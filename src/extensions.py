"""Training extensions, combinable per config: soft agreement labels, repeat-factor sampling
(RFS), and partial COCO weight transfer for the P2 model.

- soft labels: see src/soft.py (dataset encoding + SoftDetectionLoss).
- RFS (Gupta et al., LVIS 2019): class c gets r_c = max(1, sqrt(t / f_c)), f_c = fraction of training
  images containing c; an image is repeated r_i = max_c r_c over its classes (1 for normal images).
  Fractional repeats use stochastic rounding, drawn ONCE with a fixed seed (a static oversampled
  index list; the original re-draws every epoch, a negligible difference at these repeat factors).
  At t = 0.1 the epoch grows ~9% and 6 rare classes are oversampled (Pneumothorax x2.7).
- Image-quality augmentation: random Gaussian blur, additive grey Gaussian noise
  and JPEG re-compression, applied after the geometric augmentations (pixel-only, boxes unchanged).
  Motivated by the robustness test: models trained without it collapse under mild sensor noise.

Dataset classes are module-level (not built with type()) because Windows dataloader workers unpickle
the dataset by import path. Do not rename them while a run that uses them is training.
"""
from __future__ import annotations

import re

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER

from src.soft import SoftDetectionLoss, SoftYOLODataset


# ------------------------------------------------------------------- RFS
def repeat_factors(labels: list[dict], t: float) -> tuple[np.ndarray, dict]:
    classes = [set(np.floor(lb["cls"].reshape(-1)).astype(int).tolist()) for lb in labels]
    n = len(labels)
    counts: dict[int, int] = {}
    for cs in classes:
        for c in cs:
            counts[c] = counts.get(c, 0) + 1
    r_c = {c: max(1.0, float(np.sqrt(t / (k / n)))) for c, k in counts.items()}
    r_i = np.array([max([1.0] + [r_c[c] for c in cs]) for cs in classes])
    return r_i, r_c


def repeat_labels(labels: list[dict], t: float, seed: int) -> list[dict]:
    r_i, r_c = repeat_factors(labels, t)
    rng = np.random.default_rng(seed)
    base = np.floor(r_i)
    k = (base + (rng.random(len(r_i)) < (r_i - base))).astype(int)
    out = [lb for lb, ki in zip(labels, k) for _ in range(ki)]  # shared dicts: items are deep-copied on access
    boosted = ", ".join(f"{c}:x{r:.2f}" for c, r in sorted(r_c.items()) if r > 1)
    LOGGER.info(f"RFS t={t}: {len(labels)} -> {len(out)} samples/epoch (x{len(out) / len(labels):.3f}); "
                f"class repeat factors {boosted or 'none > 1'}")
    return out


class RepeatFactorMixin:
    rfs_t: float | None = None  # set by ExtTrainer before construction (main process only)
    rfs_seed: int = 0

    def get_labels(self) -> list[dict]:
        labels = super().get_labels()
        if self.rfs_t:
            labels = repeat_labels(labels, self.rfs_t, self.rfs_seed)
            self.im_files = [lb["im_file"] for lb in labels]
        return labels


class RFSYOLODataset(RepeatFactorMixin, YOLODataset):
    pass


class RFSSoftYOLODataset(RepeatFactorMixin, SoftYOLODataset):
    pass


# ------------------------------------------------- image-quality augmentation
class QualityAug:
    """Pixel-only degradations (each applied independently with its own probability):
    blur ~ Gaussian sigma U(blur_sigma), noise ~ N(0, s) with s ~ U(noise_std) grey levels (same on all channels,
    the images are grey), JPEG quality ~ U(jpeg_quality). Randomness comes from np.random, which Ultralytics
    seeds per dataloader worker."""

    def __init__(self, blur_p=0.2, blur_sigma=(0.5, 2.0), noise_p=0.3, noise_std=(2.0, 12.0),
                 jpeg_p=0.2, jpeg_quality=(30, 90)):
        self.blur_p, self.blur_sigma = float(blur_p), tuple(blur_sigma)
        self.noise_p, self.noise_std = float(noise_p), tuple(noise_std)
        self.jpeg_p, self.jpeg_quality = float(jpeg_p), tuple(jpeg_quality)

    def __call__(self, labels: dict) -> dict:
        img = labels["img"]
        if np.random.rand() < self.blur_p:
            img = cv2.GaussianBlur(img, (0, 0), np.random.uniform(*self.blur_sigma))
        if np.random.rand() < self.noise_p:
            n = np.random.normal(0, np.random.uniform(*self.noise_std), img.shape[:2]).astype(np.float32)
            img = np.clip(img.astype(np.float32) + n[..., None], 0, 255).astype(np.uint8)
        if np.random.rand() < self.jpeg_p:
            q = int(np.random.randint(self.jpeg_quality[0], self.jpeg_quality[1] + 1))
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
            if ok:
                img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        labels["img"] = np.ascontiguousarray(img)
        return labels

    def __repr__(self) -> str:
        return (f"QualityAug(blur p={self.blur_p} sigma={self.blur_sigma}, noise p={self.noise_p} "
                f"std={self.noise_std}, jpeg p={self.jpeg_p} q={self.jpeg_quality})")


class QualityYOLODataset(YOLODataset):
    """YOLODataset with QualityAug inserted just before Format (i.e. after mosaic/affine/flip/HSV).
    build_transforms runs again at close_mosaic, and the transform is re-inserted there too."""

    quality_cfg: dict | None = None  # set by ExtTrainer before construction (main process only)

    def build_transforms(self, hyp=None):
        t = super().build_transforms(hyp)
        if self.augment and self.quality_cfg:
            t.insert(-1, QualityAug(**self.quality_cfg))
        return t


# --------------------------------------------------------------- trainer
class ExtTrainer(DetectionTrainer):
    """DetectionTrainer with optional soft labels and RFS. Build subclasses with make_trainer()."""

    soft_gamma: float | None = None
    rfs_t: float | None = None
    rfs_seed: int = 0
    quality_aug: dict | None = None

    def build_dataset(self, img_path, mode="train", batch=None):
        if mode != "train" or (self.soft_gamma is None and not self.rfs_t and not self.quality_aug):
            return super().build_dataset(img_path, mode, batch)
        if self.quality_aug:
            if self.soft_gamma is not None or self.rfs_t:
                raise NotImplementedError("quality_aug is only implemented without soft labels / RFS")
            cls = QualityYOLODataset
            cls.quality_cfg = dict(self.quality_aug)
        elif self.rfs_t:
            cls = RFSSoftYOLODataset if self.soft_gamma is not None else RFSYOLODataset
            cls.rfs_t, cls.rfs_seed = self.rfs_t, self.rfs_seed
        else:
            cls = SoftYOLODataset
        import ultralytics.data.build as build
        orig = build.YOLODataset
        build.YOLODataset = cls
        try:
            return super().build_dataset(img_path, mode, batch)
        finally:
            build.YOLODataset = orig

    def set_model_attributes(self):
        super().set_model_attributes()
        if self.soft_gamma is not None:
            self.model.criterion = SoftDetectionLoss(self.model, gamma=self.soft_gamma)
            LOGGER.info(f"Soft agreement labels enabled (gamma={self.soft_gamma})")


def make_trainer(soft_labels: dict | None = None, rfs: dict | None = None, seed: int = 0,
                 quality_aug: dict | None = None) -> type[ExtTrainer]:
    attrs = {"soft_gamma": float(soft_labels.get("gamma", 1.0)) if soft_labels else None,
             "rfs_t": float(rfs["t"]) if rfs else None, "rfs_seed": seed,
             "quality_aug": dict(quality_aug) if quality_aug else None}
    return type("ExtTrainer", (ExtTrainer,), attrs)


# ------------------------------------------------- partial weight transfer
def build_partial_pretrained(model_yaml: str, weights: str, max_layer: int) -> YOLO:
    """YOLO from `model_yaml`, initialised from `weights` for layers 0..max_layer only (matching names
    and shapes). Layers after max_layer are re-indexed in the new architecture, so a name+shape match
    there would be a coincidence, not the same layer; they are left at random init."""
    yolo = YOLO(model_yaml)
    src = YOLO(weights).model.float().state_dict()
    dst = yolo.model.state_dict()
    layer = re.compile(r"^model\.(\d+)\.")
    keep = {k: v for k, v in src.items()
            if (m := layer.match(k)) and int(m.group(1)) <= max_layer and k in dst and dst[k].shape == v.shape}
    yolo.model.load_state_dict(keep, strict=False)
    n_dst = sum(1 for k in dst if not k.endswith("num_batches_tracked"))
    n_keep = sum(1 for k in keep if not k.endswith("num_batches_tracked"))
    LOGGER.info(f"Partial transfer {weights} -> {model_yaml}: {n_keep}/{n_dst} tensors (layers 0-{max_layer})")
    yolo.load(yolo.model)  # marks the model as checkpoint-initialised so train() starts from these weights
    return yolo
