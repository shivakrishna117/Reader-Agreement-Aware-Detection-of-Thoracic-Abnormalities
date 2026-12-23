"""Reader-agreement-aware soft targets for YOLO (Ultralytics 8.4).

Each WBF consensus box carries `agreement` a in {1/3, 2/3, 1} = fraction of the image's 3 readers
who drew it. In the loss, every anchor assigned to a GT box has its task-aligned target score
multiplied by w = a**gamma. So a finding drawn by one reader asks for a lower confidence than a
unanimous one. This affects the classification BCE target and (because Ultralytics weights the box
and DFL losses by the same target scores) the localisation weight of that anchor.

The loss is renormalised by the *unweighted* target-score sum, so the only change from hard WBF
training is the per-box target. The overall loss scale and the weight of negatives stay the same.
That keeps the "WBF hard" vs "WBF soft" ablation clean.

Plumbing:
- Ultralytics rejects non-integer class ids in label files, so labels stay integer. Agreement lives
  in sidecar files `<variant>/agreement/<split>/<id>.txt` (cls cx cy w h a). The training dataset
  attaches it to each box after loading, as the fractional part of `cls` (cls = class + 0.4*a,
  frac in (0, 0.4], so int() and Ultralytics' integer-centred label histogram still see the
  class). The fraction survives mosaic, affine filtering and collation for free, because all of them index `cls` together with the boxes.
- The loss decodes the fraction (class = floor, a = frac / 0.4). Integer labels (validation) give
  frac = 0, which means weight 1, so logged val losses equal the standard loss.
- Ultralytics strips `model.criterion` before saving checkpoints, so weights stay plain YOLO files.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER
from ultralytics.utils.loss import v8DetectionLoss

SCALE = 0.4      # cls = class + SCALE * agreement
MATCH_TOL = 1e-4  # sidecar vs label-file box mismatch tolerance (normalised coords; files use 6 dp)


def encode(cls: np.ndarray, agreement: np.ndarray) -> np.ndarray:
    return np.floor(cls) + SCALE * np.clip(agreement, 1e-3, 1.0)


def decode(cls: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (integer class as float, agreement); agreement is 1 for plain integer labels."""
    base = cls.floor()
    frac = cls - base
    agreement = torch.where(frac > 1e-4, (frac / SCALE).clamp(max=1.0), torch.ones_like(frac))
    return base, agreement


def sidecar_path(im_file: str) -> Path:
    p = Path(im_file)  # <variant>/images/<split>/<id>.png
    return p.parents[2] / "agreement" / p.parent.name / f"{p.stem}.txt"


class SoftYOLODataset(YOLODataset):
    """YOLODataset whose `cls` carries the reader-agreement score in its fractional part."""

    def get_labels(self) -> list[dict]:
        labels = super().get_labels()
        n_box = n_miss = 0
        agree_sum = 0.0
        for lb in labels:
            n = len(lb["cls"])
            if n == 0:
                continue
            path = sidecar_path(lb["im_file"])
            if not path.exists():
                raise FileNotFoundError(f"Soft labels need agreement sidecars; missing {path}. "
                                        "Run: python scripts/prepare_yolo.py --variant wbf")
            side = np.loadtxt(path, ndmin=2, dtype=np.float64)
            cls = lb["cls"].reshape(-1)
            agreement = np.ones(n)
            # Match by class + box, not by line order: the label loader can drop duplicates and reorder
            for k in range(n):
                cand = side[side[:, 0] == cls[k]]
                if len(cand) == 0:
                    n_miss += 1
                    continue
                d = np.abs(cand[:, 1:5] - lb["bboxes"][k]).max(1)
                j = int(d.argmin())
                if d[j] > MATCH_TOL:
                    n_miss += 1
                    continue
                agreement[k] = cand[j, 5]
            lb["cls"] = encode(lb["cls"], agreement.reshape(-1, 1)).astype(np.float32)
            n_box += n
            agree_sum += float(agreement.sum())
        if n_miss:
            raise ValueError(f"{n_miss}/{n_box} boxes had no matching agreement sidecar row")
        LOGGER.info(f"{self.prefix}soft labels: {n_box} boxes, mean agreement {agree_sum / max(n_box, 1):.3f}")
        return labels


class WeightedAssigner(nn.Module):
    """Wraps TaskAlignedAssigner; scales target scores by the assigned GT box's weight."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner
        self.gt_weight: torch.Tensor | None = None  # (b, n_max_boxes), set before each call
        self.norm_ratio: torch.Tensor | float = 1.0

    def forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, **extra):
        out = self.inner(pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, **extra)
        self.norm_ratio = 1.0
        if gt_bboxes.shape[1] == 0 or self.gt_weight is None:
            return out
        target_labels, target_bboxes, target_scores, fg_mask, target_gt_idx = out
        w = self.gt_weight.gather(1, target_gt_idx.long())  # (b, anchors)
        hard_sum = target_scores.sum().clamp(min=1)
        target_scores = target_scores * w.unsqueeze(-1).to(target_scores.dtype)
        self.norm_ratio = target_scores.sum().clamp(min=1) / hard_sum
        return target_labels, target_bboxes, target_scores, fg_mask, target_gt_idx


class SoftDetectionLoss(v8DetectionLoss):
    def __init__(self, model: nn.Module, gamma: float = 1.0, **kw):
        super().__init__(model, **kw)
        self.gamma = gamma
        self.assigner = WeightedAssigner(self.assigner)

    def get_assigned_targets_and_loss(self, preds, batch, **assign_kwargs):
        cls, agreement = decode(batch["cls"].view(-1).float())
        weight = agreement.pow(self.gamma)
        batch = {**batch, "cls": cls.view_as(batch["cls"])}
        bs = preds["boxes"].shape[0]
        n = len(weight)
        t = torch.cat((batch["batch_idx"].view(-1, 1).float(), weight.view(-1, 1),
                       torch.zeros(n, 4, device=weight.device)), 1)
        # Same padding as the GT boxes, so index j in gt_weight matches GT j of each image
        self.assigner.gt_weight = self.preprocess(t.to(self.device), bs,
                                                  scale_tensor=torch.ones(4, device=self.device))[..., 0]
        out, loss, _ = super().get_assigned_targets_and_loss(preds, batch, **assign_kwargs)
        # Super divided by the soft target-score sum; switch to the hard sum (see module docstring)
        loss = loss * self.assigner.norm_ratio
        self.assigner.gt_weight = None
        return out, loss, dict(zip(self.loss_names, loss.detach()))


class SoftLabelTrainer(DetectionTrainer):
    """DetectionTrainer with agreement-weighted targets. Subclass via make_soft_trainer(gamma)."""

    gamma: float = 1.0

    def build_dataset(self, img_path, mode="train", batch=None):
        if mode != "train":
            return super().build_dataset(img_path, mode, batch)
        import ultralytics.data.build as build
        orig = build.YOLODataset
        build.YOLODataset = SoftYOLODataset
        try:
            return super().build_dataset(img_path, mode, batch)
        finally:
            build.YOLODataset = orig

    def set_model_attributes(self):
        super().set_model_attributes()  # attaches model.args, needed by the loss
        self.model.criterion = SoftDetectionLoss(self.model, gamma=self.gamma)
        LOGGER.info(f"Soft agreement labels enabled (gamma={self.gamma})")


def make_soft_trainer(gamma: float = 1.0) -> type[SoftLabelTrainer]:
    return type("SoftLabelTrainer", (SoftLabelTrainer,), {"gamma": float(gamma)})
