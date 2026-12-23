"""CPU checks for the image-quality augmentation (src/extensions.py: QualityAug, QualityYOLODataset).

Run from the repo root: python tests/test_quality_aug.py
"""
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import yaml
from ultralytics.cfg import get_cfg

from src.extensions import ExtTrainer, QualityAug, QualityYOLODataset, make_trainer

IMG = str(ROOT / "data/yolo/wbf/images/train")
DATA = {"names": {i: str(i) for i in range(14)}, "nc": 14, "channels": 3}
CFG = yaml.safe_load(open(ROOT / "configs/wbf_quality.yaml", encoding="utf-8"))["quality_aug"]

# 1. The transform itself: always-on settings change pixels, keep shape/dtype, never touch boxes
img = np.full((64, 64, 3), 128, np.uint8)
img[16:48, 16:48] = 220
for kw in ({"blur_p": 1, "noise_p": 0, "jpeg_p": 0}, {"blur_p": 0, "noise_p": 1, "jpeg_p": 0},
           {"blur_p": 0, "noise_p": 0, "jpeg_p": 1, "jpeg_quality": (30, 30)}):
    np.random.seed(0)
    lab = {"img": img.copy(), "bboxes_marker": 1}
    out = QualityAug(**kw)(lab)
    assert out["img"].shape == img.shape and out["img"].dtype == np.uint8, kw
    assert (out["img"] != img).any(), f"no change with {kw}"
    assert out["bboxes_marker"] == 1
    assert (out["img"][..., 0] == out["img"][..., 1]).all(), "grey image must stay grey"
np.random.seed(0)
same = QualityAug(blur_p=0, noise_p=0, jpeg_p=0)({"img": img.copy()})["img"]
assert (same == img).all()
# noise level matches the requested std
np.random.seed(1)
big = np.full((512, 512, 3), 128, np.uint8)
n = QualityAug(blur_p=0, noise_p=1, noise_std=(10, 10), jpeg_p=0)({"img": big.copy()})["img"].astype(float) - 128
assert abs(n.std() - 10) < 0.3, n.std()
print("QualityAug transform ok")

# 2. Dataset: inserted right before Format when augmenting, absent for validation-style datasets
QualityYOLODataset.quality_cfg = CFG
hyp = get_cfg(overrides={"imgsz": 1024})
ds = QualityYOLODataset(img_path=IMG, imgsz=1024, augment=True, hyp=hyp, rect=False, cache=None, batch_size=8,
                        stride=32, pad=0.0, data=DATA, task="detect")
names = [type(t).__name__ for t in ds.transforms.transforms]
assert names[-2:] == ["QualityAug", "Format"], names
noaug = QualityYOLODataset(img_path=IMG, imgsz=1024, augment=False, hyp=hyp, rect=False, cache=None, batch_size=8,
                           stride=32, pad=0.0, data=DATA, task="detect")
assert "QualityAug" not in [type(t).__name__ for t in noaug.transforms.transforms]
# close_mosaic rebuilds transforms: still inserted exactly once
ds.close_mosaic(hyp)
names = [type(t).__name__ for t in ds.transforms.transforms]
assert names.count("QualityAug") == 1 and names[-2:] == ["QualityAug", "Format"], names
# Windows workers unpickle the dataset: the transform keeps its parameters without the class attribute
QualityYOLODataset.quality_cfg = None
ds2 = pickle.loads(pickle.dumps(ds))
qa = [t for t in ds2.transforms.transforms if isinstance(t, QualityAug)][0]
assert qa.noise_p == CFG["noise_p"] and qa.noise_std == tuple(CFG["noise_std"]), qa
sample = ds2[0]
assert sample["img"].shape[0] == 3 and len(sample["bboxes"]) == len(sample["cls"])
print("QualityYOLODataset ok:", qa)

# 3. Trainer factory
T = make_trainer(None, None, seed=42, quality_aug=CFG)
assert issubclass(T, ExtTrainer) and T.quality_aug == CFG and T.soft_gamma is None and not T.rfs_t
print("ALL CHECKS PASSED")
