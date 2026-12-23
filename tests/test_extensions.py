"""CPU checks for src/extensions.py: RFS datasets, worker pickling, P2 model + partial transfer.

Run from the repo root: python tests/test_extensions.py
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
import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg

from src.extensions import (RFSSoftYOLODataset, RFSYOLODataset, build_partial_pretrained, make_trainer,
                            repeat_factors)
from src.soft import SCALE, SoftDetectionLoss

IMG = str(ROOT / "data/yolo/wbf/images/train")
DATA = {"names": {i: str(i) for i in range(14)}, "nc": 14, "channels": 3}


def make(cls, t, augment=False):
    cls.rfs_t, cls.rfs_seed = t, 42
    return cls(img_path=IMG, imgsz=1024, augment=augment, hyp=get_cfg(overrides={"imgsz": 1024}), rect=False,
               cache=None, batch_size=8, stride=32, pad=0.0, data=DATA, task="detect")


# --- 1. RFS on the real training set ----------------------------------------------------------
plain = make(RFSYOLODataset, None)
n0 = len(plain)
r_i, r_c = repeat_factors(plain.labels, 0.1)
assert n0 == 5515 and abs(r_i.mean() - 1.09) < 0.01, r_i.mean()
assert abs(r_c[12] - 2.68) < 0.02, r_c  # Pneumothorax

rfs = make(RFSYOLODataset, 0.1)
assert len(rfs) == len(rfs.im_files) == len(rfs.labels)
assert abs(len(rfs) / n0 - r_i.mean()) < 0.02, (len(rfs), n0)
# repeated images are exactly the ones containing boosted classes; normals never repeat
counts = {}
for f in rfs.im_files:
    counts[f] = counts.get(f, 0) + 1
lab = {lb["im_file"]: lb for lb in plain.labels}
for f, k in counts.items():
    if k > 1:
        cs = set(lab[f]["cls"].reshape(-1).astype(int).tolist())
        assert any(r_c[c] > 1 for c in cs), (f, cs)
assert all(counts[f] == 1 for f, lb in lab.items() if len(lb["cls"]) == 0)
pneumo = [f for f, lb in lab.items() if 12 in lb["cls"].reshape(-1).astype(int)]
print(f"RFS: {n0} -> {len(rfs)} samples; Pneumothorax images x{np.mean([counts[f] for f in pneumo]):.2f} "
      f"(expected ~{r_c[12]:.2f})")

# --- 2. RFS + soft: fractions preserved, sample loads, dataset pickles (Windows workers) --------
both = make(RFSSoftYOLODataset, 0.1, augment=True)
assert len(both) == len(rfs)
cls = np.concatenate([lb["cls"].reshape(-1) for lb in both.labels])
frac = cls - np.floor(cls)
assert (frac > 0).all() and (frac <= SCALE + 1e-6).all()
s = both[0]
assert s["img"].shape[1:] == (1024, 1024)
clone = pickle.loads(pickle.dumps(both))
assert type(clone).__name__ == "RFSSoftYOLODataset" and len(clone) == len(both)
print("RFS+soft dataset ok; pickles; sample boxes:", len(s["cls"]))

# --- 3. trainer factory ----------------------------------------------------------------------
T = make_trainer({"gamma": 1.0}, {"t": 0.1}, seed=42)
assert T.soft_gamma == 1.0 and T.rfs_t == 0.1 and T.rfs_seed == 42
T2 = make_trainer(None, {"t": 0.1})
assert T2.soft_gamma is None

# --- 4. P2 model: architecture, partial transfer, forward + soft loss ------------------------
yolo = build_partial_pretrained(str(ROOT / "configs/models/yolo11m-p2.yaml"), "yolo11m.pt", 16)
m = yolo.model
assert m.stride.tolist() == [4.0, 8.0, 16.0, 32.0], m.stride
src = YOLO("yolo11m.pt").model.float().state_dict()
dst = m.state_dict()
same = [k for k in dst if k.startswith(tuple(f"model.{i}." for i in range(17)))]
assert same and all(torch.equal(dst[k].float(), src[k].float()) for k in same), "layers 0-16 must equal COCO"
later = [k for k in dst if k.startswith("model.29.") and k in src and dst[k].shape == src[k].shape]
assert not any(torch.equal(dst[k].float(), src[k].float()) for k in later if dst[k].numel() > 1), \
    "layers > 16 must not be transferred"
n_params = sum(p.numel() for p in m.parameters())
print(f"P2 model: strides {m.stride.tolist()}, {n_params / 1e6:.1f} M params, {len(same)} tensors from COCO")
m.args = get_cfg()
m.train()
preds = m(torch.rand(2, 3, 256, 256))
loss_fn = SoftDetectionLoss(m)
batch = {"batch_idx": torch.tensor([0., 1.]), "cls": torch.tensor([[5 + SCALE / 3], [12 + SCALE]]),
         "bboxes": torch.tensor([[.5, .5, .05, .05], [.3, .3, .3, .3]])}
loss, _ = loss_fn(preds, batch)
loss.sum().backward()
assert torch.isfinite(loss).all()
print("P2 forward + soft loss ok:", [round(x, 3) for x in loss.tolist()])
print("ALL CHECKS PASSED")
