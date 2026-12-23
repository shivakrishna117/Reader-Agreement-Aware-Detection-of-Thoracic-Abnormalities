"""CPU checks for src/soft.py (run while the GPU is busy)."""
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import v8DetectionLoss

from src.soft import SCALE, SoftDetectionLoss, SoftYOLODataset, decode

torch.manual_seed(0)

# --- 1. loss equivalence / sensitivity on a tiny model ---------------------------------------
model = DetectionModel("yolo11n.yaml", nc=14, verbose=False)
model.args = get_cfg()
model.train()
img = torch.rand(2, 3, 256, 256)
preds = model(img)
cls_int = torch.tensor([[3.], [13.], [0.], [7.]])
batch = {"batch_idx": torch.tensor([0., 0., 1., 1.]), "cls": cls_int,
         "bboxes": torch.tensor([[.3, .3, .2, .2], [.6, .6, .3, .4], [.5, .5, .4, .4], [.2, .7, .1, .1]])}

hard = v8DetectionLoss(model)
soft = SoftDetectionLoss(model, gamma=1.0)
l_hard, items_hard = hard(preds, batch)
l_int, _ = soft(preds, batch)                                       # integer labels -> weight 1
l_one, _ = soft(preds, {**batch, "cls": cls_int + SCALE * 1.0})      # agreement 1 everywhere
agree = torch.tensor([[1 / 3], [2 / 3], [1.], [1 / 3]])
l_mix, items_mix = soft(preds, {**batch, "cls": cls_int + SCALE * agree})
print("hard          ", l_hard.tolist())
print("soft int      ", l_int.tolist())
print("soft agree=1  ", l_one.tolist())
print("soft mixed    ", l_mix.tolist())
assert torch.allclose(l_hard, l_int, atol=1e-5), "integer labels must reproduce the stock loss"
assert torch.allclose(l_hard, l_one, atol=1e-5), "agreement 1 must reproduce the stock loss"
assert not torch.allclose(l_hard, l_mix, atol=1e-4), "agreement < 1 must change the loss"
# gradient flows
l_mix.sum().backward()
assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())

# empty batch (normal images only)
empty = {"batch_idx": torch.zeros(0), "cls": torch.zeros(0, 1), "bboxes": torch.zeros(0, 4)}
le_h, _ = hard(model(img), empty)
le_s, _ = soft(model(img), empty)
assert torch.allclose(le_h, le_s, atol=1e-5), (le_h, le_s)
print("empty batch ok", le_s.tolist())

# decode round trip
b, a = decode((cls_int + SCALE * agree).view(-1))
assert torch.equal(b, cls_int.view(-1)) and torch.allclose(a, agree.view(-1), atol=1e-5)

# --- 2. real dataset: agreement attached to every training box -------------------------------
hyp = get_cfg(overrides={"imgsz": 1024, "cache": False})
ds = SoftYOLODataset(img_path=str(ROOT / "data/yolo/wbf/images/train"), imgsz=1024, augment=False,
                     hyp=hyp, rect=False, cache=None, batch_size=8, stride=32, pad=0.0,
                     data={"names": {i: str(i) for i in range(14)}, "nc": 14, "channels": 3},
                     task="detect")
cls = np.concatenate([lb["cls"].reshape(-1) for lb in ds.labels])
frac = cls - np.floor(cls)
agr = np.round(frac / SCALE * 3) / 3
print("boxes", len(cls), "agreement counts", sorted(Counter(np.round(agr, 3)).items()))
assert len(cls) == 17905 and (frac > 0).all() and (frac <= SCALE + 1e-6).all()
# class histogram unchanged by the encoding
assert np.array_equal(np.bincount(cls.astype(int), minlength=14),
                      np.histogram(cls, bins=np.linspace(0, 14, 15) - 0.5)[0])
# a full augmented sample still carries the fractions
ds2 = SoftYOLODataset(img_path=str(ROOT / "data/yolo/wbf/images/train"), imgsz=1024, augment=True,
                      hyp=get_cfg(overrides={"imgsz": 1024, "mosaic": 1.0}), rect=False, cache=None,
                      batch_size=8, stride=32, pad=0.0,
                      data={"names": {i: str(i) for i in range(14)}, "nc": 14, "channels": 3}, task="detect")
s = ds2[0]
f = s["cls"].view(-1) - s["cls"].view(-1).floor()
print("augmented sample:", len(f), "boxes, fractions", sorted(set(np.round(f.numpy() / SCALE, 3).tolist())))
assert len(f) == 0 or (f > 0).all()
print("ALL CHECKS PASSED")

