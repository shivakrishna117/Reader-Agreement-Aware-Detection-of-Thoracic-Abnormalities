"""Target construction from multi-reader annotations.

raw : every reader's box kept as-is (duplicates included); the baseline.
wbf : Weighted Box Fusion of the readers' boxes per image and class, giving consensus boxes.
      Each fused box also gets an `agreement` score = fraction of readers supporting it
      (used for soft targets). Validation/test ground truth always uses wbf.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from ensemble_boxes import weighted_boxes_fusion

from src.data import boxes_only

COLS = ["image_id", "class_id", "x1", "y1", "x2", "y2", "agreement"]


def raw_boxes(df: pd.DataFrame) -> pd.DataFrame:
    b = boxes_only(df)[["image_id", "class_id", "x1", "y1", "x2", "y2"]].copy()
    b["agreement"] = 1.0
    return b


def wbf_boxes(df: pd.DataFrame, size: int, iou_thr: float = 0.4) -> pd.DataFrame:
    b = boxes_only(df)
    n_readers = df.groupby("image_id")["rad_id"].nunique()
    rows = []
    for img, g in b.groupby("image_id"):
        readers = sorted(g["rad_id"].unique())
        boxes, scores, labels = [], [], []
        for r in readers:
            gr = g[g["rad_id"] == r]
            xyxy = np.clip(gr[["x1", "y1", "x2", "y2"]].to_numpy() / size, 0, 1)
            boxes.append(xyxy.tolist())
            scores.append([1.0] * len(gr))
            labels.append(gr["class_id"].astype(int).tolist())
        fb, fs, fl = weighted_boxes_fusion(boxes, scores, labels, iou_thr=iou_thr, skip_box_thr=0.0)
        # With unit scores and conf_type='avg', fused score = boxes in cluster / readers on the image
        # (capped at 1); rescale to "fraction of the image's 3 readers who drew it".
        k = len(readers) / n_readers[img]
        for box, s, lab in zip(fb, fs, fl):
            x1, y1, x2, y2 = (np.asarray(box) * size).tolist()
            rows.append((img, int(lab), x1, y1, x2, y2, float(min(1.0, s * k))))
    return pd.DataFrame(rows, columns=COLS)


def to_yolo_lines(boxes: pd.DataFrame, size: int, with_agreement: bool = False) -> list[str]:
    """YOLO rows `cls cx cy w h` (normalised); with_agreement appends the agreement score as a
    6th column (sidecar files for soft-label training; Ultralytics itself only reads 5 columns)."""
    lines = []
    for r in boxes.itertuples():
        cx, cy = (r.x1 + r.x2) / 2 / size, (r.y1 + r.y2) / 2 / size
        w, h = (r.x2 - r.x1) / size, (r.y2 - r.y1) / size
        if w <= 0 or h <= 0:
            continue
        line = f"{r.class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
        lines.append(f"{line} {r.agreement:.4f}" if with_agreement else line)
    return lines
