"""Annotation loading and shared helpers for VinBigData."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

CLASS_NAMES = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Consolidation", "ILD", "Infiltration", "Lung Opacity", "Nodule/Mass",
    "Other lesion", "Pleural effusion", "Pleural thickening", "Pneumothorax",
    "Pulmonary fibrosis",
]
NO_FINDING_ID = 14


def load_config(path: str | Path = ROOT / "configs" / "default.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def load_annotations(cfg: dict) -> pd.DataFrame:
    """Return per-reader annotations with boxes rescaled to the PNG resolution.

    Added columns: orig_h, orig_w, x1, y1, x2, y2 (PNG pixels), w, h, area.
    "No finding" rows keep NaN boxes.
    """
    d = cfg["data"]
    df = pd.read_csv(resolve(d["annotations_csv"]))
    meta = pd.read_csv(resolve(d["meta_csv"])).rename(columns={"dim0": "orig_h", "dim1": "orig_w"})
    df = df.merge(meta[["image_id", "orig_h", "orig_w"]], on="image_id", how="left")
    missing = df["orig_h"].isna().sum()
    if missing:
        raise ValueError(f"{missing} annotation rows have no original-size metadata")

    s = d["image_size"]
    sx, sy = s / df["orig_w"], s / df["orig_h"]
    df["x1"], df["x2"] = df["x_min"] * sx, df["x_max"] * sx
    df["y1"], df["y2"] = df["y_min"] * sy, df["y_max"] * sy
    df["w"], df["h"] = df["x2"] - df["x1"], df["y2"] - df["y1"]
    df["area"] = df["w"] * df["h"]
    return df


def boxes_only(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["class_id"] != NO_FINDING_ID].copy()


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between boxes a (N,4) and b (M,4) in x1,y1,x2,y2."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)
