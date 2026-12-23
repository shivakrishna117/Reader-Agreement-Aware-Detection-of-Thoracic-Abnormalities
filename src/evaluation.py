"""Evaluation: COCO metrics (pycocotools), fast weighted AP for bootstrap, P/R/F1, localisation errors.

All boxes are x1,y1,x2,y2 in 1024 px coordinates.
"""
from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from src.data import CLASS_NAMES, iou_matrix

REC_THRS = np.linspace(0, 1, 101)


# ------------------------------------------------------------------ COCO-style
def _coco_objects(gt: pd.DataFrame, pred: pd.DataFrame, image_ids: list[str]):
    idx = {iid: k for k, iid in enumerate(image_ids)}
    images = [{"id": idx[i], "width": 1024, "height": 1024} for i in image_ids]
    cats = [{"id": c, "name": n} for c, n in enumerate(CLASS_NAMES)]
    anns = []
    for k, r in enumerate(gt.itertuples()):
        w, h = r.x2 - r.x1, r.y2 - r.y1
        anns.append({"id": k + 1, "image_id": idx[r.image_id], "category_id": int(r.class_id),
                     "bbox": [r.x1, r.y1, w, h], "area": w * h, "iscrowd": 0})
    coco_gt = COCO()
    coco_gt.dataset = {"images": images, "categories": cats, "annotations": anns}
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt.createIndex()
    dets = [{"image_id": idx[r.image_id], "category_id": int(r.class_id), "score": float(r.score),
             "bbox": [r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1]} for r in pred.itertuples()]
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(dets) if dets else COCO()
    return coco_gt, coco_dt


def coco_metrics(gt: pd.DataFrame, pred: pd.DataFrame, image_ids: list[str]) -> tuple[dict, pd.DataFrame]:
    coco_gt, coco_dt = _coco_objects(gt, pred, image_ids)
    out = {}
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.evaluate(); ev.accumulate(); ev.summarize()
    s = ev.stats
    out.update({"mAP50_95": s[0], "mAP50": s[1], "mAP75": s[2], "AP_small": s[3], "AP_medium": s[4],
                "AP_large": s[5], "AR100": s[8]})
    # precision: [T iou, R recall, K class, A area, M maxdet]
    prec = ev.eval["precision"]
    per_class = []
    for k in range(len(CLASS_NAMES)):
        p50 = prec[0, :, k, 0, -1]; pall = prec[:, :, k, 0, -1]
        per_class.append({"class": CLASS_NAMES[k],
                          "AP50": p50[p50 > -1].mean() if (p50 > -1).any() else np.nan,
                          "AP50_95": pall[pall > -1].mean() if (pall > -1).any() else np.nan})
    # Official VinBigData competition metric: mAP at IoU 0.4
    with contextlib.redirect_stdout(io.StringIO()):
        ev4 = COCOeval(coco_gt, coco_dt, "bbox")
        ev4.params.iouThrs = np.array([0.4])
        ev4.evaluate(); ev4.accumulate()
    p4 = ev4.eval["precision"][0, :, :, 0, -1]
    out["mAP40_official"] = float(np.mean([p4[:, k][p4[:, k] > -1].mean() for k in range(p4.shape[1]) if (p4[:, k] > -1).any()]))
    return {k: float(v) for k, v in out.items()}, pd.DataFrame(per_class)


# ------------------------------------------------- matching for bootstrap/PR
def match(gt: pd.DataFrame, pred: pd.DataFrame, image_ids: list[str], iou_thr: float = 0.5) -> dict:
    """Greedy COCO-style matching per image and class.

    Returns per-class arrays: img (image index), score, tp (0/1), best_iou, and gt_per_img (n_images,).
    Also detection-level `dup` flags (FP that overlaps an already-matched GT), and GT-level arrays
    (same order): gt_best_iou, gt_score (score of the detection matched to it, 0 if missed) and
    gt_agree (reader agreement of the GT box, if the GT has an `agreement` column, else NaN).
    """
    idx = {iid: k for k, iid in enumerate(image_ids)}
    g = {k: v for k, v in gt.groupby(["image_id", "class_id"])}
    p = {k: v for k, v in pred.groupby(["image_id", "class_id"])}
    res = {}
    for c in range(len(CLASS_NAMES)):
        imgs, scores, tps, ious, dups = [], [], [], [], []
        gt_per_img = np.zeros(len(image_ids))
        gt_best_iou = []  # best IoU each GT box reaches with any same-class detection
        gt_score, gt_agree = [], []
        for iid in image_ids:
            gb = g.get((iid, c)); pb = p.get((iid, c))
            ng = 0 if gb is None else len(gb)
            gt_per_img[idx[iid]] = ng
            if ng:
                gt_agree += (gb["agreement"].tolist() if "agreement" in gb else [np.nan] * ng)
            if pb is None:
                gt_best_iou += [0.0] * ng
                gt_score += [0.0] * ng
                continue
            pb = pb.sort_values("score", ascending=False)
            pbox = pb[["x1", "y1", "x2", "y2"]].to_numpy()
            if ng:
                iou = iou_matrix(pbox, gb[["x1", "y1", "x2", "y2"]].to_numpy())
                gt_best_iou += iou.max(0).tolist()
            used = np.zeros(ng, bool)
            matched_score = np.zeros(ng)
            for d in range(len(pb)):
                tp, best, dup = 0, 0.0, 0
                if ng:
                    cand = np.where(~used, iou[d], -1)
                    j = int(cand.argmax()); best = float(iou[d].max())
                    if cand[j] >= iou_thr:
                        used[j] = True; tp = 1
                        matched_score[j] = pb["score"].iat[d]
                    elif best >= iou_thr:
                        dup = 1
                imgs.append(idx[iid]); scores.append(pb["score"].iat[d]); tps.append(tp)
                ious.append(best); dups.append(dup)
            gt_score += matched_score.tolist()
        order = np.argsort(-np.asarray(scores), kind="stable")
        res[c] = {"img": np.asarray(imgs, int)[order], "score": np.asarray(scores)[order],
                  "tp": np.asarray(tps)[order], "iou": np.asarray(ious)[order],
                  "dup": np.asarray(dups)[order], "gt_per_img": gt_per_img,
                  "gt_best_iou": np.asarray(gt_best_iou), "gt_score": np.asarray(gt_score),
                  "gt_agree": np.asarray(gt_agree, float)}
    return res


def weighted_ap(m: dict, w: np.ndarray) -> float:
    """101-point interpolated AP for one class with per-image weights w (bootstrap multiplicities)."""
    n_gt = (m["gt_per_img"] * w).sum()
    if n_gt == 0:
        return np.nan
    dw = w[m["img"]]
    tp = np.cumsum(m["tp"] * dw); fp = np.cumsum((1 - m["tp"]) * dw)
    if len(tp) == 0:
        return 0.0
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-12)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    ix = np.searchsorted(rec, REC_THRS, side="left")
    return float(np.where(ix < len(prec), prec[np.minimum(ix, len(prec) - 1)], 0).mean())


def map_from_matches(matches: dict, w: np.ndarray) -> tuple[float, np.ndarray]:
    aps = np.array([weighted_ap(matches[c], w) for c in range(len(CLASS_NAMES))])
    return float(np.nanmean(aps)), aps


def bootstrap(matches: dict, n_images: int, n: int = 1000, seed: int = 0) -> np.ndarray:
    """Return (n, 1 + n_classes) array: column 0 = mAP50, rest = per-class AP50."""
    rng = np.random.default_rng(seed)
    out = np.empty((n, 1 + len(CLASS_NAMES)))
    for b in range(n):
        w = np.bincount(rng.integers(0, n_images, n_images), minlength=n_images).astype(float)
        m, aps = map_from_matches(matches, w)
        out[b, 0] = m; out[b, 1:] = aps
    return out


# ------------------------------------------------------------ thresholds/PR
def prf_at(matches: dict, thr: float) -> dict:
    tp = sum(int(m["tp"][m["score"] >= thr].sum()) for m in matches.values())
    nd = sum(int((m["score"] >= thr).sum()) for m in matches.values())
    ng = sum(m["gt_per_img"].sum() for m in matches.values())
    p = tp / nd if nd else 0.0; r = tp / ng if ng else 0.0
    return {"threshold": thr, "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "tp": tp, "fp": nd - tp, "fn": int(ng - tp)}


def best_f1_threshold(matches: dict) -> float:
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    return float(max(grid, key=lambda t: prf_at(matches, t)["f1"]))


# ---------------------------------------------------------------- calibration
def _ece_arrays(matches: dict, min_score: float):
    s = np.concatenate([m["score"] for m in matches.values()])
    t = np.concatenate([m["tp"] for m in matches.values()]).astype(float)
    img = np.concatenate([m["img"] for m in matches.values()])
    keep = s >= min_score
    return s[keep], t[keep], img[keep]


def detection_ece(matches: dict, n_bins: int = 10, min_score: float = 0.0,
                  w: np.ndarray | None = None) -> tuple[float, pd.DataFrame]:
    """Detection expected calibration error (D-ECE, Kuppers et al. 2020, confidence-only form).

    Pools all classes' detections with score >= min_score; equal-width confidence bins; in each bin
    compares mean confidence with precision (fraction of TPs at the matching IoU).
    ECE = sum_b n_b/N * |precision_b - conf_b|. Optional per-image weights w (bootstrap).
    Returns (ece, reliability table)."""
    s, t, img = _ece_arrays(matches, min_score)
    dw = np.ones(len(s)) if w is None else w[img]
    total = dw.sum()
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(s, edges[1:-1]), 0, n_bins - 1)
    rows, ece = [], 0.0
    for k in range(n_bins):
        sel = b == k
        n = dw[sel].sum()
        conf = float((s[sel] * dw[sel]).sum() / n) if n else np.nan
        prec = float((t[sel] * dw[sel]).sum() / n) if n else np.nan
        if n:
            ece += n / total * abs(prec - conf)
        rows.append({"bin_low": edges[k], "bin_high": edges[k + 1], "n": float(n), "mean_conf": conf,
                     "precision": prec})
    return (float(ece) if total else np.nan), pd.DataFrame(rows)


def bootstrap_ece(matches: dict, n_images: int, n: int = 1000, seed: int = 0,
                  min_scores: tuple = (0.0, 0.1)) -> np.ndarray:
    """(n, len(min_scores)) bootstrap ECE; same image resampling seed as bootstrap() for paired tests."""
    rng = np.random.default_rng(seed)
    out = np.empty((n, len(min_scores)))
    for b in range(n):
        w = np.bincount(rng.integers(0, n_images, n_images), minlength=n_images).astype(float)
        out[b] = [detection_ece(matches, min_score=ms, w=w)[0] for ms in min_scores]
    return out


def agreement_report(matches: dict, thr: float) -> pd.DataFrame:
    """Per reader-agreement level of the GT boxes: recall at `thr` and mean confidence of matched
    detections. Tests whether confidence tracks how many readers drew the finding."""
    agree = np.concatenate([m["gt_agree"] for m in matches.values()])
    score = np.concatenate([m["gt_score"] for m in matches.values()])
    if np.isnan(agree).all():
        return pd.DataFrame()
    level = np.round(agree * 3).astype(int)  # 1, 2, 3 readers
    rows = []
    for r in sorted(set(level.tolist())):
        sel = level == r
        hit = score[sel] > 0
        rows.append({"readers": f"{r}/3", "n_gt": int(sel.sum()),
                     "recall_any": float(hit.mean()),
                     "recall_at_thr": float((score[sel] >= thr).mean()),
                     "mean_matched_score": float(score[sel][hit].mean()) if hit.any() else np.nan})
    return pd.DataFrame(rows)


def localisation_report(matches: dict, thr: float, iou_thr: float = 0.5) -> pd.DataFrame:
    rows = []
    for c, m in matches.items():
        keep = m["score"] >= thr
        tp = m["tp"][keep]; dup = m["dup"][keep]; iou = m["iou"][keep]
        n_gt = int(m["gt_per_img"].sum())
        rows.append({"class": CLASS_NAMES[c], "gt": n_gt, "tp": int(tp.sum()),
                     "missed": n_gt - int(tp.sum()),
                     "fp_background": int(((tp == 0) & (iou < 0.1)).sum()),
                     "fp_poor_localisation": int(((tp == 0) & (iou >= 0.1) & (iou < iou_thr)).sum()),
                     "fp_duplicate": int(dup.sum()),
                     "median_tp_iou": float(np.median(iou[tp == 1])) if tp.sum() else np.nan})
    return pd.DataFrame(rows)
