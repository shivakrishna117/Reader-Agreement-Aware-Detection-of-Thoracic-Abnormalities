"""Additional CPU analyses for the report (16 Nov), all from saved predictions:

1. GT-definition sensitivity: re-score val/test predictions with 1-reader GT boxes ignored (COCO iscrowd regions)
   and with only >=2-reader boxes kept, for every evaluated run.
2. Post-hoc calibration: Platt scaling (logistic regression on logit(score) -> TP at IoU 0.5) fitted on VAL
   detections of each model, applied to TEST; D-ECE before / after on the SAME detections (original score >= 0.1). mAP is unchanged by
   construction (one monotone map shared by all classes keeps every per-class ranking).
3. Multiplicity: moved to scripts/holm.py (single-model and ensemble comparisons, one Holm family). (Old note: family
   chosen after the results were known), Holm-corrected.
4. Same-reader overlaps: how often one reader drew two same-class boxes with IoU >= 0.4 on one image (the case where
   the WBF agreement score would count one reader twice).
5. Image-level audit: original DICOM sizes/aspect ratios (train_meta.csv) and intensity/contrast spread per split.
   Near-duplicate images are checked by scripts/duplicate_check.py (run it first; it caches the thumbnails used here).

Usage: python scripts/extra_analyses.py           -> report/extra_analyses.json + printed tables
"""
import contextlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd
from pycocotools.cocoeval import COCOeval

from src import evaluation as E
from src.data import ROOT, boxes_only, iou_matrix, load_annotations, load_config, resolve

cfg = load_config()
RUNS = ROOT / "runs"
RUN_NAMES = ["baseline_s42", "baseline_s43", "baseline_s44", "wbf_s42", "wbf_s43", "wbf_s44", "soft_s42", "soft_s43",
             "wbf_rfs_s42", "wbf_p2_b6_s42", "wbf_quality_s42", "wbf_quality_s43", "wbf640_s42"]
split = pd.read_csv(resolve(cfg["split"]["out_csv"]))
ids = {s: sorted(split.loc[split["split"] == s, "image_id"]) for s in ("val", "test")}
gts = {s: pd.read_csv(resolve(cfg["yolo"]["root"]) / "gt" / f"{s}_consensus.csv") for s in ("val", "test")}
out = {}


# ------------------------------------------------------------------ 1. GT definition
def coco_map(gt, pred, image_ids, ignore=None):
    cg, cd = E._coco_objects(gt, pred, image_ids)
    if ignore is not None:
        for a, ig in zip(cg.dataset["annotations"], ignore):
            a["iscrowd"] = int(ig)
        with contextlib.redirect_stdout(io.StringIO()):
            cg.createIndex()
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(cg, cd, "bbox"); ev.evaluate(); ev.accumulate(); ev.summarize()
    return float(ev.stats[1]), float(ev.stats[0])


rows = []
for r in RUN_NAMES:
    for s in ("val", "test"):
        pred = pd.read_csv(RUNS / r / f"eval_{s}" / "predictions.csv")
        gt = gts[s]
        all50, all5095 = coco_map(gt, pred, ids[s])
        ig50, _ = coco_map(gt, pred, ids[s], ignore=(gt["agreement"] < 0.5).to_numpy())
        two = gt[gt["agreement"] > 0.5]
        two50, _ = coco_map(two, pred, ids[s])
        three = gt[gt["agreement"] > 0.9]
        three50, _ = coco_map(three, pred, ids[s])
        rows.append({"run": r, "split": s, "mAP50_all": all50, "mAP50_ignore_1reader": ig50,
                     "mAP50_ge2_only": two50, "mAP50_3of3_only": three50})
gtdef = pd.DataFrame(rows)
out["gt_definition"] = gtdef.round(4).to_dict("records")
print("1. GT definition sensitivity (mAP50)\n", gtdef.round(3).to_string(index=False))


# ------------------------------------------------------------------ 2. Platt scaling
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt(s, y, iters=500):
    """Newton's method on the logistic log-likelihood with features [logit(s), 1]."""
    X = np.stack([logit(s), np.ones_like(s)], 1)
    w = np.array([1.0, 0.0])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y)
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(2)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def apply_platt(s, w):
    return 1 / (1 + np.exp(-(w[0] * logit(s) + w[1])))


cal = []
for r in RUN_NAMES:
    m = {}
    for s in ("val", "test"):
        pred = pd.read_csv(RUNS / r / f"eval_{s}" / "predictions.csv")
        m[s] = (pred, E.match(gts[s], pred, ids[s], 0.5))
    sv = np.concatenate([v["score"] for v in m["val"][1].values()])
    tv = np.concatenate([v["tp"] for v in m["val"][1].values()]).astype(float)
    keep = sv >= 0.01  # fit where detections are informative; near-zero scores dominate counts otherwise
    w = fit_platt(sv[keep], tv[keep])
    before = E.detection_ece(m["test"][1], min_score=0.1)[0]
    mt = {c: dict(v, score=apply_platt(v["score"], w)) for c, v in m["test"][1].items()}
    after_new_set = E.detection_ece(mt, min_score=0.1)[0]  # calibrated score >= 0.1 (a larger set: Platt lifts scores)
    # same detections as `before` (original score >= 0.1), only their scores recalibrated
    same = {c: {"score": apply_platt(v["score"][v["score"] >= 0.1], w), "tp": v["tp"][v["score"] >= 0.1],
                "img": v["img"][v["score"] >= 0.1]} for c, v in m["test"][1].items()}
    after = E.detection_ece(same, min_score=0.0)[0]
    # check mAP invariance: same per-class ordering -> same AP
    ap_before = E.map_from_matches(m["test"][1], np.ones(len(ids["test"])))[0]
    order_ok = all((np.argsort(-mt[c]["score"], kind="stable") == np.argsort(-v["score"], kind="stable")).all()
                   for c, v in m["test"][1].items())
    cal.append({"run": r, "platt_a": w[0], "platt_b": w[1], "test_ECE0.1_before": before,
                "test_ECE_after_same_detections": after, "test_ECE0.1_after_recalibrated_set": after_new_set,
                "ranking_unchanged": bool(order_ok), "test_mAP50_fast": ap_before})
cal = pd.DataFrame(cal)
out["calibration"] = cal.round(4).to_dict("records")
print("\n2. Platt scaling fitted on val, applied to test\n", cal.round(3).to_string(index=False))

# 3. Holm-corrected paired tests now live in scripts/holm.py (family of 15 incl. ensembles); run it after this script.

# ------------------------------------------------------------------ 4. same-reader overlaps
ann = load_annotations(cfg)
b = boxes_only(ann)
n_pairs = n_groups = 0
for _, g in b.groupby(["image_id", "rad_id", "class_id"]):
    if len(g) < 2:
        continue
    x = g[["x1", "y1", "x2", "y2"]].to_numpy()
    iou = np.triu(iou_matrix(x, x), 1)
    k2 = int((iou >= 0.4).sum())
    if k2:
        n_pairs += k2; n_groups += 1
out["same_reader_overlaps"] = {"pairs_iou_ge_0.4": n_pairs, "reader_image_class_groups": n_groups, "total_boxes": len(b)}
print(f"\n4. Same-reader same-class overlapping pairs (IoU >= 0.4): {n_pairs} in {n_groups} groups, of {len(b)} boxes")

# ------------------------------------------------------------------ 5. image-level audit
meta = pd.read_csv(resolve(cfg["data"]["meta_csv"]))
meta = meta[meta["image_id"].isin(split["image_id"])]
ar = meta["dim1"] / meta["dim0"]
out["original_size"] = {"n": int(len(meta)), "height_median": float(meta["dim0"].median()),
                        "width_median": float(meta["dim1"].median()),
                        "height_range": [int(meta["dim0"].min()), int(meta["dim0"].max())],
                        "width_range": [int(meta["dim1"].min()), int(meta["dim1"].max())],
                        "aspect_w_over_h_median": float(ar.median()),
                        "aspect_w_over_h_p5_p95": [float(ar.quantile(0.05)), float(ar.quantile(0.95))],
                        "share_aspect_outside_0.9_1.1": float(((ar < 0.9) | (ar > 1.1)).mean())}
print("\n5a. Original sizes:", out["original_size"])


# 5b. Intensity / acquisition variation, from the 32x32 thumbnails cached by scripts/duplicate_check.py
thumbs = ROOT / "data" / "thumbs32.npy"
if thumbs.exists():
    T = np.load(thumbs).reshape(len(split), -1)
    mean_i, std_i = T.mean(1), T.std(1)
    inten = pd.DataFrame({"split": split["split"].to_numpy(), "mean": mean_i, "contrast_sd": std_i})
    out["intensity"] = {
        "overall": {"mean_p5_p50_p95": np.percentile(mean_i, [5, 50, 95]).round(1).tolist(),
                    "contrast_sd_p5_p50_p95": np.percentile(std_i, [5, 50, 95]).round(1).tolist()},
        "by_split": inten.groupby("split")[["mean", "contrast_sd"]].median().round(1).to_dict("index")}
    print("5b. Intensity:", out["intensity"])
else:
    print("5b. skipped: run scripts/duplicate_check.py first (it caches data/thumbs32.npy)")

# near-duplicate results are owned by scripts/duplicate_check.py; keep them if already present
p_json = ROOT / "report" / "extra_analyses.json"
if p_json.exists():
    old = json.loads(p_json.read_text(encoding="utf-8"))
    for key in ("near_duplicates", "holm_test_mAP50", "holm_family_size"):  # owned by duplicate_check.py / holm.py
        if key in old:
            out[key] = old[key]
(ROOT / "report").mkdir(exist_ok=True)
p_json.write_text(json.dumps(out, indent=1), encoding="utf-8")
print("\nSaved report/extra_analyses.json")