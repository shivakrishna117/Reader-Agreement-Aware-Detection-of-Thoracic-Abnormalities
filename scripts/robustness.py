"""Robustness to image-quality / acquisition variation.

Re-runs inference on the held-out split with synthetic perturbations that mimic acquisition differences, and
reports the drop vs clean images with paired bootstrap CIs (same image resamples as evaluate.py).

Usage:
  python scripts/robustness.py --run runs/wbf_s42 --split test
  python scripts/robustness.py --run runs/wbf_s42 --split test --conditions clean blur2 noise10

Conditions (all deterministic; noise seeded per image):
  clean            no change (sanity check: should reproduce evaluate.py)
  blur1, blur2     Gaussian blur, sigma 1 / 2 px (focus, motion, detector MTF)
  noise5, noise10  additive Gaussian noise, std 5 / 10 grey levels (low-dose quantum noise)
  gamma0.7/1.5     gamma curve (exposure / windowing differences between scanners)
  contrast0.6      contrast compressed to 60% around the mean (flat, under-processed films)
  down512          down-sample to 512 px and back (lower-resolution acquisition / archiving)
  jpeg30           JPEG quality 30 (lossy compression in PACS exports)
Post-processing and the confidence threshold (from eval_val/metrics.json) are identical to evaluate.py.
Outputs: <run>/robustness_<split>/results.csv and predictions_<condition>.csv.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd
import yaml

from src import evaluation as E
from src.data import load_config, resolve, seed_everything

NMS_IOU, CONF, MAX_DET = 0.6, 0.001, 100  # must match scripts/evaluate.py
ALL = ["clean", "blur1", "blur2", "noise5", "noise10", "gamma0.7", "gamma1.5", "contrast0.6", "down512", "jpeg30"]


def perturb(img: np.ndarray, cond: str, seed: int) -> np.ndarray:
    if cond == "clean":
        return img
    if cond.startswith("blur"):
        s = float(cond[4:])
        return cv2.GaussianBlur(img, (0, 0), s)
    if cond.startswith("noise"):
        rng = np.random.default_rng(seed)
        n = rng.normal(0, float(cond[5:]), img.shape[:2])[..., None]  # same noise on all 3 (grey) channels
        return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
    if cond.startswith("gamma"):
        g = float(cond[5:])
        lut = np.clip(255 * (np.arange(256) / 255) ** g, 0, 255).astype(np.uint8)
        return cv2.LUT(img, lut)
    if cond.startswith("contrast"):
        a = float(cond[8:])
        m = img.mean()
        return np.clip(m + a * (img.astype(np.float32) - m), 0, 255).astype(np.uint8)
    if cond.startswith("down"):
        s = int(cond[4:])
        h, w = img.shape[:2]
        return cv2.resize(cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    if cond.startswith("jpeg"):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(cond[4:])])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    raise ValueError(cond)


def predict(model, paths: list[Path], cond: str, imgsz: int) -> pd.DataFrame:
    rows = []
    for k in range(0, len(paths), 16):
        chunk = paths[k:k + 16]
        imgs = [perturb(cv2.imread(str(p), cv2.IMREAD_COLOR), cond, seed=k + j) for j, p in enumerate(chunk)]
        for p, res in zip(chunk, model.predict(imgs, imgsz=imgsz, conf=CONF, iou=NMS_IOU, max_det=MAX_DET,
                                               verbose=False)):
            b = res.boxes
            for xyxy, s, c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()):
                rows.append((p.stem, int(c), float(s), *map(float, xyxy)))
    return pd.DataFrame(rows, columns=["image_id", "class_id", "score", "x1", "y1", "x2", "y2"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--conditions", nargs="*", default=ALL)
    ap.add_argument("--bootstrap", type=int, default=500)
    args = ap.parse_args()

    from ultralytics import YOLO
    cfg = load_config()
    seed_everything(cfg["seed"])
    run = resolve(args.run)
    out = run / f"robustness_{args.split}"
    out.mkdir(exist_ok=True)
    imgsz = int(yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8")).get("imgsz", 1024))
    thr = json.loads((run / "eval_val" / "metrics.json").read_text())["threshold"]

    split = pd.read_csv(resolve(cfg["split"]["out_csv"]))
    image_ids = sorted(split.loc[split["split"] == args.split, "image_id"])
    gt = pd.read_csv(resolve(cfg["yolo"]["root"]) / "gt" / f"{args.split}_consensus.csv")
    img_dir, ext = resolve(cfg["data"]["image_dir"]), cfg["data"]["image_ext"]
    paths = [img_dir / f"{i}{ext}" for i in image_ids]
    weights = run / "weights" / "best.pt"
    model = YOLO(str(weights))

    # Saved predictions are reused only if they came from these exact weights and image size. Otherwise (e.g. the run
    # was retrained under the same name) they are discarded, so stale predictions can never be scored silently.
    st = weights.stat()
    fingerprint = {"weights_size": st.st_size, "weights_mtime": int(st.st_mtime), "imgsz": imgsz, "split": args.split}
    meta = out / "predictions_meta.json"
    old = json.loads(meta.read_text()) if meta.exists() else None
    if old != fingerprint:
        stale = list(out.glob("predictions_*.csv"))
        if stale and old is not None:
            print(f"Weights changed since the saved predictions were made: discarding {len(stale)} files")
        if stale and old is None:
            print(f"No fingerprint for {len(stale)} saved prediction files (made before 16 Nov): re-checking clean only")
        if old is not None:
            for f in stale:
                f.unlink()
    meta.write_text(json.dumps(fingerprint), encoding="utf-8")
    legacy_unverified = old is None

    # Clean is always scored (first): every row's drop and its paired CI are measured against it. Its predictions
    # are cached, so this only re-scores them.
    conditions = ["clean"] + [c for c in dict.fromkeys(args.conditions) if c != "clean"]
    rows, boots = [], {}
    for cond in conditions:
        t0 = time.time()
        pred_csv = out / f"predictions_{cond}.csv"
        pred = pd.read_csv(pred_csv) if pred_csv.exists() else predict(model, paths, cond, imgsz)
        if cond == "clean" and legacy_unverified and pred_csv.exists():
            # legacy files: verify against evaluate.py's predictions from the same weights
            ref = run / f"eval_{args.split}" / "predictions.csv"
            if ref.exists() and len(pd.read_csv(ref)) != len(pred):
                raise SystemExit(f"Saved clean predictions do not match {ref}; delete {out} and rerun")
        pred.to_csv(pred_csv, index=False)
        metrics, _ = E.coco_metrics(gt, pred, image_ids)
        matches = E.match(gt, pred, image_ids, 0.5)
        prf = E.prf_at(matches, thr)
        boots[cond] = E.bootstrap(matches, len(image_ids), args.bootstrap, seed=cfg["seed"])[:, 0]
        ece, _ = E.detection_ece(matches, min_score=0.1)
        rows.append({"condition": cond, "mAP50": metrics["mAP50"], "mAP50_95": metrics["mAP50_95"],
                     "AP_small": metrics["AP_small"], "mAP40_official": metrics["mAP40_official"],
                     "precision": prf["precision"], "recall": prf["recall"], "f1": prf["f1"],
                     "fp_per_image": prf["fp"] / len(image_ids), "ECE_0.1": ece})
        print(f"{cond:12s} mAP50 {metrics['mAP50']:.4f}  recall {prf['recall']:.3f}  ({time.time() - t0:.0f}s)", flush=True)

    res = pd.DataFrame(rows)
    clean = res.set_index("condition").loc["clean"]
    for i, r in res.iterrows():
        d = boots[r["condition"]] - boots["clean"]
        res.loc[i, "d_mAP50"] = r["mAP50"] - clean["mAP50"]
        res.loc[i, "d_mAP50_lo"], res.loc[i, "d_mAP50_hi"] = np.nanpercentile(d, [2.5, 97.5])
        res.loc[i, "rel_drop_%"] = 100 * (r["mAP50"] - clean["mAP50"]) / clean["mAP50"]
    res["n_bootstrap"] = args.bootstrap

    # Merge with earlier results: rows for conditions not rerun now are kept, but only if they were measured against
    # the same clean baseline (identical clean mAP50 means the same weights and predictions); otherwise they are stale.
    res_csv = out / "results.csv"
    if res_csv.exists():
        prev = pd.read_csv(res_csv)
        prev_clean = prev.loc[prev["condition"] == "clean", "mAP50"]
        if len(prev_clean) and abs(float(prev_clean.iloc[0]) - round(float(clean["mAP50"]), 4)) < 1e-4:
            keep = prev[~prev["condition"].isin(res["condition"])]
            if len(keep):
                print(f"Keeping {len(keep)} earlier rows: {', '.join(keep['condition'])}")
            res = pd.concat([res, keep], ignore_index=True)
        else:
            print("Earlier results.csv has a different clean score (different weights): replacing it")
    order = {c: k for k, c in enumerate(ALL)}
    res = res.sort_values("condition", key=lambda s: s.map(lambda c: order.get(c, len(order)))).reset_index(drop=True)
    res.round(4).to_csv(res_csv, index=False)
    print("\n" + res.round(3).to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
