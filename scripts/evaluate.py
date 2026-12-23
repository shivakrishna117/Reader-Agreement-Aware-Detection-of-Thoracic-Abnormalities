"""Evaluate a trained run on val or test against WBF consensus ground truth.

Usage:
  python scripts/evaluate.py --run runs/baseline_s42 --split val
  python scripts/evaluate.py --run runs/baseline_s42 --split test     # threshold taken from val

Outputs in <run>/eval_<split>/: predictions.csv (one row per detection), metrics.json, per_class.csv,
localisation.csv, reliability.csv (D-ECE bins), agreement.csv (recall/score by reader agreement),
bootstrap.npy and bootstrap_ece.npy (same resampling seed, for paired comparisons).
Post-processing (documented, identical for all models): class-wise NMS IoU 0.6, conf >= 0.001,
max 100 detections per image.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src import evaluation as E
from src.data import CLASS_NAMES, load_config, resolve, seed_everything

NMS_IOU, CONF, MAX_DET = 0.6, 0.001, 100


def predict(run: Path, image_dir: Path, image_ids: list[str], ext: str, imgsz: int, tta: bool,
            nms_iou: float = NMS_IOU, max_det: int = MAX_DET, weights: str = "best.pt") -> pd.DataFrame:
    from ultralytics import YOLO
    model = YOLO(str(run / "weights" / weights))
    rows = []
    paths = [str(image_dir / f"{i}{ext}") for i in image_ids]
    for k in range(0, len(paths), 32):
        for res in model.predict(paths[k:k + 32], imgsz=imgsz, conf=CONF, iou=nms_iou, max_det=max_det,
                                 augment=tta, verbose=False, stream=True):
            iid = Path(res.path).stem
            b = res.boxes
            for xyxy, s, c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()):
                rows.append((iid, int(c), float(s), *map(float, xyxy)))
    return pd.DataFrame(rows, columns=["image_id", "class_id", "score", "x1", "y1", "x2", "y2"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--reuse", action="store_true", help="reuse saved predictions.csv")
    ap.add_argument("--nms-iou", type=float, default=NMS_IOU, help="sensitivity analysis only")
    ap.add_argument("--max-det", type=int, default=MAX_DET, help="sensitivity analysis only")
    ap.add_argument("--weights", default="best.pt", help="best.pt (default) or last.pt")
    args = ap.parse_args()

    cfg = load_config()
    seed_everything(cfg["seed"])
    run = resolve(args.run)
    tag = "_tta" if args.tta else ""
    if (args.nms_iou, args.max_det, args.weights) != (NMS_IOU, MAX_DET, "best.pt"):
        tag += f"_nms{args.nms_iou}_det{args.max_det}_{Path(args.weights).stem}"
    out = run / f"eval_{args.split}{tag}"
    out.mkdir(exist_ok=True)

    root = resolve(cfg["yolo"]["root"])
    split = pd.read_csv(resolve(cfg["split"]["out_csv"]))
    image_ids = sorted(split.loc[split["split"] == args.split, "image_id"])
    gt = pd.read_csv(root / "gt" / f"{args.split}_consensus.csv")

    pred_csv = out / "predictions.csv"
    if args.reuse and pred_csv.exists():
        pred = pd.read_csv(pred_csv)
    else:
        # Predict at the run's training resolution (e.g. 640 for the resolution ablation); boxes come
        # back in original-image (1024 px) coordinates either way, matching the GT.
        run_args = run / "args.yaml"
        imgsz = cfg["data"]["image_size"]
        if run_args.exists():
            import yaml
            imgsz = int(yaml.safe_load(run_args.read_text(encoding="utf-8")).get("imgsz", imgsz))
        print(f"Predicting {len(image_ids)} {args.split} images at {imgsz} px ...")
        pred = predict(run, resolve(cfg["data"]["image_dir"]), image_ids, cfg["data"]["image_ext"],
                       imgsz, args.tta, args.nms_iou, args.max_det, args.weights)
        pred.to_csv(pred_csv, index=False)

    metrics, per_class = E.coco_metrics(gt, pred, image_ids)
    matches = E.match(gt, pred, image_ids, 0.5)
    fast_map, _ = E.map_from_matches(matches, np.ones(len(image_ids)))
    metrics["mAP50_fast_check"] = fast_map  # should be close to mAP50 from pycocotools

    # Confidence threshold: maximise F1 on val; test reuses the val threshold (no test tuning)
    if args.split == "val":
        thr = E.best_f1_threshold(matches)
    else:
        val_metrics = run / f"eval_val{tag}" / "metrics.json"
        if not val_metrics.exists():
            sys.exit("Evaluate on val first: the test threshold is fixed from val.")
        thr = json.loads(val_metrics.read_text())["threshold"]
    metrics.update(E.prf_at(matches, thr))

    boot = E.bootstrap(matches, len(image_ids), args.bootstrap, seed=cfg["seed"])
    np.save(out / "bootstrap.npy", boot)
    lo, hi = np.nanpercentile(boot[:, 0], [2.5, 97.5])
    metrics["mAP50_CI95"] = [float(lo), float(hi)]
    ci = np.nanpercentile(boot[:, 1:], [2.5, 97.5], axis=0)
    per_class["AP50_CI_low"], per_class["AP50_CI_high"] = ci[0], ci[1]

    # Calibration (H1): D-ECE on all detections and on score >= 0.1 (fixed cut, same for every model)
    rel = []
    for ms, key in [(0.0, "ECE_all"), (0.1, "ECE_0.1")]:
        ece, table = E.detection_ece(matches, min_score=ms)
        metrics[key] = ece
        rel.append(table.assign(min_score=ms))
    boot_ece = E.bootstrap_ece(matches, len(image_ids), args.bootstrap, seed=cfg["seed"])
    np.save(out / "bootstrap_ece.npy", boot_ece)
    for j, key in enumerate(["ECE_all", "ECE_0.1"]):
        metrics[f"{key}_CI95"] = [float(x) for x in np.nanpercentile(boot_ece[:, j], [2.5, 97.5])]
    pd.concat(rel).to_csv(out / "reliability.csv", index=False)

    agree = E.agreement_report(matches, thr)
    if len(agree):
        agree.to_csv(out / "agreement.csv", index=False)

    loc = E.localisation_report(matches, thr)
    per_class.round(4).to_csv(out / "per_class.csv", index=False)
    loc.to_csv(out / "localisation.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}, indent=2))
    print(per_class.round(3).to_string(index=False))
    if len(agree):
        print("\nBy reader agreement of the GT box:")
        print(agree.round(3).to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
