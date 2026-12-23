"""Ensemble saved predictions of several runs with weighted box fusion (CPU only, no inference).

Usage:
  python scripts/ensemble.py --name ens_wbf2 --runs wbf_s42 wbf_s43
  python scripts/ensemble.py --name ens_main4 --runs baseline_s42 baseline_s43 wbf_s42 wbf_s43 --calibrate
Then evaluate like any run (val first; the test threshold comes from val):
  python scripts/evaluate.py --run runs/ens_wbf2 --split val --reuse
  python scripts/evaluate.py --run runs/ens_wbf2 --split test --reuse

Each member's predictions.csv (already NMS'd, <= 100 boxes/image) is fused per image and class with WBF
(IoU 0.6, conf_type 'avg': a box found by k of n models gets its mean score times k/n). The fused list is cut
to the 100 highest-scoring boxes per image, so the evaluation protocol is unchanged.
--calibrate first maps each member's scores through its Platt scaling fitted on validation
(report/extra_analyses.json), so members with different confidence scales (e.g. soft targets) average fairly.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from ensemble_boxes import weighted_boxes_fusion

from src.data import ROOT, load_config, resolve

SIZE, MAX_DET = 1024.0, 100


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--robustness", action="store_true",
                    help="also fuse the members' saved perturbed-test predictions (robustness_test/predictions_<cond>.csv) "
                         "and score each condition -> runs/<name>/robustness_test/results.csv")
    args = ap.parse_args()

    cfg = load_config()
    split = pd.read_csv(resolve(cfg["split"]["out_csv"]))
    platt = {}
    if args.calibrate:
        cal = json.loads((ROOT / "report" / "extra_analyses.json").read_text(encoding="utf-8"))["calibration"]
        platt = {c["run"]: (c["platt_a"], c["platt_b"]) for c in cal}

    out_run = ROOT / "runs" / args.name

    def load(r, path):
        p = pd.read_csv(path)
        if args.calibrate:
            a, b = platt[r]
            sc = np.clip(p["score"].to_numpy(), 1e-6, 1 - 1e-6)
            p["score"] = 1 / (1 + np.exp(-(a * np.log(sc / (1 - sc)) + b)))
        return {k: v for k, v in p.groupby("image_id")}

    for s in ("val", "test"):
        ids = sorted(split.loc[split["split"] == s, "image_id"])
        members = [load(r, ROOT / "runs" / r / f"eval_{s}" / "predictions.csv") for r in args.runs]
        d = out_run / f"eval_{s}"
        d.mkdir(parents=True, exist_ok=True)
        fuse(members, ids, args.iou).to_csv(d / "predictions.csv", index=False)
        print(f"{args.name} {s}: fused {len(args.runs)} models")
    (out_run / "ensemble.json").write_text(json.dumps(vars(args), indent=1), encoding="utf-8")

    if args.robustness:
        from scripts.robustness import ALL
        from src import evaluation as E
        ids = sorted(split.loc[split["split"] == "test", "image_id"])
        gt = pd.read_csv(resolve(cfg["yolo"]["root"]) / "gt" / "test_consensus.csv")
        rob = out_run / "robustness_test"
        rob.mkdir(exist_ok=True)
        rows, boots = [], {}
        for cond in ALL:
            files = [ROOT / "runs" / r / "robustness_test" / f"predictions_{cond}.csv" for r in args.runs]
            if not all(f.exists() for f in files):
                print(f"skip {cond}: not every member has saved predictions")
                continue
            pred = fuse([load(r, f) for r, f in zip(args.runs, files)], ids, args.iou)
            pred.to_csv(rob / f"predictions_{cond}.csv", index=False)
            met, _ = E.coco_metrics(gt, pred, ids)
            # same 500 image resamples (config seed) as scripts/robustness.py, so drops are paired with clean
            boots[cond] = E.bootstrap(E.match(gt, pred, ids, 0.5), len(ids), 500, seed=cfg["seed"])[:, 0]
            rows.append({"condition": cond, "mAP50": met["mAP50"], "mAP50_95": met["mAP50_95"]})
        res = pd.DataFrame(rows)
        clean = float(res.loc[res["condition"] == "clean", "mAP50"].iloc[0])
        res["d_mAP50"] = res["mAP50"] - clean
        for i, c in enumerate(res["condition"]):
            lo, hi = np.nanpercentile(boots[c] - boots["clean"], [2.5, 97.5])
            res.loc[i, "d_mAP50_lo"], res.loc[i, "d_mAP50_hi"] = lo, hi
        res["rel_drop_%"] = 100 * (res["mAP50"] - clean) / clean
        res["n_bootstrap"] = 500
        res.round(4).to_csv(rob / "results.csv", index=False)
        print(res.round(3).to_string(index=False))


def fuse(members, ids, iou):
    """WBF of the members' boxes per image and class; keep the top MAX_DET fused boxes per image."""
    rows = []
    for iid in ids:
        boxes, scores, labels = [], [], []
        for m in members:
            g = m.get(iid)
            if g is None:
                boxes.append([]); scores.append([]); labels.append([])
                continue
            boxes.append(np.clip(g[["x1", "y1", "x2", "y2"]].to_numpy() / SIZE, 0, 1).tolist())
            scores.append(g["score"].tolist()); labels.append(g["class_id"].tolist())
        if not any(len(b) for b in boxes):
            continue
        fb, fs, fl = weighted_boxes_fusion(boxes, scores, labels, iou_thr=iou, skip_box_thr=0.0, conf_type="avg")
        for k in np.argsort(-fs)[:MAX_DET]:
            rows.append((iid, int(fl[k]), float(fs[k]), *(fb[k] * SIZE).tolist()))
    return pd.DataFrame(rows, columns=["image_id", "class_id", "score", "x1", "y1", "x2", "y2"])


if __name__ == "__main__":
    main()
