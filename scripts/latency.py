"""Accuracy-latency trade-off: GPU inference time per image, batch 1, for each model.

Usage: python scripts/latency.py            -> report/latency.json
Times are Ultralytics' own per-stage timings (preprocess, inference, NMS) averaged over 200 test images after
20 warm-up images, at each run's training resolution, with the evaluation post-processing settings.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO

from src.data import ROOT, load_config, resolve

cfg = load_config()
split = pd.read_csv(resolve(cfg["split"]["out_csv"]))
ids = sorted(split.loc[split["split"] == "test", "image_id"])[:220]
paths = [str(resolve(cfg["data"]["image_dir"]) / f"{i}{cfg['data']['image_ext']}") for i in ids]
out = {"gpu": torch.cuda.get_device_name(0)}
for run in ["wbf_s42", "wbf640_s42", "wbf_p2_b6_s42"]:
    rd = ROOT / "runs" / run
    imgsz = int(yaml.safe_load((rd / "args.yaml").read_text(encoding="utf-8"))["imgsz"])
    model = YOLO(str(rd / "weights" / "best.pt"))
    params = sum(p.numel() for p in model.model.parameters()) / 1e6
    times = []
    for k, p in enumerate(paths):
        r = model.predict(p, imgsz=imgsz, conf=0.001, iou=0.6, max_det=100, verbose=False)[0]
        if k >= 20:
            times.append([r.speed["preprocess"], r.speed["inference"], r.speed["postprocess"]])
    t = np.array(times)
    mAP = json.loads((rd / "eval_test" / "metrics.json").read_text())
    out[run] = {"imgsz": imgsz, "params_M": round(params, 2), "ms_preprocess": float(t[:, 0].mean()),
                "ms_inference": float(t[:, 1].mean()), "ms_postprocess": float(t[:, 2].mean()),
                "ms_total": float(t.sum(1).mean()), "test_mAP50": mAP["mAP50"], "test_AP_small": mAP["AP_small"]}
    print(run, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out[run].items()})
(ROOT / "report").mkdir(exist_ok=True)
(ROOT / "report" / "latency.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
