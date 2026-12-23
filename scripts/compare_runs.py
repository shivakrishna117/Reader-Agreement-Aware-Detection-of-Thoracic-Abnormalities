"""Compare evaluated runs: paired image-bootstrap differences (test and val) for every method pair in the list below
(seed noise, WBF vs raw, soft vs WBF, and each ablation vs WBF), a mean (sd) table across seeds per method, and
per-class AP50 differences between the two baseline seeds.

Usage: python scripts/compare_runs.py .     (argument = repo root)
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

R = Path(sys.argv[1]) / "runs"

def load(run, split):
    d = R / run / f"eval_{split}"
    return (json.loads((d / "metrics.json").read_text()),
            np.load(d / "bootstrap.npy")[:, 0], np.load(d / "bootstrap_ece.npy")[:, 1],
            pd.read_csv(d / "per_class.csv"))

def paired(a, b, split):
    ma, ba, ea, _ = load(a, split); mb, bb, eb, _ = load(b, split)
    d, de = bb - ba, eb - ea
    q = lambda x: np.nanpercentile(x, [2.5, 97.5])
    return dict(pair=f"{b} - {a}", split=split,
                dmAP50=round(mb["mAP50"] - ma["mAP50"], 4), ci=np.round(q(d), 3).tolist(),
                p_gt0=round(float(np.nanmean(d > 0)), 3),
                dmAP50_95=round(mb["mAP50_95"] - ma["mAP50_95"], 4),
                dmAP40=round(mb["mAP40_official"] - ma["mAP40_official"], 4),
                dAP_S=round(mb["AP_small"] - ma["AP_small"], 4),
                dECE01=round(mb["ECE_0.1"] - ma["ECE_0.1"], 4), ece_ci=np.round(q(de), 3).tolist())

rows = [paired(a, b, s) for s in ("val", "test")
        for a, b in [("baseline_s42", "baseline_s43"),
                     ("baseline_s42", "wbf_s42"), ("baseline_s43", "wbf_s43"),
                     ("baseline_s42", "soft_s42"), ("baseline_s43", "soft_s43"),
                     ("wbf_s42", "soft_s42"), ("wbf_s43", "soft_s43"),
                     ("wbf_s42", "wbf_rfs_s42"), ("wbf_s42", "wbf_p2_b6_s42"),
                     ("wbf_s42", "wbf_quality_s42"), ("wbf_s42", "wbf640_s42"),
                     ("baseline_s42", "baseline_s44"), ("baseline_s44", "wbf_s44"), ("wbf_s43", "wbf_quality_s43")]
        if (R / a / f"eval_{s}").exists() and (R / b / f"eval_{s}").exists()]
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string(index=False))

# Mean (sd) across seeds per method
print("\nMean (sd) across seeds:")
summ = []
for method in ("baseline", "wbf", "soft", "wbf_rfs", "wbf_quality"):
    for s in ("val", "test"):
        ms = [json.loads((d / f"eval_{s}" / "metrics.json").read_text())
              for d in sorted(R.glob(f"{method}_s*")) if (d / f"eval_{s}" / "metrics.json").exists()]
        if not ms:
            continue
        row = {"method": method, "split": s, "n_seeds": len(ms)}
        for k in ("mAP50", "mAP50_95", "mAP40_official", "AP_small", "f1", "ECE_0.1"):
            v = np.array([m[k] for m in ms])
            row[k] = f"{v.mean():.3f} ({v.std(ddof=1):.3f})" if len(v) > 1 else f"{v[0]:.3f}"
        summ.append(row)
print(pd.DataFrame(summ).to_string(index=False))

# Per-class seed noise on test
for s in ("val", "test"):
    p42, p43 = load("baseline_s42", s)[3], load("baseline_s43", s)[3]
    m = p42.merge(p43, on=p42.columns[0], suffixes=("_s42", "_s43"))
    col = [c for c in p42.columns if c.upper().startswith("AP50") and "CI" not in c][0]
    m["diff"] = m[f"{col}_s43"] - m[f"{col}_s42"]
    print(f"\nPer-class {col} {s}: s42 vs s43 (|diff| mean {m['diff'].abs().mean():.3f}, max {m['diff'].abs().max():.3f})")
    print(m[[p42.columns[0], f"{col}_s42", f"{col}_s43", "diff"]].round(3).to_string(index=False))
