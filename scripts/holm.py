"""Paired-bootstrap tests of test mAP@0.5 with Holm correction, for every comparison the report draws.

Two-sided bootstrap p = 2 * min(P(d <= 0), P(d >= 0)) over the 1,000 shared image resamples, floored at
1/1000 when no resample crosses zero (reported as p < 0.002). Holm step-down over the whole family.
The family was fixed after the results were known (see report Section 5).

Usage: python scripts/holm.py      -> updates "holm_test_mAP50" in report/extra_analyses.json and prints the table
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data import ROOT

FAMILY = [
    # single-model comparisons (Table 2): every variant against the WBF model of the same seed, WBF against raw
    ("baseline_s42", "wbf_s42"), ("baseline_s43", "wbf_s43"), ("baseline_s44", "wbf_s44"),
    ("wbf_s42", "soft_s42"), ("wbf_s43", "soft_s43"),
    ("wbf_s42", "wbf_quality_s42"), ("wbf_s43", "wbf_quality_s43"),
    ("wbf_s42", "wbf_rfs_s42"), ("wbf_s42", "wbf_p2_b6_s42"), ("wbf_s42", "wbf640_s42"),
    # ensemble comparisons (Section 6.7)
    ("wbf_s42", "ens_all13"), ("wbf_s43", "ens_all13"), ("wbf_s44", "ens_all13"),
    ("ens_raw3", "ens_wbf3"),            # equal cost: 3 seeds of raw vs 3 seeds of WBF
    ("ens_wbf2c", "ens_quality2"),       # equal cost: calibrated WBF pair vs calibrated quality-aug pair
]


def main() -> None:
    rows = []
    for a, b in FAMILY:
        ba = np.load(ROOT / "runs" / a / "eval_test" / "bootstrap.npy")[:, 0]
        bb = np.load(ROOT / "runs" / b / "eval_test" / "bootstrap.npy")[:, 0]
        d = bb - ba
        n = len(d)
        p = min(1.0, 2 * max(min(np.mean(d <= 0), np.mean(d >= 0)), 1 / n))
        ma = json.loads((ROOT / "runs" / a / "eval_test" / "metrics.json").read_text())["mAP50"]
        mb = json.loads((ROOT / "runs" / b / "eval_test" / "metrics.json").read_text())["mAP50"]
        rows.append({"comparison": f"{b} - {a}", "delta": mb - ma, "ci_lo": float(np.percentile(d, 2.5)),
                     "ci_hi": float(np.percentile(d, 97.5)), "p_two_sided": p,
                     "p_floor": bool(min(np.mean(d <= 0), np.mean(d >= 0)) == 0)})
    t = pd.DataFrame(rows).sort_values("p_two_sided").reset_index(drop=True)
    k, run_max, adj = len(t), 0.0, []
    for i, p in enumerate(t["p_two_sided"]):
        run_max = max(run_max, min(1.0, (k - i) * p))
        adj.append(run_max)
    t["p_holm"] = adj
    path = ROOT / "report" / "extra_analyses.json"
    ex = json.loads(path.read_text(encoding="utf-8"))
    ex["holm_test_mAP50"] = t.round(4).to_dict("records")
    ex["holm_family_size"] = k
    path.write_text(json.dumps(ex, indent=1), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(f"Family of {k} comparisons (p_floor = no resample crossed zero, so p < {2 / n:.3f}):")
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
