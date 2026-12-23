"""Figures and summary numbers for the report (reads evaluated runs; no GPU).

Usage: python scripts/make_report_figures.py
Writes report/figures/*.png and report/numbers.json.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.data import CLASS_NAMES, ROOT

RUNS = ROOT / "runs"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
C = {"baseline": "#7f7f7f", "wbf": "#2b6cb0", "soft": "#d69e2e", "wbf_rfs": "#805ad5", "wbf_p2_b6": "#c53030",
     "wbf_quality": "#2f855a", "wbf640": "#319795", "ens_all13": "#1a202c", "ens_quality2": "#276749"}
LABEL = {"baseline": "Raw boxes (baseline)", "wbf": "WBF consensus", "soft": "WBF + soft agreement",
         "wbf_rfs": "WBF + RFS", "wbf_p2_b6": "WBF + P2 head", "wbf_quality": "WBF + quality aug.",
         "wbf640": "WBF at 640 px", "ens_all13": "Ensemble, all 13", "ens_quality2": "Ensemble, 2 quality aug."}
SHORT = {n: n.replace("Pulmonary ", "Pulm. ").replace("Pleural ", "Pl. ").replace(" enlargement", " enl.") for n in CLASS_NAMES}


def metrics(run, split):
    return json.loads((RUNS / run / f"eval_{split}" / "metrics.json").read_text())


def boot(run, split):
    return np.load(RUNS / run / f"eval_{split}" / "bootstrap.npy")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


num = {}
methods = {"baseline": ["baseline_s42", "baseline_s43", "baseline_s44"], "wbf": ["wbf_s42", "wbf_s43", "wbf_s44"],
           "soft": ["soft_s42", "soft_s43"], "wbf_rfs": ["wbf_rfs_s42"], "wbf_p2_b6": ["wbf_p2_b6_s42"],
           "wbf_quality": ["wbf_quality_s42", "wbf_quality_s43"], "wbf640": ["wbf640_s42"],
           "ens_quality2": ["ens_quality2"], "ens_all13": ["ens_all13"]}

# ---------------------------------------------------------------- 1. main results (test mAP50 per run, CI)
fig, ax = plt.subplots(figsize=(7.6, 3.1))
x = 0
ticks, labels = [], []
for m, runs in methods.items():
    xs = []
    for r in runs:
        mt = metrics(r, "test")
        lo, hi = mt["mAP50_CI95"]
        ax.errorbar(x, mt["mAP50"], yerr=[[mt["mAP50"] - lo], [hi - mt["mAP50"]]], fmt="o", color=C[m], capsize=3, ms=5)
        ax.annotate("" if r.startswith("ens") else "s" + r.split("_s")[-1], (x, hi), textcoords="offset points", xytext=(0, 3),
                    ha="center", fontsize=7, color="#555")
        xs.append(x); x += 0.6
    ticks.append(np.mean(xs)); labels.append(LABEL[m].replace(" + ", "\n+ ").replace(" (", "\n(").replace(", ", "\n").replace(" at ", "\nat "))
    x += 0.6
ax.axhline(metrics("wbf_s42", "test")["mAP50"], color=C["wbf"], ls=":", lw=1)
ax.set_xticks(ticks, labels, fontsize=6.8)
ax.set_ylabel("test mAP@0.5 (95% bootstrap CI)")
ax.set_ylim(0.27, 0.44)
save(fig, "main_results")

# ---------------------------------------------------------------- 2. mean (sd) table numbers
rows = []
for m, runs in methods.items():
    for split in ("val", "test"):
        ms = [metrics(r, split) for r in runs]
        row = {"method": m, "split": split, "n": len(ms)}
        for k in ("mAP50", "mAP50_95", "mAP40_official", "AP_small", "AP_medium", "AP_large", "precision", "recall",
                  "f1", "ECE_0.1", "threshold", "fp"):
            v = np.array([mm[k] for mm in ms], float)
            row[k] = float(v.mean()); row[k + "_sd"] = float(v.std(ddof=1)) if len(v) > 1 else None
        rows.append(row)
num["summary"] = rows


def paired(a, b, split):
    d = boot(b, split)[:, 0] - boot(a, split)[:, 0]
    return {"d": metrics(b, split)["mAP50"] - metrics(a, split)["mAP50"],
            "lo": float(np.nanpercentile(d, 2.5)), "hi": float(np.nanpercentile(d, 97.5)), "p_gt0": float(np.nanmean(d > 0))}


num["paired"] = {f"{b}-{a}-{s}": paired(a, b, s) for s in ("val", "test") for a, b in [
    ("baseline_s42", "baseline_s43"), ("baseline_s42", "wbf_s42"), ("baseline_s43", "wbf_s43"),
    ("wbf_s42", "soft_s42"), ("wbf_s43", "soft_s43"), ("baseline_s42", "soft_s42"), ("baseline_s43", "soft_s43"),
    ("wbf_s42", "wbf_rfs_s42"), ("wbf_s42", "wbf_p2_b6_s42"), ("wbf_s42", "wbf_quality_s42"), ("wbf_s42", "wbf640_s42"),
    ("baseline_s44", "wbf_s44"), ("wbf_s43", "wbf_quality_s43"), ("baseline_s42", "baseline_s44"),
    ("wbf_s42", "ens_all13"), ("wbf_s43", "ens_all13"), ("wbf_s44", "ens_all13"), ("wbf_s42", "ens_wbf3"),
    ("wbf_s42", "ens_quality2"), ("wbf_quality_s42", "ens_quality2"), ("wbf_quality_s43", "ens_quality2")]}

# ---------------------------------------------------------------- 3. reliability diagrams
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
for ax, (m, r) in zip(axes, [("baseline", "baseline_s42"), ("wbf", "wbf_s42"), ("soft", "soft_s42")]):
    rel = pd.read_csv(RUNS / r / "eval_test" / "reliability.csv")
    rel = rel[(rel["min_score"] == 0.1) & (rel["n"] > 0)]
    ax.plot([0, 1], [0, 1], color="#999", lw=0.8, ls="--")
    ax.bar(rel["bin_low"] + 0.05, rel["precision"], width=0.09, color=C[m], alpha=0.85)
    ax.plot(rel["mean_conf"], rel["precision"], "o", color="k", ms=3)
    ax.set_title(f"{LABEL[m]}\nECE = {metrics(r, 'test')['ECE_0.1']:.3f}", fontsize=8)
    ax.set_xlabel("confidence"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
axes[0].set_ylabel("precision (IoU 0.5)")
save(fig, "reliability")

# ---------------------------------------------------------------- 4. confidence by reader agreement
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
agree = {}
for m, r in [("baseline", "baseline_s42"), ("wbf", "wbf_s42"), ("soft", "soft_s42")]:
    a = pd.read_csv(RUNS / r / "eval_test" / "agreement.csv")
    agree[m] = a.to_dict("records")
    axes[0].plot(a["readers"], a["mean_matched_score"], "o-", color=C[m], label=LABEL[m])
    axes[1].plot(a["readers"], a["recall_any"], "o-", color=C[m])
axes[0].set_ylabel("mean confidence of matched detection"); axes[0].set_xlabel("readers who drew the GT box")
axes[1].set_ylabel("recall (any confidence)"); axes[1].set_xlabel("readers who drew the GT box")
axes[0].legend(fontsize=7, frameon=False)
save(fig, "agreement")
num["agreement"] = agree

# ---------------------------------------------------------------- 5. H2: per-class soft gain vs disagreement
dis = pd.read_csv(ROOT / "outputs" / "audit" / "reader_disagreement_by_class.csv").set_index("class")
h2 = {}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
for ax, (ref, lab) in zip(axes, [("wbf", "soft − WBF"), ("baseline", "soft − raw baseline")]):
    gains = []
    for s in ("42", "43"):
        p_soft = pd.read_csv(RUNS / f"soft_s{s}" / "eval_test" / "per_class.csv").set_index("class")["AP50"]
        p_ref = pd.read_csv(RUNS / f"{ref}_s{s}" / "eval_test" / "per_class.csv").set_index("class")["AP50"]
        gains.append(p_soft - p_ref)
    g = pd.concat(gains, axis=1).mean(axis=1)
    d = dis.loc[g.index, "disagreement_score"]
    rho, p = spearmanr(d, g)
    h2[ref] = {"rho": float(rho), "p": float(p), "gain_by_class": g.round(4).to_dict()}
    ax.axhline(0, color="#999", lw=0.8)
    ax.scatter(d, g, color=C["soft"], s=18)
    for cls in g.index:
        ax.annotate(SHORT[cls], (d[cls], g[cls]), fontsize=6, xytext=(2, 2), textcoords="offset points")
    ax.set_xlabel("reader disagreement score (audit)")
    ax.set_ylabel(f"test AP50 gain, {lab}\n(mean of seeds 42, 43)")
    ax.set_title(f"Spearman ρ = {rho:.2f} (p = {p:.2f})", fontsize=8)
save(fig, "h2_disagreement")
num["h2"] = h2

# ---------------------------------------------------------------- 6. robustness
rob_runs = [("wbf", "wbf_s42"), ("wbf_quality", "wbf_quality_s42"), ("wbf640", "wbf640_s42"), ("wbf_p2_b6", "wbf_p2_b6_s42"),
            ("ens_quality2", "ens_quality2")]
rob = {}
fig, ax = plt.subplots(figsize=(7.2, 2.8))
for m, r in rob_runs:
    t = pd.read_csv(RUNS / r / "robustness_test" / "results.csv")
    rob[r] = t.reindex(columns=["condition", "mAP50", "d_mAP50_lo", "d_mAP50_hi", "rel_drop_%", "recall", "fp_per_image"]).round(4).to_dict("records")
    ax.plot(t["condition"], t["mAP50"], "o-" if m != "ens_quality2" else "s--", color=C[m], label=LABEL[m], ms=4)
ax.set_ylabel("test mAP@0.5"); ax.set_ylim(0, 0.38)
ax.tick_params(axis="x", labelsize=7.5)
ax.legend(fontsize=7, frameon=False, ncol=2, loc="lower left")
save(fig, "robustness")
num["robustness"] = rob

# ---------------------------------------------------------------- 7. per-class AP (wbf_s42 test) with CI
pc = pd.read_csv(RUNS / "wbf_s42" / "eval_test" / "per_class.csv").sort_values("AP50")
fig, ax = plt.subplots(figsize=(7.2, 3.0))
y = np.arange(len(pc))
ax.barh(y, pc["AP50"], color=C["wbf"], alpha=0.85)
ax.errorbar(pc["AP50"], y, xerr=[pc["AP50"] - pc["AP50_CI_low"], pc["AP50_CI_high"] - pc["AP50"]], fmt="none",
            color="k", lw=0.8, capsize=2)
ax.set_yticks(y, [SHORT[c] for c in pc["class"]], fontsize=7.5)
ax.set_xlabel("test AP@0.5, WBF model seed 42 (95% bootstrap CI)")
save(fig, "per_class")
num["per_class_wbf_s42_test"] = pc.round(4).to_dict("records")

# ---------------------------------------------------------------- 8. size / resolution / P2
size = {}
for r in ["wbf_s42", "wbf_s43", "wbf640_s42", "wbf_p2_b6_s42", "baseline_s42", "baseline_s43"]:
    mt = metrics(r, "test"); pcl = pd.read_csv(RUNS / r / "eval_test" / "per_class.csv").set_index("class")
    size[r] = {"AP_small": mt["AP_small"], "AP_medium": mt["AP_medium"], "AP_large": mt["AP_large"],
               "nodule": float(pcl.loc["Nodule/Mass", "AP50"]), "calcification": float(pcl.loc["Calcification", "AP50"]),
               "fp": mt["fp"], "fp_per_image": mt["fp"] / 1500}
num["size"] = size

# P2 vs WBF training curves
fig, ax = plt.subplots(figsize=(3.5, 2.4))
for m, r in [("wbf", "wbf_s42"), ("wbf_p2_b6", "wbf_p2_b6_s42"), ("wbf640", "wbf640_s42"), ("wbf_quality", "wbf_quality_s42")]:
    rc = pd.read_csv(RUNS / r / "results.csv")
    rc.columns = [c.strip() for c in rc.columns]
    ax.plot(rc["epoch"], rc["metrics/mAP50(B)"], color=C[m], label=LABEL[m], lw=1.2)
ax.set_xlabel("epoch"); ax.set_ylabel("val mAP@0.5 (Ultralytics)")
ax.legend(fontsize=6.5, frameon=False)
save(fig, "curves")

# ---------------------------------------------------------------- 9. copy audit / analysis figures
for src, dst in [(ROOT / "outputs/audit/class_frequency.png", "audit_class_frequency.png"),
                 (ROOT / "outputs/audit/reader_disagreement.png", "audit_reader_disagreement.png"),
                 (ROOT / "outputs/audit/box_sizes.png", "audit_box_sizes.png"),
                 (ROOT / "outputs/audit/reader_workload.png", "audit_reader_workload.png"),
                 (ROOT / "outputs/audit/visualisations/grid_01.png", "audit_grid.png"),
                 (RUNS / "wbf_s42/analysis_test/iou_distribution.png", "iou_distribution.png"),
                 (RUNS / "wbf_s42/analysis_test/vis_1_random_abnormal.png", "vis_random.png"),
                 (RUNS / "wbf_s42/analysis_test/vis_3_most_false_positives.png", "vis_fp.png"),
                 (RUNS / "wbf_s42/analysis_test/vis_2_most_missed.png", "vis_missed.png")]:
    if src.exists():
        shutil.copy(src, OUT / dst)
num["by_reader"] = {r: pd.read_csv(RUNS / r / "analysis_test" / "by_reader.csv").head(3).round(4).to_dict("records")
                    for r in ["baseline_s42", "wbf_s42", "soft_s42"]}
num["localisation_wbf_s42_test"] = pd.read_csv(RUNS / "wbf_s42/eval_test/localisation.csv").round(3).to_dict("records")
num["iou_wbf_s42_test"] = pd.read_csv(RUNS / "wbf_s42/analysis_test/iou_distribution.csv").round(3).to_dict("records")

(ROOT / "report" / "numbers.json").write_text(json.dumps(num, indent=1), encoding="utf-8")
print("H2:", {k: (round(v["rho"], 3), round(v["p"], 3)) for k, v in h2.items()})
print("figures:", sorted(p.name for p in OUT.glob("*.png")))
