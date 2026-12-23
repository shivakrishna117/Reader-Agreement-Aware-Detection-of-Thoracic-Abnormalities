"""Package checkpoints, predictions and evaluation outputs for sharing (runs/ is too large for git).

Usage: python scripts/package_runs.py      -> release/vinbig_runs.zip + release/MANIFEST.txt

Included per training run: weights/best.pt, args.yaml, run_config.json, results.csv, eval_val/ and eval_test/
(predictions.csv in the documented format, metrics, per-class, localisation, reliability, bootstrap arrays),
eval_rsna/predictions.csv (external RSNA sample, 14-class raw predictions),
robustness_test/results.csv and analysis_test/. Ensembles: their eval outputs, ensemble.json and robustness results.
Excluded: runs/smoke (an early pipeline test), last.pt, training plots, perturbed-image predictions.
"""
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import ROOT

RUNS = ROOT / "runs"
OUT = ROOT / "release"
SKIP_RUNS = {"smoke"}


def wanted(rel: Path) -> bool:
    parts = rel.parts
    if parts[0] in SKIP_RUNS:
        return False
    name, sub = rel.name, parts[1] if len(parts) > 2 else ""
    if len(parts) == 2:
        return name in {"args.yaml", "run_config.json", "results.csv", "ensemble.json"}
    if sub == "weights":
        return name == "best.pt"
    if sub in {"eval_val", "eval_test", "eval_rsna", "analysis_test"}:
        return True
    if sub == "robustness_test":
        return name in {"results.csv", "predictions_meta.json"}
    return False


def main() -> None:
    OUT.mkdir(exist_ok=True)
    files = sorted(p for p in RUNS.rglob("*") if p.is_file() and wanted(p.relative_to(RUNS)))
    zpath = OUT / "vinbig_runs.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in files:
            # .pt and .npy barely compress; store them to save time
            ctype = zipfile.ZIP_STORED if f.suffix in {".pt", ".npy", ".png"} else zipfile.ZIP_DEFLATED
            z.write(f, Path("runs") / f.relative_to(RUNS), compress_type=ctype)
    runs = sorted({f.relative_to(RUNS).parts[0] for f in files})
    lines = [f"vinbig_runs.zip: {len(files)} files, {zpath.stat().st_size / 2**20:.0f} MB, {len(runs)} runs", ""]
    lines += [f"{r}: " + ("best.pt + " if (RUNS / r / "weights" / "best.pt").exists() else "") + "evaluation outputs"
              for r in runs]
    lines += ["", "Unzip into the repository root (it recreates runs/<name>/...). Then e.g.",
              "  python scripts/evaluate.py --run runs/wbf_s42 --split test --reuse",
              "  python scripts/compare_runs.py ."]
    (OUT / "MANIFEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:1]))


if __name__ == "__main__":
    main()
