"""Run the full dataset audit and write figures, tables and a summary.

Usage:  python scripts/run_audit.py [--split train]   (default: all labelled images)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import audit
from src.data import load_annotations, load_config, resolve, seed_everything


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=None, help="restrict to one split from outputs/splits/split.csv")
    args = ap.parse_args()

    cfg = load_config()
    seed_everything(cfg["seed"])
    out = resolve(cfg["audit"]["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    df = load_annotations(cfg)
    if args.split:
        split = pd.read_csv(resolve(cfg["split"]["out_csv"]))
        df = df[df["image_id"].isin(split.loc[split["split"] == args.split, "image_id"])]
    print(f"Loaded {len(df)} annotation rows on {df['image_id'].nunique()} images")

    summary = {}
    print("1/7 class frequency");      freq = audit.class_frequency(df, out)
    summary["no_finding"] = audit.no_finding_stats(df)
    summary["boxes"] = audit.degenerate_boxes(df)
    print("2/7 box sizes");            sizes = audit.box_sizes(df, out, cfg["size_thresholds"])
    print("3/7 boxes per image");      summary["boxes_per_image"] = audit.boxes_per_image(df, out)
    print("4/7 co-occurrence");        audit.cooccurrence(df, out)
    print("5/7 reader workload");      work = audit.reader_workload(df, out)
    print("6/7 reader agreement");     pairs = audit.pairwise_box_agreement(df, cfg["audit"]["match_iou"])
    dis = audit.disagreement_table(df, pairs, out)
    print("7/7 visualisations")
    picks = audit.pick_vis_images(df, pairs, cfg["audit"]["n_vis_images"], cfg["seed"])
    n_vis = audit.visualise(df, picks, resolve(cfg["data"]["image_dir"]), cfg["data"]["image_ext"], out)

    summary.update({
        "annotation_rows": int(len(df)),
        "readers": int(df["rad_id"].nunique()),
        "top3_readers_share_of_images_%": round(100 * work["images"].head(3).sum() / work["images"].sum(), 1),
        "rarest_class": freq.iloc[-1]["class"], "rarest_class_boxes": int(freq.iloc[-1]["boxes"]),
        "commonest_class": freq.iloc[0]["class"], "commonest_class_boxes": int(freq.iloc[0]["boxes"]),
        "imbalance_ratio": round(freq.iloc[0]["boxes"] / freq.iloc[-1]["boxes"], 1),
        "most_disputed_class": dis.iloc[0]["class"], "least_disputed_class": dis.iloc[-1]["class"],
        "classes_mostly_small_%": sizes["small"].sort_values(ascending=False).head(3).to_dict(),
        "images_visualised": n_vis,
    })
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))
    print(f"\nAll outputs in {out}")


if __name__ == "__main__":
    main()
