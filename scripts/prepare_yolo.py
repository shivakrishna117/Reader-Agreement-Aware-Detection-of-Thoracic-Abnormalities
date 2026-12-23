"""Build a YOLO-format dataset for one target variant.

Usage: python scripts/prepare_yolo.py --variant raw|wbf

- train labels follow --variant; val/test labels are always WBF consensus (fixed ground truth).
- train = all abnormal images + a seeded random subsample of normal images (cfg.train.normal_images).
- val/test keep ALL images, including every normal image, so false positives are measured realistically.
- Images are hard-linked (no copies). Consensus GT is also saved as CSV for COCO-style evaluation.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml

from src.data import CLASS_NAMES, load_annotations, load_config, resolve, seed_everything
from src.labels import raw_boxes, to_yolo_lines, wbf_boxes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["raw", "wbf"], default="raw")
    args = ap.parse_args()

    cfg = load_config()
    seed_everything(cfg["seed"])
    size, ext = cfg["data"]["image_size"], cfg["data"]["image_ext"]
    img_dir = resolve(cfg["data"]["image_dir"])
    root = resolve(cfg["yolo"]["root"]) / args.variant

    df = load_annotations(cfg)
    split = pd.read_csv(resolve(cfg["split"]["out_csv"]))

    print("Fusing reader boxes with WBF ...")
    wbf = wbf_boxes(df, size, cfg["yolo"]["wbf_iou"])
    gt_dir = resolve(cfg["yolo"]["root"]) / "gt"
    gt_dir.mkdir(parents=True, exist_ok=True)
    for s in ["val", "test"]:
        ids = set(split.loc[split["split"] == s, "image_id"])
        wbf[wbf["image_id"].isin(ids)].to_csv(gt_dir / f"{s}_consensus.csv", index=False)
    train_boxes = raw_boxes(df) if args.variant == "raw" else wbf

    abnormal = set(df.loc[df["class_id"] != 14, "image_id"])
    rng = np.random.default_rng(cfg["seed"])
    raw_like = [p for p in resolve(cfg["yolo"]["root"]).iterdir()
                if p.is_dir() and p.name not in {args.variant, "gt"}]
    counts = {}
    for s in ["train", "val", "test"]:
        ids = split.loc[split["split"] == s, "image_id"].tolist()
        if s == "train":
            normals = sorted(i for i in ids if i not in abnormal)
            keep = rng.choice(normals, size=min(cfg["train"]["normal_images"], len(normals)), replace=False)
            ids = sorted(i for i in ids if i in abnormal) + sorted(keep)
        boxes = train_boxes if s == "train" else wbf
        by_img = dict(tuple(boxes[boxes["image_id"].isin(ids)].groupby("image_id")))

        (root / "images" / s).mkdir(parents=True, exist_ok=True)
        (root / "labels" / s).mkdir(parents=True, exist_ok=True)
        sidecar = s == "train" and args.variant == "wbf"   # agreement scores for soft-label training
        if sidecar:
            (root / "agreement" / s).mkdir(parents=True, exist_ok=True)
        n_boxes = n_npy = 0
        for i in ids:
            dst = root / "images" / s / f"{i}{ext}"
            if not dst.exists():
                os.link(img_dir / f"{i}{ext}", dst)
            # Reuse decoded-image caches (`cache: disk`) of other variants: same pixels, ~3 MB each
            npy = dst.with_suffix(".npy")
            if not npy.exists():
                for other in raw_like:
                    src = other / "images" / s / npy.name
                    if src.exists():
                        os.link(src, npy)
                        n_npy += 1
                        break
            lines = to_yolo_lines(by_img[i], size) if i in by_img else []
            n_boxes += len(lines)
            (root / "labels" / s / f"{i}.txt").write_text("\n".join(lines), encoding="utf-8")
            if sidecar:
                soft = to_yolo_lines(by_img[i], size, with_agreement=True) if i in by_img else []
                (root / "agreement" / s / f"{i}.txt").write_text("\n".join(soft), encoding="utf-8")
        if n_npy:
            print(f"{s:5s}: hard-linked {n_npy} cached .npy arrays from other variants")
        counts[s] = (len(ids), n_boxes)
        print(f"{s:5s}: {len(ids):6d} images, {n_boxes:6d} boxes")

    data_yaml = {"path": str(root).replace("\\", "/"), "train": "images/train", "val": "images/val",
                 "test": "images/test", "names": dict(enumerate(CLASS_NAMES))}
    with open(root / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)
    print(f"Wrote {root / 'data.yaml'}")


if __name__ == "__main__":
    main()
