"""Create a frozen train/val/test split by image_id.

Stratification: each image is assigned to the stratum of its rarest finding
(or "No finding"), so rare classes are represented in every split.
VinBigData has no patient IDs, so patient-level grouping is not possible.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data import CLASS_NAMES, NO_FINDING_ID, load_config, resolve, seed_everything


def main() -> None:
    cfg = load_config()
    seed = cfg["seed"]
    seed_everything(seed)

    df = pd.read_csv(resolve(cfg["data"]["annotations_csv"]))
    # Global frequency of each class, counted once per image
    img_cls = df[["image_id", "class_id"]].drop_duplicates()
    freq = img_cls["class_id"].value_counts()

    # Rarest class present on each image (No finding only if nothing else is present)
    findings = img_cls[img_cls["class_id"] != NO_FINDING_ID].copy()
    findings["freq"] = findings["class_id"].map(freq)
    rarest = findings.sort_values("freq").drop_duplicates("image_id").set_index("image_id")["class_id"]
    images = pd.DataFrame({"image_id": img_cls["image_id"].unique()})
    images["stratum"] = images["image_id"].map(rarest).fillna(NO_FINDING_ID).astype(int)

    # Merge tiny strata so stratified splitting cannot fail
    counts = images["stratum"].value_counts()
    small = counts[counts < 10].index
    images.loc[images["stratum"].isin(small), "stratum"] = -1

    s = cfg["split"]
    holdout = s["val_frac"] + s["test_frac"]
    train, rest = train_test_split(images, test_size=holdout, stratify=images["stratum"], random_state=seed)
    val, test = train_test_split(rest, test_size=s["test_frac"] / holdout, stratify=rest["stratum"], random_state=seed)
    train, val, test = train.assign(split="train"), val.assign(split="val"), test.assign(split="test")
    out = pd.concat([train, val, test]).sort_values("image_id")[["image_id", "split", "stratum"]]

    out_path = resolve(s["out_csv"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    # Summary: images per split and per-class image counts per split
    print(out["split"].value_counts().to_string(), "\n")
    merged = img_cls.merge(out[["image_id", "split"]], on="image_id")
    table = merged.pivot_table(index="class_id", columns="split", values="image_id", aggfunc="count").fillna(0).astype(int)
    table.index = [CLASS_NAMES[i] if i < len(CLASS_NAMES) else "No finding" for i in table.index]
    table = table[["train", "val", "test"]]
    print(table.to_string())
    table.to_csv(out_path.parent / "split_class_counts.csv")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
