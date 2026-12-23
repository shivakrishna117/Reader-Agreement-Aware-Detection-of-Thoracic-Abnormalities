"""Error analysis for one evaluated run. Needs evaluate.py to have run first.

Usage: python scripts/analyze.py --run runs/wbf_s42 --split test

Outputs in <run>/analysis_<split>/:
  iou_distribution.png / .csv   IoU of true positives and best IoU of false positives at the val threshold,
                                per class, plus how many GT boxes are matched only at IoU 0.4-0.5 ("near misses")
  by_reader.csv                 performance against each radiologist's own boxes on the images they read
                                (AP50 / AP40 with that reader as ground truth, recall and precision at the threshold)
  by_size_frequency.csv         per-class AP50 next to training-set frequency and median box size
  vis_*.png                     ground truth (green) vs predictions >= threshold (red = FP, blue = TP), 4 pages:
                                random abnormal, hardest (most missed GT), most false positives, normal images
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src import evaluation as E
from src.data import CLASS_NAMES, boxes_only, iou_matrix, load_annotations, load_config, resolve

SHORT = {i: n.split("/")[0][:14] for i, n in enumerate(CLASS_NAMES)}


def iou_distribution(matches: dict, thr: float, out: Path) -> pd.DataFrame:
    rows, tp_all, fp_all = [], [], []
    for c, m in matches.items():
        keep = m["score"] >= thr
        tp_iou = m["iou"][keep & (m["tp"] == 1)]
        fp_iou = m["iou"][keep & (m["tp"] == 0)]
        tp_all.append(tp_iou); fp_all.append(fp_iou)
        n_gt = int(m["gt_per_img"].sum())
        g = m["gt_best_iou"]
        rows.append({"class": CLASS_NAMES[c], "n_gt": n_gt, "n_tp": len(tp_iou), "n_fp": len(fp_iou),
                     "tp_iou_median": np.median(tp_iou) if len(tp_iou) else np.nan,
                     "tp_iou_q25": np.quantile(tp_iou, 0.25) if len(tp_iou) else np.nan,
                     "fp_iou_0": int((fp_iou < 0.1).sum()), "fp_iou_0.1_0.5": int(((fp_iou >= 0.1) & (fp_iou < 0.5)).sum()),
                     "gt_near_miss_0.4_0.5": int(((g >= 0.4) & (g < 0.5)).sum()),
                     "gt_never_overlapped_0.1": int((g < 0.1).sum())})
    t = pd.DataFrame(rows)
    t.round(3).to_csv(out / "iou_distribution.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    bins = np.linspace(0, 1, 41)
    axes[0].hist(np.concatenate(tp_all), bins=bins, color="#4363d8", alpha=0.8, label="true positives")
    axes[0].hist(np.concatenate(fp_all), bins=bins, color="#e6194b", alpha=0.6, label="false positives (best IoU)")
    axes[0].axvline(0.5, ls="--", c="k", lw=1); axes[0].axvline(0.4, ls=":", c="k", lw=1)
    axes[0].set_xlabel("IoU with consensus GT"); axes[0].set_ylabel("detections"); axes[0].legend()
    axes[0].set_title(f"IoU distribution at confidence >= {thr:.2f}")
    t2 = t.sort_values("tp_iou_median")
    axes[1].barh(t2["class"], t2["tp_iou_median"], color="#4363d8")
    axes[1].set_xlim(0.4, 1); axes[1].set_xlabel("median IoU of true positives")
    axes[1].set_title("Localisation tightness per class")
    fig.tight_layout(); fig.savefig(out / "iou_distribution.png", dpi=130); plt.close(fig)
    return t


def by_reader(ann: pd.DataFrame, pred: pd.DataFrame, image_ids: list[str], thr: float, out: Path) -> pd.DataFrame:
    """Each reader's own boxes as ground truth, on the images that reader read (incl. their 'No finding' images)."""
    a = ann[ann["image_id"].isin(image_ids)]
    rows = []
    for r, g in a.groupby("rad_id"):
        ids = sorted(g["image_id"].unique())
        if len(ids) < 100:
            continue
        gt = boxes_only(g)[["image_id", "class_id", "x1", "y1", "x2", "y2"]]
        p = pred[pred["image_id"].isin(ids)]
        if len(gt) < 50:  # readers who (almost) never draw boxes: only FP rate is meaningful
            rows.append({"reader": r, "images": len(ids), "gt_boxes": len(gt),
                         "fp_per_image_at_thr": float((p["score"] >= thr).sum() / len(ids))})
            continue
        met, _ = E.coco_metrics(gt, p, ids)
        m = E.prf_at(E.match(gt, p, ids, 0.5), thr)
        rows.append({"reader": r, "images": len(ids), "gt_boxes": len(gt),
                     "boxes_per_abnormal_image": len(gt) / max(gt["image_id"].nunique(), 1),
                     "AP50": met["mAP50"], "AP40": met["mAP40_official"], "recall_at_thr": m["recall"],
                     "precision_at_thr": m["precision"], "fp_per_image_at_thr": m["fp"] / len(ids)})
    t = pd.DataFrame(rows).sort_values("images", ascending=False)
    t.round(4).to_csv(out / "by_reader.csv", index=False)
    return t


def by_size_frequency(ann: pd.DataFrame, split: pd.DataFrame, per_class: pd.DataFrame, out: Path) -> pd.DataFrame:
    train_ids = set(split.loc[split["split"] == "train", "image_id"])
    b = boxes_only(ann[ann["image_id"].isin(train_ids)])
    t = per_class.copy()
    t["train_images_with_class"] = [b.loc[b["class_id"] == c, "image_id"].nunique() for c in range(len(CLASS_NAMES))]
    t["median_box_area_px"] = [b.loc[b["class_id"] == c, "area"].median() for c in range(len(CLASS_NAMES))]
    t["share_small_<32^2"] = [(b.loc[b["class_id"] == c, "area"] < 32 ** 2).mean() for c in range(len(CLASS_NAMES))]
    t.round(4).to_csv(out / "by_size_frequency.csv", index=False)
    return t


def draw(path: Path, gt: pd.DataFrame, pred: pd.DataFrame, size: int = 512) -> Image.Image:
    im = Image.open(path).convert("RGB")
    s = size / im.width
    im = im.resize((size, int(im.height * s)))
    dr = ImageDraw.Draw(im); font = ImageFont.load_default()
    for r in gt.itertuples():
        dr.rectangle([r.x1 * s, r.y1 * s, r.x2 * s, r.y2 * s], outline="#3cb44b", width=3)
        dr.text((r.x1 * s + 2, r.y2 * s - 11), f"{SHORT[r.class_id]} {r.agreement * 3:.0f}/3", fill="#3cb44b", font=font)
    for r in pred.itertuples():
        col = "#4363d8" if r.tp else "#e6194b"
        dr.rectangle([r.x1 * s, r.y1 * s, r.x2 * s, r.y2 * s], outline=col, width=2)
        dr.text((r.x1 * s + 2, r.y1 * s + 1), f"{SHORT[r.class_id]} {r.score:.2f}", fill=col, font=font)
    return im


def flag_tp(gt: pd.DataFrame, pred: pd.DataFrame) -> pd.Series:
    tp = np.zeros(len(pred), bool)
    for (iid, c), pb in pred.groupby(["image_id", "class_id"]):
        gb = gt[(gt["image_id"] == iid) & (gt["class_id"] == c)]
        if len(gb):
            iou = iou_matrix(pb[["x1", "y1", "x2", "y2"]].to_numpy(), gb[["x1", "y1", "x2", "y2"]].to_numpy())
            tp[pred.index.get_indexer(pb.index)] = iou.max(1) >= 0.5
    return pd.Series(tp, index=pred.index)


def visualise(gt, pred, image_ids, thr, img_dir, ext, out, seed, per_page=9):
    p = pred[pred["score"] >= thr].reset_index(drop=True)
    p["tp"] = flag_tp(gt, p).to_numpy()
    rng = np.random.default_rng(seed)
    abnormal = sorted(set(gt["image_id"]))
    normal = sorted(set(image_ids) - set(abnormal))
    n_tp = p[p["tp"]].groupby("image_id").size()
    missed = (gt.groupby("image_id").size() - n_tp.reindex(abnormal).fillna(0)).sort_values(ascending=False)
    fps = p[~p["tp"]].groupby("image_id").size().sort_values(ascending=False)
    pages = {"random_abnormal": list(rng.choice(abnormal, per_page, replace=False)),
             "most_missed": list(missed.index[:per_page]),
             "most_false_positives": list(fps.index[:per_page]),
             "normal_images": list(rng.choice(normal, per_page, replace=False))}
    for k, (name, ids) in enumerate(pages.items(), 1):
        fig, axes = plt.subplots(3, 3, figsize=(15, 15))
        for ax, iid in zip(np.ravel(axes), ids):
            ax.imshow(draw(img_dir / f"{iid}{ext}", gt[gt["image_id"] == iid], p[p["image_id"] == iid]))
            ax.set_title(f"{iid[:12]}…  GT {int((gt['image_id'] == iid).sum())}  pred {int((p['image_id'] == iid).sum())}", fontsize=9)
            ax.axis("off")
        fig.suptitle(f"{name.replace('_', ' ')}: green = GT (readers/3), blue = TP, red = FP (conf >= {thr:.2f})", fontsize=13)
        fig.tight_layout(); fig.savefig(out / f"vis_{k}_{name}.png", dpi=110); plt.close(fig)
    pd.DataFrame([(n, i) for n, ids in pages.items() for i in ids], columns=["page", "image_id"]).to_csv(
        out / "vis_images.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    args = ap.parse_args()
    cfg = load_config()
    run = resolve(args.run)
    ev = run / f"eval_{args.split}"
    out = run / f"analysis_{args.split}"
    out.mkdir(exist_ok=True)

    split = pd.read_csv(resolve(cfg["split"]["out_csv"]))
    image_ids = sorted(split.loc[split["split"] == args.split, "image_id"])
    gt = pd.read_csv(resolve(cfg["yolo"]["root"]) / "gt" / f"{args.split}_consensus.csv")
    pred = pd.read_csv(ev / "predictions.csv")
    thr = json.loads((ev / "metrics.json").read_text())["threshold"]
    ann = load_annotations(cfg)

    matches = E.match(gt, pred, image_ids, 0.5)
    t = iou_distribution(matches, thr, out)
    print(f"IoU (threshold {thr}): TP median {t['tp_iou_median'].median():.3f}; near-miss GT (IoU 0.4-0.5): "
          f"{t['gt_near_miss_0.4_0.5'].sum()} of {t['n_gt'].sum()}")
    print("\nAgainst each reader's own boxes:")
    print(by_reader(ann, pred, image_ids, thr, out).round(3).to_string(index=False))
    sf = by_size_frequency(ann, split, pd.read_csv(ev / "per_class.csv"), out)
    print("\nPer class AP50 vs training frequency and box size:")
    print(sf[["class", "AP50", "train_images_with_class", "median_box_area_px", "share_small_<32^2"]].round(3).to_string(index=False))
    visualise(gt, pred, image_ids, thr, resolve(cfg["data"]["image_dir"]), cfg["data"]["image_ext"], out, cfg["seed"])
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
