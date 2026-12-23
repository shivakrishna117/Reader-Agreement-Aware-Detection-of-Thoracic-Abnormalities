"""Dataset audit and annotation analysis."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment

from src.data import CLASS_NAMES, NO_FINDING_ID, boxes_only, iou_matrix

sns.set_theme(style="whitegrid", context="paper")
SHORT = {i: n.split("/")[0][:14] for i, n in enumerate(CLASS_NAMES)}


def _save(fig, out: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- class stats
def class_frequency(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    b = boxes_only(df)
    boxes = b["class_id"].value_counts().sort_index()
    images = b.groupby("class_id")["image_id"].nunique().sort_index()
    t = pd.DataFrame({"class": [CLASS_NAMES[i] for i in boxes.index], "boxes": boxes.values,
                      "images": images.reindex(boxes.index).values})
    t["box_share_%"] = 100 * t["boxes"] / t["boxes"].sum()
    t = t.sort_values("boxes", ascending=False).reset_index(drop=True)
    t.to_csv(out / "class_frequency.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=t, y="class", x="boxes", color="#3b6ea5", ax=ax)
    ax.set_xscale("log")
    ax.set_title("Boxes per class (log scale)")
    for i, v in enumerate(t["boxes"]):
        ax.text(v, i, f" {v}", va="center", fontsize=7)
    _save(fig, out, "class_frequency")
    return t


def no_finding_stats(df: pd.DataFrame) -> dict:
    per_img = df.groupby("image_id")["class_id"].agg(lambda s: set(s))
    all_nf = per_img.apply(lambda s: s == {NO_FINDING_ID}).sum()
    any_nf = df[df["class_id"] == NO_FINDING_ID]["image_id"].nunique()
    n = len(per_img)
    return {"images": int(n), "all_readers_no_finding": int(all_nf),
            "all_readers_no_finding_%": round(100 * all_nf / n, 1),
            "images_with_any_finding": int(n - all_nf),
            "images_where_some_reader_says_no_finding_but_another_disagrees": int(any_nf - all_nf)}


# ------------------------------------------------------------------ box stats
def box_sizes(df: pd.DataFrame, out: Path, thr: dict) -> pd.DataFrame:
    b = boxes_only(df)
    b = b[(b["w"] >= 1) & (b["h"] >= 1)]  # degenerate boxes are counted in degenerate_boxes()
    b["size"] = np.where(b["area"] < thr["small"], "small", np.where(b["area"] < thr["medium"], "medium", "large"))
    b["aspect"] = b["w"] / b["h"].clip(lower=1e-6)
    b["cls"] = b["class_id"].map(SHORT)
    order = b.groupby("cls")["area"].median().sort_values().index

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(data=b, y="cls", x="area", order=order, ax=axes[0], fliersize=1, color="#8fb3d9")
    axes[0].set_xscale("log")
    for v, lab in [(thr["small"], "32²"), (thr["medium"], "96²")]:
        axes[0].axvline(v, ls="--", c="crimson", lw=1)
        axes[0].text(v, 0.01, f" {lab}", color="crimson", fontsize=8, transform=axes[0].get_xaxis_transform())
    axes[0].set_title("Box area at 1024 px (log); dashed = COCO size cut-offs")
    sns.boxplot(data=b, y="cls", x="aspect", order=order, ax=axes[1], fliersize=1, color="#b9d98f")
    axes[1].set_xscale("log")
    axes[1].set_title("Aspect ratio w/h (log)")
    _save(fig, out, "box_sizes")

    t = pd.crosstab(b["class_id"].map(lambda i: CLASS_NAMES[i]), b["size"], normalize="index").mul(100).round(1)
    t = t.reindex(columns=["small", "medium", "large"], fill_value=0)
    t.to_csv(out / "size_distribution_by_class.csv")
    return t


def degenerate_boxes(df: pd.DataFrame) -> dict:
    b = boxes_only(df)
    bad = b[(b["w"] < 1) | (b["h"] < 1)]
    return {"degenerate_boxes_(w_or_h<1px)": int(len(bad)), "total_boxes": int(len(b))}


def boxes_per_image(df: pd.DataFrame, out: Path) -> dict:
    b = boxes_only(df)
    per_img = b.groupby("image_id").size()
    per_img_reader = b.groupby(["image_id", "rad_id"]).size()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(per_img, bins=range(1, int(per_img.quantile(0.99)) + 2), ax=axes[0], color="#3b6ea5")
    axes[0].set_title("Boxes per abnormal image (all readers)")
    sns.histplot(per_img_reader, bins=range(1, int(per_img_reader.quantile(0.99)) + 2), ax=axes[1], color="#d98f3b")
    axes[1].set_title("Boxes per image per reader")
    _save(fig, out, "boxes_per_image")
    return {"boxes_per_abnormal_image_mean": round(per_img.mean(), 2),
            "boxes_per_abnormal_image_median": float(per_img.median()),
            "boxes_per_abnormal_image_max": int(per_img.max())}


def cooccurrence(df: pd.DataFrame, out: Path) -> None:
    b = boxes_only(df)
    m = pd.crosstab(b["image_id"], b["class_id"]).clip(upper=1)
    co = m.T @ m
    co.index = co.columns = [SHORT[i] for i in co.index]
    norm = co / np.diag(co)[:, None]  # P(column | row)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(norm, cmap="Blues", vmin=0, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 6}, ax=ax)
    ax.set_title("Class co-occurrence  P(column present | row present)")
    _save(fig, out, "cooccurrence")


# ------------------------------------------------------------- reader analysis
def reader_workload(df: pd.DataFrame, out: Path) -> pd.DataFrame:
    g = df.groupby("rad_id")
    t = pd.DataFrame({
        "images": g["image_id"].nunique(),
        "boxes": g.apply(lambda x: (x["class_id"] != NO_FINDING_ID).sum()),
        "no_finding_rate_%": g.apply(lambda x: 100 * x.drop_duplicates("image_id")["class_id"].eq(NO_FINDING_ID).mean()),
    }).sort_values("images", ascending=False)
    t["boxes_per_image"] = t["boxes"] / t["images"]
    t.round(2).to_csv(out / "reader_workload.csv")

    b = boxes_only(df)
    mix = pd.crosstab(b["rad_id"], b["class_id"].map(SHORT), normalize="index")
    mix = mix.loc[[r for r in t.index if r in mix.index]]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1, 2]})
    axes[0].barh(t.index[::-1], t["images"][::-1], color="#3b6ea5")
    axes[0].set_xscale("log")
    axes[0].set_title("Images read per radiologist (log)")
    sns.heatmap(mix, cmap="Purples", ax=axes[1], cbar_kws={"label": "share of reader's boxes"})
    axes[1].set_title("Class mix per reader")
    _save(fig, out, "reader_workload")
    return t


def fleiss_kappa_per_class(df: pd.DataFrame) -> pd.Series:
    """Image-level presence agreement among the 3 readers, per class.

    Computed on abnormal images only: in VinBigData every "No finding" image is unanimous
    (and read by readers who never draw boxes), which would inflate agreement.
    """
    readers = df.groupby("image_id")["rad_id"].nunique()
    abnormal = set(boxes_only(df)["image_id"])
    ids = readers[(readers == 3) & readers.index.isin(abnormal)].index
    d = df[df["image_id"].isin(ids)]
    n = 3
    out = {}
    for c in range(len(CLASS_NAMES)):
        k = (d[d["class_id"] == c].groupby("image_id")["rad_id"].nunique()
             .reindex(ids, fill_value=0).values)
        p_i = (k * (k - 1) + (n - k) * (n - k - 1)) / (n * (n - 1))
        p1 = k.sum() / (len(k) * n)
        pe = p1 ** 2 + (1 - p1) ** 2
        out[CLASS_NAMES[c]] = (p_i.mean() - pe) / (1 - pe) if pe < 1 else np.nan
    return pd.Series(out, name="fleiss_kappa")


def pairwise_box_agreement(df: pd.DataFrame, match_iou: float) -> pd.DataFrame:
    """Hungarian-match boxes between every pair of readers, per image and class.

    Returns one row per box: class_id, image_id, rad_id, best matched IoU (0 if unmatched)
    against each other reader who drew the same class on the same image.
    """
    b = boxes_only(df)
    rows = []
    for (img, cls), g in b.groupby(["image_id", "class_id"]):
        by_r = {r: gg[["x1", "y1", "x2", "y2"]].to_numpy() for r, gg in g.groupby("rad_id")}
        for ra, rb in combinations(sorted(by_r), 2):
            a, bb = by_r[ra], by_r[rb]
            iou = iou_matrix(a, bb)
            ri, ci = linear_sum_assignment(-iou)
            matched_a = np.zeros(len(a)); matched_b = np.zeros(len(bb))
            matched_a[ri] = iou[ri, ci]; matched_b[ci] = iou[ri, ci]
            rows += [(img, cls, ra, rb, v) for v in matched_a]
            rows += [(img, cls, rb, ra, v) for v in matched_b]
    t = pd.DataFrame(rows, columns=["image_id", "class_id", "rad_id", "other_rad", "iou"])
    t["matched"] = t["iou"] >= match_iou
    return t


def disagreement_table(df: pd.DataFrame, pairs: pd.DataFrame, out: Path) -> pd.DataFrame:
    kappa = fleiss_kappa_per_class(df)
    g = pairs.groupby("class_id")
    t = pd.DataFrame({
        "class": [CLASS_NAMES[i] for i in g.size().index],
        "pair_comparisons": g.size().values,
        "mean_matched_iou": g.apply(lambda x: x.loc[x["matched"], "iou"].mean()).values,
        "box_match_rate": g["matched"].mean().values,
    })
    t["fleiss_kappa"] = t["class"].map(kappa)
    # Disagreement in [0,1]: averages presence disagreement and localisation disagreement
    t["disagreement_score"] = 1 - 0.5 * (t["fleiss_kappa"].clip(0, 1) + t["box_match_rate"])
    t = t.sort_values("disagreement_score", ascending=False).reset_index(drop=True)
    t.round(3).to_csv(out / "reader_disagreement_by_class.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(data=t, y="class", x="disagreement_score", color="#c0504d", ax=axes[0])
    axes[0].set_title("Per-class reader disagreement score (higher = less agreement)")
    p = pairs.copy(); p["cls"] = p["class_id"].map(SHORT)
    order = [SHORT[CLASS_NAMES.index(c)] for c in t["class"]]
    sns.boxplot(data=p[p["iou"] > 0], y="cls", x="iou", order=order, ax=axes[1], fliersize=1, color="#8fb3d9")
    axes[1].axvline(0.4, ls="--", c="crimson", lw=1)
    axes[1].set_title("IoU of matched box pairs between readers")
    _save(fig, out, "reader_disagreement")
    return t


# -------------------------------------------------------------- visualisation
READER_COLOURS = ["#e6194b", "#3cb44b", "#4363d8"]


def _draw(img_path: Path, rows: pd.DataFrame, size: int = 512) -> Image.Image:
    im = Image.open(img_path).convert("RGB")
    scale = size / im.width
    im = im.resize((size, int(im.height * scale)))
    dr = ImageDraw.Draw(im)
    font = ImageFont.load_default()
    readers = sorted(rows["rad_id"].unique())
    for _, r in rows.iterrows():
        if r["class_id"] == NO_FINDING_ID:
            continue
        col = READER_COLOURS[readers.index(r["rad_id"]) % 3]
        box = [r["x1"] * scale, r["y1"] * scale, r["x2"] * scale, r["y2"] * scale]
        dr.rectangle(box, outline=col, width=2)
        dr.text((box[0] + 2, box[1] + 1), SHORT[int(r["class_id"])], fill=col, font=font)
    legend = "  ".join(readers)
    dr.text((4, 4), legend, fill="yellow", font=font)
    return im


def pick_vis_images(df: pd.DataFrame, pairs: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Half: images with most reader disagreement. Half: at least one image per class + random."""
    rng = np.random.default_rng(seed)
    unmatched = pairs[~pairs["matched"]].groupby("image_id").size().sort_values(ascending=False)
    hard = list(unmatched.index[: n // 2])
    b = boxes_only(df)
    cover = []
    for c in range(len(CLASS_NAMES)):
        ids = [i for i in b.loc[b["class_id"] == c, "image_id"].unique() if i not in hard + cover]
        if ids:
            cover.append(rng.choice(ids))
    rest = [i for i in b["image_id"].unique() if i not in hard + cover]
    cover += list(rng.choice(rest, size=max(0, n - len(hard) - len(cover)), replace=False))
    return pd.DataFrame({"image_id": hard + cover[: n - len(hard)],
                         "reason": ["high_disagreement"] * len(hard) + ["class_coverage"] * (n - len(hard))})


def visualise(df: pd.DataFrame, picks: pd.DataFrame, image_dir: Path, ext: str, out: Path, per_page: int = 9) -> int:
    vis = out / "visualisations"
    vis.mkdir(exist_ok=True)
    picks.to_csv(vis / "selected_images.csv", index=False)
    done = 0
    for p in range(0, len(picks), per_page):
        chunk = picks.iloc[p: p + per_page]
        cols = 3
        fig, axes = plt.subplots(int(np.ceil(len(chunk) / cols)), cols, figsize=(15, 5 * np.ceil(len(chunk) / cols)))
        for ax, (_, r) in zip(np.ravel(axes), chunk.iterrows()):
            path = image_dir / f"{r['image_id']}{ext}"
            ax.axis("off")
            if not path.exists():
                ax.set_title(f"missing: {r['image_id'][:10]}")
                continue
            ax.imshow(_draw(path, df[df["image_id"] == r["image_id"]]))
            ax.set_title(f"{r['image_id'][:12]}…  [{r['reason']}]", fontsize=9)
            done += 1
        for ax in np.ravel(axes)[len(chunk):]:
            ax.axis("off")
        fig.suptitle("Reader-coloured annotations (one colour per radiologist)", fontsize=12)
        _save(fig, vis, f"grid_{p // per_page + 1:02d}")
    return done
