"""External validation on the RSNA Pneumonia Detection Challenge. No training.

Label harmonisation. RSNA has one box class, "Lung Opacity" suggestive of pneumonia. Our models predict 14 VinBigData
classes; the three that describe parenchymal opacity (Consolidation 4, Infiltration 6, Lung Opacity 7) are merged into
one "opacity" class: their predictions are relabelled and de-duplicated with class-agnostic NMS (IoU 0.6, the same
post-processing as evaluate.py). The SAME harmonised task is scored on VinBigData test (its consensus boxes of those three
classes merged with WBF at IoU 0.4), so the in-distribution vs external gap compares like with like.

Metrics per model: box mAP@0.5 and mAP@0.4 (pycocotools, single class) with a 1,000-sample image bootstrap CI,
image-level AUC (score = highest opacity confidence on the image; positive = any GT box), and false positives per
image at the model's VinBigData validation threshold, split by RSNA's three image categories.

Usage:
  python scripts/rsna_eval.py prepare            # sample 4,000 train images (seed 42), DICOM -> 1024 px PNG, GT csv
  python scripts/rsna_eval.py predict RUN [RUN]  # GPU inference -> runs/<RUN>/eval_rsna/predictions.csv (14 classes)
  python scripts/rsna_eval.py views              # DICOM ViewPosition (AP/PA), age, sex -> columns of sample.csv
  python scripts/rsna_eval.py evaluate           # all runs with RSNA predictions + ensembles -> report/rsna.json,
                                                 # runs/<RUN>/eval_rsna/bootstrap_*.npy, paired differences
"""
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd
import yaml
from ensemble_boxes import weighted_boxes_fusion

from src import evaluation as E
from src.data import ROOT, iou_matrix, load_config, resolve, seed_everything

RSNA = ROOT / "data" / "rsna"
PNG = RSNA / "png"
ZIP = RSNA / "rsna-pneumonia-detection-challenge.zip"
OPACITY = (4, 6, 7)
OUT_CLS = 7            # harmonised boxes carry class id 7 so src.evaluation's 14-class code applies unchanged
N_SAMPLE, SEED = 4000, 42
CONF, NMS_IOU, MAX_DET = 0.001, 0.6, 100
ENSEMBLES = {"ens_quality2": ["wbf_quality_s42", "wbf_quality_s43"],
             "ens_wbf3": ["wbf_s42", "wbf_s43", "wbf_s44"],
             "ens_all13": ["baseline_s42", "baseline_s43", "baseline_s44", "wbf_s42", "wbf_s43", "wbf_s44", "soft_s42",
                           "soft_s43", "wbf_rfs_s42", "wbf_p2_b6_s42", "wbf_quality_s42", "wbf_quality_s43", "wbf640_s42"]}


# ------------------------------------------------------------------ prepare
def prepare() -> None:
    import pydicom
    labels = pd.read_csv(RSNA / "stage_2_train_labels.csv")
    info = pd.read_csv(RSNA / "stage_2_detailed_class_info.csv").drop_duplicates("patientId")
    ids = sorted(labels["patientId"].unique())
    rng = np.random.default_rng(SEED)
    sample = sorted(rng.choice(ids, size=N_SAMPLE, replace=False).tolist())
    PNG.mkdir(parents=True, exist_ok=True)
    sizes, stats = [], []
    with zipfile.ZipFile(ZIP) as z:
        for k, pid in enumerate(sample):
            with z.open(f"stage_2_train_images/{pid}.dcm") as f:
                ds = pydicom.dcmread(f)
            a = ds.pixel_array.astype(np.float32)
            if a.max() > 255:                      # RSNA images are 8-bit; guard anyway
                a = a / a.max() * 255
            if getattr(ds, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
                a = 255 - a
            img = a.astype(np.uint8)
            sizes.append(img.shape)
            stats.append((pid, float(img.mean()), float(img.std())))
            cv2.imwrite(str(PNG / f"{pid}.png"), img)
            if k % 500 == 0:
                print(f"{k}/{N_SAMPLE}", flush=True)
    s = labels[labels["patientId"].isin(sample) & (labels["Target"] == 1)]
    gt = pd.DataFrame({"image_id": s["patientId"], "class_id": OUT_CLS, "x1": s["x"], "y1": s["y"],
                       "x2": s["x"] + s["width"], "y2": s["y"] + s["height"], "agreement": np.nan})
    gt.to_csv(RSNA / "gt_sample.csv", index=False)
    meta = info[info["patientId"].isin(sample)].rename(columns={"patientId": "image_id"})
    meta = meta.merge(pd.DataFrame(stats, columns=["image_id", "mean_grey", "sd_grey"]), on="image_id")
    meta.to_csv(RSNA / "sample.csv", index=False)
    print(f"sample {N_SAMPLE} images, sizes {sorted(set(sizes))}, {len(gt)} boxes on {gt['image_id'].nunique()} images")
    print(meta["class"].value_counts().to_string())


# ------------------------------------------------------------------ predict
def predict(runs: list[str]) -> None:
    from ultralytics import YOLO
    ids = pd.read_csv(RSNA / "sample.csv")["image_id"].tolist()
    paths = [str(PNG / f"{i}.png") for i in ids]
    for run in runs:
        rd = ROOT / "runs" / run
        imgsz = int(yaml.safe_load((rd / "args.yaml").read_text(encoding="utf-8")).get("imgsz", 1024))
        model = YOLO(str(rd / "weights" / "best.pt"))
        rows = []
        for k in range(0, len(paths), 32):
            for res in model.predict(paths[k:k + 32], imgsz=imgsz, conf=CONF, iou=NMS_IOU, max_det=MAX_DET,
                                     verbose=False, stream=True):
                iid = Path(res.path).stem
                b = res.boxes
                for xyxy, s, c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()):
                    rows.append((iid, int(c), float(s), *map(float, xyxy)))
        out = rd / "eval_rsna"
        out.mkdir(exist_ok=True)
        pd.DataFrame(rows, columns=["image_id", "class_id", "score", "x1", "y1", "x2", "y2"]).to_csv(
            out / "predictions.csv", index=False)
        print(f"{run}: {len(rows)} boxes on {len(ids)} RSNA images", flush=True)


# ------------------------------------------------------------------ harmonisation + scoring
def nms_agnostic(pred: pd.DataFrame) -> pd.DataFrame:
    keep_rows = []
    for iid, g in pred.groupby("image_id"):
        g = g.sort_values("score", ascending=False)
        boxes = g[["x1", "y1", "x2", "y2"]].to_numpy()
        keep = []
        for i in range(len(g)):
            if not keep or iou_matrix(boxes[i:i + 1], boxes[keep]).max() < NMS_IOU:
                keep.append(i)
            if len(keep) == MAX_DET:
                break
        keep_rows.append(g.iloc[keep])
    return pd.concat(keep_rows) if keep_rows else pred.iloc[:0]


def harmonise_pred(pred: pd.DataFrame) -> pd.DataFrame:
    p = pred[pred["class_id"].isin(OPACITY)].copy()
    p["class_id"] = OUT_CLS
    return nms_agnostic(p)


def harmonise_vinbig_gt(gt: pd.DataFrame, size: int = 1024) -> pd.DataFrame:
    rows = []
    for iid, g in gt[gt["class_id"].isin(OPACITY)].groupby("image_id"):
        b = np.clip(g[["x1", "y1", "x2", "y2"]].to_numpy() / size, 0, 1).tolist()
        fb, _, _ = weighted_boxes_fusion([b], [[1.0] * len(b)], [[0] * len(b)], iou_thr=0.4, skip_box_thr=0.0)
        rows += [(iid, OUT_CLS, *(np.asarray(x) * size).tolist(), np.nan) for x in fb]
    return pd.DataFrame(rows, columns=["image_id", "class_id", "x1", "y1", "x2", "y2", "agreement"])


def platt(run: str):
    cal = json.loads((ROOT / "report" / "extra_analyses.json").read_text(encoding="utf-8"))["calibration"]
    a, b = {c["run"]: (c["platt_a"], c["platt_b"]) for c in cal}[run]

    def f(s):
        s = np.clip(np.asarray(s, float), 1e-6, 1 - 1e-6)
        return 1 / (1 + np.exp(-(a * np.log(s / (1 - s)) + b)))
    return f


def fused(members: list[str], ids: list[str], pred_file: str) -> pd.DataFrame:
    from scripts.ensemble import fuse
    ms = []
    for r in members:
        p = pd.read_csv(ROOT / "runs" / r / pred_file)
        p["score"] = platt(r)(p["score"])
        ms.append({k: v for k, v in p.groupby("image_id")})
    return fuse(ms, ids, 0.6)


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    from scipy.stats import rankdata
    r = rankdata(scores)
    n1, n0 = labels.sum(), (1 - labels).sum()
    return float((r[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def score(gt: pd.DataFrame, pred: pd.DataFrame, ids: list[str], thr: float, cats: pd.Series | None,
          normal: np.ndarray, views: pd.Series | None = None) -> tuple[dict, np.ndarray]:
    """`normal`: boolean per image, True = no abnormality of any kind (RSNA "Normal"; VinBig: no consensus box).
    Besides the all-images AUC, image_AUC_normal_vs_opacity drops images that are abnormal but have no opacity
    box (RSNA "No Lung Opacity / Not Normal"), which separates label definition from a real loss of discrimination."""
    hp = harmonise_pred(pred)
    met, _ = E.coco_metrics(gt, hp, ids)                     # single class present -> mAP = AP of class 7
    m = E.match(gt, hp, ids, 0.5)
    boot = E.bootstrap(m, len(ids), 1000, seed=SEED)[:, 0]   # same resamples for every model -> paired differences
    top = hp.groupby("image_id")["score"].max().reindex(ids).fillna(0).to_numpy()
    pos = np.isin(ids, gt["image_id"].unique()).astype(int)
    keep = (pos == 1) | normal
    prf = E.prf_at(m, thr)
    out = {"mAP50": met["mAP50"], "mAP50_CI95": np.nanpercentile(boot, [2.5, 97.5]).round(4).tolist(),
           "mAP40": met["mAP40_official"], "image_AUC": auc(top, pos),
           "image_AUC_normal_vs_opacity": auc(top[keep], pos[keep]),
           "n_normal": int(normal.sum()), "n_positive": int(pos.sum()), "recall_at_thr": prf["recall"],
           "precision_at_thr": prf["precision"], "threshold": thr, "n_images": len(ids), "n_gt": int(len(gt))}
    if cats is not None:  # false positives per image at thr, by RSNA image category
        fp = hp[hp["score"] >= thr].groupby("image_id").size().reindex(ids).fillna(0)
        tpb = pd.Series(0, index=ids, dtype=float)
        for iid, g in hp[hp["score"] >= thr].groupby("image_id"):
            gb = gt[gt["image_id"] == iid]
            if len(gb):
                iou = iou_matrix(g[["x1", "y1", "x2", "y2"]].to_numpy(), gb[["x1", "y1", "x2", "y2"]].to_numpy())
                tpb[iid] = min(int((iou.max(1) >= 0.5).sum()), len(gb))
        fpi = (fp - tpb).clip(lower=0)
        out["fp_per_image_by_category"] = {c: round(float(fpi[cats[cats == c].index].mean()), 3)
                                           for c in sorted(cats.unique())}
        out["images_flagged_by_category"] = {c: round(float((top[np.isin(ids, cats[cats == c].index)] >= thr).mean()), 3)
                                             for c in sorted(cats.unique())}
        if views is not None:  # DICOM ViewPosition (AP = mostly portable/bedside, PA = standing departmental film)
            v = views.reindex(ids)
            # view is confounded with the label (most opacity images are AP, most normal ones PA), so also report the
            # normal-vs-opacity AUC within each view, and the AUC of the view alone as a reference
            va = v.to_numpy()
            out["image_AUC_normal_vs_opacity_within_view"] = {
                w: round(auc(top[keep & (va == w)], pos[keep & (va == w)]), 4) for w in sorted(v.unique())}
            out["image_AUC_normal_vs_opacity_within_view"]["mean"] = round(float(np.mean(
                list(out["image_AUC_normal_vs_opacity_within_view"].values()))), 4)
            out["image_AUC_view_alone"] = round(auc((va == "AP").astype(float)[keep], pos[keep]), 4)
            out["fp_per_image_by_view"] = {w: round(float(fpi[v[v == w].index].mean()), 3) for w in sorted(v.unique())}
            out["fp_per_image_by_view_normal_only"] = {
                w: round(float(fpi[v[(v == w) & (cats.reindex(ids) == "Normal")].index].mean()), 3)
                for w in sorted(v.unique())}
    return out, boot


def views() -> None:
    """Add DICOM ViewPosition (AP/PA) and patient age/sex of the sampled images to sample.csv (headers only)."""
    import pydicom
    sample = pd.read_csv(RSNA / "sample.csv")
    rows = []
    with zipfile.ZipFile(ZIP) as z:
        for pid in sample["image_id"]:
            with z.open(f"stage_2_train_images/{pid}.dcm") as f:
                ds = pydicom.dcmread(f, stop_before_pixels=True)
            rows.append((pid, str(getattr(ds, "ViewPosition", "")), str(getattr(ds, "PatientAge", "")),
                         str(getattr(ds, "PatientSex", ""))))
    meta = pd.DataFrame(rows, columns=["image_id", "view", "age", "sex"])
    sample = sample.drop(columns=[c for c in ("view", "age", "sex") if c in sample]).merge(meta, on="image_id")
    sample.to_csv(RSNA / "sample.csv", index=False)
    print(sample["view"].value_counts().to_string())
    print(pd.crosstab(sample["class"], sample["view"]).to_string())


def paired(boots: dict, points: dict, a: list[str], b: list[str]) -> dict | None:
    """Paired bootstrap difference of mean(models a) - mean(models b) on identical image resamples."""
    if not all(x in boots for x in a + b):
        return None
    d = np.mean([boots[x] for x in a], 0) - np.mean([boots[x] for x in b], 0)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    est = np.mean([points[x] for x in a]) - np.mean([points[x] for x in b])
    return {"a": a, "b": b, "diff": round(float(est), 4),
            "CI95": np.nanpercentile(d, [2.5, 97.5]).round(4).tolist(), "p_two_sided": round(float(min(p, 1.0)), 4)}


def evaluate() -> None:
    cfg = load_config()
    seed_everything(SEED)
    sample = pd.read_csv(RSNA / "sample.csv")
    ids_r = sample["image_id"].tolist()
    cats = sample.set_index("image_id")["class"]
    gt_r = pd.read_csv(RSNA / "gt_sample.csv")
    split = pd.read_csv(resolve(cfg["split"]["out_csv"]))
    ids_v = sorted(split.loc[split["split"] == "test", "image_id"])
    full_v = pd.read_csv(resolve(cfg["yolo"]["root"]) / "gt" / "test_consensus.csv")
    gt_v = harmonise_vinbig_gt(full_v)
    normal_v = ~np.isin(ids_v, full_v["image_id"].unique())          # "No finding": no consensus box of any class
    normal_r = (cats.reindex(ids_r) == "Normal").to_numpy()
    view_r = sample.set_index("image_id")["view"] if "view" in sample else None

    runs = sorted(p.parent.parent.name for p in (ROOT / "runs").glob("*/eval_rsna/predictions.csv")
                  if not p.parent.parent.name.startswith("ens_"))
    res = {"harmonisation": "VinBig classes 4,6,7 -> one opacity class; RSNA Lung Opacity boxes",
           "rsna_sample": {"n_images": len(ids_r), "n_boxes": int(len(gt_r)),
                           "positive_images": int(gt_r["image_id"].nunique()),
                           "categories": sample["class"].value_counts().to_dict(),
                           "mean_grey_p5_p50_p95": np.percentile(sample["mean_grey"], [5, 50, 95]).round(1).tolist(),
                           "sd_grey_p5_p50_p95": np.percentile(sample["sd_grey"], [5, 50, 95]).round(1).tolist()},
           "vinbig_test_harmonised": {"n_images": len(ids_v), "n_boxes": int(len(gt_v)),
                                      "positive_images": int(gt_v["image_id"].nunique())},
           "models": {}, "paired_rsna_mAP50": {}, "paired_vinbig_mAP50": {}}
    if view_r is not None:
        res["rsna_sample"]["views"] = sample["view"].value_counts().to_dict()
        res["rsna_sample"]["views_by_category"] = pd.crosstab(sample["class"], sample["view"]).to_dict()
    boots = {"rsna": {}, "vinbig": {}}
    points = {"rsna": {}, "vinbig": {}}
    todo = [(r, [r]) for r in runs] + [(e, m) for e, m in ENSEMBLES.items() if all(x in runs for x in m)]
    for name, members in todo:
        if len(members) == 1:
            pv = pd.read_csv(ROOT / "runs" / name / "eval_test" / "predictions.csv")
            pr = pd.read_csv(ROOT / "runs" / name / "eval_rsna" / "predictions.csv")
        else:
            pv = fused(members, ids_v, "eval_test/predictions.csv")
            pr = fused(members, ids_r, "eval_rsna/predictions.csv")
        thr_src = ROOT / "runs" / name / "eval_val" / "metrics.json"
        thr = json.loads(thr_src.read_text())["threshold"]
        v, bv = score(gt_v, pv, ids_v, thr, None, normal_v)
        r, br = score(gt_r, pr, ids_r, thr, cats, normal_r, view_r)
        res["models"][name] = {"vinbig_test": v, "rsna": r}
        out = ROOT / "runs" / name / "eval_rsna"
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "bootstrap_rsna_mAP50.npy", br)
        np.save(out / "bootstrap_vinbig_harmonised_mAP50.npy", bv)
        boots["rsna"][name], boots["vinbig"][name] = br, bv
        points["rsna"][name], points["vinbig"][name] = r["mAP50"], v["mAP50"]
        print(f"{name:16s} VinBig mAP50 {v['mAP50']:.3f} AUC {v['image_AUC']:.3f}/{v['image_AUC_normal_vs_opacity']:.3f}"
              f" | RSNA mAP50 {r['mAP50']:.3f} {r['mAP50_CI95']} mAP40 {r['mAP40']:.3f} AUC {r['image_AUC']:.3f}/"
              f"{r['image_AUC_normal_vs_opacity']:.3f} FP/img {r['fp_per_image_by_category']} "
              f"{r.get('fp_per_image_by_view', '')}", flush=True)
    singles = [r for r in runs]
    best = max(singles, key=lambda x: points["rsna"][x])
    wbf = [x for x in ("wbf_s42", "wbf_s43", "wbf_s44") if x in runs]
    raw = [x for x in ("baseline_s42", "baseline_s43", "baseline_s44") if x in runs]
    qa = [x for x in ("wbf_quality_s42", "wbf_quality_s43") if x in runs]
    pairs = {f"ens_all13 vs best single ({best})": (["ens_all13"], [best]),
             "ens_all13 vs WBF (mean of seeds)": (["ens_all13"], wbf),
             "ens_wbf3 vs WBF (mean of seeds)": (["ens_wbf3"], wbf),
             "ens_quality2 vs quality aug. (mean of seeds)": (["ens_quality2"], qa),
             "quality aug. vs WBF (seed means)": (qa, wbf),
             "WBF vs raw (seed means)": (wbf, raw)}
    pairs.update({f"ens_all13 vs {x}": (["ens_all13"], [x]) for x in wbf})
    for key, (a, b) in pairs.items():
        for ds in ("rsna", "vinbig"):
            d = paired(boots[ds], points[ds], a, b)
            if d:
                res[f"paired_{ds}_mAP50"][key] = d
    for key, d in res["paired_rsna_mAP50"].items():
        print(f"RSNA paired {key}: {d['diff']:+.4f} {d['CI95']} p {d['p_two_sided']}")
    (ROOT / "report" / "rsna.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("Saved report/rsna.json")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "prepare":
        prepare()
    elif cmd == "predict":
        predict(sys.argv[2:])
    elif cmd == "views":
        views()
    elif cmd == "evaluate":
        evaluate()
    else:
        sys.exit(__doc__)
