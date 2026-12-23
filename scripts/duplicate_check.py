"""Near-duplicate image check across splits (proxy for patient leakage; VinBigData has no patient IDs).

Each image is reduced to a 32x32 grey thumbnail, standardised (zero mean, unit norm), and compared with every other
image by Pearson correlation. Pairs with r >= 0.99 are flagged, and the top-scoring cross-split pairs are saved for
visual inspection. A coarse 64-bit perceptual hash was tried first and is useless here: chest radiographs are so
similar at 8x8 that it matched 143k pairs.

Usage: python scripts/duplicate_check.py   -> report/near_duplicates.csv, updates report/extra_analyses.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd

from src.data import ROOT, load_config, resolve

cfg = load_config()
split = pd.read_csv(resolve(cfg["split"]["out_csv"]))
img_dir = resolve(cfg["data"]["image_dir"])
cache = ROOT / "data" / "thumbs32.npy"
ids = split["image_id"].tolist()
if cache.exists():
    T = np.load(cache)
else:
    T = np.stack([cv2.resize(cv2.imread(str(img_dir / f"{i}.png"), cv2.IMREAD_REDUCED_GRAYSCALE_8), (32, 32),
                             interpolation=cv2.INTER_AREA) for i in ids]).astype(np.float32)
    np.save(cache, T)
X = T.reshape(len(T), -1)
X = X - X.mean(1, keepdims=True)
X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
sp = split["split"].to_numpy()

THR = 0.99
pairs = []
for a in range(0, len(X), 1000):
    S = X[a:a + 1000] @ X.T
    for i, j in zip(*np.where(S >= THR)):
        gi = a + i
        if j > gi:
            pairs.append((ids[gi], ids[j], float(S[i, j]), sp[gi], sp[j]))
dup = pd.DataFrame(pairs, columns=["a", "b", "corr", "split_a", "split_b"]).sort_values("corr", ascending=False)
cross = dup[dup["split_a"] != dup["split_b"]]
dup.to_csv(ROOT / "report" / "near_duplicates.csv", index=False)
res = {"method": "Pearson r of 32x32 thumbnails", "threshold": THR, "pairs": int(len(dup)),
       "cross_split_pairs": int(len(cross)),
       "cross_split_involving_test": int(((cross["split_a"] == "test") | (cross["split_b"] == "test")).sum()),
       "images_involved": int(len(set(dup["a"]) | set(dup["b"]))),
       "top_cross_split": cross.head(10).round(4).to_dict("records")}
p = ROOT / "report" / "extra_analyses.json"
ex = json.loads(p.read_text(encoding="utf-8"))
ex["near_duplicates"] = res
p.write_text(json.dumps(ex, indent=1), encoding="utf-8")
print({k: v for k, v in res.items() if k != "top_cross_split"})
print(cross.head(10).to_string(index=False))

# side-by-side figure of the 6 most similar cross-split pairs, for visual confirmation
if len(cross):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    top = cross.head(6)
    fig, axes = plt.subplots(len(top), 2, figsize=(5, 2.4 * len(top)))
    axes = np.atleast_2d(axes)
    for k, r in enumerate(top.itertuples()):
        for c, (iid, s) in enumerate([(r.a, r.split_a), (r.b, r.split_b)]):
            axes[k, c].imshow(cv2.imread(str(img_dir / f"{iid}.png"), cv2.IMREAD_REDUCED_GRAYSCALE_4), cmap="gray")
            axes[k, c].set_title(f"{s}: {iid[:10]}  r={r.corr:.4f}", fontsize=7)
            axes[k, c].axis("off")
    fig.tight_layout()
    fig.savefig(ROOT / "report" / "figures" / "near_duplicates.png", dpi=130)
