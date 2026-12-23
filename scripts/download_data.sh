#!/usr/bin/env bash
# Linux / macOS equivalent of scripts/download_data.ps1: VinBigData annotations + resized 1024 px PNGs
# (~5 GB, not the 206 GB DICOMs).
# Prerequisites:
#   1. Kaggle API token at ~/.kaggle/kaggle.json (or ~/.kaggle/access_token, or $KAGGLE_API_TOKEN)
#   2. Competition rules accepted on the VinBigData competition page
#   3. The project virtualenv with requirements.txt installed (provides the kaggle CLI)
# Usage (repo root): bash scripts/download_data.sh
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
kaggle="$root/.venv/bin/kaggle"
[ -x "$kaggle" ] || kaggle="kaggle"

if [ ! -f "$HOME/.kaggle/kaggle.json" ] && [ ! -f "$HOME/.kaggle/access_token" ] && [ -z "${KAGGLE_API_TOKEN:-}" ]; then
    echo "No Kaggle token. Create one in Kaggle Settings > API and save it to ~/.kaggle/kaggle.json" >&2
    exit 1
fi

# 1. Original per-reader annotations (small)
ann="$root/data/vinbigdata"
mkdir -p "$ann"
"$kaggle" competitions download -c vinbigdata-chest-xray-abnormalities-detection -f train.csv -p "$ann"
for z in "$ann"/*.zip; do
    [ -e "$z" ] || continue
    unzip -o -q "$z" -d "$ann" && rm "$z"
done

# 2. Resized PNGs + original image sizes (train_meta.csv)
png="$root/data/vinbigdata_png"
mkdir -p "$png"
"$kaggle" datasets download -d xhlulu/vinbigdata-chest-xray-resized-png-1024x1024 -p "$png" --unzip

echo "Done. Check that data/vinbigdata/train.csv, data/vinbigdata_png/train/ and train_meta.csv exist."
