# Download VinBigData annotations + resized 1024 px PNGs (~5 GB, not the 206 GB DICOMs).
# Prerequisites:
#   1. Kaggle API token at %USERPROFILE%\.kaggle\kaggle.json
#   2. Competition rules accepted on the VinBigData competition page
#   3. pip install six   (missing dependency of the kaggle CLI)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$kaggle = Join-Path $root ".venv\Scripts\kaggle.exe"

$hasToken = (Test-Path "$env:USERPROFILE\.kaggle\access_token") -or (Test-Path "$env:USERPROFILE\.kaggle\kaggle.json") -or $env:KAGGLE_API_TOKEN
if (-not $hasToken) {
    throw "No Kaggle token. Create one in Kaggle Settings > API and save it to $env:USERPROFILE\.kaggle\access_token"
}

# 1. Original per-reader annotations (small)
$ann = Join-Path $root "data\vinbigdata"
New-Item -ItemType Directory -Force $ann | Out-Null
& $kaggle competitions download -c vinbigdata-chest-xray-abnormalities-detection -f train.csv -p $ann
Get-ChildItem $ann -Filter *.zip | ForEach-Object { Expand-Archive $_.FullName -DestinationPath $ann -Force; Remove-Item $_.FullName }

# 2. Resized PNGs + original image sizes (train_meta.csv)
$png = Join-Path $root "data\vinbigdata_png"
New-Item -ItemType Directory -Force $png | Out-Null
& $kaggle datasets download -d xhlulu/vinbigdata-chest-xray-resized-png-1024x1024 -p $png --unzip

Write-Host "Done. Check that data\vinbigdata\train.csv, data\vinbigdata_png\train\ and train_meta.csv exist."
