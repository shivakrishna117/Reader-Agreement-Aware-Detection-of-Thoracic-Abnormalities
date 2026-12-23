# CXR Abnormality Detection

**Detecting and localising 14 thoracic abnormalities on chest X-rays when the radiologists disagree.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20%7C%20CUDA%2012.8-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO11m-111F68)
![Dataset](https://img.shields.io/badge/Dataset-VinBigData%20CXR-20BEFF?logo=kaggle&logoColor=white)

Every training image in VinBigData was read by three radiologists, and on the hardest classes only about half of one
reader's boxes are confirmed by another. This project asks whether that disagreement can be put to use. It compares
three ways of building training targets from multiple readers (raw boxes, WBF consensus boxes and agreement-weighted
soft targets), then studies class imbalance, small lesions, image-quality robustness, ensembling and external
validation on RSNA Pneumonia.

📄 **Technical report:** [report/report.pdf](report/report.pdf)

---

## Contents
- [Highlights](#highlights)
- [Results](#results)
- [Method](#method)
- [Installation](#installation)
- [Data](#data)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Inference](#inference)
- [Evaluation protocol](#evaluation-protocol)
- [Repository structure](#repository-structure)
- [Limitations](#limitations)
- [References and acknowledgements](#references-and-acknowledgements)

## Highlights
- **Ensembling gives the largest gain.** Fusing all 13 trained models reaches **0.397 mAP@0.5** on test
  (95% CI 0.374–0.431), +3.7 to +4.4 points over each single WBF model.
- **Consensus targets help slightly.** Training on WBF consensus boxes beats raw reader boxes on all three seeds
  (0.356 vs 0.348 mAP@0.5), but each per-seed confidence interval includes zero.
- **Soft agreement labels do not help.** They lower mAP and clearly worsen calibration (ECE 0.28 vs 0.14), a
  negative result reported in full.
- **Image-quality augmentation prevents collapse.** A standard model drops to 0.005 mAP@0.5 under mild Gaussian noise;
  with blur/noise/JPEG augmentation it keeps 0.326.
- **Rigorous statistics.** Paired image-level bootstrap, repeated seeds and Holm-corrected tests throughout; the test
  split is never used for tuning or model selection.

## Results

Test split (1,500 images), pycocotools mAP, ground truth = WBF consensus of the three readers. Mean ± SD over seeds.

| Model | Seeds | mAP@0.5 | mAP@0.5:0.95 | ECE (score ≥ 0.1) |
|---|:-:|:-:|:-:|:-:|
| Baseline (raw reader boxes) | 3 | 0.348 ± 0.005 | 0.170 | 0.110 |
| WBF consensus targets | 3 | 0.356 ± 0.004 | 0.177 | 0.144 |
| WBF + soft agreement targets | 2 | 0.338 ± 0.003 | 0.171 | 0.276 |
| WBF + repeat-factor sampling | 1 | 0.347 | 0.174 | 0.140 |
| WBF + P2 small-object head (batch 6) | 1 | 0.318 | 0.154 | 0.141 |
| WBF at 640 px | 1 | 0.342 | 0.168 | 0.143 |
| WBF + image-quality augmentation | 2 | 0.338 ± 0.006 | 0.163 | 0.111 |
| **Ensemble, 2 quality-augmented models** (recommended) | – | 0.355 | 0.171 | **0.062** |
| **Ensemble, all 13 models** (best accuracy) | – | **0.397** | **0.204** | 0.091 |

**Robustness (test mAP@0.5):** under Gaussian noise (σ = 10) a single WBF model falls from 0.354 to 0.005, while the
quality-augmented 2-model ensemble keeps 0.331.
**External validation:** on 4,000 RSNA Pneumonia images (opacity classes, no retraining), single models fall on
average from 0.344 to 0.206 mAP@0.5 and the 13-model ensemble reaches 0.257.

<p align="center">
  <img src="report/figures/main_results.png" width="49%" alt="Main results">
  <img src="report/figures/robustness.png" width="49%" alt="Robustness to image-quality degradation">
</p>

## Method

| Component | What it does | Code |
|---|---|---|
| WBF consensus targets | Fuses the three readers' boxes per class (IoU 0.4) into one consensus box with an agreement score | [`src/labels.py`](src/labels.py) |
| Soft agreement targets | Scales each anchor's target score (and box-loss weight) by reader agreement, keeping the overall loss scale | [`src/soft.py`](src/soft.py) |
| Repeat-factor sampling | LVIS-style oversampling of images that contain rare classes | [`src/extensions.py`](src/extensions.py) |
| P2 detection head | Extra stride-4 level for small lesions, with partial COCO weight transfer | [`configs/models/yolo11m-p2.yaml`](configs/models/yolo11m-p2.yaml) |
| Image-quality augmentation | Random blur, Gaussian noise and JPEG compression during training | [`src/extensions.py`](src/extensions.py) |
| Calibrated ensembling | Platt-scales each model on validation, then fuses predictions with WBF | [`scripts/ensemble.py`](scripts/ensemble.py) |

All models share one setup: YOLO11m (COCO-pretrained), 1024 px input, 40 epochs, batch 8, AdamW (lr 1e-3, cosine to
1e-5), identical augmentation.

## Installation

Requires an NVIDIA GPU. Tested on Python 3.11.9, Windows 11 and an RTX 5080 laptop GPU (16 GB).

```bash
git clone https://github.com/shivakrishna117/cxr-abnormality-detection.git
cd cxr-abnormality-detection
python -m venv .venv
source .venv/bin/activate              # Windows: .\.venv\Scripts\Activate.ps1
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # should print True
```

> [!NOTE]
> Do not install `albumentations`: Ultralytics would silently add its own augmentations and change every result
> (see `requirements.txt`).

One 40-epoch run takes about 2.7 h (P2 head about 3.7 h); all 13 training runs took about 36 GPU-hours.

## Data

1. Create a Kaggle API token and save it in `~/.kaggle/` (`kaggle.json` or `access_token`).
2. Accept the rules of the *VinBigData Chest X-ray Abnormalities Detection* competition on Kaggle.
3. Download the data:
   ```bash
   bash scripts/download_data.sh          # Windows: .\scripts\download_data.ps1
   ```
   This fetches the original `train.csv` (per-reader boxes in original pixel coordinates) and a 1024×1024 PNG copy of
   the images ([xhlulu/vinbigdata-chest-xray-resized-png-1024x1024](https://www.kaggle.com/datasets/xhlulu/vinbigdata-chest-xray-resized-png-1024x1024)).
   Boxes are rescaled from the original image sizes.

The PNG copy is used instead of the ~206 GB DICOM set; annotations always come from the original competition file.
Images are not redistributed with this repository.

## Reproducing the experiments

All randomness is seeded (`configs/default.yaml`, plus `--seed` for training).

| Step | Command | Output |
|---|---|---|
| 1. Split (80/10/10, stratified) | `python scripts/make_splits.py` | `outputs/splits/` |
| 2. Dataset audit | `python scripts/run_audit.py` | `outputs/audit/` |
| 3. Build YOLO datasets | `python scripts/prepare_yolo.py --variant raw` and `--variant wbf` | `data/yolo/` |
| 4. Train | `python scripts/train.py --config configs/<cfg>.yaml --seed 42` | `runs/<cfg>_s42/` |
| 5. Evaluate (val, then test) | `python scripts/evaluate.py --run runs/<run> --split val` | `runs/<run>/eval_val/` |
| 6. Compare runs | `python scripts/compare_runs.py .` | console |
| 7. Robustness | `python scripts/robustness.py --run runs/<run> --split test` | `runs/<run>/robustness_test/` |
| 8. Error analysis | `python scripts/analyze.py --run runs/<run> --split test` | `runs/<run>/analysis_test/` |
| 9. Ensemble | `python scripts/ensemble.py --name <name> --runs <run> <run> ... --calibrate` | `runs/<name>/` |
| 10. RSNA validation | `python scripts/rsna_eval.py prepare`, `predict <runs>`, `views`, `evaluate` | `report/rsna.json` |

Add `--resume` to a training command to continue an interrupted run. Evaluate ensembles with
`python scripts/evaluate.py --run runs/<ensemble> --split val --reuse`.

<details>
<summary><b>Experiment configurations</b></summary>

| Config | Change from the baseline |
|---|---|
| `baseline.yaml` | trains on every reader's raw box |
| `wbf.yaml` | WBF consensus boxes (IoU 0.4) |
| `soft.yaml` | WBF + target score × reader agreement |
| `wbf_rfs.yaml` | WBF + repeat-factor sampling (t = 0.1) |
| `wbf_p2.yaml --set batch=6 --name wbf_p2_b6_s42` | WBF + P2 head; batch 6, as batch 8 exceeded 16 GB GPU memory |
| `wbf_quality.yaml` | WBF + blur / noise / JPEG augmentation |
| `wbf.yaml --set imgsz=640 --name wbf640_s42` | WBF at 640 px |
| `soft_rfs.yaml`, `full.yaml` | soft-label variants (not run after soft labels failed) |

Seeds: raw and WBF 42/43/44; soft and quality augmentation 42/43; other variants 42.
</details>

<details>
<summary><b>Report figures and statistics</b></summary>

```bash
python scripts/make_report_figures.py
python scripts/extra_analyses.py       # ground-truth definitions, Platt calibration, image audit
python scripts/duplicate_check.py
python scripts/holm.py                 # paired tests with Holm correction
python scripts/latency.py
```
Then print `report/report.html` to PDF from any Chromium browser (A4, no headers).
</details>

**Checkpoints.** `runs/` is too large for git. `python scripts/package_runs.py` packs every `best.pt`, prediction file
and evaluation output into `release/vinbig_runs.zip` (about 770 MB); unzip it in the repository root to recreate `runs/`.

## Inference

```python
from ultralytics import YOLO

model = YOLO("runs/wbf_s42/weights/best.pt")
results = model.predict("path/to/xray.png", imgsz=1024, conf=0.13, iou=0.6, max_det=100)
results[0].save("prediction.png")
```
`conf=0.13` is the F1-optimal threshold of `wbf_s42` on validation. Checkpoints are plain Ultralytics weights.

**Prediction files** (`runs/<run>/eval_<split>/predictions.csv`) have one row per detection:

| Column | Meaning |
|---|---|
| `image_id` | VinBigData image id |
| `class_id` | 0–13, in the order of `CLASS_NAMES` in `src/data.py` |
| `score` | confidence |
| `x1, y1, x2, y2` | box in pixels of the 1024×1024 PNG (scale by original width/1024 and height/1024 for DICOM coordinates) |

## Evaluation protocol
- **Ground truth:** WBF consensus of the three readers (IoU 0.4), identical for every model, with an agreement column.
- **Post-processing:** class-wise NMS at IoU 0.6, confidence ≥ 0.001, at most 100 detections per image.
- **Metrics:** mAP@0.5 (headline), mAP@0.5:0.95, mAP@0.75, AP small/medium/large (COCO areas at 1024 px), AR100,
  official VinBigData mAP@0.4, per-class AP, precision/recall/F1 and detection ECE.
- **Model selection:** checkpoints and the F1 threshold are chosen on validation only; test labels are never used for
  training, tuning or selection.
- **Uncertainty:** 1,000-sample image-level bootstrap with shared resamples (paired differences), repeated seeds and
  Holm correction across comparisons.

## Repository structure
```
configs/          experiment configs (one YAML per run) and the P2 model definition
src/
  data.py         annotation loading, rescaling, class names, IoU
  audit.py        dataset audit statistics and figures
  labels.py       raw vs WBF target construction with reader agreement
  soft.py         agreement-weighted soft targets (dataset and loss)
  extensions.py   repeat-factor sampling, image-quality augmentation, P2 weight transfer
  evaluation.py   COCO metrics, matching, bootstrap, F1 threshold, D-ECE, localisation reports
scripts/          data preparation, training, evaluation, robustness, ensembling, RSNA validation, report figures
tests/            CPU tests for the custom training code
outputs/          data split and dataset audit
report/           technical report, figures and result summaries
```

Run the tests with `python tests/test_soft.py`, `python tests/test_extensions.py` and `python tests/test_quality_aug.py`.

## Limitations
- VinBigData has no patient IDs, so the split is per image and patient leakage cannot be ruled out.
- Images are resized PNGs rather than original DICOMs.
- Three readers draw about 95% of all boxes, so "reader variation" is mostly variation between those three.
- Rare classes have about 10 test images each, so their per-class confidence intervals are wide.
- RSNA external validation covers only the opacity classes, through a label mapping.
- Runs are seeded but not bit-exact (mixed precision, multi-worker data loading).

> [!WARNING]
> This is a research project. It is not a clinically validated medical device and must not be used for diagnosis.

## References and acknowledgements
- H. Q. Nguyen et al., *VinDr-CXR: An open dataset of chest X-rays with radiologist's annotations*, Scientific Data, 2022
  ([Kaggle competition](https://www.kaggle.com/c/vinbigdata-chest-xray-abnormalities-detection); competition rules apply).
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) and COCO-pretrained `yolo11m.pt` (AGPL-3.0).
- R. Solovyev et al., *Weighted boxes fusion*, Image and Vision Computing, 2021 ([ensemble-boxes](https://github.com/ZFTurbo/Weighted-Boxes-Fusion)).
- A. Gupta et al., *LVIS: A dataset for large vocabulary instance segmentation* (repeat-factor sampling), CVPR 2019.
- F. Küppers et al., *Multivariate confidence calibration for object detection* (D-ECE), CVPR Workshops 2020.
- RSNA Pneumonia Detection Challenge (Kaggle, 2018) for external validation.

The full reference list is in the [technical report](report/report.pdf).
