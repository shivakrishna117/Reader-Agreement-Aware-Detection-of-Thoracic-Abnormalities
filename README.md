# CXR Abnormality Detection

Reader-agreement-aware detection of thoracic abnormalities on chest X-rays (VinBigData).

A YOLO11m detector for 14 chest X-ray abnormalities, a study of how to train when three
radiologists disagree (raw boxes vs WBF consensus vs agreement-weighted soft targets), class-balanced sampling, a P2
small-object head, image-quality augmentation, and a robustness / error analysis.
Technical report: [report/report.pdf](report/report.pdf).

## 1. Setup (Windows or Linux, NVIDIA GPU)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1                       # Linux: source .venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt                    # exact versions used for every reported number
python -c "import torch; print(torch.cuda.is_available())"   # must print True
```
Tested on Python 3.11.9, Windows 11, RTX 5080 laptop GPU (16 GB). One 40-epoch run at 1024 px takes ~2.7 h
(P2 head at batch 6 ~3.7 h); the thirteen training runs together took about 36 GPU-hours. Do not install `albumentations` (see the note in `requirements.txt`).

## 2. Data
1. Create a Kaggle API token and save it to `%USERPROFILE%\.kaggle\` (`kaggle.json` or the newer `access_token`).
2. Accept the rules of the *VinBigData Chest X-ray Abnormalities Detection* competition on Kaggle.
3. `.\scripts\download_data.ps1` (Windows) or `bash scripts/download_data.sh` (Linux/macOS) fetches the original `train.csv` (per-reader boxes in original pixel coordinates)
   and a community 1024×1024 PNG copy of the training images (`xhlulu/vinbigdata-chest-xray-resized-png-1024x1024`,
   with `train_meta.csv` holding the original sizes). Boxes are rescaled to 1024 px from the original sizes.
   Images are not redistributed with this repository.

Why PNG and not DICOM: the DICOM set is ~206 GB; the PNG copy is a straight resize of the same images, and all
annotations come from the original competition file.

## 3. Reproducing everything (in order)
All randomness is seeded (`configs/default.yaml: seed 42`; training seed via `--seed`).

| Step | Command | Output |
|---|---|---|
| Split (80/10/10, stratified by rarest class) | `python scripts/make_splits.py` | `outputs/splits/split.csv` |
| Dataset audit | `python scripts/run_audit.py` | `outputs/audit/` (figures, tables, 36 visualisations) |
| YOLO datasets | `python scripts/prepare_yolo.py --variant raw` then `--variant wbf` | `data/yolo/{raw,wbf,gt}` |
| Train | `python scripts/train.py --config configs/<cfg>.yaml --seed 42` | `runs/<cfg>_s42/` |
| Resume an interrupted run | same command + `--resume` | |
| Evaluate (val first, then test) | `python scripts/evaluate.py --run runs/<run> --split val` and `--split test` | `runs/<run>/eval_<split>/` |
| Compare runs (paired bootstrap, mean ± sd over seeds) | `python scripts/compare_runs.py .` | console |
| Robustness to image quality | `python scripts/robustness.py --run runs/<run> --split test` | `runs/<run>/robustness_test/` |
| Error analysis + GT-vs-prediction figures | `python scripts/analyze.py --run runs/<run> --split test` | `runs/<run>/analysis_test/` |
| CPU unit tests | `python tests/test_soft.py`, `tests/test_extensions.py`, `tests/test_quality_aug.py` | |

### Configurations (all: YOLO11m COCO-pretrained, 1024 px, 40 epochs, batch 8, AdamW 1e-3 cosine, same augmentation, except where stated)
| Config | Training targets / change | Purpose |
|---|---|---|
| `baseline.yaml` | every reader's raw box | baseline |
| `wbf.yaml` | WBF consensus boxes (IoU 0.4) | label fusion |
| `soft.yaml` | WBF + target score × reader agreement (1/3, 2/3, 1) | H1: soft multi-reader targets |
| `wbf_rfs.yaml` | WBF + repeat-factor sampling (t = 0.1) | class imbalance |
| `wbf_p2.yaml --set batch=6 --name wbf_p2_b6_s42` | WBF + extra stride-4 (P2) detection level; **batch 6** (batch 8 needed 15.9 of 16 GB GPU memory and crashed the machine) | H3: small lesions |
| `wbf_quality.yaml` | WBF + blur / noise / JPEG augmentation | augmentation setting 2, robustness |
| `wbf.yaml --set imgsz=640 --name wbf640_s42` | WBF at 640 px | input-resolution setting 2 |
| `soft_rfs.yaml`, `full.yaml` | soft-label variants of the chain (not run; soft labels were dropped after H1 failed) | |

## 4. Evaluation protocol
- Ground truth for val/test = WBF consensus of the three readers (IoU 0.4), identical for every model
  (`data/yolo/gt/{val,test}_consensus.csv`, with an `agreement` column).
- Post-processing for every model: class-wise NMS IoU 0.6, confidence ≥ 0.001, at most 100 detections per image.
- Metrics: pycocotools mAP@0.5 (headline), mAP@0.5:0.95, mAP@0.75, AP small/medium/large (COCO areas at 1024 px:
  < 32², 32²–96², > 96²), AR100, official VinBigData mAP@0.4, per-class AP, P/R/F1, D-ECE calibration.
- Model selection: `best.pt` by Ultralytics' validation fitness (mAP-based) on **val**; the P/R/F1 confidence threshold maximises F1
  on **val** and is reused unchanged on test. Test labels are never used for training, tuning or selection.
- Uncertainty: 1,000-sample image-level bootstrap (same resamples for every model → paired differences) plus
  repeated seeds (42, 43, 44 for raw and WBF; 42, 43 for soft and quality augmentation; 42 for the other variants).

## 5. Prediction files
`runs/<run>/eval_<split>/predictions.csv`, one row per detection:

| column | meaning |
|---|---|
| `image_id` | VinBigData image id |
| `class_id` | 0–13 (order in `src/data.py: CLASS_NAMES`) |
| `score` | confidence |
| `x1, y1, x2, y2` | box in pixels of the 1024×1024 PNG (multiply by original width/1024 and height/1024 for DICOM coordinates) |

## 6. Inference on new images
```python
from ultralytics import YOLO
model = YOLO("runs/wbf_s42/weights/best.pt")
res = model.predict("path/to/xray.png", imgsz=1024, conf=0.13, iou=0.6, max_det=100)  # 0.13 = val F1 threshold of wbf_s42
res[0].save("prediction.png")
```
Checkpoints: `runs/<run>/weights/best.pt` (plain Ultralytics weights; the soft-label loss is not stored in them).

## 7. Repository layout
```
configs/            default.yaml (paths, seed, split) + one YAML per experiment; models/yolo11m-p2.yaml
src/data.py         annotation loading, rescaling, class names, IoU
src/audit.py        dataset audit statistics and figures
src/labels.py       raw vs WBF target construction (+ reader agreement)
src/soft.py         agreement-weighted soft targets (dataset + loss)
src/extensions.py   repeat-factor sampling, image-quality augmentation, P2 partial weight transfer
src/evaluation.py   COCO metrics, matching, bootstrap, F1 threshold, D-ECE, localisation / agreement reports
scripts/            make_splits, run_audit, prepare_yolo, train, evaluate, compare_runs, robustness, analyze,
                    ensemble, rsna_eval, report figures and statistics
tests/              CPU tests for the custom training code
outputs/            split and audit outputs          runs/  checkpoints, curves, evaluations (git-ignored)
```

## 8. Report and results
- Technical report: [report/report.pdf](report/report.pdf) (source `report/report.html`).
- Regenerate the report's figures and numbers: `python scripts/make_report_figures.py`, `python scripts/extra_analyses.py`
  (ground-truth definitions, Platt calibration, image audit), `python scripts/duplicate_check.py`,
  `python scripts/holm.py` (paired tests, one Holm family of 15 including ensembles), `python scripts/latency.py`;
  then print the HTML to PDF (any Chromium browser, A4, no headers).
- **Recommended system:** `runs/ens_quality2`, the fusion of `wbf_quality_s42` and `wbf_quality_s43` (WBF targets +
  image-quality augmentation, each Platt-calibrated on validation; coefficients in `report/extra_analyses.json`):
  clean test mAP@0.5 0.355 (same as a single WBF model), 0.331 under strong noise where a single WBF model gets 0.005.
  Rebuild: `python scripts/ensemble.py --name ens_quality2 --runs wbf_quality_s42 wbf_quality_s43 --calibrate --robustness`.
- **Best clean accuracy:** `runs/ens_all13` (all 13 trained models fused, test mAP@0.5 0.397, +3.7 to +4.4 points over each
  single WBF model) at ~13× the inference cost. Ensembles reuse saved predictions; evaluate them with
  `python scripts/evaluate.py --run runs/<ensemble> --split val --reuse` (then `--split test --reuse`).
- Seeds: raw and WBF 42/43/44, soft and quality augmentation 42/43, other variants 42.
- **External validation (RSNA Pneumonia):** accept the competition rules on Kaggle, `pydicom` (pinned in `requirements.txt`), download
  `rsna-pneumonia-detection-challenge.zip` into `data/rsna/` (plus `stage_2_train_labels.csv` and
  `stage_2_detailed_class_info.csv`), then `python scripts/rsna_eval.py prepare` (seeded 4,000-image sample),
  `python scripts/rsna_eval.py predict <run> ...`, `python scripts/rsna_eval.py views` (DICOM AP/PA view tag) and
  `python scripts/rsna_eval.py evaluate` → `report/rsna.json` (incl. normal-vs-opacity AUC, paired bootstrap differences;
  bootstrap arrays in `runs/<run>/eval_rsna/`).
- Two runs were paused and resumed once (`baseline_s42` at epoch 21, `soft_s43` at epoch 20). Runs are seeded but
  not bit-exact (mixed precision, multi-worker loading).
- **Checkpoints and predictions:** `runs/` is too large for git, so `python scripts/package_runs.py` builds
  `release/vinbig_runs.zip` (770 MB: every `best.pt`, all val/test `predictions.csv` and evaluation outputs, robustness
  and analysis results; see `release/MANIFEST.txt`). Unzip it in the repository root to recreate `runs/`, then run the
  inference snippet above or any evaluation with `--reuse`. Without it, retrain with the commands above (~1.8–2.7 h per
  model).

## 9. References and licences
VinDr-CXR / VinBigData (Nguyen et al., Scientific Data 2022; Kaggle competition 2021, competition rules apply, images
not redistributed); 1024 px PNG copy by xhlulu (Kaggle); Ultralytics YOLO11 and COCO-pretrained `yolo11m.pt` (AGPL-3.0);
ensemble-boxes WBF (Solovyev et al., 2021); LVIS repeat-factor sampling (Gupta et al., CVPR 2019); detection ECE
(Küppers et al., CVPRW 2020); pycocotools (COCO, Lin et al., 2014). Full list in the report.

## 10. Limitations
No patient IDs in VinBigData, so the split is per image and patient leakage cannot be excluded; PNG resize instead of
DICOM; three readers (R8, R9, R10) draw ~95% of all boxes, so "reader variation" is mostly variation between them;
rare classes have ~10 test images (wide CIs); training and model selection use one dataset; external validation (RSNA) covers only the
opacity classes through a label mapping. This is a research project, not a clinically validated device.
