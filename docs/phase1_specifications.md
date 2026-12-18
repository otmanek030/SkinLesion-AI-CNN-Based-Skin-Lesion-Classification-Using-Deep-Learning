# Phase 1: specifications, dataset comparison and architecture

Status: written 2026-12-18. Selected dataset: PAD-UFES-20. No training has been run yet.

## 1. Project specifications

**Title.** Skin Disease Detection and Classification Using CNN (repo: SkinLesion AI).

**Nature of the work.** An educational research prototype. It is **not a medical device and not a diagnostic tool**. Every output (notebooks, report, app) carries this statement: *"Predictions are experimental, produced by a student research model, and must not be used for medical decisions. Consult a dermatologist for any skin concern."*

**Problem statement.** Given one clinical image of a skin lesion, predict its diagnostic category among a fixed set of classes and return a probability for each class.

**Objectives.**
1. Select and document one public dataset with verified provenance and licence.
2. Build a leakage-safe pipeline: images of the same patient never appear in two splits.
3. Train a custom CNN from scratch (TensorFlow/Keras) as a baseline.
4. Train a MobileNetV2 transfer-learning model (ImageNet weights, frozen then fine-tuned) and compare it with the baseline on the same test set.
5. Report honest metrics, focusing on class imbalance and minority-class recall.
6. Ship a Streamlit app that uses exactly the same preprocessing as training.
7. Deliver report, defence deck, README and requirements.txt.

**In scope.** Single dataset, single image per prediction, image-only models, 224x224 RGB input, 6 classes.
**Out of scope.** Combining datasets, using patient metadata as model input (possible extension), segmentation, clinical validation, deployment to real users.

**Metrics.**
- Primary: **macro F1-score** (every class counts equally, so rare melanoma matters as much as frequent classes).
- Also: accuracy, balanced accuracy, per-class precision/recall/F1, confusion matrix (raw and row-normalised).
- Safety view: recall on malignant classes (MEL, BCC, SCC), reported separately.
- All numbers come from the held-out test set, evaluated once at the end.

**Constraints.** Runs on a laptop CPU or a free Google Colab GPU. Fixed seeds, pinned library ranges.

## 2. Dataset comparison (verified)

Figures come from the linked official sources. **[to verify]** marks items not confirmed from an official source.

| | **PAD-UFES-20** | **HAM10000** | **ISIC Challenge 2019** |
|---|---|---|---|
| Official source | [Mendeley Data, DOI 10.17632/zr7vgbcyr2.1](https://data.mendeley.com/datasets/zr7vgbcyr2/1) | [Harvard Dataverse, DOI 10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T) | [ISIC Challenge data page](https://challenge.isic-archive.com/data/) |
| Paper | Pacheco et al., *Data in Brief* 32:106221, 2020 ([PMC7479321](https://pmc.ncbi.nlm.nih.gov/articles/PMC7479321)) | Tschandl, Rosendahl, Kittler, *Scientific Data* 5:180161, 2018 ([PMC6091241](https://pmc.ncbi.nlm.nih.gov/articles/PMC6091241)) | Composite of BCN20000, HAM10000 and MSK (citations on the data page) |
| Images | 2,298 (PNG) | 10,015 | 25,331 training (JPEG) |
| Patients / lesions | 1,373 patients, 1,641 lesions | Fewer lesions than images; exact count not given in the paper **[to verify]** | Lesion identifier in metadata; counts **[to verify]** |
| Classes | 6: ACK 730, BCC 845, MEL 52, NEV 244, SCC 192, SEK 235 | 7: nv 6,705, mel 1,113, bkl 1,099, bcc 514, akiec 327, vasc 142, df 115 | 8 in training (MEL, NV, BCC, AK, BKL, DF, VASC, SCC); test adds an unknown class |
| Imaging | Smartphone clinical photos, variable size and lighting | Dermoscopic only, cropped to 800x600 px | Dermoscopic |
| Ground truth | 58.4% biopsy-proven (100% for BCC, MEL, SCC) | 53.3% histopathology; rest follow-up, consensus or confocal | Mixed by source |
| Leakage-safe IDs | patient_id, lesion_id, img_id | lesion_id, image_id (no patient id) | lesion identifier |
| Licence | **CC BY 4.0** | **CC BY-NC 4.0** (metadata CC0) | **CC BY-NC** |
| Download size | **[to verify]** | **[to verify]** | **[to verify]** |

**Key differences.**
- *Image type.* Dermoscopic images use a magnifying lens with controlled light; PAD-UFES-20 images are ordinary phone photos, which match what an app user uploads.
- *Leakage control.* Only PAD-UFES-20 has an explicit patient_id (strictest split). HAM10000 allows lesion-level grouping only.
- *Label sets differ* (e.g. SEK separate in PAD-UFES-20, inside bkl in HAM10000), one reason not to merge datasets naively.
- *Size and balance.* HAM10000/ISIC are larger but dominated by nevi (67% in HAM10000). PAD-UFES-20 is small and fits a laptop or Colab.

## 3. Recommendation: PAD-UFES-20

1. Smartphone photos match the Streamlit use case.
2. patient_id enables a true patient-level split.
3. CC BY 4.0 is the most permissive licence of the three.
4. 2,298 images keep training manageable.
5. Single source, single label set, peer-reviewed description.

**Risks handled openly:** severe imbalance (MEL ≈ 2.3%, only a handful of test images, so MEL metrics are noisy); partial biopsy confirmation for ACK, NEV, SEK; variable image quality; small data (favours transfer learning, to be tested, not assumed).

**Fallback:** HAM10000 with a lesion_id-grouped split, stating the dermoscopic vs phone-photo mismatch as a limitation.

## 4. Architecture

```
SkinLesion-AI/
├── dataset/
│   ├── raw/            # PAD-UFES-20 as downloaded (git-ignored)
│   ├── processed/      # 224x224 PNGs (git-ignored)
│   ├── splits/         # train/val/test CSVs + summaries (committed)
│   └── README.md       # dataset documentation and download steps
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_custom_cnn.ipynb
│   └── 04_transfer_learning.ipynb
├── src/
│   ├── config.py        # paths, seed, classes, hyperparameters
│   ├── preprocessing.py # load/verify, resize, patient-level split, tf.data, augmentation
│   ├── model.py         # build_custom_cnn(), build_mobilenetv2()
│   ├── train.py         # training CLI (class weights, early stopping, checkpoints)
│   ├── evaluate.py      # test metrics, confusion matrices, comparison
│   └── inference.py     # input validation + Predictor used by the app
├── models/              # custom_cnn.keras, mobilenetv2.keras, class_labels.json
├── app/app.py           # Streamlit interface
├── reports/figures/, reports/metrics/
├── docs/phase1_specifications.md
├── tests/test_pipeline.py  # synthetic-data smoke test
├── requirements.txt
└── README.md
```

**Flow.** raw data → `preprocessing verify` (counts vs paper) → resize/pad to 224x224 → patient-level StratifiedGroupKFold split (~70/15/15) → tf.data with augmentation on train only → `train.py` (class weights, EarlyStopping, best checkpoint) → `evaluate.py` once on test → `inference.py` reuses `load_and_resize` → `app.py`.

**Consistency guarantee.** Pixel normalisation is a `Rescaling` layer inside each saved model ([0,1] custom CNN, [-1,1] MobileNetV2), and both training images and app uploads go through the same `load_and_resize` function. A test checks that app-path and evaluation-path probabilities match.

## 5. Phase plan

| Phase | Content |
|---|---|
| 1 | Specs, dataset comparison and selection, architecture (this document) |
| 2 | Download, verify counts, EDA, preprocessing, patient-level split |
| 3 | Custom CNN training and evaluation |
| 4 | MobileNetV2 and comparison |
| 5 | Streamlit app with the best model |
| 6 | Report, defence deck, README finalisation |
