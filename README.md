# SkinLesion AI: CNN-Based Skin Lesion Classification Using Deep Learning

Academic mini-project: classify clinical smartphone photos of skin lesions into six diagnostic categories with a **custom CNN** and **MobileNetV2 transfer learning** (TensorFlow/Keras), and demonstrate the best model in a **Streamlit** app.

> ⚠️ **Educational research prototype, not a medical device.** Predictions are experimental and must not be used for medical decisions. Anyone concerned about a skin lesion should see a dermatologist.

## Dataset

**PAD-UFES-20** (Pacheco et al., *Data in Brief* 32:106221, 2020), 2,298 smartphone images from 1,373 patients in six classes: actinic keratosis (ACK), basal cell carcinoma (BCC), melanoma (MEL), melanocytic nevus (NEV), squamous cell carcinoma (SCC) and seborrheic keratosis (SEK). Licence CC BY 4.0. Download: https://data.mendeley.com/datasets/zr7vgbcyr2/1

Why this dataset, and how it compares with HAM10000 and ISIC: [`docs/phase1_specifications.md`](docs/phase1_specifications.md). Download and folder details: [`dataset/README.md`](dataset/README.md).

## Project structure

```
├── dataset/
│   ├── raw/                 # PAD-UFES-20 as downloaded (not in git)
│   ├── processed/           # 224x224 images (not in git)
│   ├── splits/              # patient-level train/val/test CSVs
│   └── README.md
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_custom_cnn.ipynb
│   └── 04_transfer_learning.ipynb
├── src/
│   ├── config.py            # paths, classes, seed, hyperparameters
│   ├── preprocessing.py     # verification, resizing, patient-level split, tf.data, augmentation
│   ├── model.py             # custom CNN and MobileNetV2 builders
│   ├── train.py             # training script
│   ├── evaluate.py          # test metrics, confusion matrices, model comparison
│   └── inference.py         # upload validation + Predictor (used by the app)
├── models/                  # custom_cnn.keras, mobilenetv2.keras, class_labels.json
├── app/app.py               # Streamlit interface
├── reports/figures/  reports/metrics/
├── docs/phase1_specifications.md
├── tests/test_pipeline.py   # end-to-end smoke test on synthetic images
├── requirements.txt
└── README.md
```

## Installation

Python 3.10 to 3.12 is recommended (3.13 works with TensorFlow 2.20).

```bash
git clone https://github.com/otmanek030/SkinLesion-AI-CNN-Based-Skin-Lesion-Classification-Using-Deep-Learning.git
cd SkinLesion-AI-CNN-Based-Skin-Lesion-Classification-Using-Deep-Learning

python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

Check the installation (runs the whole pipeline on tiny synthetic images, about 1 minute on CPU):

```bash
pytest -q
```

## Running the project

All commands run from the project root.

**1. Get the data.** Download PAD-UFES-20 from Mendeley Data and extract everything into `dataset/raw/` (see [`dataset/README.md`](dataset/README.md)).

**2. Verify, preprocess and split.**

```bash
python -m src.preprocessing all
```

Compares your files with the published counts, writes 224x224 images to `dataset/processed/`, and writes a patient-level split to `dataset/splits/`.

**3. Train.**

```bash
python -m src.train --model custom_cnn
python -m src.train --model mobilenetv2
```

**4. Evaluate on the test set and compare.**

```bash
python -m src.evaluate --model custom_cnn
python -m src.evaluate --model mobilenetv2
python -m src.evaluate --compare
```

Metrics go to `reports/metrics/`, figures to `reports/figures/`.

**5. Run the web app.**

```bash
streamlit run app/app.py
```

Single image from the command line: `python -m src.inference path/to/image.jpg --model mobilenetv2`.

**Notebooks.** The four notebooks walk through the same steps with explanations and plots: `jupyter notebook notebooks/`.

### Google Colab

Open a notebook from GitHub in Colab, set *Runtime > Change runtime type > GPU*, and run the first setup cell: it clones the repo and installs the requirements. Put the extracted dataset in your Google Drive and set `DRIVE_DATA` in the data cell.

## Methodology in brief

- **Preprocessing:** EXIF rotation fix, RGB, pad to square (no distortion), resize to 224x224. The same function (`src.preprocessing.load_and_resize`) is used for training and in the app.
- **Normalisation inside the model:** `Rescaling` layers ([0,1] for the custom CNN, [-1,1] for MobileNetV2) are saved in the `.keras` file, so inference can't use the wrong scaling.
- **Leakage-safe split:** `StratifiedGroupKFold` grouped by `patient_id`, about 70/15/15; no patient or lesion appears in two splits (checked automatically).
- **Imbalance:** balanced class weights, macro F1 as the main metric, per-class recall reported, with malignant classes (BCC, MEL, SCC) shown separately.
- **Augmentation (training only):** flips, rotation, zoom, translation, brightness, contrast. No hue changes.
- **Regularisation:** batch normalisation, dropout, L2, early stopping with best-weight restore, learning-rate reduction.
- **Transfer learning:** MobileNetV2 (ImageNet) with a frozen base for the head, then fine-tuning of the top layers at a 100x lower learning rate.

## Results

No results yet: models have not been trained on the real dataset. This section will be filled with the numbers produced by `src/evaluate.py`, never typed by hand.

## Project status

| Phase | Content | Status |
|---|---|---|
| 1 | Specifications, dataset comparison, architecture | Done |
| 2 | Download, verification, EDA, preprocessing, split | Code ready, data to download |
| 3 | Custom CNN | Code ready, to train |
| 4 | MobileNetV2 and comparison | Code ready, to train |
| 5 | Streamlit app | Code ready, needs a trained model |
| 6 | Academic report and defence presentation | After results |

## Limitations

Small dataset with strong class imbalance (melanoma is about 2% of images), labels for ACK, NEV and SEK are mostly not biopsy-confirmed, variable smartphone image quality, and a single data source. Results will not generalise to clinical practice.

## Citation

Pacheco, A. G. C., et al. (2020). PAD-UFES-20: A skin lesion dataset composed of patient data and clinical images collected from smartphones. *Data in Brief*, 32, 106221. https://doi.org/10.1016/j.dib.2020.106221
