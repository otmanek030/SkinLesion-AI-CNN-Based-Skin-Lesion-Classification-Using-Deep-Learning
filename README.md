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
│   ├── 04_transfer_learning.ipynb
│   └── 05_colab_training.ipynb   # whole pipeline on a Colab GPU
├── src/
│   ├── config.py            # paths, classes, seed, hyperparameters
│   ├── download.py          # PAD-UFES-20 download from Mendeley (SHA-256 checked)
│   ├── preprocessing.py     # verification, resizing, patient-level split, tf.data, augmentation
│   ├── model.py             # custom CNN and MobileNetV2 builders
│   ├── train.py             # training script (photo-only baselines)
│   ├── metadata.py          # patient information as model input
│   ├── milk10k.py           # extra clinical photos, pretraining only
│   ├── train_fusion.py      # photo + patient information models
│   ├── evaluate.py          # test metrics, confusion matrices, model comparison
│   └── inference.py         # upload validation + Predictor (used by the app)
├── models/                  # custom_cnn.keras, mobilenetv2.keras, class_labels.json
├── app/app.py               # Streamlit interface
├── reports/figures/  reports/metrics/
├── docs/phase1_specifications.md  docs/improving_accuracy.md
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

**1. Get the data.** `python -m src.download` fetches PAD-UFES-20 from Mendeley Data into `dataset/raw/` (about 3.6 GB, hashes checked), or download it by hand (see [`dataset/README.md`](dataset/README.md)). Short on disk? Use the Colab notebook below instead.

**2. Verify, preprocess and split.**

```bash
python -m src.preprocessing all
```

Compares your files with the published counts, writes 224x224 images to `dataset/processed/`, and writes a patient-level split to `dataset/splits/`.

**3. Train.**

```bash
python -m src.train --model custom_cnn
python -m src.train --model mobilenetv2

# improved models: photo + patient information (best results)
python -m src.train_fusion --backbone mobilenetv2
python -m src.train_fusion --backbone efficientnetb0
python -m src.train_fusion --ensemble
```

**4. Evaluate on the test set and compare.**

```bash
python -m src.evaluate --model custom_cnn
python -m src.evaluate --model mobilenetv2
python -m src.evaluate --model fusion_ensemble
python -m src.evaluate --compare
```

Metrics go to `reports/metrics/`, figures to `reports/figures/`.

**5. Run the web app.**

```bash
streamlit run app/app.py
```

Single image from the command line: `python -m src.inference path/to/image.jpg --model mobilenetv2`.

**Notebooks.** The four notebooks walk through the same steps with explanations and plots: `jupyter notebook notebooks/`.

### Training on Google Colab (recommended if the dataset does not fit on your machine)

The dataset is about 3.6 GB to download, so training can run entirely on a free Colab GPU and only the trained models (a few tens of MB) come back to the laptop.

1. Open [`notebooks/05_colab_training.ipynb`](notebooks/05_colab_training.ipynb) in Colab: *File > Open notebook > GitHub*, paste this repository's URL and pick the notebook (or use the badge at the top of the notebook). `REPO_BRANCH` in the first code cell is `main`.
2. *Runtime > Change runtime type > T4 GPU*, then *Runtime > Run all*.
3. The notebook downloads PAD-UFES-20 from Mendeley Data (SHA-256 checked), verifies the counts against the paper, loads the committed patient-level split, trains the baselines and the improved models, evaluates all of them on the test set and checks that the app's inference gives the same probabilities as the evaluation.
4. At the end your browser downloads `skinlesion_trained_models.zip`. Extract it **at the project root** on the laptop: it fills `models/` (the `.keras` files, `class_labels.json`, `training_environment.json`), `reports/metrics/`, `reports/figures/` and `dataset/splits/`.
5. Run the app as usual (`streamlit run app/app.py`, or the Docker command). Commit `dataset/splits/` so everyone uses the same split.

**Google Drive cache (on by default).** The first run asks for access to your Google Drive, downloads the dataset once, and saves the 224x224 images and `metadata.csv` to `MyDrive/SkinLesionAI/pad_ufes20_processed_224.zip` (about 0.3 GB). Every later session restores that file in seconds and skips the 3.6 GB download; verification is still recomputed each run, and the committed patient-level split is reused. The results zip is copied to the same folder. If Drive access is refused, the notebook simply downloads from Mendeley. Set `USE_DRIVE = False` to never use Drive, or delete the cache file to force a fresh download.

Other option: `QUICK_TEST = True` trains 2 epochs per stage only, to check that everything works (those models are not results).

The download step is also available on its own: `python -m src.download` (`--list` shows the files and sizes first).

The other notebooks (01 to 04) also run on Colab: their first cell clones the repository.

## Methodology in brief

- **Preprocessing:** EXIF rotation fix, RGB, pad to square (no distortion), resize to 224x224. The same function (`src.preprocessing.load_and_resize`) is used for training and in the app.
- **Normalisation inside the model:** `Rescaling` layers ([0,1] for the custom CNN, [-1,1] for MobileNetV2) are saved in the `.keras` file, so inference can't use the wrong scaling.
- **Leakage-safe split:** `StratifiedGroupKFold` grouped by `patient_id`, about 70/15/15; no patient or lesion appears in two splits (checked automatically).
- **Imbalance:** softened class weights (square root of inverse class frequency), macro F1 as the main metric, per-class recall reported, with malignant classes (BCC, MEL, SCC) shown separately.
- **Augmentation (training only):** flips, rotation, zoom, translation, brightness, contrast. No hue changes.
- **Regularisation:** batch normalisation, dropout, L2, early stopping with best-weight restore, learning-rate reduction.
- **Transfer learning:** MobileNetV2 (ImageNet) with a frozen base for the head, then fine-tuning of the top layers at a 10x lower learning rate.
- **Model selection:** early stopping, checkpointing and learning-rate reduction follow validation macro F1, not validation loss (with class weights, the unweighted validation loss rises early even while the model improves on the rare classes).

## Results

Test set of 358 images, no patient shared with training:

| Model | Accuracy | Macro F1 | MEL recall | SCC recall |
|---|---|---|---|---|
| Custom CNN, photo only (Colab, 22 Dec 2026) | 0.534 | 0.385 | 1/7 | 0/35 |
| MobileNetV2, photo only (Colab, 22 Dec 2026) | 0.665 | 0.583 | 3/7 | 9/35 |
| **Ensemble, photo + patient information** (30 Dec 2026) | **0.793** | **0.690** | 3/7 | 13/35 |
| Same ensemble, photo only | 0.735 | 0.640 | 3/7 | 12/35 |

The 95% interval of the best accuracy is 74% to 84%. Melanoma and SCC recall remain low, so the model must not be used to rule out cancer. Details, ablations and a data leak found in the metadata: [`docs/improving_accuracy.md`](docs/improving_accuracy.md).

## Project status

| Phase | Content | Status |
|---|---|---|
| 1 | Specifications, dataset comparison, architecture | Done |
| 2 | Download, verification, EDA, preprocessing, split | Done |
| 3 | Custom CNN | Trained |
| 4 | MobileNetV2 and comparison | Trained, then improved with patient information and extra data |
| 5 | Streamlit app | Done |
| 6 | Academic report and defence presentation | After results |

## Limitations

Small dataset with strong class imbalance (melanoma is about 2% of images), labels for ACK, NEV and SEK are mostly not biopsy-confirmed, variable smartphone image quality, and a single data source. Results will not generalise to clinical practice.

## Citation

Pacheco, A. G. C., et al. (2020). PAD-UFES-20: A skin lesion dataset composed of patient data and clinical images collected from smartphones. *Data in Brief*, 32, 106221. https://doi.org/10.1016/j.dib.2020.106221
