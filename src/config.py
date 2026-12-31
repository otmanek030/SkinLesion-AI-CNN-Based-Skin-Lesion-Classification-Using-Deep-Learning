"""Central configuration for the SkinLesion AI project.

Every path, hyperparameter and constant shared between training, evaluation
and the Streamlit app lives here, so that the pipeline stays consistent and
reproducible. Change values here rather than hard-coding them elsewhere.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Paths (resolved from this file, so scripts work from any working directory,
# on a laptop or in Google Colab)
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_DIR = DATASET_DIR / "raw"              # PAD-UFES-20 exactly as downloaded
PROCESSED_DIR = DATASET_DIR / "processed"  # resized 224x224 PNG images
SPLITS_DIR = DATASET_DIR / "splits"        # train.csv / val.csv / test.csv

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"

LABELS_PATH = MODELS_DIR / "class_labels.json"

# --------------------------------------------------------------------------
# Dataset: PAD-UFES-20 (Pacheco et al., Data in Brief 32:106221, 2020)
# https://data.mendeley.com/datasets/zr7vgbcyr2/1  - licence CC BY 4.0
# --------------------------------------------------------------------------
METADATA_FILENAME = "metadata.csv"
LABEL_COLUMN = "diagnostic"
PATIENT_COLUMN = "patient_id"
LESION_COLUMN = "lesion_id"
# In PAD-UFES-20, lesion_id numbers are NOT unique across patients (the same
# number is reused for unrelated lesions of different patients), so a lesion
# is identified by the pair (patient_id, lesion_id). See lesion_keys().
IMAGE_COLUMN = "img_id"

# Fixed, alphabetical class order. The index of each class in this list is the
# integer label used by the models; it is also saved to class_labels.json.
CLASS_NAMES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
CLASS_DESCRIPTIONS = {
    "ACK": "Actinic keratosis",
    "BCC": "Basal cell carcinoma",
    "MEL": "Melanoma",
    "NEV": "Melanocytic nevus",
    "SCC": "Squamous cell carcinoma",
    "SEK": "Seborrheic keratosis",
}
MALIGNANT_CLASSES = ["BCC", "MEL", "SCC"]
NUM_CLASSES = len(CLASS_NAMES)

# Figures published in the dataset paper. Used only to *check* the download;
# the project never reports these as its own results.
EXPECTED_TOTAL_IMAGES = 2298
EXPECTED_CLASS_COUNTS = {"ACK": 730, "BCC": 845, "MEL": 52, "NEV": 244, "SCC": 192, "SEK": 235}
EXPECTED_PATIENTS = 1373
EXPECTED_LESIONS = 1641

# --------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------
IMG_SIZE = 224
IMG_SHAPE = (IMG_SIZE, IMG_SIZE, 3)
ALLOWED_EXTENSIONS = (".png", ".jpg", ".jpeg")

# --------------------------------------------------------------------------
# Splitting (patient-level, stratified)
# --------------------------------------------------------------------------
SEED = 42
TEST_FRACTION = 0.15
VAL_FRACTION = 0.15

# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
BATCH_SIZE = 32
CUSTOM_CNN = {
    "epochs": 100,              # upper bound; early stopping decides
    "learning_rate": 1e-3,
    "dropout": 0.3,
    "l2": 5e-5,
}
MOBILENETV2 = {
    "head_epochs": 15,          # stage 1: frozen base, train new head
    "head_learning_rate": 1e-3,
    "finetune_epochs": 40,      # stage 2: unfreeze the top of the base
    "finetune_learning_rate": 1e-4,
    "finetune_from_layer": 100,  # layers before this index stay frozen
    "dropout": 0.3,
}

# Model selection. Validation *loss* is a poor guide here: training uses class
# weights but validation loss is unweighted, so it rises as soon as the model
# starts predicting the rare classes, and early stopping on it ends training
# after a few epochs. The main metric of the project is macro F1, so early
# stopping, checkpointing and learning-rate reduction follow validation macro F1.
MONITOR = "val_macro_f1"
MONITOR_MODE = "max"
EARLY_STOPPING_PATIENCE = 15
REDUCE_LR_PATIENCE = 5

# Class weights = ("balanced" weight) ** CLASS_WEIGHT_POWER. 1.0 is the full
# inverse-frequency weighting (melanoma, ~2% of images, would weigh ~16x more
# than BCC), which makes training unstable; 0.5 (square root) still favours rare
# classes but much more gently.
CLASS_WEIGHT_POWER = 0.5

# Photo + patient metadata models (src/train_fusion.py)
FUSION = {
    "pretrain_head_epochs": 2,      # stage 0 (MILK10k), head only
    "pretrain_epochs": 12,          # stage 0 (MILK10k), top of the backbone
    "head_epochs": 10,              # stage 1: frozen backbone, new head
    "head_learning_rate": 1e-3,
    "finetune_epochs": 30,          # stage 2: unfreeze the top of the backbone
    "finetune_learning_rate": 5e-5,
    "early_stopping_patience": 10,
    "dropout": 0.4,
    "metadata_dropout": 0.3,        # share of training rows shown without metadata
    "focal_gamma": 2.0,
    # Stronger than CLASS_WEIGHT_POWER. In 5-fold cross-validation on train + val
    # this gave the best macro F1 and three times the SCC recall of no weighting,
    # for about 2 points of accuracy (docs/improving_accuracy.md).
    "class_weight_power": 0.75,
}
# Backbone layers before this index stay frozen (about the first two thirds).
FINETUNE_FROM = {"mobilenetv2": 100, "efficientnetb0": 160}

MODEL_FILES = {
    "fusion_ensemble": MODELS_DIR / "fusion_ensemble.keras",
    "mobilenetv2_fusion": MODELS_DIR / "mobilenetv2_fusion.keras",
    "efficientnetb0_fusion": MODELS_DIR / "efficientnetb0_fusion.keras",
    "mobilenetv2": MODELS_DIR / "mobilenetv2.keras",
    "custom_cnn": MODELS_DIR / "custom_cnn.keras",
}
# Models whose prediction is averaged over the 8 flips/rotations of the photo
# (test-time augmentation), in the evaluation and in the app alike.
TTA_MODELS = {"fusion_ensemble", "mobilenetv2_fusion", "efficientnetb0_fusion"}


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy and TensorFlow for (as far as possible) repeatable runs.

    GPU kernels can still be slightly non-deterministic; results should be
    close, not bit-identical, between runs.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:  # allows using the data utilities without TensorFlow
        pass


def ensure_dirs() -> None:
    """Create every output directory used by the pipeline."""
    for d in (RAW_DIR, PROCESSED_DIR, SPLITS_DIR, MODELS_DIR, FIGURES_DIR, METRICS_DIR):
        d.mkdir(parents=True, exist_ok=True)
