"""MILK10k: extra clinical photos, used ONLY to pretrain the image backbone.

    python -m src.milk10k        # download, check, crop, write dataset/milk10k/

Source: MILK study team, *MILK10k*, ISIC Archive, DOI 10.34970/648456
(paper: DOI 10.1016/j.jid.2025.06.1594). Licence **CC BY-NC**: non-commercial use
with attribution. PAD-UFES-20 is CC BY 4.0, so a model pretrained this way should
be shared for non-commercial use only.

Why this dataset and not HAM10000 / ISIC 2019: those are dermoscopic (contact
lens, polarised light). MILK10k pairs every dermoscopic image with a **clinical
close-up**, which is much nearer to a smartphone photo. Only the close-ups are used.

How the two datasets are kept apart:
  * MILK10k never enters the PAD-UFES-20 train/val/test splits or any metric.
    It is a separate "stage 0"; every model is then fine-tuned on PAD-UFES-20 only.
  * Labels: mapped from the detailed diagnosis (``map_diagnosis``), because the
    official 11 classes do not match. Bowen's disease goes to SCC as in the
    PAD-UFES-20 paper (MILK10k files it under AKIEC). Solar lentigo and lichen
    planus-like keratosis are dropped rather than called SEK.
  * Framing: MILK10k close-ups are wide with a small central lesion, PAD-UFES-20
    photos are cropped to the lesion. The central ``CENTER_CROP`` square is kept.
  * Class balance differs (52% BCC, 3% ACK), so pretraining has its own class
    weights and its classification head is thrown away.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src import config
from src.download import RemoteFile, download_file
from src.preprocessing import load_and_resize

BASE_URL = "https://isic-archive.s3.amazonaws.com/dois/10.34970-648456"
FILES = [
    RemoteFile("milk10k.csv", "", f"{BASE_URL}/milk10k.csv", 2129778,
               "347c3a386331c1a8948f4d87a952be9aff3e859b668ddb2d08f35321addc2ebf"),
    RemoteFile("training_supp.csv", "", f"{BASE_URL}/supplements/training_supp.csv", 641153,
               "13768a20082af5ec869d715760aaa96fae29ac0078b17ab11e6078acd9e17fba"),
    RemoteFile("milk10k.zip", "", f"{BASE_URL}/milk10k.zip", 361486216,
               "47cfe0870997657429d3578e40d22900521a7e0194b1e03fa946bfc4a3e93b58"),
]
MILK_DIR = config.DATASET_DIR / "milk10k"
CENTER_CROP = 0.7   # fraction of the short side kept around the image centre
VAL_FRACTION = 0.1


def map_diagnosis(diagnosis: str) -> str | None:
    """MILK10k detailed diagnosis -> PAD-UFES-20 class, or None if there is no equivalent."""
    if diagnosis == "Solar or actinic keratosis":
        return "ACK"
    if diagnosis == "Basal cell carcinoma":
        return "BCC"
    if diagnosis.startswith("Melanoma"):
        return "MEL"
    if diagnosis == "Blue nevus" or diagnosis.startswith("Nevus"):
        return "NEV"
    if diagnosis.startswith("Squamous cell carcinoma") or diagnosis == "Keratoacanthoma":
        return "SCC"
    if diagnosis == "Seborrheic keratosis":
        return "SEK"
    return None


def center_crop(img: Image.Image, fraction: float = CENTER_CROP) -> Image.Image:
    side = round(min(img.size) * fraction)
    left, top = (img.width - side) // 2, (img.height - side) // 2
    return img.crop((left, top, left + side, top + side))


def build_table(milk_dir: Path = MILK_DIR) -> pd.DataFrame:
    """One row per usable clinical close-up: image_stem, lesion_id, diagnostic, label."""
    df = pd.read_csv(milk_dir / "milk10k.csv", low_memory=False)
    df = df[df["image_type"] == "clinical: close-up"]
    df = df.merge(pd.read_csv(milk_dir / "training_supp.csv")[["isic_id", "diagnosis_full"]], on="isic_id")
    df[config.LABEL_COLUMN] = df["diagnosis_full"].map(map_diagnosis)
    df = df[df[config.LABEL_COLUMN].notna()].rename(columns={"isic_id": "image_stem"})
    df["label"] = df[config.LABEL_COLUMN].map(config.CLASS_NAMES.index).astype(int)
    cols = ["image_stem", "lesion_id", config.LABEL_COLUMN, "label"]
    return df[cols].sort_values("image_stem").reset_index(drop=True)


def prepare(milk_dir: Path = MILK_DIR) -> pd.DataFrame:
    """Download (once), check hashes, crop and resize. Returns the table with a ``path`` column."""
    out_dir = milk_dir / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    for rf in FILES[:2]:
        download_file(rf, milk_dir / rf.filename)
    table = build_table(milk_dir)
    table["path"] = table["image_stem"].map(lambda s: str(out_dir / f"{s}.png"))
    todo = [r for r in table.itertuples() if not Path(r.path).exists()]
    if todo:
        zip_path = download_file(FILES[2], milk_dir / FILES[2].filename)
        with zipfile.ZipFile(zip_path) as zf:
            for r in todo:
                with zf.open(f"images/{r.image_stem}.jpg") as f, Image.open(f) as img:
                    Image.fromarray(load_and_resize(center_crop(img))).save(r.path)
    print(f"MILK10k: {len(table)} clinical close-ups ready")
    print(table[config.LABEL_COLUMN].value_counts().reindex(config.CLASS_NAMES).to_string())
    return table


def train_val_split(table: pd.DataFrame, seed: int = config.SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified 90/10 split, only to decide when to stop pretraining.

    There is one close-up per lesion, but MILK10k publishes no patient id, so
    these validation scores may be optimistic. They are never reported as results.
    """
    from sklearn.model_selection import train_test_split

    train, val = train_test_split(table, test_size=VAL_FRACTION, stratify=table["label"], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True)


if __name__ == "__main__":
    prepare()
