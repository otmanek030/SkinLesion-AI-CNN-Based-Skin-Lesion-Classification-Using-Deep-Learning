"""Data loading, verification, preprocessing and leakage-safe splitting.

Command-line usage (run from the project root):

    python -m src.preprocessing verify    # check the raw download against the paper
    python -m src.preprocessing prepare   # resize images into dataset/processed/
    python -m src.preprocessing split     # patient-level train/val/test CSVs
    python -m src.preprocessing all       # verify + prepare + split

The function ``load_and_resize`` is the single source of truth for turning an
image into model input. Training *and* the Streamlit app call it, so the two
can never drift apart.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

from src import config


# ==========================================================================
# 1. Shared image preprocessing (used by training AND inference)
# ==========================================================================
def load_and_resize(image: str | Path | Image.Image, size: int = config.IMG_SIZE) -> np.ndarray:
    """Return a ``(size, size, 3)`` uint8 RGB array.

    Steps:
      1. Apply the EXIF orientation tag (phone photos are often stored rotated).
      2. Convert to RGB (drops alpha channels, expands greyscale).
      3. Pad to a square with black borders so the lesion is not stretched.
      4. Resize to ``size x size`` with bicubic interpolation.

    Pixel values stay in [0, 255]. Normalisation is done *inside* each model
    (a Rescaling layer), so the saved .keras file always contains the exact
    normalisation it was trained with.
    """
    img = Image.open(image) if not isinstance(image, Image.Image) else image
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    img = ImageOps.pad(img, (size, size), method=Image.Resampling.BICUBIC, color=(0, 0, 0))
    return np.asarray(img, dtype=np.uint8)


# ==========================================================================
# 2. Raw dataset discovery and verification
# ==========================================================================
def find_metadata(raw_dir: Path = config.RAW_DIR) -> Path:
    """Locate metadata.csv anywhere under ``raw_dir`` (the zip may add sub-folders)."""
    matches = sorted(raw_dir.rglob(config.METADATA_FILENAME))
    if not matches:
        raise FileNotFoundError(
            f"'{config.METADATA_FILENAME}' not found under {raw_dir}.\n"
            "Download PAD-UFES-20 from https://data.mendeley.com/datasets/zr7vgbcyr2/1 "
            "and extract it into dataset/raw/ (see dataset/README.md)."
        )
    return matches[0]


def index_images(raw_dir: Path = config.RAW_DIR) -> dict[str, Path]:
    """Map image file stem (e.g. 'PAT_46_881_939') to its path, searching all sub-folders."""
    index: dict[str, Path] = {}
    for path in raw_dir.rglob("*"):
        if path.suffix.lower() in config.ALLOWED_EXTENSIONS and path.is_file():
            index[path.stem] = path
    return index


def load_metadata(raw_dir: Path = config.RAW_DIR, image_dir: Path | None = None) -> pd.DataFrame:
    """Read metadata.csv, attach each row's image path and integer label.

    Images are looked up under ``image_dir`` (default: ``raw_dir``). Passing
    ``image_dir=PROCESSED_DIR`` lets the pipeline run from the 224x224 images
    alone, e.g. when they were restored from a Google Drive cache.

    Rows whose image file is missing or whose label is unknown are dropped and
    reported, never silently ignored.
    """
    meta_path = find_metadata(raw_dir)
    df = pd.read_csv(meta_path)

    required = {config.LABEL_COLUMN, config.PATIENT_COLUMN, config.LESION_COLUMN, config.IMAGE_COLUMN}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"metadata.csv is missing expected columns: {sorted(missing_cols)}")

    images = index_images(image_dir if image_dir is not None else raw_dir)
    df["image_stem"] = df[config.IMAGE_COLUMN].astype(str).map(lambda s: Path(s).stem)
    df["raw_path"] = df["image_stem"].map(lambda s: str(images[s]) if s in images else None)

    n_missing = int(df["raw_path"].isna().sum())
    if n_missing:
        print(f"[warning] {n_missing} metadata rows have no matching image file; dropping them.")
        df = df[df["raw_path"].notna()]

    unknown = sorted(set(df[config.LABEL_COLUMN]) - set(config.CLASS_NAMES))
    if unknown:
        print(f"[warning] unknown labels {unknown}; dropping those rows.")
        df = df[df[config.LABEL_COLUMN].isin(config.CLASS_NAMES)]

    duplicated = int(df["image_stem"].duplicated().sum())
    if duplicated:
        print(f"[warning] {duplicated} duplicated image ids; keeping the first occurrence.")
        df = df.drop_duplicates("image_stem")

    df["label"] = df[config.LABEL_COLUMN].map(config.CLASS_NAMES.index).astype(int)
    return df.reset_index(drop=True)


def lesion_keys(df: pd.DataFrame) -> pd.Series:
    """Unique lesion identifier: ``"<patient_id>/<lesion_id>"``.

    ``lesion_id`` alone is not unique in PAD-UFES-20: the official metadata.csv
    has 1,641 distinct ``lesion_id`` values but 1,891 distinct
    (``patient_id``, ``lesion_id``) pairs, and 250 ``lesion_id`` values are used
    by two different patients, usually with different diagnoses and ages, i.e.
    different lesions. Comparing ``lesion_id`` alone would treat those
    unrelated lesions as the same one.
    """
    return df[config.PATIENT_COLUMN].astype(str) + "/" + df[config.LESION_COLUMN].astype(str)


def verify_dataset(df: pd.DataFrame) -> dict:
    """Compare the local copy with the figures published in the dataset paper.

    Returns a report dict and prints a readable summary. Mismatches are flagged
    but do not stop the pipeline: the actual files are the ground truth.
    """
    counts = df[config.LABEL_COLUMN].value_counts().reindex(config.CLASS_NAMES, fill_value=0)
    report = {
        "images": int(len(df)),
        "patients": int(df[config.PATIENT_COLUMN].nunique()),
        "lesions": int(df[config.LESION_COLUMN].nunique()),
        "patient_lesion_pairs": int(lesion_keys(df).nunique()),
        "class_counts": {k: int(v) for k, v in counts.items()},
    }
    expected = {
        "images": config.EXPECTED_TOTAL_IMAGES,
        "patients": config.EXPECTED_PATIENTS,
        "lesions": config.EXPECTED_LESIONS,
        "class_counts": config.EXPECTED_CLASS_COUNTS,
    }
    report["matches_paper"] = all(report[k] == expected[k] for k in expected)

    print("Dataset verification (local files vs. published paper)")
    for key in ("images", "patients", "lesions"):
        flag = "OK" if report[key] == expected[key] else "MISMATCH"
        print(f"  {key:<9} local={report[key]:>5}  paper={expected[key]:>5}  {flag}")
    print(f"  distinct (patient_id, lesion_id) pairs: {report['patient_lesion_pairs']} "
          "(lesion_id numbers are reused across patients; the split uses the pairs)")
    for cls in config.CLASS_NAMES:
        loc, exp = report["class_counts"][cls], expected["class_counts"][cls]
        print(f"  {cls:<9} local={loc:>5}  paper={exp:>5}  {'OK' if loc == exp else 'MISMATCH'}")
    return report


# ==========================================================================
# 3. Resizing raw images into dataset/processed/
# ==========================================================================
def prepare_images(df: pd.DataFrame, out_dir: Path = config.PROCESSED_DIR, overwrite: bool = False) -> pd.DataFrame:
    """Resize every image to 224x224 and save it as PNG; skip unreadable files.

    Returns ``df`` with a ``path`` column pointing to the processed image.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    paths, failed = [], []
    for i, row in enumerate(df.itertuples(index=False), start=1):
        out_path = out_dir / f"{row.image_stem}.png"
        if overwrite or not out_path.exists():
            try:
                Image.fromarray(load_and_resize(row.raw_path)).save(out_path)
            except Exception as exc:  # corrupt or unreadable image
                print(f"[warning] could not process {row.raw_path}: {exc}")
                failed.append(row.image_stem)
                paths.append(None)
                continue
        paths.append(str(out_path))
        if i % 250 == 0:
            print(f"  processed {i}/{len(df)} images")
    df = df.copy()
    df["path"] = paths
    if failed:
        print(f"[warning] {len(failed)} images failed and were removed.")
    return df[df["path"].notna()].reset_index(drop=True)


# ==========================================================================
# 4. Patient-level stratified split
# ==========================================================================
def _one_group_fold(df: pd.DataFrame, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Take one fold of ~``fraction`` of the rows, grouped by patient, stratified by label."""
    n_splits = max(2, round(1 / fraction))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rest_idx, fold_idx = next(sgkf.split(df, df["label"], groups=df[config.PATIENT_COLUMN]))
    return rest_idx, fold_idx


def split_by_patient(
    df: pd.DataFrame,
    test_fraction: float = config.TEST_FRACTION,
    val_fraction: float = config.VAL_FRACTION,
    seed: int = config.SEED,
) -> dict[str, pd.DataFrame]:
    """Split into train/val/test so that **no patient appears in two splits**.

    All images of a patient (and therefore of each lesion) stay together. This
    prevents the model from being tested on a lesion it has already seen from
    another angle, which would inflate the scores.
    """
    rest_idx, test_idx = _one_group_fold(df, test_fraction, seed)
    rest, test = df.iloc[rest_idx], df.iloc[test_idx]

    # val_fraction is relative to the full dataset, so rescale for the remainder
    rel_val = val_fraction / (1.0 - test_fraction)
    train_idx, val_idx = _one_group_fold(rest.reset_index(drop=True), rel_val, seed)
    rest = rest.reset_index(drop=True)
    splits = {
        "train": rest.iloc[train_idx].reset_index(drop=True),
        "val": rest.iloc[val_idx].reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }
    assert_no_leakage(splits)
    return splits


def assert_no_leakage(splits: dict[str, pd.DataFrame]) -> None:
    """Raise if any patient or any lesion is shared between two splits.

    Lesions are compared by (patient_id, lesion_id), because lesion_id numbers
    are reused across patients (see ``lesion_keys``).
    """
    keys = {name: {config.PATIENT_COLUMN: set(part[config.PATIENT_COLUMN].astype(str)),
                   "lesion (patient_id/lesion_id)": set(lesion_keys(part))}
            for name, part in splits.items()}
    names = list(splits)
    for col in (config.PATIENT_COLUMN, "lesion (patient_id/lesion_id)"):
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                shared = keys[a][col] & keys[b][col]
                if shared:
                    examples = ", ".join(sorted(shared)[:5])
                    raise AssertionError(f"{len(shared)} {col} values shared between {a} and {b}: {examples}")


def get_splits(df: pd.DataFrame, splits_dir: Path = config.SPLITS_DIR) -> dict[str, pd.DataFrame]:
    """Return the split saved in ``splits_dir``, creating it only if there is none.

    The split CSVs are committed to git because ``StratifiedGroupKFold`` gives a
    different split in different scikit-learn versions (the same seed gives 358
    test images with 1.6 and 329 with 1.10). Recomputing it could silently change
    the test set between two runs and make their scores impossible to compare.
    Delete the CSVs to build a new split.
    """
    names = ("train", "val", "test")
    if not all((splits_dir / f"{n}.csv").exists() for n in names):
        splits = split_by_patient(df)
        save_splits(splits, splits_dir)
        return splits
    by_stem = df.drop_duplicates("image_stem").set_index("image_stem", drop=False)
    stems = {n: pd.read_csv(splits_dir / f"{n}.csv")["image_stem"] for n in names}
    listed = pd.concat(list(stems.values()))
    if set(listed) != set(by_stem.index) or listed.duplicated().any():
        raise ValueError(f"The split in {splits_dir} does not match the images found "
                         f"({len(listed)} listed, {len(by_stem)} found). Check the dataset, "
                         "or delete the split CSVs to create a new split.")
    splits = {n: by_stem.loc[s].reset_index(drop=True) for n, s in stems.items()}
    assert_no_leakage(splits)
    print("Using the saved split:", {n: len(p) for n, p in splits.items()})
    return splits


def save_splits(splits: dict[str, pd.DataFrame], out_dir: Path = config.SPLITS_DIR) -> None:
    """Write the split CSVs (relative image paths, so they work on any machine)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["image_stem", config.PATIENT_COLUMN, config.LESION_COLUMN, config.LABEL_COLUMN, "label"]
    summary = {}
    for name, part in splits.items():
        part[cols].to_csv(out_dir / f"{name}.csv", index=False)
        summary[name] = {
            "images": int(len(part)),
            "patients": int(part[config.PATIENT_COLUMN].nunique()),
            "class_counts": {
                c: int((part[config.LABEL_COLUMN] == c).sum()) for c in config.CLASS_NAMES
            },
        }
    with open(out_dir / "split_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def load_split(name: str, splits_dir: Path = config.SPLITS_DIR,
               processed_dir: Path = config.PROCESSED_DIR) -> pd.DataFrame:
    """Load train/val/test CSV and add absolute processed-image paths."""
    csv = splits_dir / f"{name}.csv"
    if not csv.exists():
        raise FileNotFoundError(f"{csv} not found. Run: python -m src.preprocessing all")
    df = pd.read_csv(csv)
    df["path"] = df["image_stem"].map(lambda s: str(processed_dir / f"{s}.png"))
    return df


# ==========================================================================
# 5. tf.data pipelines and augmentation
# ==========================================================================
def build_augmenter():
    """Light augmentation suited to clinical photos (training data only).

    Flips and rotations: lesions have no canonical orientation.
    Zoom/translation: framing varies between smartphone photos.
    Brightness/contrast: lighting varies between phones and rooms.
    Colour hue is NOT changed, because colour is diagnostically important.
    """
    import keras

    return keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal_and_vertical"),
            keras.layers.RandomRotation(0.1, fill_mode="constant"),
            keras.layers.RandomZoom(0.1, fill_mode="constant"),
            keras.layers.RandomTranslation(0.05, 0.05, fill_mode="constant"),
            keras.layers.RandomBrightness(0.1, value_range=(0, 255)),
            keras.layers.RandomContrast(0.1),
        ],
        name="augmentation",
    )


def make_dataset(df: pd.DataFrame, training: bool, batch_size: int = config.BATCH_SIZE,
                 seed: int = config.SEED):
    """Build a ``tf.data.Dataset`` of (float32 image in [0,255], one-hot label).

    ``training=True`` shuffles and augments; validation/test data are never
    augmented, so their metrics reflect real, unmodified images.
    """
    import tensorflow as tf

    paths = df["path"].to_numpy()
    labels = tf.one_hot(df["label"].to_numpy(), config.NUM_CLASSES)

    def _load(path, label):
        raw = tf.io.read_file(path)
        img = tf.io.decode_png(raw, channels=3)
        img = tf.ensure_shape(img, config.IMG_SHAPE)  # processed images are already 224x224
        return tf.cast(img, tf.float32), label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    # Decode each PNG once and keep it in memory (about 150 KB per image, so
    # ~250 MB for the training split); later epochs skip disk reads and decoding.
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if training:
        ds = ds.shuffle(len(df), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    if training:
        augmenter = build_augmenter()
        ds = ds.map(lambda x, y: (tf.clip_by_value(augmenter(x, training=True), 0.0, 255.0), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def compute_class_weights(labels: Iterable[int], power: float = config.CLASS_WEIGHT_POWER) -> dict[int, float]:
    """Class weights so rare classes (e.g. MEL) weigh more in the loss.

    Starts from scikit-learn's "balanced" weights (inverse class frequency),
    softens them with ``power`` (1.0 = fully balanced, 0.5 = square root,
    0 = no weighting), then rescales them so the average weight per training
    image is 1, which keeps the loss on its usual scale.
    """
    from sklearn.utils.class_weight import compute_class_weight

    labels = np.asarray(list(labels))
    classes = np.arange(config.NUM_CLASSES)
    present = np.unique(labels)
    weights = compute_class_weight("balanced", classes=present, y=labels) ** power
    counts = np.array([(labels == c).sum() for c in present])
    weights = weights * len(labels) / float((weights * counts).sum())
    out = {int(c): 1.0 for c in classes}
    out.update({int(c): float(w) for c, w in zip(present, weights)})
    return out


# ==========================================================================
# CLI
# ==========================================================================
def run_all(raw_dir: Path = config.RAW_DIR, processed_dir: Path = config.PROCESSED_DIR,
            splits_dir: Path = config.SPLITS_DIR, steps: tuple[str, ...] = ("verify", "prepare", "split")):
    config.set_seed()
    df = load_metadata(raw_dir)
    if "verify" in steps:
        report = verify_dataset(df)
        splits_dir.mkdir(parents=True, exist_ok=True)
        with open(splits_dir / "verification.json", "w") as f:
            json.dump(report, f, indent=2)
    if "prepare" in steps or "split" in steps:
        df = prepare_images(df, processed_dir)
    if "split" in steps:
        get_splits(df, splits_dir)
    return df


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="PAD-UFES-20 preprocessing")
    parser.add_argument("step", choices=["verify", "prepare", "split", "all"])
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--splits-dir", type=Path, default=config.SPLITS_DIR)
    args = parser.parse_args(argv)
    steps = ("verify", "prepare", "split") if args.step == "all" else (args.step,)
    run_all(args.raw_dir, args.processed_dir, args.splits_dir, steps)


if __name__ == "__main__":
    sys.exit(main())
