"""Cache the preprocessed dataset as one zip file (used for Google Drive on Colab).

The cache holds ``metadata.csv`` and the 224x224 PNG images (about 0.3 GB
instead of the 3.6 GB original download), plus a small ``cache_info.json``.
It does NOT hold the split: verification and the patient-level split are
recomputed from ``metadata.csv`` on every run, so they always follow the
current code.

    from src import data_cache
    data_cache.save_cache(Path("/content/drive/MyDrive/SkinLesionAI/pad_ufes20_processed_224.zip"))
    data_cache.restore_cache(same_path)   # True if restored, False if missing or outdated
"""

from __future__ import annotations

import datetime
import json
import zipfile
from pathlib import Path

from src import config
from src.preprocessing import find_metadata

CACHE_VERSION = 1
INFO_NAME = "cache_info.json"


def _info(n_images: int) -> dict:
    return {
        "cache_version": CACHE_VERSION,
        "dataset": "PAD-UFES-20 (https://data.mendeley.com/datasets/zr7vgbcyr2/1)",
        "img_size": config.IMG_SIZE,
        "n_images": n_images,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }


def save_cache(zip_path: Path, raw_dir: Path = config.RAW_DIR, processed_dir: Path = config.PROCESSED_DIR,
               root: Path = config.PROJECT_ROOT) -> Path:
    """Write metadata.csv + processed PNGs to ``zip_path`` (written to a temporary
    name first, so an interrupted session never leaves a half-written cache)."""
    images = sorted(processed_dir.glob("*.png"))
    if not images:
        raise FileNotFoundError(f"No processed images in {processed_dir}; run preprocessing first.")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = zip_path.with_name(zip_path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as zf:  # PNGs are already compressed
        zf.write(find_metadata(raw_dir), (raw_dir / config.METADATA_FILENAME).relative_to(root))
        for p in images:
            zf.write(p, p.relative_to(root))
        zf.writestr(INFO_NAME, json.dumps(_info(len(images)), indent=2))
    tmp.replace(zip_path)
    return zip_path


def restore_cache(zip_path: Path, root: Path = config.PROJECT_ROOT) -> bool:
    """Extract a cache made by ``save_cache``. Returns False (and extracts nothing)
    if the file is missing, unreadable, or was built for another image size."""
    if not zip_path.exists():
        print(f"No cache at {zip_path}.")
        return False
    try:
        with zipfile.ZipFile(zip_path) as zf:
            info = json.loads(zf.read(INFO_NAME))
            if info.get("cache_version") != CACHE_VERSION or info.get("img_size") != config.IMG_SIZE:
                print(f"Cache {zip_path} is outdated ({info}); ignoring it.")
                return False
            members = [m for m in zf.namelist() if m != INFO_NAME]
            zf.extractall(root, members=members)
    except (zipfile.BadZipFile, KeyError, json.JSONDecodeError) as exc:
        print(f"Cache {zip_path} is unreadable ({exc}); ignoring it.")
        return False
    print(f"Restored {info['n_images']} images and metadata.csv from {zip_path} (created {info['created_utc']}).")
    return True
