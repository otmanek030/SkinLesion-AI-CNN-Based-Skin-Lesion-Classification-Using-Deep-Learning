"""Download PAD-UFES-20 from its official source (Mendeley Data) into dataset/raw/.

    python -m src.download                 # download, check SHA-256, extract
    python -m src.download --keep-zips     # keep the zip files after extracting
    python -m src.download --list          # only show what would be downloaded

The file list is read from the public Mendeley Data API for dataset
``zr7vgbcyr2`` version 1, the same files the "Download All" button gives.
Every file is checked against the SHA-256 hash that Mendeley publishes, so a
truncated or altered download is detected before it is used.

Sizes (as listed by Mendeley): metadata.csv 0.3 MB and three image archives
of about 1.1 to 1.25 GB each, roughly 3.6 GB in total. The archives are
downloaded and extracted one at a time and deleted after extraction, so the
peak disk use stays near 5 GB. Intended for Google Colab or any machine with
enough free disk; the laptop only needs the trained models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from src import config

DATASET_ID = "zr7vgbcyr2"
DATASET_VERSION = 1
API_BASE = "https://data.mendeley.com/public-api/datasets"
USER_AGENT = "SkinLesionAI-dataset-downloader/1.0"


@dataclass
class RemoteFile:
    filename: str
    folder: str      # "" for the dataset root, otherwise the Mendeley folder name
    url: str
    size: int
    sha256: str


# Snapshot of the API answer (read 18 Dec 2026), used only if the API cannot
# be reached. The download URLs and hashes are Mendeley's own.
_FILES_URL = f"https://data.mendeley.com/public-files/datasets/{DATASET_ID}/files"
FALLBACK_MANIFEST = [
    RemoteFile("metadata.csv", "", f"{_FILES_URL}/fa850265-57da-48f0-ba3e-998b3e44b1f6/file_downloaded",
               316209, "14d145235cedb022548257acb0d84dcd949e2c916f65d2baa7c38ed5339e9527"),
    RemoteFile("imgs_part_1.zip", "images", f"{_FILES_URL}/1cc2f71f-20a2-412d-b746-a9b9bc20c966/file_downloaded",
               1245184680, "0ab44f60938bf57445e12f518a8878954cc734e6b0aec6d01194e2d26b4b2dca"),
    RemoteFile("imgs_part_2.zip", "images", f"{_FILES_URL}/559a60ed-5504-475d-996c-6a8bc253b5e7/file_downloaded",
               1126646990, "e2d9a3cbd58e823f5ae33163c48643e7d1b54ae3f9e145f01f8e9f16a363a60b"),
    RemoteFile("imgs_part_3.zip", "images", f"{_FILES_URL}/34dcdf8e-e5f1-4b35-aa0b-5135051ff852/file_downloaded",
               1220565093, "ecc4ef10143a43e1d01cb736773148607a78b530417eb76f2c38ad24bf5d0d2c"),
]


def _get_json(url: str, timeout: int = 60):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def _parse_files(items: list[dict], folder: str) -> list[RemoteFile]:
    files = []
    for it in items:
        details = it.get("content_details", {})
        files.append(RemoteFile(
            filename=it["filename"],
            folder=folder,
            url=details["download_url"],
            size=int(it.get("size") or details.get("size") or 0),
            sha256=details.get("sha256_hash", ""),
        ))
    return files


def list_remote_files() -> list[RemoteFile]:
    """Ask the Mendeley public API for every file of the dataset (root + folders)."""
    base = f"{API_BASE}/{DATASET_ID}"
    files = _parse_files(_get_json(f"{base}/files?folder_id=root&version={DATASET_VERSION}"), "")
    for folder in _get_json(f"{base}/folders/{DATASET_VERSION}"):
        items = _get_json(f"{base}/files?folder_id={folder['id']}&version={DATASET_VERSION}")
        files.extend(_parse_files(items, folder.get("name", "")))
    if not files:
        raise RuntimeError("The Mendeley API returned no files")
    return files


def get_manifest() -> list[RemoteFile]:
    """Live file list from Mendeley, or the stored snapshot if the API is unreachable."""
    try:
        files = list_remote_files()
        print(f"File list from the Mendeley API ({len(files)} files).")
    except Exception as exc:  # network error, API change...
        print(f"[warning] Mendeley API not reachable ({exc}); using the stored file list.")
        files = FALLBACK_MANIFEST
    return files


def sha256_of(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def download_file(rf: RemoteFile, dest: Path, retries: int = 3) -> Path:
    """Stream ``rf`` to ``dest`` (skips it if already present with the right hash)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and rf.sha256 and dest.stat().st_size == rf.size and sha256_of(dest) == rf.sha256:
        print(f"  {rf.filename}: already downloaded, hash OK")
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(rf.url, headers={"User-Agent": USER_AGENT})
            h = hashlib.sha256()
            done, last_print, start = 0, 0.0, time.time()
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
                while block := resp.read(4 * 1024 * 1024):
                    out.write(block)
                    h.update(block)
                    done += len(block)
                    if time.time() - last_print > 10:
                        pct = f"{100 * done / rf.size:5.1f}%" if rf.size else ""
                        speed = done / max(time.time() - start, 1e-6) / 1e6
                        print(f"  {rf.filename}: {done / 1e6:8.1f} MB {pct}  ({speed:.1f} MB/s)")
                        last_print = time.time()
            if rf.size and done != rf.size:
                raise IOError(f"size mismatch: got {done} bytes, expected {rf.size}")
            if rf.sha256 and h.hexdigest() != rf.sha256:
                raise IOError("SHA-256 mismatch: the file is corrupt or has changed")
            tmp.replace(dest)
            print(f"  {rf.filename}: {done / 1e6:.1f} MB downloaded, SHA-256 OK")
            return dest
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            if attempt == retries:
                raise RuntimeError(f"Could not download {rf.filename}: {exc}") from exc
            print(f"  [retry {attempt}/{retries - 1}] {rf.filename}: {exc}")
            time.sleep(5 * attempt)
    raise AssertionError("unreachable")


def extract_zip(zip_path: Path, out_dir: Path) -> int:
    """Extract ``zip_path`` into ``out_dir`` and return the number of files written.

    ``zipfile.extractall`` strips absolute paths and ``..`` components, so the
    archive cannot write outside ``out_dir``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        zf.extractall(out_dir)
    return len(members)


def download_dataset(raw_dir: Path = config.RAW_DIR, keep_zips: bool = False,
                     files: list[RemoteFile] | None = None) -> Path:
    """Download and extract the whole dataset into ``raw_dir``; return the metadata path."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    files = files if files is not None else get_manifest()
    total = sum(f.size for f in files)
    free = shutil.disk_usage(raw_dir).free
    print(f"Total download: {total / 1e9:.2f} GB, free disk: {free / 1e9:.1f} GB")
    if free < 1.5 * max((f.size for f in files), default=0) + 4e9:
        print("[warning] free disk space looks tight for download + extraction.")

    for rf in files:
        target_dir = raw_dir / rf.folder if rf.folder else raw_dir
        dest = target_dir / rf.filename
        if rf.filename.lower().endswith(".zip"):
            marker = target_dir / f".{rf.filename}.extracted"
            if marker.exists():
                print(f"  {rf.filename}: already extracted")
                continue
            download_file(rf, dest)
            n = extract_zip(dest, target_dir)
            marker.write_text(rf.sha256)
            print(f"  {rf.filename}: extracted {n} files into {target_dir}")
            if not keep_zips:
                dest.unlink()
        else:
            download_file(rf, dest)

    from src.preprocessing import find_metadata, index_images
    n_images = len(index_images(raw_dir))
    print(f"Done. {n_images} image files found under {raw_dir}")
    return find_metadata(raw_dir)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download PAD-UFES-20 from Mendeley Data")
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    parser.add_argument("--keep-zips", action="store_true", help="keep archives after extraction")
    parser.add_argument("--list", action="store_true", help="only print the file list")
    args = parser.parse_args(argv)
    if args.list:
        for f in get_manifest():
            print(f"{f.folder + '/' if f.folder else ''}{f.filename:<20} {f.size / 1e6:10.1f} MB  sha256={f.sha256}")
        return
    download_dataset(args.raw_dir, keep_zips=args.keep_zips)


if __name__ == "__main__":
    sys.exit(main())
