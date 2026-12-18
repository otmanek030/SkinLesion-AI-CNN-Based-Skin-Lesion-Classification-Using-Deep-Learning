"""Offline tests for src/download.py, using a local HTTP server and a tiny fake archive."""

from __future__ import annotations

import hashlib
import http.server
import threading
import zipfile
from functools import partial

import pytest

from src import download


@pytest.fixture()
def server(tmp_path):
    srv_dir = tmp_path / "srv"
    srv_dir.mkdir()
    (srv_dir / "metadata.csv").write_text("patient_id,lesion_id,img_id,diagnostic\nPAT_1,1,PAT_1_1_1.png,BCC\n")
    with zipfile.ZipFile(srv_dir / "imgs_part_1.zip", "w") as zf:
        zf.writestr("imgs_part_1/PAT_1_1_1.png", b"not-really-a-png")
    handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(srv_dir))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def remote(name, folder=""):
        data = (srv_dir / name).read_bytes()
        return download.RemoteFile(name, folder, f"{base}/{name}", len(data), hashlib.sha256(data).hexdigest())

    yield remote
    httpd.shutdown()


def test_download_extract_and_skip(server, tmp_path):
    raw = tmp_path / "raw"
    files = [server("metadata.csv"), server("imgs_part_1.zip", "images")]
    meta = download.download_dataset(raw, files=files)
    assert meta == raw / "metadata.csv"
    assert (raw / "images" / "imgs_part_1" / "PAT_1_1_1.png").exists()
    assert not (raw / "images" / "imgs_part_1.zip").exists()  # archive removed after extraction
    download.download_dataset(raw, files=files)  # second run: everything skipped, no error


def test_hash_mismatch_is_rejected(server, tmp_path):
    bad = server("metadata.csv")
    bad.sha256 = "0" * 64
    with pytest.raises(RuntimeError, match="SHA-256"):
        download.download_file(bad, tmp_path / "metadata.csv", retries=1)
    assert not (tmp_path / "metadata.csv").exists()


def test_fallback_manifest_is_complete():
    names = {f.filename for f in download.FALLBACK_MANIFEST}
    assert names == {"metadata.csv", "imgs_part_1.zip", "imgs_part_2.zip", "imgs_part_3.zip"}
    assert all(len(f.sha256) == 64 for f in download.FALLBACK_MANIFEST)
