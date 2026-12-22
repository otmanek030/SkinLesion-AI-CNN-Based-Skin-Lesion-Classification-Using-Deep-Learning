"""Draw the two figures of the report that contain photographs.

    python reports/report/photo_figures.py

Needs an internet connection and the project's requirements (Pillow, Keras).

The photographs come from the copy of PAD-UFES-20 in the ISIC Archive
(https://api.isic-archive.com/collections/406, licence CC BY, attributed to the
Federal University of Espírito Santo). The repository keeps only the finished
figures, not the downloaded files.

Output:
    figures/sample_images.svg         two images of each class
    figures/augmentation_example.svg  one image and five augmented versions,
                                      made by the project's own functions
"""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis import MUTED, SEED, save_svg, text  # noqa: E402
from src.preprocessing import build_augmenter, load_and_resize  # noqa: E402

# Diagnosis, licence and attribution of each image were checked on its ISIC Archive page.
SAMPLES = {
    "BCC": ("ISIC_0214387", "ISIC_0231267"), "SCC": ("ISIC_0551660", "ISIC_0174519"),
    "MEL": ("ISIC_0381852", "ISIC_1212987"), "ACK": ("ISIC_0126578", "ISIC_0111385"),
    "NEV": ("ISIC_0425133", "ISIC_0135610"), "SEK": ("ISIC_0394476", "ISIC_0376123"),
}
AUGMENTED = "ISIC_0425133"
CELL, GAP, GROUP_GAP = 101, 5, 14  # six cells and their gaps fill the 640 units of the text width


def download(isic_id: str) -> Image.Image:
    with urlopen(f"https://isic-archive.s3.amazonaws.com/images/{isic_id}.jpg", timeout=60) as response:
        return Image.open(io.BytesIO(response.read())).convert("RGB")


def photo(image: Image.Image, x: float, y: float) -> str:
    """SVG image element with the picture embedded as JPEG."""
    buffer = io.BytesIO()
    image.resize((336, 336), Image.Resampling.LANCZOS).save(buffer, "JPEG", quality=88)
    data = base64.b64encode(buffer.getvalue()).decode()
    return f'<image x="{x:g}" y="{y:g}" width="{CELL}" height="{CELL}" href="data:image/jpeg;base64,{data}"/>'


def draw_samples() -> None:
    body = [text(0, 12, "Malignant", color=MUTED, weight=600),
            text(3 * (CELL + GAP) - GAP + GROUP_GAP, 12, "Not malignant", color=MUTED, weight=600)]
    for i, (code, ids) in enumerate(SAMPLES.items()):
        x = i * (CELL + GAP) + (GROUP_GAP - GAP if i >= 3 else 0)
        body.append(text(x, 32, code, weight=600))
        body += [photo(download(isic_id), x, 40 + j * (CELL + GAP)) for j, isic_id in enumerate(ids)]
    save_svg("sample_images.svg", 40 + 2 * CELL + GAP, "Two images of each class of PAD-UFES-20", body)


def draw_augmentation() -> None:
    import keras

    keras.utils.set_random_seed(SEED)
    prepared = load_and_resize(download(AUGMENTED))
    batch = np.repeat(prepared[None].astype("float32"), 5, axis=0)
    versions = np.asarray(build_augmenter()(batch, training=True))
    first = CELL + GROUP_GAP
    body = [text(0, 12, "Prepared image", weight=600), text(first, 12, "Five random versions", weight=600),
            photo(Image.fromarray(prepared), 0, 20)]
    for i, version in enumerate(versions):
        image = Image.fromarray(np.clip(version, 0, 255).astype("uint8"))
        body.append(photo(image, first + i * (CELL + GAP), 20))
    save_svg("augmentation_example.svg", 20 + CELL, "One image and five augmented versions", body)


if __name__ == "__main__":
    draw_samples()
    draw_augmentation()
    print("Wrote figures/sample_images.svg and figures/augmentation_example.svg")
