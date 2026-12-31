"""Single-image inference shared by the Streamlit app and the notebooks.

    python -m src.inference path/to/image.jpg --model mobilenetv2

It reuses ``preprocessing.load_and_resize`` (the exact function used to build
the training images), and the saved model contains its own normalisation, so
training and inference see identical inputs.
"""

from __future__ import annotations

import argparse
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from src import config, metadata
from src.preprocessing import load_and_resize

MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
MIN_SIDE_PX = 64


class InvalidImageError(ValueError):
    """Raised when an uploaded file cannot be used as model input."""


def validate_and_open(data: bytes, filename: str = "") -> Image.Image:
    """Check an uploaded file and return it as a PIL image.

    Rejects: empty or oversized files, unsupported extensions, files that are
    not decodable images, and images too small to contain a usable lesion.
    """
    if not data:
        raise InvalidImageError("The file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise InvalidImageError(f"The file is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")
    if filename and Path(filename).suffix.lower() not in config.ALLOWED_EXTENSIONS:
        raise InvalidImageError(f"Unsupported file type. Allowed: {', '.join(config.ALLOWED_EXTENSIONS)}.")
    try:
        img = Image.open(io.BytesIO(data))
        img.verify()                      # detects truncated / corrupt files
        img = Image.open(io.BytesIO(data))  # verify() invalidates the object; reopen
        img.load()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise InvalidImageError("The file could not be read as an image.") from exc
    if min(img.size) < MIN_SIDE_PX:
        raise InvalidImageError(f"The image is too small ({img.size[0]}x{img.size[1]}); "
                                f"each side must be at least {MIN_SIDE_PX} px.")
    return img


def dihedral_views(images: np.ndarray) -> list[np.ndarray]:
    """The 8 flips/rotations of a batch ``(n, h, h, 3)``; lesions have no "right way up"."""
    views = []
    for k in range(4):
        rotated = np.rot90(images, k, axes=(1, 2))
        views += [rotated, rotated[:, :, ::-1]]
    return views


def needs_metadata(model) -> bool:
    return len(model.inputs) > 1


def predict_probs(model, images: np.ndarray, meta: np.ndarray | None = None, tta: bool = False) -> np.ndarray:
    """Class probabilities; used by both the evaluation and the app.

    ``meta=None`` with a photo + metadata model means "no metadata" (zero vector).
    """
    if needs_metadata(model) and meta is None:
        meta = np.zeros((len(images), metadata.METADATA_DIM), np.float32)

    def run(x):
        x = np.ascontiguousarray(x, dtype=np.float32)
        inputs = {"image": x, "metadata": meta} if needs_metadata(model) else x
        return model.predict(inputs, verbose=0)

    if not tta:
        return run(images)
    return np.mean([run(v) for v in dihedral_views(images)], axis=0)


@dataclass
class Prediction:
    label: str
    description: str
    confidence: float
    probabilities: dict[str, float]


class Predictor:
    """Load a trained model + label map once, then predict many images."""

    def __init__(self, model_name: str = "mobilenetv2", models_dir: Path = config.MODELS_DIR):
        import keras

        model_path = models_dir / f"{model_name}.keras"
        labels_path = models_dir / config.LABELS_PATH.name
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if not labels_path.exists():
            raise FileNotFoundError(f"Label map not found: {labels_path}")
        self.model_name = model_name
        self.model = keras.models.load_model(model_path, compile=False)
        self.uses_metadata = needs_metadata(self.model)
        self.tta = model_name in config.TTA_MODELS
        self.labels = json.loads(labels_path.read_text())
        self.class_names: list[str] = self.labels["class_names"]
        self.img_size: int = int(self.labels.get("img_size", config.IMG_SIZE))

        n_out = self.model.output_shape[-1]
        if n_out != len(self.class_names):
            raise ValueError(f"Model outputs {n_out} classes but label map has {len(self.class_names)}.")

    def preprocess(self, image: str | Path | Image.Image) -> np.ndarray:
        """Image -> (1, H, W, 3) float32 batch in [0, 255]."""
        return load_and_resize(image, self.img_size).astype(np.float32)[None, ...]

    def predict(self, image: str | Path | Image.Image, record: dict | None = None) -> Prediction:
        """Classify one photo. ``record`` (age, region, symptoms; see ``src.metadata``) is
        optional and only used by models trained with metadata."""
        meta = metadata.encode(record)[None] if self.uses_metadata else None
        probs = predict_probs(self.model, self.preprocess(image), meta, self.tta)[0]
        idx = int(np.argmax(probs))
        name = self.class_names[idx]
        return Prediction(
            label=name,
            description=self.labels.get("class_descriptions", {}).get(name, name),
            confidence=float(probs[idx]),
            probabilities={c: float(p) for c, p in zip(self.class_names, probs)},
        )


def available_models(models_dir: Path = config.MODELS_DIR) -> list[str]:
    """Names of trained models present in models/."""
    return [name for name, path in config.MODEL_FILES.items() if (models_dir / path.name).exists()]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Classify one skin lesion image (research use only)")
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", default="mobilenetv2", choices=list(config.MODEL_FILES))
    args = parser.parse_args(argv)
    img = validate_and_open(args.image.read_bytes(), args.image.name)
    pred = Predictor(args.model).predict(img)
    print(f"Prediction: {pred.label} ({pred.description}), confidence {pred.confidence:.1%}")
    for c, p in sorted(pred.probabilities.items(), key=lambda kv: -kv[1]):
        print(f"  {c}: {p:.4f}")
    print("\nExperimental research output. Not a medical diagnosis.")


if __name__ == "__main__":
    main()
