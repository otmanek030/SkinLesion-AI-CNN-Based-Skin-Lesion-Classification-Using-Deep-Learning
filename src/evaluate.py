"""Evaluate trained models on the held-out test set and compare them.

Usage (from the project root):

    python -m src.evaluate --model custom_cnn
    python -m src.evaluate --model mobilenetv2
    python -m src.evaluate --model mobilenetv2_fusion                # photo + metadata
    python -m src.evaluate --model mobilenetv2_fusion --photo-only   # same model, no metadata given
    python -m src.evaluate --compare          # table of all evaluated models

The test set is used **only here**, after all tuning on the validation set is
finished. Every number written to reports/ is computed from real predictions;
nothing is typed in by hand.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src import config
from src import metadata
from src.inference import needs_metadata, predict_probs
from src.preprocessing import load_split


def predict_split(model, df: pd.DataFrame, meta: np.ndarray | None = None, tta: bool = False) -> np.ndarray:
    """Return class probabilities ``(n_images, n_classes)`` for a split."""
    images = np.stack([np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) for p in df["path"]])
    return predict_probs(model, images, meta, tta)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Accuracy, balanced accuracy, macro/weighted F1, per-class metrics and confusion matrix."""
    y_pred = y_prob.argmax(axis=1)
    labels = list(range(config.NUM_CLASSES))
    report = classification_report(y_true, y_pred, labels=labels, target_names=config.CLASS_NAMES,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    malignant_idx = [config.CLASS_NAMES.index(c) for c in config.MALIGNANT_CLASSES]
    return {
        "n_test_images": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "per_class": {c: {k: float(v) for k, v in report[c].items()} for c in config.CLASS_NAMES},
        "malignant_recall": {config.CLASS_NAMES[i]: float(report[config.CLASS_NAMES[i]]["recall"])
                             for i in malignant_idx},
        "confusion_matrix": cm.tolist(),
    }


def plot_confusion_matrices(cm: np.ndarray, title: str, out_path: Path) -> None:
    """Save raw-count and row-normalised (recall) confusion matrices side by side."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=config.CLASS_NAMES, yticklabels=config.CLASS_NAMES)
    axes[0].set_title("Counts")
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=axes[1],
                xticklabels=config.CLASS_NAMES, yticklabels=config.CLASS_NAMES)
    axes[1].set_title("Normalised by true class (recall)")
    for ax in axes:
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def evaluate(
    model_name: str,
    split: str = "test",
    models_dir: Path = config.MODELS_DIR,
    splits_dir: Path = config.SPLITS_DIR,
    processed_dir: Path = config.PROCESSED_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    raw_dir: Path = config.RAW_DIR,
    photo_only: bool = False,
) -> dict:
    """Evaluate a saved model on a split, write JSON metrics and figures, return the metrics.

    ``photo_only=True`` hides the metadata from a photo + metadata model; its
    files are saved under ``<model>_photo_only``.
    """
    import keras

    model_path = models_dir / f"{model_name}.keras"
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found. Train it first: python -m src.train --model {model_name}")
    model = keras.models.load_model(model_path, compile=False)
    df = load_split(split, splits_dir, processed_dir)
    use_meta = needs_metadata(model) and not photo_only
    tta = model_name in config.TTA_MODELS
    y_prob = predict_split(model, df, metadata.attach(df, raw_dir) if use_meta else None, tta)
    if photo_only:
        model_name = f"{model_name}_photo_only"
    metrics = compute_metrics(df["label"].to_numpy(), y_prob)
    metrics.update({"model": model_name, "split": split, "metadata_used": use_meta, "test_time_augmentation": tta})

    (reports_dir / "metrics").mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "metrics" / f"{model_name}_{split}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    pd.DataFrame(y_prob, columns=config.CLASS_NAMES).assign(
        image_stem=df["image_stem"], true=df[config.LABEL_COLUMN],
        pred=[config.CLASS_NAMES[i] for i in y_prob.argmax(1)],
    ).to_csv(reports_dir / "metrics" / f"{model_name}_{split}_predictions.csv", index=False)
    plot_confusion_matrices(np.array(metrics["confusion_matrix"]), f"{model_name} - {split} set",
                            reports_dir / "figures" / f"{model_name}_{split}_confusion_matrix.png")

    print(f"\n{model_name} on {split} ({metrics['n_test_images']} images)")
    print(f"  accuracy          {metrics['accuracy']:.4f}")
    print(f"  balanced accuracy {metrics['balanced_accuracy']:.4f}")
    print(f"  macro F1          {metrics['macro_f1']:.4f}")
    print(classification_report(df["label"], y_prob.argmax(1), labels=list(range(config.NUM_CLASSES)),
                                target_names=config.CLASS_NAMES, zero_division=0))
    return metrics


COMPARED = ("custom_cnn", "mobilenetv2", "mobilenetv2_fusion_photo_only", "mobilenetv2_fusion",
            "efficientnetb0_fusion_photo_only", "efficientnetb0_fusion",
            "fusion_ensemble_photo_only", "fusion_ensemble")


def compare(model_names=COMPARED, split: str = "test",
            reports_dir: Path = config.REPORTS_DIR) -> pd.DataFrame:
    """Build a comparison table from the saved metric files (missing models are skipped)."""
    rows = []
    for name in model_names:
        path = reports_dir / "metrics" / f"{name}_{split}_metrics.json"
        if not path.exists():
            print(f"[skip] {path} not found")
            continue
        m = json.loads(path.read_text())
        row = {"model": name, "accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"],
               "macro_f1": m["macro_f1"], "weighted_f1": m["weighted_f1"]}
        row.update({f"recall_{c}": m["per_class"][c]["recall"] for c in config.CLASS_NAMES})
        rows.append(row)
    table = pd.DataFrame(rows)
    if not table.empty:
        table.to_csv(reports_dir / "metrics" / f"model_comparison_{split}.csv", index=False)
        print(table.round(4).to_string(index=False))
    return table


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate skin lesion classifiers")
    parser.add_argument("--model", choices=list(config.MODEL_FILES))
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--compare", action="store_true", help="compare all evaluated models")
    parser.add_argument("--photo-only", action="store_true", help="hide the metadata from the model")
    args = parser.parse_args(argv)
    if args.compare:
        compare(split=args.split)
    elif args.model:
        evaluate(args.model, split=args.split, photo_only=args.photo_only)
    else:
        parser.error("give --model or --compare")


if __name__ == "__main__":
    main()
