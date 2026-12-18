"""Train the custom CNN or MobileNetV2 on the patient-level splits.

Usage (from the project root, after ``python -m src.preprocessing all``):

    python -m src.train --model custom_cnn
    python -m src.train --model mobilenetv2

Outputs:
    models/<model>.keras                 best weights (highest validation macro F1)
    models/class_labels.json             index -> class mapping, shared by the app
    reports/metrics/<model>_history.csv  per-epoch loss / accuracy / macro F1
    reports/figures/<model>_history.png  learning curves
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import keras
import pandas as pd

from src import config
from src.model import BUILDERS, compile_model, unfreeze_top_layers
from src.preprocessing import compute_class_weights, load_split, make_dataset


def save_class_labels(path: Path = config.LABELS_PATH) -> None:
    """Write the label mapping used by ``src.inference`` and the Streamlit app."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "class_names": config.CLASS_NAMES,
        "class_descriptions": config.CLASS_DESCRIPTIONS,
        "malignant_classes": config.MALIGNANT_CLASSES,
        "img_size": config.IMG_SIZE,
        "input_range": [0, 255],
        "note": "Normalisation is built into each model (Rescaling layer).",
        "dataset": "PAD-UFES-20 (https://data.mendeley.com/datasets/zr7vgbcyr2/1)",
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def _callbacks(model_path: Path, log_path: Path,
               best_so_far: float | None = None) -> list[keras.callbacks.Callback]:
    """Early stopping, LR reduction and checkpointing, all on ``config.MONITOR``.

    ``best_so_far`` stops stage 2 from overwriting a better stage-1 checkpoint.
    """
    monitor, mode = config.MONITOR, config.MONITOR_MODE
    return [
        keras.callbacks.EarlyStopping(monitor=monitor, mode=mode, patience=config.EARLY_STOPPING_PATIENCE,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor=monitor, mode=mode, factor=0.5,
                                          patience=config.REDUCE_LR_PATIENCE, min_lr=1e-7, verbose=1),
        keras.callbacks.ModelCheckpoint(str(model_path), monitor=monitor, mode=mode, save_best_only=True,
                                        initial_value_threshold=best_so_far, verbose=1),
        keras.callbacks.CSVLogger(str(log_path), append=log_path.exists()),
    ]


def _best(values: list[float]) -> float:
    return max(values) if config.MONITOR_MODE == "max" else min(values)


def plot_history(history: pd.DataFrame, title: str, out_path: Path) -> None:
    """Save loss, accuracy and macro-F1 learning curves."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, metric in zip(axes, ("loss", "accuracy", "macro_f1")):
        if metric in history:
            ax.plot(history[metric].to_numpy(), label="train")
            ax.plot(history[f"val_{metric}"].to_numpy(), label="validation")
        ax.set_title(metric)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def train(
    model_name: str,
    epochs: int | None = None,
    batch_size: int = config.BATCH_SIZE,
    splits_dir: Path = config.SPLITS_DIR,
    processed_dir: Path = config.PROCESSED_DIR,
    models_dir: Path = config.MODELS_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    weights: str | None = "imagenet",
) -> tuple[keras.Model, pd.DataFrame]:
    """Train ``model_name`` and return (best model, training history).

    ``epochs`` overrides the configured number (for MobileNetV2 it applies to
    each of the two stages); useful for quick tests.
    """
    if model_name not in BUILDERS:
        raise ValueError(f"model must be one of {list(BUILDERS)}")
    config.set_seed()
    models_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics").mkdir(parents=True, exist_ok=True)

    train_df = load_split("train", splits_dir, processed_dir)
    val_df = load_split("val", splits_dir, processed_dir)
    train_ds = make_dataset(train_df, training=True, batch_size=batch_size)
    val_ds = make_dataset(val_df, training=False, batch_size=batch_size)
    class_weight = compute_class_weights(train_df["label"])
    print("Class weights:", {config.CLASS_NAMES[k]: round(v, 3) for k, v in class_weight.items()})

    model_path = models_dir / f"{model_name}.keras"
    log_path = reports_dir / "metrics" / f"{model_name}_history.csv"
    if log_path.exists():
        log_path.unlink()  # start a fresh log for a fresh run

    if model_name == "custom_cnn":
        hp = config.CUSTOM_CNN
        model = compile_model(BUILDERS[model_name](), hp["learning_rate"])
        model.fit(train_ds, validation_data=val_ds, epochs=epochs or hp["epochs"],
                  class_weight=class_weight, callbacks=_callbacks(model_path, log_path))
    else:
        hp = config.MOBILENETV2
        model = BUILDERS[model_name](weights=weights)
        # Stage 1: frozen base, train only the new head
        compile_model(model, hp["head_learning_rate"])
        h1 = model.fit(train_ds, validation_data=val_ds, epochs=epochs or hp["head_epochs"],
                       class_weight=class_weight, callbacks=_callbacks(model_path, log_path))
        # Stage 2: unfreeze top of the base, fine-tune with a much lower LR
        unfreeze_top_layers(model, hp["finetune_from_layer"])
        compile_model(model, hp["finetune_learning_rate"])
        start = len(h1.history["loss"])
        model.fit(train_ds, validation_data=val_ds, initial_epoch=start,
                  epochs=start + (epochs or hp["finetune_epochs"]),
                  class_weight=class_weight,
                  callbacks=_callbacks(model_path, log_path, best_so_far=_best(h1.history[config.MONITOR])))

    # Reload the checkpoint so the returned model is exactly the saved file.
    model = keras.models.load_model(model_path)
    save_class_labels(models_dir / config.LABELS_PATH.name)
    history = pd.read_csv(log_path)
    plot_history(history, f"{model_name} learning curves", reports_dir / "figures" / f"{model_name}_history.png")
    print(f"Saved best model to {model_path}")
    return model, history


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a skin lesion classifier")
    parser.add_argument("--model", choices=list(BUILDERS), required=True)
    parser.add_argument("--epochs", type=int, default=None, help="override configured epochs")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    args = parser.parse_args(argv)
    train(args.model, epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
