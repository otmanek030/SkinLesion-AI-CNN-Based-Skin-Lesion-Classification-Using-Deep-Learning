"""Train the photo + patient metadata models (three stages).

    python -m src.train_fusion --backbone mobilenetv2
    python -m src.train_fusion --backbone efficientnetb0
    python -m src.train_fusion --ensemble                             # average of the two
    python -m src.train_fusion --backbone mobilenetv2 --no-pretrain   # PAD-UFES-20 only

Stage 0  pretrain the backbone on MILK10k clinical close-ups (separate dataset, see src/milk10k.py)
Stage 1  PAD-UFES-20, backbone frozen: train the metadata branch and the fusion head
Stage 2  PAD-UFES-20, top of the backbone unfrozen, low learning rate

The loss is a class-weighted focal loss: class weights raise the cost of missing
a rare class (MEL, SCC), the focal term lowers the weight of easy images. Model
selection uses the PAD-UFES-20 validation set only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from src import config, metadata
from src.model import build_backbone, build_fusion, set_backbone_trainable
from src.preprocessing import compute_class_weights, load_split
from src.train import plot_history, save_class_labels

HP = config.FUSION


def build_augmenter() -> keras.Sequential:
    """Any rotation is valid for a skin photo; zoom and light vary between phones. No hue change."""
    return keras.Sequential([
        keras.layers.RandomFlip("horizontal_and_vertical"),
        keras.layers.RandomRotation(0.5, fill_mode="reflect"),
        keras.layers.RandomZoom((-0.25, 0.1), fill_mode="reflect"),
        keras.layers.RandomTranslation(0.05, 0.05, fill_mode="reflect"),
        keras.layers.RandomBrightness(0.15, value_range=(0, 255)),
        keras.layers.RandomContrast(0.15),
    ], name="augmentation")


def make_dataset(df: pd.DataFrame, meta: np.ndarray | None, training: bool,
                 batch_size: int = config.BATCH_SIZE):
    """``tf.data`` of ({image, metadata}, one-hot label), or (image, label) if ``meta`` is None.

    In training, ``metadata_dropout`` of the rows get the all-zero "no metadata"
    vector, so the model also learns to work from the photo alone.
    """
    import tensorflow as tf

    m = np.zeros((len(df), 1), np.float32) if meta is None else meta.astype(np.float32)
    y = tf.one_hot(df["label"].to_numpy(), config.NUM_CLASSES)

    def load(path, m, y):
        img = tf.io.decode_png(tf.io.read_file(path), channels=3)
        return tf.ensure_shape(img, config.IMG_SHAPE), m, y

    ds = tf.data.Dataset.from_tensor_slices((df["path"].to_numpy(dtype=object).astype(str), m, y))
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).cache()  # uint8: ~150 KB per image
    if training:
        ds = ds.shuffle(len(df), seed=config.SEED, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    augment = build_augmenter() if training else None

    def finish(x, m, y):
        x = tf.cast(x, tf.float32)
        if training:
            x = tf.clip_by_value(augment(x, training=True), 0.0, 255.0)
            keep = tf.random.uniform((tf.shape(m)[0], 1)) >= HP["metadata_dropout"]
            m = m * tf.cast(keep, tf.float32)
        return (x, y) if meta is None else ({"image": x, "metadata": m}, y)

    return ds.map(finish, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def compile_model(model: keras.Model, learning_rate: float, labels, loss: str = "focal",
                  power: float = config.CLASS_WEIGHT_POWER) -> None:
    weights = compute_class_weights(labels, power)
    alpha = [weights[c] for c in range(config.NUM_CLASSES)]
    gamma = HP["focal_gamma"] if loss == "focal" else 0.0  # gamma 0 = weighted cross-entropy
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss=keras.losses.CategoricalFocalCrossentropy(alpha=alpha, gamma=gamma),
        metrics=[keras.metrics.CategoricalAccuracy(name="accuracy"),
                 keras.metrics.F1Score(average="macro", name="macro_f1")],
    )


def _fit(model, train_ds, val_ds, epochs: int, history: list, patience: int | None = None) -> float:
    """Train, keep the weights of the best validation macro F1, return that score."""
    patience = patience or HP["early_stopping_patience"]
    h = model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=2, callbacks=[
        keras.callbacks.EarlyStopping(monitor=config.MONITOR, mode="max", patience=patience,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor=config.MONITOR, mode="max", factor=0.5, patience=4),
    ])
    history.append(pd.DataFrame(h.history))
    return max(h.history[config.MONITOR])


def pretrain_backbone(name: str, models_dir: Path = config.MODELS_DIR, epochs: int | None = None) -> keras.Model:
    """Stage 0: fit the backbone on MILK10k close-ups and drop the head. Cached in ``models/``."""
    from src import milk10k

    backbone = build_backbone(name)
    cache = models_dir / f"{name}_milk10k.weights.h5"
    if cache.exists():
        print(f"Stage 0: using {cache.name}")
        backbone.load_weights(cache)
        return backbone
    train_df, val_df = milk10k.train_val_split(milk10k.prepare())
    train_ds, val_ds = make_dataset(train_df, None, True), make_dataset(val_df, None, False)
    x = keras.layers.Dropout(HP["dropout"])(backbone.output)
    model = keras.Model(backbone.input, keras.layers.Dense(config.NUM_CLASSES, activation="softmax")(x))
    history: list = []
    set_backbone_trainable(backbone, None)
    compile_model(model, HP["head_learning_rate"], train_df["label"])
    _fit(model, train_ds, val_ds, epochs or HP["pretrain_head_epochs"], history)
    set_backbone_trainable(backbone, config.FINETUNE_FROM[name])
    compile_model(model, 1e-4, train_df["label"])
    best = _fit(model, train_ds, val_ds, epochs or HP["pretrain_epochs"], history, patience=4)
    print(f"Stage 0 done: MILK10k validation macro F1 {best:.3f} (not a project result)")
    backbone.save_weights(cache)
    return backbone


def train_fusion(
    backbone_name: str = "mobilenetv2",
    pretrain: bool = True,
    use_metadata: bool = True,
    loss: str = "focal",
    learning_rate: float = HP["finetune_learning_rate"],
    epochs: int | None = None,
    seed: int = config.SEED,
    out_name: str | None = None,
    raw_dir: Path = config.RAW_DIR,
    splits_dir: Path = config.SPLITS_DIR,
    processed_dir: Path = config.PROCESSED_DIR,
    models_dir: Path = config.MODELS_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    weights: str | None = "imagenet",
) -> tuple[keras.Model, pd.DataFrame]:
    """Run the three stages and save ``models/<backbone>_fusion.keras``.

    ``use_metadata=False`` feeds the "no metadata" vector everywhere (ablation).
    ``epochs`` overrides every stage, for quick tests.
    """
    config.set_seed(seed)
    out_name = out_name or f"{backbone_name}_fusion"
    models_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics").mkdir(parents=True, exist_ok=True)

    data = {}
    for split in ("train", "val"):
        df = load_split(split, splits_dir, processed_dir)
        meta = metadata.attach(df, raw_dir)
        data[split] = (df, meta if use_metadata else np.zeros_like(meta))
    labels = data["train"][0]["label"]
    train_ds, val_ds = make_dataset(*data["train"], True), make_dataset(*data["val"], False)

    backbone = pretrain_backbone(backbone_name, models_dir, epochs) if pretrain \
        else build_backbone(backbone_name, weights)
    model = build_fusion(backbone, metadata.METADATA_DIM)
    history: list = []

    print("Stage 1: frozen backbone")
    set_backbone_trainable(backbone, None)
    compile_model(model, HP["head_learning_rate"], labels, loss, HP["class_weight_power"])
    best1 = _fit(model, train_ds, val_ds, epochs or HP["head_epochs"], history)
    stage1 = model.get_weights()

    print("Stage 2: top of the backbone unfrozen")
    set_backbone_trainable(backbone, config.FINETUNE_FROM[backbone_name])
    compile_model(model, learning_rate, labels, loss, HP["class_weight_power"])
    best2 = _fit(model, train_ds, val_ds, epochs or HP["finetune_epochs"], history)
    if best2 < best1:
        print("Stage 2 did not improve validation macro F1; keeping stage 1.")
        model.set_weights(stage1)

    model.save(models_dir / f"{out_name}.keras")
    save_class_labels(models_dir / config.LABELS_PATH.name)
    hist = pd.concat(history, ignore_index=True)
    hist.to_csv(reports_dir / "metrics" / f"{out_name}_history.csv", index_label="epoch")
    plot_history(hist, f"{out_name} learning curves", reports_dir / "figures" / f"{out_name}_history.png")
    print(f"Saved {out_name}: best validation macro F1 {max(best1, best2):.3f}")
    return model, hist


def build_ensemble(names=("mobilenetv2_fusion", "efficientnetb0_fusion"),
                   models_dir: Path = config.MODELS_DIR) -> keras.Model:
    """Average the probabilities of the trained fusion models, saved as one ordinary
    ``.keras`` file (``fusion_ensemble``) so evaluation and the app need no special case."""
    image = keras.Input(shape=config.IMG_SHAPE, name="image")
    meta = keras.Input(shape=(metadata.METADATA_DIM,), name="metadata")
    outputs = []
    for name in names:
        member = keras.models.load_model(models_dir / f"{name}.keras", compile=False)
        member.name = name
        outputs.append(member({"image": image, "metadata": meta}))
    model = keras.Model([image, meta], keras.layers.Average(name="probabilities")(outputs), name="fusion_ensemble")
    model.save(models_dir / "fusion_ensemble.keras")
    return model


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a photo + metadata model")
    parser.add_argument("--backbone", choices=list(config.FINETUNE_FROM), default="mobilenetv2")
    parser.add_argument("--no-pretrain", action="store_true", help="skip the MILK10k stage")
    parser.add_argument("--no-metadata", action="store_true", help="photo only (ablation)")
    parser.add_argument("--loss", choices=["focal", "ce"], default="focal")
    parser.add_argument("--learning-rate", type=float, default=HP["finetune_learning_rate"])
    parser.add_argument("--epochs", type=int, default=None, help="override every stage")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--name", default=None, help="output name (default <backbone>_fusion)")
    parser.add_argument("--ensemble", action="store_true", help="combine the two trained models, no training")
    a = parser.parse_args(argv)
    if a.ensemble:
        build_ensemble()
        return
    train_fusion(a.backbone, not a.no_pretrain, not a.no_metadata, a.loss, a.learning_rate,
                 a.epochs, a.seed, a.name)


if __name__ == "__main__":
    main()
