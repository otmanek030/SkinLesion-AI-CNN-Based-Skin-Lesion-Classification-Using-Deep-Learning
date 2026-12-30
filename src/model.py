"""Model definitions: a custom CNN baseline and MobileNetV2 transfer learning.

Both models take a ``(224, 224, 3)`` float tensor with pixel values in
[0, 255] and output softmax probabilities over the 6 classes. Each model
normalises its own input with a ``Rescaling`` layer, so the saved ``.keras``
file is self-contained: the app only needs ``preprocessing.load_and_resize``.
"""

from __future__ import annotations

import keras
from keras import layers, regularizers

from src import config


def _conv_block(x, filters: int, l2: float, name: str):
    """Conv -> BatchNorm -> ReLU (twice), then 2x2 max-pooling."""
    for i in (1, 2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                          kernel_regularizer=regularizers.l2(l2), name=f"{name}_conv{i}")(x)
        x = layers.BatchNormalization(name=f"{name}_bn{i}")(x)
        x = layers.Activation("relu", name=f"{name}_relu{i}")(x)
    return layers.MaxPooling2D(2, name=f"{name}_pool")(x)


def build_custom_cnn(
    num_classes: int = config.NUM_CLASSES,
    input_shape: tuple[int, int, int] = config.IMG_SHAPE,
    dropout: float = config.CUSTOM_CNN["dropout"],
    l2: float = config.CUSTOM_CNN["l2"],
) -> keras.Model:
    """Custom CNN trained from scratch.

    Design choices:
      * 4 convolutional blocks (32 -> 64 -> 128 -> 256 filters): each block halves
        the spatial size and doubles the number of feature maps, a standard
        VGG-style progression.
      * Batch normalisation stabilises and speeds up training.
      * Global average pooling instead of Flatten keeps the parameter count low
        (important with only ~1,600 training images) and reduces overfitting.
      * Dropout + L2 weight decay as regularisation.
    """
    inputs = keras.Input(shape=input_shape, name="image")
    x = layers.Rescaling(1.0 / 255, name="normalize_0_1")(inputs)
    for i, filters in enumerate((32, 64, 128, 256), start=1):
        x = _conv_block(x, filters, l2, name=f"block{i}")
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(l2), name="fc")(x)
    x = layers.Dropout(dropout / 2, name="dropout_fc")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probabilities")(x)
    return keras.Model(inputs, outputs, name="custom_cnn")


def build_mobilenetv2(
    num_classes: int = config.NUM_CLASSES,
    input_shape: tuple[int, int, int] = config.IMG_SHAPE,
    dropout: float = config.MOBILENETV2["dropout"],
    weights: str | None = "imagenet",
) -> keras.Model:
    """MobileNetV2 pretrained on ImageNet, with a new classification head.

    The base starts **frozen** (stage 1). Call ``unfreeze_top_layers`` for
    stage 2 fine-tuning. MobileNetV2 expects inputs in [-1, 1], hence the
    ``Rescaling(1/127.5, offset=-1)`` layer (identical to
    ``keras.applications.mobilenet_v2.preprocess_input``).
    """
    base = keras.applications.MobileNetV2(input_shape=input_shape, include_top=False, weights=weights)
    base.trainable = False

    inputs = keras.Input(shape=input_shape, name="image")
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="normalize_-1_1")(inputs)
    # training=False keeps BatchNorm layers in inference mode even when the
    # base is later unfrozen; recommended for fine-tuning on small datasets.
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probabilities")(x)
    return keras.Model(inputs, outputs, name="mobilenetv2_transfer")


def build_backbone(name: str, weights: str | None = "imagenet") -> keras.Model:
    """``image`` in [0, 255] -> pooled feature vector, normalisation included.

    Kept as one nested model so that weights pretrained on MILK10k (stage 0) can
    be moved into the fusion model.
    """
    image = keras.Input(shape=config.IMG_SHAPE, name="image")
    if name == "mobilenetv2":
        base = keras.applications.MobileNetV2(input_shape=config.IMG_SHAPE, include_top=False, weights=weights)
        x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="normalize_-1_1")(image)
    elif name == "efficientnetb0":
        # EfficientNet has its own normalisation layers and expects [0, 255]
        base = keras.applications.EfficientNetB0(input_shape=config.IMG_SHAPE, include_top=False, weights=weights)
        x = image
    else:
        raise ValueError(f"unknown backbone {name!r}")
    x = base(x, training=False)  # BatchNorm always in inference mode
    return keras.Model(image, layers.GlobalAveragePooling2D(name="gap")(x), name=f"{name}_backbone")


def set_backbone_trainable(backbone: keras.Model, from_layer: int | None) -> None:
    """Freeze the backbone (``None``) or unfreeze it from ``from_layer`` on (never BatchNorm)."""
    base = get_base(backbone)
    backbone.trainable = True
    for i, layer in enumerate(base.layers):
        layer.trainable = (from_layer is not None and i >= from_layer
                           and not isinstance(layer, layers.BatchNormalization))


def build_fusion(backbone: keras.Model, metadata_dim: int, num_classes: int = config.NUM_CLASSES,
                 dropout: float = config.FUSION["dropout"]) -> keras.Model:
    """Late fusion: image features and a small metadata network, joined before the classifier.

    Both branches are projected to compact vectors first, so the 1,280 image
    features do not drown the 22 metadata values.
    """
    image = keras.Input(shape=config.IMG_SHAPE, name="image")
    meta = keras.Input(shape=(metadata_dim,), name="metadata")
    x = layers.Dropout(dropout, name="image_dropout")(backbone(image))
    x = layers.Dense(128, activation="relu", name="image_fc")(x)
    m = layers.Dense(32, activation="relu", name="metadata_fc")(meta)
    z = layers.Concatenate(name="fusion")([x, m])
    z = layers.Dropout(dropout, name="fusion_dropout")(z)
    z = layers.Dense(64, activation="relu", name="fusion_fc")(z)
    out = layers.Dense(num_classes, activation="softmax", name="probabilities")(z)
    return keras.Model([image, meta], out, name=f"{backbone.name}_fusion")


def get_base(model: keras.Model) -> keras.Model:
    """Return the nested MobileNetV2 base model."""
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            return layer
    raise ValueError("No nested base model found")


def unfreeze_top_layers(model: keras.Model, from_layer: int = config.MOBILENETV2["finetune_from_layer"]) -> None:
    """Unfreeze base layers from ``from_layer`` onwards (BatchNorm stays frozen)."""
    base = get_base(model)
    base.trainable = True
    for i, layer in enumerate(base.layers):
        layer.trainable = i >= from_layer and not isinstance(layer, layers.BatchNormalization)


def compile_model(model: keras.Model, learning_rate: float) -> keras.Model:
    """Adam + categorical cross-entropy, tracking accuracy and macro F1."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss=keras.losses.CategoricalCrossentropy(),
        metrics=[
            keras.metrics.CategoricalAccuracy(name="accuracy"),
            keras.metrics.F1Score(average="macro", name="macro_f1"),
        ],
    )
    return model


BUILDERS = {"custom_cnn": build_custom_cnn, "mobilenetv2": build_mobilenetv2}


if __name__ == "__main__":
    for name, builder in BUILDERS.items():
        m = builder()
        print(f"{name}: {m.count_params():,} parameters")
        m.summary()
