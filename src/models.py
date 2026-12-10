"""Transfer-learning models: MobileNetV2 and VGG16 with a small classification head."""

import keras
from keras import layers

from src.config import INPUT_SHAPE, NUM_CLASSES, SEED

ARCHITECTURES = ("mobilenetv2", "vgg16")

# Name of the first base layer that becomes trainable in fine-tuning (stage 2).
# MobileNetV2: layer 107 of 154 onwards, i.e. blocks 12-16 and the final 1x1
#              conv (16 layers with weights, 1.78 M parameters without BatchNorm;
#              unfreeze_top reports 31 because it also counts the ReLU, Add and
#              padding layers in this range, which have no weights).
# VGG16:       only the last convolutional block (block5_conv1..3, 7.08 M parameters).
FINE_TUNE_FROM = {
    "mobilenetv2": "block_12_expand",
    "vgg16": "block5_conv1",
}


@keras.saving.register_keras_serializable(package="galaxy")
class ImageNetPreprocess(layers.Layer):
    """Applies the Keras `preprocess_input` of the chosen backbone inside the model.

    MobileNetV2 expects pixels scaled to [-1, 1]; VGG16 expects BGR channel
    order with the ImageNet channel means subtracted. Keeping this step in the
    model means the saved .keras file takes raw RGB pixels in 0..255, so the
    web app cannot accidentally use a different preprocessing than training.
    """

    def __init__(self, arch, **kwargs):
        super().__init__(**kwargs)
        if arch not in ARCHITECTURES:
            raise ValueError(f"Unknown architecture {arch!r}, expected one of {ARCHITECTURES}")
        self.arch = arch

    def call(self, inputs):
        if self.arch == "mobilenetv2":
            return keras.applications.mobilenet_v2.preprocess_input(inputs)
        return keras.applications.vgg16.preprocess_input(inputs)

    def get_config(self):
        return {**super().get_config(), "arch": self.arch}


def build_augmentation(seed=SEED):
    """Random geometric augmentation, active only during training.

    Galaxies have no "up" direction on the sky, so any rotation and both flips
    produce a valid image of the same class. Zoom is kept small (10 %) so the
    galaxy stays inside the frame. No colour changes: the g/r/z colours carry
    information about the galaxy type (e.g. red smooth vs blue spiral).
    """
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical", seed=seed),
            layers.RandomRotation(0.5, fill_mode="reflect", seed=seed),  # up to +-180 degrees
            layers.RandomZoom(0.1, fill_mode="reflect", seed=seed),
        ],
        name="augmentation",
    )


def build_base(arch, weights="imagenet"):
    """ImageNet backbone without its classifier (include_top=False)."""
    if arch == "mobilenetv2":
        return keras.applications.MobileNetV2(
            include_top=False, weights=weights, input_shape=INPUT_SHAPE)
    if arch == "vgg16":
        return keras.applications.VGG16(
            include_top=False, weights=weights, input_shape=INPUT_SHAPE)
    raise ValueError(f"Unknown architecture {arch!r}, expected one of {ARCHITECTURES}")


def build_model(arch, dropout=0.3, weights="imagenet", seed=SEED):
    """Build the full model: raw image -> augmentation -> preprocess -> base -> head.

    The head is GlobalAveragePooling2D -> Dropout -> Dense(10, softmax).
    Global average pooling turns the 7x7xC feature map into one C-vector, so
    the dense layer has only C*10 weights (12,810 for MobileNetV2, 5,130 for
    VGG16). A Flatten layer would give 7*7*512*10 = 250,890 weights for VGG16
    alone, and many more with a hidden dense layer, which overfits easily.

    The base starts frozen (stage 1). It is called with training=False so its
    BatchNorm layers always use the ImageNet statistics, also after unfreezing.
    """
    base = build_base(arch, weights=weights)
    base.trainable = False

    inputs = keras.Input(shape=INPUT_SHAPE, name="image")  # raw RGB, 0..255
    x = build_augmentation(seed)(inputs)
    x = ImageNetPreprocess(arch, name="preprocess")(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, seed=seed, name="dropout")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="classifier")(x)
    return keras.Model(inputs, outputs, name=f"galaxy_{arch}")


def get_base(model):
    """Return the backbone sub-model inside a model made by `build_model`."""
    for layer in model.layers:
        if isinstance(layer, keras.Model) and layer.name != "augmentation":
            return layer
    raise ValueError("No backbone found in the model")


def unfreeze_top(model, arch):
    """Stage 2: make the top of the backbone trainable, keep BatchNorm frozen.

    Layers from FINE_TUNE_FROM[arch] to the end become trainable, except
    BatchNormalization layers: with only ~12k training images their running
    statistics would be re-estimated on small batches and destroy the
    pre-trained features. Returns the number of trainable layers in the base.
    The model must be compiled again after this call.
    """
    base = get_base(model)
    base.trainable = True
    names = [layer.name for layer in base.layers]
    start = names.index(FINE_TUNE_FROM[arch])
    for i, layer in enumerate(base.layers):
        layer.trainable = i >= start and not isinstance(layer, layers.BatchNormalization)
    return sum(layer.trainable for layer in base.layers)


def count_params(model):
    """Return (total, trainable) parameter counts."""
    trainable = sum(keras.ops.size(w) for w in model.trainable_weights)
    total = sum(keras.ops.size(w) for w in model.weights)
    return int(total), int(trainable)


def export_for_inference(model, arch, path):
    """Save a copy of the model without optimizer state (smaller file for the app).

    A fresh model with the same architecture gets the trained weights and is
    saved uncompiled, so the Adam moment estimates are not stored.
    """
    clean = build_model(arch, weights=None)
    clean.set_weights(model.get_weights())
    clean.save(path)
    return clean
