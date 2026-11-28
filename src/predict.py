"""Predicting the class of a single galaxy image (used by the tests and the web app)."""

from dataclasses import dataclass

import numpy as np
from PIL import Image

from src.config import CLASS_NAMES, NUM_CLASSES
from src.data import resize_images

# Smaller images carry too little detail to be resized to 224x224 sensibly.
MIN_IMAGE_SIDE = 32


@dataclass
class Prediction:
    class_id: int
    class_name: str
    confidence: float
    top_k: list            # [(class name, probability), ...], highest first
    probabilities: np.ndarray  # shape (10,), sums to 1


def load_model(path):
    """Load a trained .keras model.

    Importing src.models registers the custom ImageNetPreprocess layer, which
    Keras needs to rebuild the saved model.
    """
    import keras

    import src.models  # noqa: F401  (registers ImageNetPreprocess)

    return keras.models.load_model(path)


def center_crop_square(image):
    """Crop the largest centred square, so non-square uploads are not stretched.

    Galaxy10 images are square with the galaxy in the centre, so for them
    this does nothing.
    """
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side))


def preprocess_image(image):
    """Turn a PIL image into a (1, 224, 224, 3) float32 batch with pixels in 0..255.

    Any mode (greyscale, RGBA, palette) is converted to RGB. Scaling to the
    range the backbone expects happens inside the model, as in training.
    """
    if not isinstance(image, Image.Image):
        raise TypeError(
            f"Expected a PIL.Image.Image, got {type(image).__name__}. "
            "Open the file first, e.g. Image.open(path).")
    width, height = image.size
    if min(width, height) < MIN_IMAGE_SIDE:
        raise ValueError(
            f"Image is too small ({width}x{height}); "
            f"both sides must be at least {MIN_IMAGE_SIDE} pixels.")

    image = center_crop_square(image.convert("RGB"))
    array = np.asarray(image, dtype=np.uint8)
    return resize_images(array[np.newaxis]).numpy()


def predict_image(model, image, top_k=3):
    """Classify one PIL image.

    Returns a Prediction with the most likely class, its probability
    (confidence), the top-k classes and all ten probabilities.
    """
    if not 1 <= top_k <= NUM_CLASSES:
        raise ValueError(f"top_k must be between 1 and {NUM_CLASSES}, got {top_k}")

    batch = preprocess_image(image)
    probs = np.asarray(model(batch, training=False))[0].astype(np.float64)
    if probs.shape != (NUM_CLASSES,):
        raise ValueError(f"Model returned shape {probs.shape}, expected ({NUM_CLASSES},)")

    order = np.argsort(probs)[::-1]
    best = int(order[0])
    return Prediction(
        class_id=best,
        class_name=CLASS_NAMES[best],
        confidence=float(probs[best]),
        top_k=[(CLASS_NAMES[i], float(probs[i])) for i in order[:top_k]],
        probabilities=probs,
    )
