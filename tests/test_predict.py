"""Tests for src.predict.

Most tests use a tiny stand-in model with the same input and output as the
real one (224x224x3 raw pixels -> 10 softmax probabilities), so they run in
seconds and do not need the trained model or the ImageNet weights. The last
test loads the trained model from models/ if it is present.
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.config import CLASS_NAMES, INPUT_SHAPE, NUM_CLASSES
from src.predict import MIN_IMAGE_SIDE, load_model, predict_image, preprocess_image

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


@pytest.fixture(scope="module")
def tiny_model():
    import keras

    keras.utils.set_random_seed(0)
    inputs = keras.Input(shape=INPUT_SHAPE)
    x = keras.layers.Rescaling(1 / 255)(inputs)
    x = keras.layers.Conv2D(4, 3, strides=4, activation="relu")(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    outputs = keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return keras.Model(inputs, outputs)


def random_image(size=(256, 256), mode="RGB", seed=0):
    rng = np.random.default_rng(seed)
    channels = {"RGB": 3, "RGBA": 4}.get(mode)
    shape = (size[1], size[0], channels) if channels else (size[1], size[0])
    return Image.fromarray(rng.integers(0, 256, shape, dtype=np.uint8), mode=mode)


def test_class_names():
    assert len(CLASS_NAMES) == NUM_CLASSES == 10
    assert len(set(CLASS_NAMES)) == 10


def test_preprocess_shape_and_range():
    batch = preprocess_image(random_image())
    assert batch.shape == (1, *INPUT_SHAPE)
    assert batch.dtype == np.float32
    assert 0.0 <= batch.min() and batch.max() <= 255.0


def test_output_structure(tiny_model):
    result = predict_image(tiny_model, random_image())
    assert result.probabilities.shape == (NUM_CLASSES,)
    assert 0 <= result.class_id < NUM_CLASSES
    assert result.class_name == CLASS_NAMES[result.class_id]
    assert len(result.top_k) == 3
    assert result.top_k[0] == (result.class_name, result.confidence)


def test_probabilities_sum_to_one(tiny_model):
    result = predict_image(tiny_model, random_image(seed=1))
    assert np.isclose(result.probabilities.sum(), 1.0, atol=1e-5)
    assert np.all(result.probabilities >= 0)


def test_top_k_sorted(tiny_model):
    result = predict_image(tiny_model, random_image(seed=2), top_k=5)
    probs = [p for _, p in result.top_k]
    assert len(probs) == 5
    assert probs == sorted(probs, reverse=True)
    assert np.isclose(result.confidence, result.probabilities.max())


@pytest.mark.parametrize("mode", ["L", "RGBA"])
def test_other_colour_modes_are_converted(tiny_model, mode):
    result = predict_image(tiny_model, random_image(mode=mode))
    assert result.probabilities.shape == (NUM_CLASSES,)


def test_non_square_image(tiny_model):
    result = predict_image(tiny_model, random_image(size=(400, 250)))
    assert np.isclose(result.probabilities.sum(), 1.0, atol=1e-5)


def test_same_image_same_prediction(tiny_model):
    image = random_image(seed=3)
    first = predict_image(tiny_model, image).probabilities
    second = predict_image(tiny_model, image).probabilities
    np.testing.assert_allclose(first, second)


@pytest.mark.parametrize("bad_input", ["galaxy.jpg", None, np.zeros((224, 224, 3))])
def test_wrong_type_raises_clear_error(tiny_model, bad_input):
    with pytest.raises(TypeError, match="PIL.Image.Image"):
        predict_image(tiny_model, bad_input)


def test_too_small_image_raises(tiny_model):
    small = random_image(size=(MIN_IMAGE_SIDE - 1, MIN_IMAGE_SIDE - 1))
    with pytest.raises(ValueError, match="too small"):
        predict_image(tiny_model, small)


def test_invalid_top_k(tiny_model):
    with pytest.raises(ValueError, match="top_k"):
        predict_image(tiny_model, random_image(), top_k=0)


@pytest.mark.skipif(not list(MODELS_DIR.glob("*.keras")), reason="no trained model in models/")
def test_trained_model():
    model = load_model(sorted(MODELS_DIR.glob("*.keras"))[0])
    result = predict_image(model, random_image(seed=4))
    assert np.isclose(result.probabilities.sum(), 1.0, atol=1e-4)
    assert result.class_name in CLASS_NAMES
