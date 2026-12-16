"""Tests for wrong and borderline inputs of the web app (src.ood, src.explain).

The tests with the trained model and the fitted detector are skipped when
models/mobilenetv2.keras or models/galaxy_detector.npz is missing.
"""

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.config import CLASS_NAMES, INPUT_SHAPE, MODELS_DIR, NUM_CLASSES, REPO_ROOT
from src.explain import analyse, extract_features, overlay_heatmap
from src.ood import (GalaxyDetector, InvalidImageError, assess, blank_image_reason,
                     open_upload)
from src.predict import MIN_IMAGE_SIDE, preprocess_image

EXAMPLES = sorted((REPO_ROOT / "app" / "examples").glob("*.jpg"))
NOT_GALAXIES = sorted((Path(__file__).parent / "data" / "not_galaxies").glob("*.jpg"))
MODEL_PATH = MODELS_DIR / "mobilenetv2.keras"
DETECTOR_PATH = MODELS_DIR / "galaxy_detector.npz"
needs_trained = pytest.mark.skipif(not (MODEL_PATH.exists() and DETECTOR_PATH.exists()),
                                   reason="trained model or detector not available")


def to_bytes(image, fmt="PNG"):
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def text_page():
    image = Image.new("RGB", (400, 400), "white")
    draw = ImageDraw.Draw(image)
    for line in range(15):
        draw.text((20, 20 + 24 * line), "The quick brown fox jumps over the lazy dog", fill="black")
    return image


# ---------------------------------------------------------------- file checks
def test_empty_file_is_rejected():
    with pytest.raises(InvalidImageError, match="empty"):
        open_upload(b"")


@pytest.mark.parametrize("data", [b"hello, this is a text file", b"%PDF-1.7\n" + b"0" * 500, bytes(range(256)) * 4])
def test_non_image_bytes_are_rejected(data):
    with pytest.raises(InvalidImageError, match="not a readable image"):
        open_upload(data)


def test_huge_image_is_rejected_before_decoding():
    # 7000 x 7000 = 49 million pixels, above MAX_PIXELS, but a small PNG file.
    data = to_bytes(Image.new("L", (7000, 7000), 0))
    with pytest.raises(InvalidImageError, match="too large"):
        open_upload(data)


def test_exif_rotation_is_applied():
    image = Image.new("RGB", (80, 40), "black")
    exif = Image.Exif()
    exif[0x0112] = 6   # "rotate 90 degrees clockwise" as stored by phone cameras
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    assert open_upload(buffer.getvalue()).size == (40, 80)


def test_truncated_image_is_rejected():
    rng = np.random.default_rng(0)
    data = to_bytes(Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)), "JPEG")
    with pytest.raises(InvalidImageError):
        open_upload(data[: len(data) // 2])


@pytest.mark.parametrize("size", [(10, 10), (MIN_IMAGE_SIDE - 1, 300), (1, 1)])
def test_too_small_image_is_rejected(size):
    with pytest.raises(InvalidImageError, match="too small"):
        open_upload(to_bytes(Image.new("RGB", size, "gray")))


@pytest.mark.parametrize("mode", ["L", "RGBA", "P"])
def test_valid_image_is_opened_as_rgb(mode):
    image = open_upload(to_bytes(Image.new(mode, (64, 80))))
    assert image.mode == "RGB" and image.size == (64, 80)


def test_16_bit_greyscale_png_is_scaled_not_clipped():
    grey = np.linspace(0, 255, 64 * 80).reshape(80, 64).astype(np.uint8)
    image = open_upload(to_bytes(Image.fromarray(grey.astype(np.uint16) * 257)))
    assert image.mode == "RGB" and image.size == (64, 80)
    assert np.array_equal(np.asarray(image)[..., 0], grey)


@pytest.mark.parametrize("colour", ["black", "white", (40, 90, 200)])
def test_flat_colour_is_reported(colour):
    assert blank_image_reason(Image.new("RGB", (256, 256), colour))


def test_text_page_is_not_flat():
    assert blank_image_reason(text_page()) == ""


# ---------------------------------------------------------------- detector
def test_detector_threshold_and_save_load(tmp_path):
    rng = np.random.default_rng(0)
    means = rng.normal(0, 5, (3, 8))
    labels = np.repeat(np.arange(3), 300)
    train = means[labels] + rng.normal(size=(900, 8))
    val = means[np.repeat(np.arange(3), 100)] + rng.normal(size=(300, 8))
    detector = GalaxyDetector.fit(train, labels, val, quantile=0.99)

    assert np.mean(detector.is_galaxy(val)) == pytest.approx(0.99, abs=0.01)
    assert not detector.is_galaxy(means[0] + 50).any()          # far away from every class

    path = tmp_path / "detector.npz"
    detector.save(path)
    loaded = GalaxyDetector.load(path)
    assert loaded.threshold == detector.threshold
    np.testing.assert_allclose(loaded.distance(val), detector.distance(val))


# ---------------------------------------------------------------- Grad-CAM pass
@pytest.fixture(scope="module")
def tiny_model():
    """Same layer structure as the trained model, but tiny and random."""
    import keras

    from src.models import ImageNetPreprocess

    keras.utils.set_random_seed(0)
    backbone_in = keras.Input(shape=INPUT_SHAPE)
    backbone_out = keras.layers.Conv2D(8, 3, strides=32, activation="relu")(backbone_in)
    backbone = keras.Model(backbone_in, backbone_out, name="tiny_backbone")
    inputs = keras.Input(shape=INPUT_SHAPE)
    x = keras.Sequential([keras.layers.RandomFlip()], name="augmentation")(inputs)
    x = ImageNetPreprocess("mobilenetv2", name="preprocess")(x)
    x = backbone(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.3)(x)
    return keras.Model(inputs, keras.layers.Dense(NUM_CLASSES, activation="softmax")(x))


def test_analyse_matches_full_model(tiny_model):
    batch = preprocess_image(text_page())
    result = analyse(tiny_model, batch)
    np.testing.assert_allclose(result.probabilities, np.asarray(tiny_model(batch, training=False))[0], atol=1e-6)
    assert result.features.shape == (8,)
    np.testing.assert_allclose(extract_features(tiny_model, batch)[0], result.features, atol=1e-6)
    assert result.heatmap.shape == (7, 7)
    assert result.heatmap.min() >= 0 and result.heatmap.max() <= 1


def test_overlay_keeps_image_shape():
    image = np.zeros((224, 224, 3), np.uint8)
    out = overlay_heatmap(image, np.random.default_rng(0).random((7, 7)))
    assert out.shape == image.shape and out.dtype == np.uint8


# ---------------------------------------------------------------- trained model and detector
@pytest.fixture(scope="module")
def trained():
    from src.predict import load_model

    return load_model(MODEL_PATH), GalaxyDetector.load(DETECTOR_PATH)


def verdict_for(trained, image):
    model, detector = trained
    result = analyse(model, preprocess_image(image))
    return result, assess(image, result.features[np.newaxis], detector)


@needs_trained
def test_there_is_one_example_per_class():
    assert sorted(int(p.name.split("_")[0]) for p in EXAMPLES) == list(range(NUM_CLASSES))


@needs_trained
@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_example_galaxies_are_accepted_and_classified(trained, path):
    image = open_upload(path.read_bytes())
    result, verdict = verdict_for(trained, image)
    assert verdict.is_galaxy, verdict
    assert CLASS_NAMES[int(result.probabilities.argmax())] == CLASS_NAMES[int(path.name.split("_")[0])]


@needs_trained
def test_16_bit_version_of_an_example_gets_the_same_class(trained):
    path = EXAMPLES[9]
    grey = np.asarray(Image.open(path).convert("L"))
    as_8bit, _ = verdict_for(trained, open_upload(to_bytes(Image.fromarray(grey))))
    as_16bit, verdict = verdict_for(trained, open_upload(to_bytes(Image.fromarray(grey.astype(np.uint16) * 257))))
    assert verdict.is_galaxy, verdict
    assert int(as_16bit.probabilities.argmax()) == int(as_8bit.probabilities.argmax())


@needs_trained
@pytest.mark.parametrize("path", NOT_GALAXIES, ids=lambda p: p.stem)
def test_real_non_galaxy_photos_are_rejected(trained, path):
    _, verdict = verdict_for(trained, open_upload(path.read_bytes()))
    assert not verdict.is_galaxy
    assert verdict.distance > trained[1].threshold


@needs_trained
@pytest.mark.parametrize("make", [
    text_page,
    lambda: Image.fromarray(np.random.default_rng(1).integers(0, 256, (256, 256, 3), dtype=np.uint8)),
    lambda: Image.new("RGB", (256, 256), "white"),
    lambda: Image.new("RGB", (256, 256), "black"),
], ids=["text", "noise", "white", "black"])
def test_synthetic_non_galaxies_are_rejected(trained, make):
    _, verdict = verdict_for(trained, make())
    assert not verdict.is_galaxy


def test_image_refused_by_pil_as_too_big_is_reported_as_too_large(monkeypatch):
    # PIL raises DecompressionBombError for images above 2 x MAX_IMAGE_PIXELS (about 179 million pixels)
    # before our own size check; a lower limit makes a small test image trigger the same path.
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)
    data = to_bytes(Image.new("L", (300, 300), 0))
    with pytest.raises(InvalidImageError, match="too large"):
        open_upload(data)
