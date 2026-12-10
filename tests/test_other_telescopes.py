"""Tests for the second chance given to galaxy photos from other telescopes (src.ood).

The tests with real photos are skipped when the trained model, the detector or
models/other_telescope_check.npz is missing.
"""

import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.config import MODELS_DIR
from src.ood import (GALAXY10_LIKE, OTHER_TELESCOPE, GalaxyDetector, OtherTelescopeCheck, assess,
                     dark_border_fraction, open_upload)

DATA = Path(__file__).parent / "data"
OTHER_PHOTOS = sorted((DATA / "other_telescopes").glob("*.jpg"))
NOT_GALAXIES = sorted((DATA / "not_galaxies").glob("*.jpg"))
MODEL_PATH = MODELS_DIR / "mobilenetv2.keras"
DETECTOR_PATH = MODELS_DIR / "galaxy_detector.npz"
CHECK_PATH = MODELS_DIR / "other_telescope_check.npz"
needs_trained = pytest.mark.skipif(not (MODEL_PATH.exists() and DETECTOR_PATH.exists() and CHECK_PATH.exists()),
                                   reason="trained model, detector or other-telescope check not available")


def galaxy_like_image(size=224, background=5):
    """A bright blob in the middle of a dark frame."""
    y, x = np.mgrid[:size, :size]
    blob = 230 * np.exp(-((x - size / 2) ** 2 + (y - size / 2) ** 2) / (2 * (size / 8) ** 2))
    grey = np.clip(background + blob, 0, 255)
    return np.repeat(grey[..., None], 3, axis=2)


# ---------------------------------------------------------------- dark border
def test_dark_border_of_a_black_frame_is_one():
    assert dark_border_fraction(galaxy_like_image()) == 1.0


def test_dark_border_of_a_white_image_is_zero():
    assert dark_border_fraction(np.full((224, 224, 3), 255.0)) == 0.0


def test_dark_border_ignores_the_centre():
    image = np.full((224, 224, 3), 255.0)
    image[:22] = image[-22:] = image[:, :22] = image[:, -22:] = 0
    assert dark_border_fraction(image) == 1.0


# ---------------------------------------------------------------- the SVM check itself
@pytest.fixture(scope="module")
def toy_check():
    rng = np.random.default_rng(0)
    galaxies = rng.normal(size=(60, 16)) + 3 * np.eye(16)[0]
    others = rng.normal(size=(80, 16)) - 3 * np.eye(16)[0]
    return OtherTelescopeCheck.fit(galaxies, others, C=3.0), galaxies, others


def test_numpy_decision_matches_scikit_learn(toy_check):
    from sklearn.svm import SVC

    check, galaxies, others = toy_check
    x = np.r_[OtherTelescopeCheck.normalise(galaxies), OtherTelescopeCheck.normalise(others)]
    y = np.r_[np.ones(len(galaxies)), np.zeros(len(others))]
    svm = SVC(C=3.0, kernel="rbf", gamma="scale", class_weight="balanced").fit(x, y)
    np.testing.assert_allclose(check.decision(np.r_[galaxies, others]), svm.decision_function(x), atol=1e-8)


def test_check_separates_the_toy_data(toy_check):
    check, galaxies, others = toy_check
    assert np.mean(check.decision(galaxies) > 0) > 0.9
    assert np.mean(check.decision(others) < 0) > 0.9


def test_the_dark_border_rule_can_veto(toy_check):
    check, galaxies, _ = toy_check
    assert check.accepts(galaxies[:1], [0.9])[0]
    assert not check.accepts(galaxies[:1], [0.1])[0]


def test_save_and_load_keep_the_decision(toy_check, tmp_path):
    check, galaxies, others = toy_check
    path = tmp_path / "check.npz"
    check.save(path)
    loaded = OtherTelescopeCheck.load(path)
    x = np.r_[galaxies, others]
    np.testing.assert_allclose(loaded.decision(x), check.decision(x), atol=1e-4)
    assert loaded.min_dark_border == check.min_dark_border and loaded.min_decision == check.min_decision


class FarDetector(GalaxyDetector):
    """A detector that puts every image beyond the threshold."""

    def __init__(self):
        super().__init__(np.zeros((1, 16)), np.eye(16), threshold=0.0)

    def distance(self, features):
        return np.full(len(np.atleast_2d(features)), 100.0)


def test_assess_uses_the_second_chance_only_when_needed(toy_check):
    check, galaxies, others = toy_check
    image = Image.fromarray(galaxy_like_image().astype(np.uint8))
    frame = galaxy_like_image()
    verdict = assess(image, galaxies[:1], FarDetector(), check, model_input=frame)
    assert verdict.is_galaxy and verdict.kind == OTHER_TELESCOPE
    verdict = assess(image, others[:1], FarDetector(), check, model_input=frame)
    assert not verdict.is_galaxy and "another telescope" in verdict.reason
    # Without the second chance the old behaviour is kept.
    verdict = assess(image, galaxies[:1], FarDetector())
    assert not verdict.is_galaxy and verdict.kind == ""
    near = GalaxyDetector(np.zeros((1, 16)), np.eye(16), threshold=1e9)
    assert assess(image, galaxies[:1], near, check, model_input=frame).kind == GALAXY10_LIKE


# ---------------------------------------------------------------- real photos
@pytest.fixture(scope="module")
def trained():
    from src.predict import load_model

    return load_model(MODEL_PATH), GalaxyDetector.load(DETECTOR_PATH), OtherTelescopeCheck.load(CHECK_PATH)


def verdict_for(trained, image):
    from src.explain import analyse
    from src.predict import preprocess_image

    model, detector, check = trained
    batch = preprocess_image(image)
    result = analyse(model, batch)
    return assess(image, result.features[np.newaxis], detector, check, model_input=batch[0])


def test_other_telescope_photos_have_free_licences():
    rows = list(csv.DictReader(open(DATA / "other_telescopes" / "sources.csv", encoding="utf-8")))
    assert sorted(r["file"] for r in rows) == sorted(p.name for p in OTHER_PHOTOS)
    assert all(r["licence"] == "CC BY 4.0" for r in rows)


@needs_trained
@pytest.mark.parametrize("path", OTHER_PHOTOS, ids=lambda p: p.stem)
def test_galaxy_photos_from_other_telescopes_are_accepted(trained, path):
    verdict = verdict_for(trained, open_upload(path.read_bytes()))
    assert verdict.is_galaxy, verdict


@needs_trained
@pytest.mark.parametrize("path", NOT_GALAXIES, ids=lambda p: p.stem)
def test_non_galaxy_photos_are_still_rejected_with_the_second_chance(trained, path):
    assert not verdict_for(trained, open_upload(path.read_bytes())).is_galaxy


@needs_trained
@pytest.mark.parametrize("mode", ["RGBA", "L", "P"])
def test_other_image_modes_are_handled(trained, mode):
    image = Image.fromarray(galaxy_like_image(256).astype(np.uint8)).convert(mode)
    verdict = verdict_for(trained, open_upload(_png(image)))
    assert verdict.kind in ("", GALAXY10_LIKE, OTHER_TELESCOPE)


def _png(image):
    import io

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
