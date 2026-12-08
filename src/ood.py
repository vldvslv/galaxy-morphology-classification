"""Deciding whether an uploaded file is a usable galaxy image before classifying it.

The classifier always answers with one of the ten galaxy classes, even for a
photo of a dog. Two layers of checks stop that:

1. File checks (open_upload, blank_image_reason): the upload must be a real,
   readable image, not empty, not tiny and not a single flat colour.
2. A distance check in feature space (GalaxyDetector): the pooled backbone
   features of every training galaxy are summarised by one mean vector per
   class and one shared covariance matrix. For a new image we take the
   Mahalanobis distance to the closest class mean (Lee et al., 2018). Galaxy10
   images land close to the training galaxies; dogs, rooms, text or X-rays
   land far away. The threshold is the 99.5th percentile of the distances of
   the validation galaxies, so about 0.5 % of real galaxies are rejected by
   design. The test galaxies and the non-galaxy images were not used to set it.

The maximum softmax probability is a much weaker signal: the model can be 99 %
"sure" about a cat. notebooks/05_app_assets.ipynb compares both on numbers.
"""

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.predict import MIN_IMAGE_SIDE

NOT_A_GALAXY = "This does not look like a galaxy image"

# Refuse absurdly large images before decoding them (decompression bombs).
MAX_PIXELS = 40_000_000
# Standard deviation of the grey levels below which an image is one flat colour.
MIN_GREY_STD = 2.0


class InvalidImageError(ValueError):
    """The uploaded file cannot be used as an image; the message is shown to the user."""


@dataclass
class Verdict:
    is_galaxy: bool
    reason: str        # empty when is_galaxy is True
    distance: float    # Mahalanobis distance, nan if the feature check did not run


def open_upload(data):
    """Open uploaded bytes as an RGB PIL image or raise InvalidImageError."""
    if not data:
        raise InvalidImageError("The file is empty.")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            width, height = probe.size
            if width * height > MAX_PIXELS:
                raise InvalidImageError(f"The image is too large ({width}x{height} pixels).")
            probe.verify()  # checks the file structure without decoding all pixels
        image = Image.open(io.BytesIO(data))
        image.load()        # decodes the pixels, fails on truncated files
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise InvalidImageError("The file is not a readable image (it may be damaged or of another type).") from error
    if min(image.size) < MIN_IMAGE_SIDE:
        raise InvalidImageError(
            f"The image is too small ({image.size[0]}x{image.size[1]} pixels); "
            f"both sides must be at least {MIN_IMAGE_SIDE} pixels.")
    return image.convert("RGB")


def blank_image_reason(image):
    """Return a reason if the image is (almost) one flat colour, else an empty string."""
    grey = np.asarray(image.convert("L"), dtype=np.float32)
    if grey.std() < MIN_GREY_STD:
        return "The image is almost a single flat colour."
    return ""


class GalaxyDetector:
    """Class-conditional Mahalanobis distance with a shared covariance matrix."""

    def __init__(self, means, precision, threshold):
        self.means = np.asarray(means, dtype=np.float64)          # (10, C)
        self.precision = np.asarray(precision, dtype=np.float64)  # (C, C), inverse covariance
        self.threshold = float(threshold)

    @classmethod
    def fit(cls, features, labels, val_features, quantile=0.995):
        """Fit on training features and set the threshold on validation galaxies."""
        from sklearn.covariance import LedoitWolf

        features = np.asarray(features, dtype=np.float64)
        labels = np.asarray(labels)
        classes = np.unique(labels)
        means = np.stack([features[labels == c].mean(axis=0) for c in classes])
        centred = features - means[np.searchsorted(classes, labels)]
        # Ledoit-Wolf shrinkage keeps the 1280x1280 covariance well conditioned.
        precision = LedoitWolf(assume_centered=True).fit(centred).precision_
        # Rounded to float32 now, so the saved file gives exactly the same distances.
        detector = cls(means.astype(np.float32), precision.astype(np.float32), threshold=np.inf)
        detector.threshold = float(np.quantile(detector.distance(val_features), quantile))
        return detector

    def distance(self, features):
        """Mahalanobis distance to the closest class mean; features (N, C) or (C,)."""
        f = np.atleast_2d(np.asarray(features, dtype=np.float64))
        out = np.empty(len(f))
        for start in range(0, len(f), 256):  # in pieces to keep memory small
            diff = f[start:start + 256, None, :] - self.means[None, :, :]   # (n, 10, C)
            squared = np.sum((diff @ self.precision) * diff, axis=-1)       # (n, 10)
            out[start:start + 256] = np.sqrt(np.maximum(squared.min(axis=1), 0))
        return out

    def is_galaxy(self, features):
        return self.distance(features) <= self.threshold

    def save(self, path):
        np.savez_compressed(path, means=self.means.astype(np.float32),
                            precision=self.precision.astype(np.float32),
                            threshold=np.float64(self.threshold))

    @classmethod
    def load(cls, path):
        with np.load(path) as stored:
            return cls(stored["means"], stored["precision"], float(stored["threshold"]))


def assess(image, features, detector):
    """Combine the flat-colour check and the feature-distance check into one verdict."""
    reason = blank_image_reason(image)
    if reason:
        return Verdict(False, reason, float("nan"))
    distance = float(detector.distance(features)[0])
    if distance > detector.threshold:
        return Verdict(False, "Its features are far from every galaxy class the model was trained on.", distance)
    return Verdict(True, "", distance)
