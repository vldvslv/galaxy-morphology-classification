"""Deciding whether an uploaded file is a usable galaxy image before classifying it.

The classifier always answers with one of the ten galaxy classes, even for a
photo of a dog. Three layers of checks deal with that:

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

3. A second chance for galaxy photos from other telescopes (OtherTelescopeCheck).
   Hubble, JWST or ground-based photos of galaxies look different from the
   DECaLS cut-outs (resolution, colours, framing), so many of them are far from
   the training galaxies and the distance check rejects them. A support vector
   machine on the same features, trained on such photos against everyday
   pictures and other astronomy pictures (nebulae, star clusters, planets),
   accepts them again, but only if at least 30 % of the image border is dark sky. These
   images are classified with a warning that the class is less reliable.
   notebooks/06_other_telescopes.ipynb fits it and measures it on images that
   were not used for fitting.
"""

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.predict import MIN_IMAGE_SIDE

NOT_A_GALAXY = "This does not look like a galaxy image"

# Refuse absurdly large images before decoding them (decompression bombs).
MAX_PIXELS = 40_000_000
# Standard deviation of the grey levels below which an image is one flat colour.
MIN_GREY_STD = 2.0


class InvalidImageError(ValueError):
    """The uploaded file cannot be used as an image; the message is shown to the user."""


# Kinds of accepted images.
GALAXY10_LIKE = "galaxy10"              # close to the training galaxies
OTHER_TELESCOPE = "other_telescope"    # a galaxy photo unlike the DECaLS cut-outs

# Border of the model input (pixels of the 224x224 square) used by dark_border_fraction,
# and the grey level below which a pixel counts as dark sky.
BORDER = 22
DARK_LEVEL = 50


@dataclass
class Verdict:
    is_galaxy: bool
    reason: str        # empty when is_galaxy is True
    distance: float    # Mahalanobis distance, nan if the feature check did not run
    kind: str = ""     # GALAXY10_LIKE or OTHER_TELESCOPE when is_galaxy is True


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
        image = ImageOps.exif_transpose(image)  # phone photos: apply the stored rotation
    except InvalidImageError:
        raise
    except Image.DecompressionBombError as error:  # PIL refuses images far above MAX_PIXELS before we can check
        raise InvalidImageError("The image is too large (far more than "
                                f"{MAX_PIXELS // 1_000_000} million pixels).") from error
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
        raise InvalidImageError("The file is not a readable image (it may be damaged or of another type).") from error
    if min(image.size) < MIN_IMAGE_SIDE:
        raise InvalidImageError(
            f"The image is too small ({image.size[0]}x{image.size[1]} pixels); "
            f"both sides must be at least {MIN_IMAGE_SIDE} pixels.")
    return to_8bit(image).convert("RGB")


def to_8bit(image):
    """Scale 16-bit and 32-bit single-channel images (common for astronomy PNGs) to 8 bits.

    PIL's convert("RGB") clips such pixels at 255 instead of scaling them,
    so a 16-bit galaxy would turn into a white square.
    """
    if image.mode not in ("I", "I;16", "I;16L", "I;16B", "I;16N", "F"):
        return image
    pixels = np.asarray(image, dtype=np.float64)
    low, high = float(pixels.min()), float(pixels.max())
    if image.mode != "F" and low >= 0 and high <= 65535:
        scaled = pixels / 257.0  # the full 16-bit range, as image viewers show it
    else:
        scaled = (pixels - low) / max(high - low, 1e-12) * 255.0
    return Image.fromarray(np.clip(np.round(scaled), 0, 255).astype(np.uint8))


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


def dark_border_fraction(pixels):
    """Share of the border pixels of an (H, W, 3) image in 0..255 that are dark sky.

    Galaxy photos have the galaxy in the middle of a dark sky; everyday photos
    rarely have a dark frame. Grey levels use the ITU-R 601 weights (as PIL "L").
    """
    grey = np.asarray(pixels, dtype=np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    b = BORDER
    border = np.concatenate([grey[:b].ravel(), grey[-b:].ravel(), grey[b:-b, :b].ravel(), grey[b:-b, -b:].ravel()])
    return float(np.mean(border < DARK_LEVEL))


class OtherTelescopeCheck:
    """RBF support vector machine on L2-normalised features, plus a dark-border rule.

    Stored as plain arrays (support vectors, their weights, intercept, gamma),
    so the app computes the decision value with NumPy and needs no pickled
    scikit-learn object.
    """

    def __init__(self, support_vectors, dual_coef, intercept, gamma,
                 min_decision=0.0, min_dark_border=0.3):
        self.support_vectors = np.asarray(support_vectors, dtype=np.float64)  # (S, C)
        self.dual_coef = np.asarray(dual_coef, dtype=np.float64)              # (S,)
        self.intercept = float(intercept)
        self.gamma = float(gamma)
        self.min_decision = float(min_decision)
        self.min_dark_border = float(min_dark_border)

    @staticmethod
    def normalise(features):
        f = np.atleast_2d(np.asarray(features, dtype=np.float64))
        return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)

    @classmethod
    def fit(cls, galaxy_features, other_features, C=3.0, **thresholds):
        """Fit on galaxy photos (label 1) against everything else (label 0)."""
        from sklearn.svm import SVC

        x = np.r_[cls.normalise(galaxy_features), cls.normalise(other_features)]
        y = np.r_[np.ones(len(galaxy_features)), np.zeros(len(other_features))]
        svm = SVC(C=C, kernel="rbf", gamma="scale", class_weight="balanced").fit(x, y)
        return cls(svm.support_vectors_, svm.dual_coef_[0], svm.intercept_[0], svm._gamma, **thresholds)

    def decision(self, features):
        """SVM decision value: above 0 means "looks like a galaxy photo"."""
        f = self.normalise(features)
        squared = (np.sum(f ** 2, axis=1)[:, None] + np.sum(self.support_vectors ** 2, axis=1)[None, :]
                   - 2 * f @ self.support_vectors.T)
        return np.exp(-self.gamma * np.maximum(squared, 0)) @ self.dual_coef + self.intercept

    def accepts(self, features, dark_border):
        return (self.decision(features) >= self.min_decision) & (np.asarray(dark_border) >= self.min_dark_border)

    def save(self, path):
        np.savez_compressed(path, support_vectors=self.support_vectors.astype(np.float32),
                            dual_coef=self.dual_coef, intercept=self.intercept, gamma=self.gamma,
                            min_decision=self.min_decision, min_dark_border=self.min_dark_border)

    @classmethod
    def load(cls, path):
        with np.load(path) as s:
            return cls(s["support_vectors"], s["dual_coef"], float(s["intercept"]), float(s["gamma"]),
                       float(s["min_decision"]), float(s["min_dark_border"]))


def assess(image, features, detector, other=None, model_input=None):
    """Combine the flat-colour check, the feature-distance check and, if given,
    the second chance for galaxy photos from other telescopes into one verdict.

    model_input: the (224, 224, 3) square the model saw, needed for the dark-border rule.
    """
    reason = blank_image_reason(image)
    if reason:
        return Verdict(False, reason, float("nan"))
    distance = float(detector.distance(features)[0])
    if distance <= detector.threshold:
        return Verdict(True, "", distance, GALAXY10_LIKE)
    reason = "Its features are far from every galaxy class the model was trained on."
    if other is not None and model_input is not None:
        if bool(other.accepts(features, [dark_border_fraction(model_input)])[0]):
            return Verdict(True, "", distance, OTHER_TELESCOPE)
        reason = ("Its features are far from every galaxy class the model was trained on, and it does "
                  "not look like a galaxy photo from another telescope either.")
    return Verdict(False, reason, distance)
