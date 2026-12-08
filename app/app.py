"""Streamlit web app: upload a galaxy image, get its morphology class, a Grad-CAM map
and a short description written by a language model.

Run locally from the repository root:
    streamlit run app/app.py
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import CLASS_NAMES, MODELS_DIR, REPORTS_DIR, SHORT_NAMES  # noqa: E402
from src.explain import analyse, overlay_heatmap  # noqa: E402
from src.llm import DEFAULT_MODEL, LOW_CONFIDENCE, describe, is_low_confidence  # noqa: E402
from src.ood import NOT_A_GALAXY, GalaxyDetector, InvalidImageError, assess, open_upload  # noqa: E402
from src.predict import load_model, preprocess_image  # noqa: E402

EXAMPLES_DIR = REPO_ROOT / "app" / "examples"
MODEL_PATH = MODELS_DIR / "mobilenetv2.keras"
DETECTOR_PATH = MODELS_DIR / "galaxy_detector.npz"
CENTRE_CROP_NOTE = "The image is not square, so only its centred square part was classified."

st.set_page_config(page_title="Galaxy Morphology Classifier", page_icon="🌌", layout="wide")


# ---------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading the model...")
def get_model():
    return load_model(MODEL_PATH)


@st.cache_resource
def get_detector():
    return GalaxyDetector.load(DETECTOR_PATH)


@st.cache_data
def get_metrics():
    test = json.loads((REPORTS_DIR / "mobilenetv2_test_metrics.json").read_text())
    ood = json.loads((REPORTS_DIR / "ood_metrics.json").read_text())
    return test, ood


def get_secret(name, default=""):
    """Read a value from Streamlit secrets, then from the environment."""
    try:
        value = st.secrets.get(name)
    except Exception:  # no secrets.toml at all
        value = None
    return value or os.environ.get(name, default)


@st.cache_data(show_spinner=False, max_entries=50)
def analyse_bytes(data):
    """Everything the page shows about one uploaded file (cached by file content)."""
    try:
        image = open_upload(data)
    except InvalidImageError as error:
        return {"error": str(error)}
    batch = preprocess_image(image)
    result = analyse(get_model(), batch)
    verdict = assess(image, result.features[np.newaxis], get_detector())
    shown = batch[0].clip(0, 255).astype(np.uint8)
    return {
        "error": "",
        "image": shown,
        "is_galaxy": verdict.is_galaxy,
        "reason": verdict.reason,
        "distance": verdict.distance,
        "probabilities": result.probabilities,
        "overlay": overlay_heatmap(shown, result.heatmap),
        "non_square": image.size[0] != image.size[1],
    }


class FallbackUsed(Exception):
    """Raised inside the cached function so that fallback texts are never cached."""

    def __init__(self, description):
        super().__init__(description.note)
        self.description = description


@st.cache_data(show_spinner=False, ttl=7 * 24 * 3600)
def llm_description(class_name, low_confidence, alternatives):
    """Cached per class (and alternatives when unsure), so each text is generated once.

    Streamlit does not cache a call that raises, so after a failed request
    (no key, rate limit, network) the next visitor gets a new attempt.
    """
    description = describe(class_name, low_confidence, alternatives,
                            api_key=get_secret("GROQ_API_KEY"), model=get_secret("GROQ_MODEL", DEFAULT_MODEL))
    if description.source != "llm":
        raise FallbackUsed(description)
    return description


def get_description(class_name, low_confidence, alternatives):
    try:
        return llm_description(class_name, low_confidence, alternatives)
    except FallbackUsed as fallback:
        return fallback.description


# ---------------------------------------------------------------- page parts
def choose_image():
    """Upload widget and the clickable examples; returns (bytes, label) or (None, None)."""
    if "source" not in st.session_state:
        st.session_state.source = None

    def uploaded():
        st.session_state.source = "upload"

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.subheader("1. Upload an image")
        upload = st.file_uploader("A colour image of a galaxy (JPG, JPEG or PNG)",
                                  type=["jpg", "jpeg", "png"], key="upload", on_change=uploaded)
        st.caption("Works best with Galaxy10-style cut-outs: the galaxy in the centre of a square "
                   "image from a survey telescope.")
    with right:
        st.subheader("...or click an example")
        examples = sorted(EXAMPLES_DIR.glob("*.jpg"))
        for row in range(0, len(examples), 5):
            columns = st.columns(5)
            for column, path in zip(columns, examples[row:row + 5]):
                class_id = int(path.name.split("_")[0])
                with column:
                    st.image(str(path), width="stretch")
                    if st.button(SHORT_NAMES[class_id], key=f"ex_{path.name}", width="stretch"):
                        st.session_state.source = path.name

    source = st.session_state.source
    if source == "upload" and upload is not None:
        return upload.getvalue(), upload.name
    if source and source != "upload":
        return (EXAMPLES_DIR / source).read_bytes(), f"example: {CLASS_NAMES[int(source.split('_')[0])]}"
    return None, None


def show_rejection(result, label):
    preview, message = st.columns([1, 3], gap="large")
    preview.image(result["image"], caption=label, width="stretch")
    with message:
        st.error(f"**{NOT_A_GALAXY}.** {result['reason']}")
        st.markdown(
            "The classifier only knows ten kinds of galaxies, so instead of guessing a class for this "
            "picture the app stops here. Try one of the example images, or a galaxy cut-out from a sky "
            "survey (for example the [Legacy Surveys viewer](https://www.legacysurvey.org/viewer)).")


def show_result(result, label):
    probs = result["probabilities"]
    order = np.argsort(probs)[::-1]
    best = int(order[0])
    confidence = float(probs[best])

    preview, summary = st.columns([1, 2])
    preview.image(result["image"], caption=label, width="stretch")
    with summary:
        st.markdown(f"### {CLASS_NAMES[best]}")
        st.metric("Confidence", f"{confidence:.1%}")
    if is_low_confidence(confidence):
        st.warning(f"Low confidence (below {LOW_CONFIDENCE:.0%}): the model is unsure, look at the "
                   "other likely classes too.")
    st.markdown("**Top-3 classes**")
    for i in order[:3]:
        st.progress(float(probs[i]), text=f"{CLASS_NAMES[i]}: {probs[i]:.1%}")
    return best, confidence, order


def show_gradcam(result):
    st.markdown("**What the model looked at (Grad-CAM)**")
    a, b = st.columns(2)
    a.image(result["image"], caption="Model input (224×224 centred square)", width="stretch")
    b.image(result["overlay"], caption="Grad-CAM for the predicted class", width="stretch")
    st.caption("Red and yellow areas influenced the prediction most, blue areas little. For a "
               "sensible prediction the warm colours should lie on the galaxy (its arms, bar, bulge "
               "or tails), not on the empty sky or on other objects. The map is coarse (7×7 cells "
               "scaled up), so it shows regions, not single pixels.")


def show_description(class_name, low_confidence, alternatives):
    with st.spinner("Writing the description..."):
        description = get_description(class_name, low_confidence, tuple(alternatives))
    for paragraph in description.text.split("\n\n"):
        st.write(paragraph)
    if description.source == "llm":
        st.caption(f"Written by a language model ({get_secret('GROQ_MODEL', DEFAULT_MODEL)} via Groq) "
                   "from short reference notes about each class. It can still make mistakes.")
    else:
        st.info(f"Pre-written description shown. {description.note}")


def show_about():
    test, ood = get_metrics()
    with st.expander("About the model", expanded=False):
        st.markdown(
            f"""
- **Model:** MobileNetV2 pretrained on ImageNet, fine-tuned in two stages on
  [Galaxy10 DECaLS](https://doi.org/10.5281/zenodo.10845026) (17,615 images after removing duplicates,
  10 classes, split 70/15/15).
- **Test set (2,640 images, used once):** accuracy **{test['accuracy']:.4f}**, macro-F1 **{test['macro_f1']:.4f}**.
- **"Not a galaxy" check:** Mahalanobis distance of the image features to the closest galaxy class.
  It rejected **{ood['test_galaxies_rejected']} of {ood['test_galaxies']}** test galaxies
  ({ood['test_galaxies_rejected_rate']:.2%}) and **{ood['non_galaxy_rejected']} of {ood['non_galaxy_images']}**
  non-galaxy images ({ood['non_galaxy_rejected_rate']:.2%}: dogs, cats, flowers, objects, rooms,
  X-rays, text, screenshots, synthetic pictures).
- **Hardest classes:** Disturbed and Unbarred Loose Spiral; Edge-on with and without bulge are often
  confused with each other.
- **Description:** a language model (Groq) writes it from verified notes; without it a pre-written text is shown.
"""
        )
    st.caption("For academic use only. A student project for the Deep Learning course; the predictions "
               "are not scientific measurements. Images: DESI Legacy Imaging Surveys; labels: Galaxy Zoo.")


# ---------------------------------------------------------------- page
st.title("🌌 Galaxy Morphology Classifier")
st.write("Upload an image of a galaxy and a fine-tuned MobileNetV2 network tells which of ten "
         "morphology classes it belongs to, shows which part of the image it used, and a language "
         "model explains what this type of galaxy is.")

data, label = choose_image()
st.divider()

if data is None:
    st.info("Upload an image or click one of the examples to see the result.")
else:
    with st.spinner("Classifying..."):
        result = analyse_bytes(data)
    if result["error"]:
        st.error(f"**{NOT_A_GALAXY}.** {result['error']}")
    elif not result["is_galaxy"]:
        show_rejection(result, label)
    else:
        result_column, description_column = st.columns(2, gap="large")
        with result_column:
            st.header("Result")
            best, confidence, order = show_result(result, label)
            if result["non_square"]:
                st.caption(CENTRE_CROP_NOTE)
            show_gradcam(result)
        with description_column:
            st.header("Description")
            show_description(CLASS_NAMES[best], is_low_confidence(confidence),
                             [CLASS_NAMES[i] for i in order[1:3]])

st.divider()
show_about()
