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
from src.galaxy_info import FACTS  # noqa: E402
from src.llm import (DEFAULT_MODEL, LOW_CONFIDENCE, SYSTEM_PROMPT, describe, fallback_description,  # noqa: E402
                     general_text, image_notes, is_greyscale, is_low_confidence)
from src.ood import (NOT_A_GALAXY, OTHER_TELESCOPE, GalaxyDetector, InvalidImageError,  # noqa: E402
                     OtherTelescopeCheck, assess, open_upload)
from src.predict import load_model, preprocess_image  # noqa: E402

EXAMPLES_DIR = REPO_ROOT / "app" / "examples"
MODEL_PATH = MODELS_DIR / "mobilenetv2.keras"
DETECTOR_PATH = MODELS_DIR / "galaxy_detector.npz"
OTHER_CHECK_PATH = MODELS_DIR / "other_telescope_check.npz"
OTHER_METRICS_PATH = REPORTS_DIR / "other_telescope_metrics.json"
CENTRE_CROP_NOTE = "The image is not square, so only its centred square part was classified."

st.set_page_config(page_title="Galaxy Morphology Classifier", page_icon="🌌", layout="wide")


# ---------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading the model...")
def get_model():
    return load_model(MODEL_PATH)


@st.cache_resource
def get_detector():
    return GalaxyDetector.load(DETECTOR_PATH)


@st.cache_resource
def get_other_check():
    """The second chance for galaxy photos from other telescopes, if notebook 06 approved it."""
    if not (OTHER_CHECK_PATH.exists() and OTHER_METRICS_PATH.exists()):
        return None
    if not json.loads(OTHER_METRICS_PATH.read_text()).get("use_in_app"):
        return None
    return OtherTelescopeCheck.load(OTHER_CHECK_PATH)


@st.cache_data
def get_metrics():
    test = json.loads((REPORTS_DIR / "mobilenetv2_test_metrics.json").read_text())
    ood = json.loads((REPORTS_DIR / "ood_metrics.json").read_text())
    other = json.loads(OTHER_METRICS_PATH.read_text()) if OTHER_METRICS_PATH.exists() else None
    return test, ood, other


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
    verdict = assess(image, result.features[np.newaxis], get_detector(), get_other_check(), model_input=batch[0])
    shown = batch[0].clip(0, 255).astype(np.uint8)
    return {
        "error": "",
        "image": shown,
        "is_galaxy": verdict.is_galaxy,
        "other_telescope": verdict.kind == OTHER_TELESCOPE,
        "heatmap": result.heatmap,
        "reason": verdict.reason,
        "distance": verdict.distance,
        "probabilities": result.probabilities,
        "overlay": overlay_heatmap(shown, result.heatmap),
        "non_square": image.size[0] != image.size[1],
        "greyscale": is_greyscale(shown),
    }


class NoGeneralText(Exception):
    """Raised inside the cached function so that a failed request is never cached."""


@st.cache_data(show_spinner=False, ttl=7 * 24 * 3600)
def llm_general_text(class_name, prompt, model, facts):
    """The general paragraphs of one class, generated once and cached.

    prompt (the system prompt), model and facts (the reference notes of the
    class) are only part of the cache key: when the instructions, the model or
    the notes change, the old texts are not reused. Nothing about the uploaded
    image is in the request, so one text per class is enough.

    Streamlit does not cache a call that raises, so after a failed request
    (no key, rate limit, network, an answer that is not used) the next visitor
    gets a new attempt.
    """
    text, note = general_text(class_name, api_key=get_secret("GROQ_API_KEY"), model=model)
    if text is None:
        raise NoGeneralText(note)
    return text


def get_description(class_name, low_confidence, alternatives, notes):
    try:
        general = llm_general_text(class_name, SYSTEM_PROMPT, get_secret("GROQ_MODEL", DEFAULT_MODEL),
                                   FACTS[class_name])
    except NoGeneralText as failed:
        return fallback_description(class_name, low_confidence, str(failed), alternatives, notes)
    return describe(class_name, low_confidence, alternatives, notes=notes, general=general)


# ---------------------------------------------------------------- page parts
def choose_image():
    """Upload widget and the clickable examples; returns (bytes, label) or (None, None)."""
    if "source" not in st.session_state:
        st.session_state.source = None

    def show(source):
        st.session_state.source = source

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.subheader("1. Upload an image")
        upload = st.file_uploader("A colour image of a galaxy (JPG, JPEG or PNG)",
                                  type=["jpg", "jpeg", "png"], key="upload", on_change=show, args=("upload",))
        st.caption("Works best with Galaxy10-style cut-outs: a small galaxy in the centre of a square "
                   "image from a survey telescope. Galaxy photos from other telescopes (Hubble, JWST, "
                   "ground-based) are classified too, but less reliably.")
        if upload is not None and st.session_state.source not in (None, "upload"):
            # An example is shown; on_change only fires for a new file, so offer the way back.
            st.button("Show my upload", on_click=show, args=("upload",))
    with right:
        st.subheader("...or click an example")
        examples = sorted(EXAMPLES_DIR.glob("*.jpg"))
        # On a phone Streamlit stacks columns, so ten full-width examples would push the result
        # far down; keep five small examples per row there.
        st.markdown("""<style>
.st-key-examples button p, .st-key-examples button .stMarkdownEllipsis {
  line-height: 1.15; white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }
@media (max-width: 640px) {
  .st-key-examples [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: 0.3rem; }
  .st-key-examples [data-testid="stColumn"] { min-width: 0 !important; width: 20% !important; flex: 1 1 0 !important; }
  .st-key-examples button { padding: 4px 2px !important; }
  .st-key-examples button p { font-size: 0.7rem; }
}
</style>""", unsafe_allow_html=True)
        examples_box = st.container(key="examples")
        for row in range(0, len(examples), 5):
            columns = examples_box.columns(5)
            for column, path in zip(columns, examples[row:row + 5]):
                class_id = int(path.name.split("_")[0])
                with column:
                    st.image(str(path), width="stretch")
                    st.button(SHORT_NAMES[class_id], key=f"ex_{path.name}", width="stretch",
                              on_click=show, args=(path.name,))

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
            "survey in which the galaxy is small and centred, as in the training images (for example a "
            "256×256 cut-out from the [Legacy Surveys viewer](https://www.legacysurvey.org/viewer) at "
            "0.262 arcsec per pixel; zoomed-in views where the galaxy fills the frame are often rejected).")
        st.caption("If this is a real galaxy photo from another telescope: such photos are accepted only when "
                   "at least 30 % of the image border is dark sky and the second check also recognises the "
                   "photo as a galaxy, so some real galaxy photos are still rejected. Close-ups in which the "
                   "galaxy fills the whole frame are rejected most often; a version with more sky around the "
                   "galaxy may work.")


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
    if result["other_telescope"]:
        st.warning("This photo does not look like the Galaxy10 DECaLS cut-outs the model was trained on "
                   "(it may come from another telescope or have another scale, colours or framing). The class "
                   "is a rough guess and the confidence can be misleading.")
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


def show_description(class_name, low_confidence, alternatives, notes):
    with st.spinner("Writing the description..."):
        description = get_description(class_name, low_confidence, tuple(alternatives), notes)
    for paragraph in description.text.split("\n\n"):
        st.write(paragraph)
    if description.source == "llm":
        st.caption(f"The general part is written by a language model ({get_secret('GROQ_MODEL', DEFAULT_MODEL)} "
                   "via Groq) from short reference notes about each class and can still contain mistakes; the "
                   "warnings, the notes about this image and what to look for are added by the app.")
    else:
        st.info(f"Pre-written description shown. {description.note}")


def show_about():
    test, ood, other = get_metrics()
    # Numbers of the app as deployed: with the second chance if notebook 06 approved it.
    use_other = bool(other and other.get("use_in_app"))
    test_rejected = other["test_galaxies_rejected_now"] if use_other else ood["test_galaxies_rejected"]
    non_galaxy_rejected = other["non_galaxy_rejected_now"] if use_other else ood["non_galaxy_rejected"]
    other_line = ""
    if use_other:
        other_line = (
            "- **Galaxy photos from other telescopes** (Hubble, JWST, ground-based) get a second chance: a "
            "support vector machine on the same features, plus a dark-sky border rule. Of "
            f"{other['holdout_galaxy_photos']} such photos not used for fitting, the app rejects "
            f"**{other['holdout_galaxy_photos_rejected_rate_now']:.1%}** (without the second chance "
            f"{other['holdout_galaxy_photos_rejected_rate_before']:.1%}); their class is less reliable.\n")
    with st.expander("About the model", expanded=False):
        st.markdown(
            f"""
- **Model:** MobileNetV2 pretrained on ImageNet, fine-tuned in two stages on
  [Galaxy10 DECaLS](https://doi.org/10.5281/zenodo.10845026) (17,615 images after removing duplicates,
  10 classes, split 70/15/15).
- **Test set (2,640 images, used once):** accuracy **{test['accuracy']:.4f}**, macro-F1 **{test['macro_f1']:.4f}**.
- **"Not a galaxy" check:** Mahalanobis distance of the image features to the closest galaxy class.
  The app rejects **{test_rejected:,} of {ood['test_galaxies']:,}** test galaxies
  ({test_rejected / ood['test_galaxies']:.2%}) and **{non_galaxy_rejected:,} of {ood['non_galaxy_images']:,}**
  non-galaxy images ({non_galaxy_rejected / ood['non_galaxy_images']:.2%}: dogs, cats, flowers, objects, rooms,
  X-rays, text, screenshots, synthetic pictures).
{other_line}- **Hardest classes:** Disturbed and Unbarred Loose Spiral; Edge-on with and without bulge are often
  confused with each other.
- **Description:** a language model (Groq) writes the general part from verified notes and the app adds the notes
  about this image; without the language model a pre-written text is shown.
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
        st.error(f"**This file cannot be used.** {result['error']}")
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
            low = is_low_confidence(confidence)
            # The alternatives only matter when the model is unsure, so they are shown only then.
            show_description(CLASS_NAMES[best], low, [CLASS_NAMES[i] for i in order[1:3]] if low else [],
                             image_notes(result["probabilities"], result["heatmap"], result["other_telescope"],
                                         result["greyscale"]))

st.divider()
show_about()
