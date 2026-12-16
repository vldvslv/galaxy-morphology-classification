"""Galaxy descriptions written by a language model (Groq API), with an offline fallback.

The model gets the predicted class, whether the classifier is unsure (and then
the other likely classes), a few coarse notes about this particular image (how
sure the classifier is, the second most likely class, where the Grad-CAM map is
strongest, whether the photo comes from another telescope) and the reference
notes from src/galaxy_info.py, and is told to rely only on those notes. If
there is no API key or the request fails for any reason, the pre-written
description of the class is returned instead, so the app always shows a
description.
"""

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

import numpy as np

from src.galaxy_info import COMMON_FACTS, FACTS, FALLBACK_DESCRIPTIONS

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"
# Below this confidence the description must say that the class is uncertain.
LOW_CONFIDENCE = 0.5
# The second class is mentioned in the image notes from this probability on.
SECOND_CLASS_MIN = 0.15
# An image whose pixels differ between the colour channels by less than this on average
# (0-255 scale) is treated as greyscale.
GREYSCALE_MAX_CHROMA = 4.0

SYSTEM_PROMPT = (
    "You explain galaxy images to a general audience for an academic demo app. "
    "Write in plain English, 2 or 3 short paragraphs, 120-170 words in total, no headings, "
    "no bullet points, no markdown. Use ONLY the facts in the reference notes; do not add "
    "names, numbers or claims that are not in them, and never mention the notes themselves. "
    "Paragraph 1: what this type of galaxy is and how it is built. "
    "Paragraph 2: well-known examples from the notes. Last paragraph: "
    "what to look for in this image, using the notes about this image; do not describe details "
    "of the image that are not in those notes. If the confidence is low, start by saying clearly that "
    "the classifier is unsure and name the other likely classes. If the notes say the photo comes "
    "from another telescope, say in one sentence that the class is less reliable for such photos. "
    "The notes about this image do not describe its colours, brightness or visible structures, so never "
    "describe what this particular image looks like beyond those notes; if the notes say that the image "
    "is greyscale, do not mention any colours of this image. "
    "The Grad-CAM map only shows where the classifier looked; never say that it confirms or proves "
    "that a feature (a bar, arms, a bulge) is present, and do not use the words confirm, confirms or confirming. "
    "Do not say why the classifier chose the class, which features drove or guided the prediction, or what "
    "is typical for a class in a Grad-CAM map; the note about the map only tells where it is strongest. "
    "Do not explain the names of example galaxies unless the notes do."
)


@dataclass
class Description:
    text: str
    source: str  # "llm" or "fallback"
    note: str    # why the fallback was used, empty for "llm"


def is_low_confidence(confidence):
    return confidence < LOW_CONFIDENCE


def is_greyscale(pixels):
    """True if an RGB image (H x W x 3 array) has (almost) no colour."""
    rgb = np.asarray(pixels, dtype=np.float32)
    return float((rgb.max(axis=-1) - rgb.min(axis=-1)).mean()) < GREYSCALE_MAX_CHROMA


def image_notes(probabilities, heatmap, other_telescope=False, greyscale=False):
    """A few coarse, checkable facts about one image for the language model.

    The values are put into a few buckets on purpose: the same notes (and the
    same cached description) then fit many images, so the free API limit is not
    used up, and the model gets nothing it could over-interpret.
    """
    from src.config import CLASS_NAMES

    probs = np.asarray(probabilities, dtype=float)
    order = np.argsort(probs)[::-1]
    top = probs[order[0]]
    if top >= 0.9:
        level = "very high (90 % or more)"
    elif top >= 0.7:
        level = "high (70-90 %)"
    elif top >= LOW_CONFIDENCE:
        level = "moderate (50-70 %)"
    else:
        level = "low (below 50 %)"
    notes = [f"The classifier gives the predicted class a {level} probability."]
    if probs[order[1]] >= SECOND_CLASS_MIN:
        notes.append(f"The second most likely class is {CLASS_NAMES[order[1]]}.")
    if greyscale:
        notes.append("The image is greyscale: it shows no colours.")
    cam = np.asarray(heatmap, dtype=float)
    if cam.max() <= 0:  # an empty map says nothing about where the model looked
        return tuple(notes + other_note(other_telescope))
    row, col = np.unravel_index(np.argmax(cam), cam.shape)
    centre = all(abs(i - (n - 1) / 2) <= n / 6 for i, n in [(row, cam.shape[0]), (col, cam.shape[1])])
    notes.append("The Grad-CAM map (where the classifier looked) is strongest in the centre of the image."
                 if centre else
                 "The Grad-CAM map is strongest away from the centre of the image, so the model may "
                 "also have used something next to the galaxy.")
    return tuple(notes + other_note(other_telescope))


def other_note(other_telescope):
    if not other_telescope:
        return []
    return ["The photo looks like a galaxy photo from another telescope (for example Hubble, "
            "JWST or a ground-based telescope), not like the DECaLS cut-outs the classifier "
            "was trained on."]


def build_messages(class_name, low_confidence, alternatives=(), notes=()):
    """Chat messages for the language model.

    The class, whether the classifier is unsure, the alternative classes and
    the coarse image notes go into the request, not the exact numbers of one
    image. The same request (and the same cached answer) therefore fits every
    image with this outcome.
    """
    if low_confidence:
        certainty = ("LOW: the classifier is unsure. Other likely classes: "
                     + (", ".join(alternatives) or "none") + ".")
    else:
        certainty = "normal: the classifier is fairly sure."
    user = (
        f"Predicted class: {class_name}\n"
        f"Confidence: {certainty}\n\n"
        + ("Notes about this image:\n" + "\n".join(notes) + "\n\n" if notes else "")
        + f"Reference notes about this class:\n{FACTS[class_name]}\n\n"
        f"Reference notes about the training images:\n{COMMON_FACTS}\n\n"
        "Write the description now."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


OTHER_TELESCOPE_NOTE = ("This photo looks like it comes from another telescope than the survey images "
                        "the classifier was trained on, so the class is less reliable.")


def fallback_description(class_name, low_confidence, note, alternatives=(), other_telescope=False):
    text = FALLBACK_DESCRIPTIONS[class_name]
    if other_telescope:
        text = OTHER_TELESCOPE_NOTE + "\n\n" + text
    if low_confidence:
        others = f" Other likely classes: {', '.join(alternatives)}." if alternatives else ""
        text = ("The classifier is not sure about this image, so treat the class below as a "
                "best guess rather than a firm answer." + others + "\n\n" + text)
    return Description(text=text, source="fallback", note=note)


def call_groq(messages, api_key, model=DEFAULT_MODEL, timeout=20):
    """Send one chat-completion request to Groq and return the reply text."""
    payload = {"model": model, "messages": messages, "temperature": 0.3, "max_tokens": 1000}
    if model.startswith("openai/gpt-oss"):
        # A reasoning model: keep the hidden reasoning short, the answer is simple.
        payload["reasoning_effort"] = "low"
    body = json.dumps(payload).encode()
    request = urllib.request.Request(GROQ_URL, data=body, method="POST", headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "galaxy-morphology-classification/1.0",
    })
    with urllib.request.urlopen(request, timeout=timeout) as response:
        reply = json.load(response)
    return reply["choices"][0]["message"]["content"].strip()


def describe(class_name, low_confidence, alternatives=(), api_key=None, model=DEFAULT_MODEL, call=call_groq,
             notes=()):
    """Description of the predicted class; never raises because of the language model.

    alternatives: names of the other likely classes (used when low_confidence is True).
    notes: coarse facts about this image from image_notes().
    """
    if class_name not in FACTS:
        raise ValueError(f"Unknown class {class_name!r}")
    alternatives = tuple(alternatives) if low_confidence else ()

    def fallback(note):
        return fallback_description(class_name, low_confidence, note, alternatives,
                                    other_telescope=any("another telescope" in n for n in notes))

    if not api_key:
        return fallback("No API key is configured.")
    try:
        text = call(build_messages(class_name, low_confidence, alternatives, tuple(notes)), api_key, model)
    except urllib.error.HTTPError as error:
        reason = "the rate limit was reached" if error.code == 429 else f"HTTP error {error.code}"
        return fallback(f"The language model is unavailable ({reason}).")
    except Exception as error:  # network problems, timeouts, unexpected replies
        return fallback(f"The language model is unavailable ({type(error).__name__}).")
    if not text:
        return fallback("The language model returned an empty answer.")
    return Description(text=text, source="llm", note="")
