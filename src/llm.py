"""Galaxy descriptions written by a language model (Groq API), with an offline fallback.

The language model only writes the general part: what the predicted type of
galaxy is and the well-known examples, from the reference notes in
src/galaxy_info.py. Everything about the uploaded image (whether the
classifier is unsure, the other likely classes, the coarse notes from
image_notes() and what to look for) is added by the code, so the model has no
chance to invent details of the image or reasons for the prediction. An answer
that still talks about the image or the classifier is not used. If there is no
API key or the request fails for any reason, the pre-written description of the
class is used instead, so the app always shows a description.
"""

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

import numpy as np

from src.galaxy_info import FACTS, FALLBACK_DESCRIPTIONS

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
    "You explain a type of galaxy to a general audience for an academic demo app. "
    "Write in plain English, exactly 2 short paragraphs, 80-130 words in total, no headings, "
    "no bullet points, no markdown. Use ONLY the facts in the reference notes; do not add "
    "names, numbers or claims that are not in them, and never mention the notes themselves. "
    "Paragraph 1: what this type of galaxy is and how it is built. "
    "Paragraph 2: the well-known examples from the notes; do not explain their names unless the notes do. "
    "Write only about the type of galaxy in general. Do not write about any particular image or photo, "
    "the classifier, its prediction or confidence, Grad-CAM, or colours of an image: another part of "
    "the app explains the uploaded image."
)
# A general description must not talk about the image or the classifier; an answer that does is not used.
OFF_TOPIC = re.compile(r"grad-?cam|classifier|predict|confiden|\b(this|the) (image|photo|picture)\b"
                       r"|gr[ae]y ?scale|monochrome|black[- ]and[- ]white|\bmodel\b"
                       r"|\b(the|these|reference) notes\b", re.IGNORECASE)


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
    notes.append("The Grad-CAM map (where the classifier looked) is strongest in the central part of the image."
                 if centre else
                 "The Grad-CAM map is strongest away from the central part of the image.")
    return tuple(notes + other_note(other_telescope))


def other_note(other_telescope):
    if not other_telescope:
        return []
    return ["The photo does not look like the DECaLS cut-outs the classifier was trained on (it may come "
            "from another telescope, for example Hubble or JWST, or have another scale or framing)."]


def build_messages(class_name):
    """Chat messages for the language model: only the class and its reference notes.

    Nothing about the uploaded image goes into the request, so the same request
    (and the same cached answer) fits every image of this class, and the model
    has nothing about the image it could over-interpret.
    """
    user = (
        f"Type of galaxy: {class_name}\n\n"
        f"Reference notes about this type:\n{FACTS[class_name]}\n\n"
        "Write the two paragraphs now."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


OTHER_TELESCOPE_NOTE = ("This photo does not look like the Galaxy10 DECaLS cut-outs the classifier was trained "
                        "on (it may come from another telescope or have another scale or framing), so the class "
                        "is less reliable.")


def compose(class_name, general, low_confidence, alternatives=(), notes=()):
    """Full description: warnings, the general paragraphs, the notes about this image, what to look for."""
    parts = []
    if low_confidence:
        others = f" Other likely classes: {', '.join(alternatives)}." if alternatives else ""
        parts.append("The classifier is not sure about this image, so treat the predicted class "
                     "as a best guess rather than a firm answer." + others)
    if any("another telescope" in n for n in notes):
        parts.append(OTHER_TELESCOPE_NOTE)
    parts.append(general.strip())
    about = [n for n in notes if "another telescope" not in n]
    if about:
        parts.append("About this image: " + " ".join(about))
    parts.append(LOOK_FOR[class_name])
    return "\n\n".join(parts)


# The last paragraph of every pre-written description says what to look for in an image of the class.
LOOK_FOR = {name: text.split("\n\n")[-1] for name, text in FALLBACK_DESCRIPTIONS.items()}
GENERAL_FALLBACK = {name: text.rsplit("\n\n", 1)[0] for name, text in FALLBACK_DESCRIPTIONS.items()}


def fallback_description(class_name, low_confidence, note, alternatives=(), notes=()):
    text = compose(class_name, GENERAL_FALLBACK[class_name], low_confidence, alternatives, notes)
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


def general_text(class_name, api_key=None, model=DEFAULT_MODEL, call=call_groq, attempts=3):
    """The general paragraphs from the language model as (text, None), or (None, why it is not used)."""
    if class_name not in FACTS:
        raise ValueError(f"Unknown class {class_name!r}")
    if not api_key:
        return None, "No API key is configured."
    for _ in range(attempts):
        try:
            text = call(build_messages(class_name), api_key, model)
        except urllib.error.HTTPError as error:
            reason = "the rate limit was reached" if error.code == 429 else f"HTTP error {error.code}"
            return None, f"The language model is unavailable ({reason})."
        except Exception as error:  # network problems, timeouts, unexpected replies
            return None, f"The language model is unavailable ({type(error).__name__})."
        if not text:
            return None, "The language model returned an empty answer."
        if not OFF_TOPIC.search(text):
            return text, None
        # The answers vary a little (temperature 0.3), so a second or third answer is usually usable.
    return None, "The language-model answer was not used because it went beyond the general description."


def describe(class_name, low_confidence, alternatives=(), api_key=None, model=DEFAULT_MODEL, call=call_groq,
             notes=(), general=None):
    """Description of the predicted class; never raises because of the language model.

    alternatives: names of the other likely classes (used when low_confidence is True).
    notes: coarse facts about this image from image_notes().
    general: an already generated (cached) general text; without it the model is asked.
    """
    if class_name not in FACTS:
        raise ValueError(f"Unknown class {class_name!r}")
    alternatives = tuple(alternatives) if low_confidence else ()
    notes = tuple(notes)
    note = None
    if general is None:
        general, note = general_text(class_name, api_key, model, call)
    if general is None:
        return fallback_description(class_name, low_confidence, note, alternatives, notes)
    return Description(text=compose(class_name, general, low_confidence, alternatives, notes), source="llm", note="")
