"""Galaxy descriptions written by a language model (Groq API), with an offline fallback.

The model gets the predicted class, whether the classifier is unsure (and then
the other likely classes) and the reference notes from src/galaxy_info.py, and
is told to rely only on those notes. If there is no API key or the request fails for any reason, the
pre-written description of the class is returned instead, so the app always
shows a description.
"""

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

from src.galaxy_info import COMMON_FACTS, FACTS, FALLBACK_DESCRIPTIONS

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"
# Below this confidence the description must say that the class is uncertain.
LOW_CONFIDENCE = 0.5

SYSTEM_PROMPT = (
    "You explain galaxy images to a general audience for an academic demo app. "
    "Write in plain English, 2 or 3 short paragraphs, 120-170 words in total, no headings, "
    "no bullet points, no markdown. Use ONLY the facts in the reference notes; do not add "
    "names, numbers or claims that are not in them, and never mention the notes themselves. "
    "Paragraph 1: what this type of galaxy is and how it is built. "
    "Paragraph 2: well-known examples from the notes. Last paragraph: "
    "what to look for in the image. If the confidence is low, start by saying clearly that "
    "the classifier is unsure and name the other likely classes."
)


@dataclass
class Description:
    text: str
    source: str  # "llm" or "fallback"
    note: str    # why the fallback was used, empty for "llm"


def is_low_confidence(confidence):
    return confidence < LOW_CONFIDENCE


def build_messages(class_name, low_confidence, alternatives=()):
    """Chat messages for the language model.

    Only the class, whether the classifier is unsure and the alternative classes
    go into the request, not the exact numbers of one image. The same request
    (and the same cached answer) therefore fits every image with this outcome.
    """
    if low_confidence:
        certainty = ("LOW: the classifier is unsure. Other likely classes: "
                     + (", ".join(alternatives) or "none") + ".")
    else:
        certainty = "normal: the classifier is fairly sure."
    user = (
        f"Predicted class: {class_name}\n"
        f"Confidence: {certainty}\n\n"
        f"Reference notes about this class:\n{FACTS[class_name]}\n\n"
        f"Reference notes about the images:\n{COMMON_FACTS}\n\n"
        "Write the description now."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def fallback_description(class_name, low_confidence, note, alternatives=()):
    text = FALLBACK_DESCRIPTIONS[class_name]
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


def describe(class_name, low_confidence, alternatives=(), api_key=None, model=DEFAULT_MODEL, call=call_groq):
    """Description of the predicted class; never raises because of the language model.

    alternatives: names of the other likely classes (used when low_confidence is True).
    """
    if class_name not in FACTS:
        raise ValueError(f"Unknown class {class_name!r}")
    alternatives = tuple(alternatives) if low_confidence else ()

    def fallback(note):
        return fallback_description(class_name, low_confidence, note, alternatives)

    if not api_key:
        return fallback("No API key is configured.")
    try:
        text = call(build_messages(class_name, low_confidence, alternatives), api_key, model)
    except urllib.error.HTTPError as error:
        reason = "the rate limit was reached" if error.code == 429 else f"HTTP error {error.code}"
        return fallback(f"The language model is unavailable ({reason}).")
    except Exception as error:  # network problems, timeouts, unexpected replies
        return fallback(f"The language model is unavailable ({type(error).__name__}).")
    if not text:
        return fallback("The language model returned an empty answer.")
    return Description(text=text, source="llm", note="")
