"""Tests for src.llm and src.galaxy_info. No network access: the API call is replaced."""

import io
import urllib.error

import numpy as np
import pytest

from src.config import CLASS_NAMES
from src.galaxy_info import FACTS, FALLBACK_DESCRIPTIONS
from src.llm import (OTHER_TELESCOPE_NOTE, SYSTEM_PROMPT, build_messages, describe, image_notes, is_greyscale,
                     is_low_confidence)


def fake_reply(text):
    def call(messages, api_key, model):
        call.messages = messages
        return text
    return call


def failing_call(error):
    def call(messages, api_key, model):
        raise error
    return call


def test_every_class_has_notes_and_fallback():
    for name in CLASS_NAMES:
        assert len(FACTS[name]) > 100
        assert FALLBACK_DESCRIPTIONS[name].count("\n\n") >= 1   # at least two paragraphs


@pytest.mark.parametrize("key", [None, ""])
def test_without_key_the_fallback_is_used(key):
    result = describe(CLASS_NAMES[5], False, api_key=key)
    assert result.source == "fallback"
    assert result.text == FALLBACK_DESCRIPTIONS[CLASS_NAMES[5]]
    assert "No API key" in result.note


def test_low_confidence_fallback_says_it_is_unsure():
    result = describe(CLASS_NAMES[0], True, [CLASS_NAMES[1], CLASS_NAMES[7]])
    assert result.text.startswith("The classifier is not sure")
    assert CLASS_NAMES[1] in result.text


def test_rate_limit_falls_back():
    error = urllib.error.HTTPError("https://api.groq.com", 429, "Too Many Requests", {}, io.BytesIO(b""))
    result = describe(CLASS_NAMES[2], False, api_key="test-key", call=failing_call(error))
    assert result.source == "fallback" and "rate limit" in result.note


@pytest.mark.parametrize("error", [TimeoutError(), urllib.error.URLError("no network"), KeyError("choices")])
def test_network_errors_fall_back(error):
    result = describe(CLASS_NAMES[3], False, api_key="test-key", call=failing_call(error))
    assert result.source == "fallback"


def test_empty_answer_falls_back():
    result = describe(CLASS_NAMES[3], False, api_key="test-key", call=fake_reply(""))
    assert result.source == "fallback"


def test_llm_answer_is_used_and_prompt_contains_the_notes():
    call = fake_reply("A barred spiral galaxy ...")
    result = describe(CLASS_NAMES[5], False, api_key="test-key", call=call)
    assert result.source == "llm" and result.text == "A barred spiral galaxy ..."
    system, user = call.messages
    assert "ONLY the facts" in system["content"]
    assert FACTS[CLASS_NAMES[5]] in user["content"]


def test_prompt_mentions_uncertainty_and_alternatives():
    user = build_messages(CLASS_NAMES[7], True, [CLASS_NAMES[6], CLASS_NAMES[0]])[1]["content"]
    assert "LOW" in user and CLASS_NAMES[6] in user and CLASS_NAMES[0] in user
    user = build_messages(CLASS_NAMES[7], False)[1]["content"]
    assert "LOW" not in user


def test_alternatives_are_ignored_when_confident():
    call = fake_reply("text")
    describe(CLASS_NAMES[7], False, [CLASS_NAMES[6]], api_key="k", call=call)
    assert CLASS_NAMES[6] not in call.messages[1]["content"]


def test_unknown_class_raises():
    with pytest.raises(ValueError):
        describe("Not a class", False)


@pytest.mark.parametrize("confidence, low", [(0.2, True), (0.4999, True), (0.5, False), (0.97, False)])
def test_low_confidence_threshold(confidence, low):
    assert is_low_confidence(confidence) is low


# ---------------------------------------------------------------- notes about one image
def probs_with(top, second, top_class=5, second_class=6):
    p = np.full(10, (1 - top - second) / 8)
    p[top_class], p[second_class] = top, second
    return p


def centred_map(row=3, col=3):
    cam = np.zeros((7, 7))
    cam[row, col] = 1
    return cam


@pytest.mark.parametrize("top, word", [(0.95, "very high"), (0.8, "high (70"), (0.6, "moderate"), (0.4, "low")])
def test_notes_put_the_confidence_into_buckets(top, word):
    notes = image_notes(probs_with(top, 0.05), centred_map())
    assert word in notes[0]


def test_second_class_is_named_only_when_it_is_likely():
    assert any(CLASS_NAMES[6] in n for n in image_notes(probs_with(0.6, 0.3), centred_map()))
    assert not any(CLASS_NAMES[6] in n for n in image_notes(probs_with(0.9, 0.05), centred_map()))


def test_notes_say_where_the_grad_cam_map_is_strongest():
    assert "in the centre" in image_notes(probs_with(0.9, 0.05), centred_map(3, 4))[-1]
    assert "away from the centre" in image_notes(probs_with(0.9, 0.05), centred_map(0, 6))[-1]


def test_same_outcome_gives_the_same_notes():
    # Different exact numbers, same buckets: the cached description can be reused.
    assert image_notes(probs_with(0.91, 0.05), centred_map()) == image_notes(probs_with(0.97, 0.01), centred_map())


def test_other_telescope_note_reaches_the_prompt_and_the_fallback():
    notes = image_notes(probs_with(0.9, 0.05), centred_map(), other_telescope=True)
    user = build_messages(CLASS_NAMES[5], False, (), notes)[1]["content"]
    assert "Notes about this image" in user and "another telescope" in user
    fallback = describe(CLASS_NAMES[5], False, notes=notes)
    assert fallback.text.startswith(OTHER_TELESCOPE_NOTE)


def test_notes_are_sent_to_the_model():
    call = fake_reply("text")
    notes = image_notes(probs_with(0.6, 0.3), centred_map())
    describe(CLASS_NAMES[5], False, api_key="k", call=call, notes=notes)
    assert all(n in call.messages[1]["content"] for n in notes)


def test_an_empty_grad_cam_map_gives_no_location_note():
    notes = image_notes(probs_with(0.9, 0.05), np.zeros((7, 7)), other_telescope=True)
    assert not any("Grad-CAM" in n for n in notes)
    assert "another telescope" in notes[-1]


def test_greyscale_images_are_detected():
    grey = np.repeat(np.linspace(0, 255, 224 * 224).reshape(224, 224, 1), 3, axis=2)
    colour = grey.copy()
    colour[..., 2] = 255 - colour[..., 2]
    assert is_greyscale(grey)
    assert not is_greyscale(colour)


def test_greyscale_note_reaches_the_prompt():
    notes = image_notes(probs_with(0.9, 0.05), centred_map(), greyscale=True)
    assert any("greyscale" in n for n in notes)
    assert "in the centre" in notes[-1]
    assert not any("greyscale" in n for n in image_notes(probs_with(0.9, 0.05), centred_map()))
    user = build_messages(CLASS_NAMES[5], False, (), notes)[1]["content"]
    assert "greyscale" in user


def test_prompt_forbids_describing_the_image_beyond_the_notes():
    assert "do not mention any colours of this image" in SYSTEM_PROMPT
    assert "do not use the words confirm" in SYSTEM_PROMPT
    assert "which features drove or guided the prediction" in SYSTEM_PROMPT


def test_grad_cam_note_does_not_claim_where_the_galaxy_is():
    # The map can be strongest in the centre even when the galaxy is elsewhere in the frame.
    assert not any("where the galaxy is" in n for n in image_notes(probs_with(0.9, 0.05), centred_map(3, 4)))
