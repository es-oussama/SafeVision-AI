"""Public pixel behavior must stay independent of previous cached label content."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from src.schemas import ComplianceResult, Detection, PersonCompliance
from src.visualization import RenderOptions, annotate


def scene(width, height, *, compliant=True, identifier="T0001", confidence=.83):
    person = Detection(identifier, 1, confidence, (.15 * width, .10 * height, .80 * width, .90 * height))
    hardhat = Detection("H1", 0, .92, (.30 * width, .09 * height, .50 * width, .24 * height))
    vest = Detection("V1", 2, .74, (.25 * width, .35 * height, .65 * width, .68 * height))
    return ComplianceResult((PersonCompliance(person, hardhat if compliant else None, vest),), ())


@pytest.mark.parametrize("width", [160, 800, 1280])
def test_locale_size_scores_and_content_round_trip_keep_exact_pixels(width):
    pixels = np.full((max(96, round(width * .75)), width, 3), 112, np.uint8)
    original = pixels.copy()
    comp = scene(width, pixels.shape[0])
    before = asdict(comp)
    french = annotate(pixels, comp, "fr")
    english = annotate(pixels, comp, "en")
    assert not np.array_equal(french, english)
    without_scores = annotate(pixels, comp, "fr", RenderOptions(scores=False))
    assert not np.array_equal(french, without_scores)
    changed = replace(comp, people=(replace(comp.people[0], person=replace(comp.people[0].person, confidence=.97)),))
    assert not np.array_equal(french, annotate(pixels, changed, "fr"))
    other = np.zeros((240, 320, 3), np.uint8)
    annotate(other, scene(320, 240, identifier="ANOTHER_LABEL"), "en")
    assert np.array_equal(annotate(pixels, comp, "fr"), french)
    assert np.array_equal(pixels, original) and asdict(comp) == before


def test_current_status_color_never_reuses_previous_compliance_color():
    pixels = np.zeros((300, 400, 3), np.uint8)
    compliant, review = scene(400, 300), scene(400, 300, compliant=False)
    first = annotate(pixels, compliant, "fr")
    current = annotate(pixels, review, "fr")
    # Sample the person's left border, away from labels and equipment boxes.
    assert tuple(first[150, 60]) == (4, 120, 87)
    assert tuple(current[150, 60]) == (180, 83, 9)
    assert review.people[0].status == "check_hardhat"
    assert np.array_equal(annotate(pixels, compliant, "fr"), first)


def test_cache_churn_cannot_change_an_earlier_render_or_retain_other_person_labels():
    pixels = np.zeros((96, 128, 3), np.uint8)
    comp = scene(128, 96, compliant=False, identifier="INITIAL_PERSON")
    initial = annotate(pixels, comp, "fr")
    for index in range(530):
        different = replace(comp, people=(replace(comp.people[0], person=replace(comp.people[0].person, id=f"OTHER_{index:04d}")),))
        annotate(pixels, different, "en" if index % 2 else "fr")
    assert np.array_equal(annotate(pixels, comp, "fr"), initial)
    assert comp.people[0].person.id == "INITIAL_PERSON"
