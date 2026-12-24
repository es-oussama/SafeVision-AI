"""A current live summary must use the same source-age limit as its renderer."""
import math

import av
import numpy as np
import pytest

from src.schemas import InferenceResult
from src.ui.live_state import current_result_is_fresh
from src.webcam import WebcamProcessor


def diagnostic(age=0., threshold=1500., **extra):
    return {"latest_result_age_ms": age, "max_result_age_ms": threshold, "ended": False, **extra}


@pytest.mark.parametrize("age", [0., 1499., 1500.])
def test_freshness_accepts_valid_current_source_through_the_exact_renderer_threshold(age):
    assert current_result_is_fresh(object(), diagnostic(age))


@pytest.mark.parametrize("age", [1500.001, -1., math.nan, math.inf, -math.inf, None, "0", True])
def test_missing_invalid_or_expired_source_age_is_never_current(age):
    assert not current_result_is_fresh(object(), diagnostic(age))


@pytest.mark.parametrize("threshold", [-1., math.nan, math.inf, None, "1500", True])
def test_missing_or_invalid_renderer_threshold_is_not_guessed(threshold):
    assert not current_result_is_fresh(object(), diagnostic(threshold=threshold))


def test_no_result_no_diagnostic_error_or_ended_session_cannot_be_fresh():
    assert not current_result_is_fresh(None, diagnostic())
    assert not current_result_is_fresh(object(), None)
    assert not current_result_is_fresh(object(), {})
    assert not current_result_is_fresh(object(), diagnostic(), error="failed inference")
    assert not current_result_is_fresh(object(), diagnostic(ended=True))


def test_actual_webcam_clock_age_and_ended_state_agree_with_ui_freshness():
    class Clock:
        now = 100.
        def __call__(self):
            return self.now
    class Detector:
        def predict(self, pixels, confidence, iou):
            return InferenceResult((), pixels.shape[1], pixels.shape[0], 1., 2.)
    clock = Clock()
    processor = WebcamProcessor(Detector(), clock=clock, tracking=False, max_result_age=1.5)
    processor.recv(av.VideoFrame.from_ndarray(np.zeros((12, 16, 3), np.uint8), format="rgb24"))
    latest, _, error = processor.snapshot()
    assert current_result_is_fresh(latest, processor.metrics_snapshot(), error)
    clock.now += 1.5
    assert current_result_is_fresh(latest, processor.metrics_snapshot(), error)
    clock.now += .01
    expired = processor.metrics_snapshot()
    assert expired["max_result_age_ms"] == 1500
    assert expired["latest_result_is_fresh"] is False
    assert not current_result_is_fresh(latest, expired, error)
    processor.on_ended()
    assert not current_result_is_fresh(processor.snapshot()[0], processor.metrics_snapshot())
