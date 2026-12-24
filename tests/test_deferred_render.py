"""Deferred rendering must preserve current detections and paint only once."""
from types import SimpleNamespace

import numpy as np
import pytest

from src import pipeline
from src.compliance import assess_compliance
from src.schemas import Detection, InferenceResult
from src.tracking import annotate_tracks
from src.visualization import annotate


class Detector:
    def predict(self, rgb, confidence=.25, iou=.45, **kwargs):
        rows = (Detection('P1', 1, .8, (20, 10, 100, 150)),
                Detection('H1', 0, .7, (40, 10, 70, 30)))
        return InferenceResult(rows, rgb.shape[1], rgb.shape[0], 1, 2)


def test_deferred_render_keeps_raw_predictions_and_current_compliance(monkeypatch):
    rgb = np.full((180, 160, 3), 100, dtype=np.uint8)
    normal = pipeline.analyze_frame(Detector(), rgb)
    def unexpected(*args, **kwargs):
        raise AssertionError('An intermediate image must not be painted.')
    monkeypatch.setattr(pipeline, 'annotate', unexpected)
    deferred = pipeline.analyze_frame(Detector(), rgb, tracking=True, render=False)
    assert deferred.annotated is None and deferred.render_ms == 0
    assert deferred.inference.detections == normal.inference.detections
    assert deferred.compliance == normal.compliance
    assert deferred.association_ms >= 0
    assert np.array_equal(rgb, np.full_like(rgb, 100))
    tracks = SimpleNamespace(tracks=(SimpleNamespace(detection_id='P1', display_id='T0001', is_low_confidence=False),))
    painted = annotate_tracks(rgb, deferred, tracks)
    assert painted.shape == rgb.shape and not np.array_equal(painted, rgb)
    assert deferred.compliance.people[0].person.id == 'P1'


def test_default_render_remains_available_to_image_exports():
    rgb = np.zeros((180, 160, 3), dtype=np.uint8)
    analysis = pipeline.analyze_frame(Detector(), rgb)
    assert np.array_equal(analysis.annotated, annotate(rgb, analysis.compliance))
    assert analysis.render_ms >= 0 and analysis.association_ms >= 0


def test_invalid_render_flag_fails_before_inference():
    class NoInference:
        def predict(self, *args, **kwargs):
            raise AssertionError('Validation must happen first.')
    with pytest.raises(ValueError, match='boolean'):
        pipeline.analyze_frame(NoInference(), np.zeros((2, 2, 3), dtype=np.uint8), render=1)
