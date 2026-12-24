"""Codec resolution changes preserve geometric track space, never stale PPE."""
from dataclasses import replace
import json

import pytest

from src.pipeline import Analysis
from src.schemas import ComplianceResult, Detection, InferenceResult, PersonCompliance
from src.tracking import SessionTracker
from src.webcam import WebcamProcessor


def scene(width=640, height=480, *, hardhat=True, index=0, model=None):
    scale = (width / 640, height / 480) * 2

    def item(name, category, bbox):
        return Detection(f"{name}{index}", category, .9,
                         tuple(value * factor for value, factor in zip(bbox, scale)))

    person = item("P", 1, (80, 40, 200, 320))
    helmet = item("H", 0, (110, 40, 165, 80)) if hardhat else None
    vest = item("V", 2, (95, 125, 185, 220))
    detections = tuple(value for value in (person, helmet, vest) if value is not None)
    compliance = ComplianceResult((PersonCompliance(person, helmet, vest, False, False, False),), (), ())
    return Analysis(InferenceResult(detections, width, height, 1., 2.), compliance, None,
                    3., f"controlled-{index}", .25, .45,
                    model_info=model or {"sha256": "same-model", "input_size": 416, "checkpoint": "best_v1.pt"},
                    tracking_detections=(person,))


def test_webcam_codec_resize_and_return_keep_id_but_current_omission_is_immediate():
    subject = SessionTracker(adaptive_resolution=True, temporal_evidence=True, recovery_seconds=.5)
    original = None
    for index, timestamp in enumerate((0., .25, .5)):
        original = subject.update(scene(index=index), timestamp)
    assert original.tracks[0].temporal.phase == "confirmed_current"
    identifier = original.tracks[0].session_track_id
    current = scene(480, 360, hardhat=False, index=3)
    removed = subject.update(current, .6)
    assert removed.tracks[0].session_track_id == identifier
    assert removed.tracks[0].bbox == (60., 30., 150., 240.)
    assert removed.tracks[0].bbox == current.compliance.people[0].person.bbox
    assert removed.tracks[0].status == "check_hardhat"
    assert removed.tracks[0].temporal.phase == "pending_review"
    assert removed.tracks[0].temporal.equipment_source == "current_frame_only"
    assert current.compliance.people[0].hardhat is None
    assert current.compliance.compliant_count == 0
    # Returning to the original codec size is a second scale change. Actual
    # PPE is present now, but the previous omission requires fresh recovery.
    returned = subject.update(scene(index=4), .7)
    assert returned.tracks[0].session_track_id == identifier
    assert returned.tracks[0].bbox == (80., 40., 200., 320.)
    assert returned.tracks[0].temporal.phase == "pending_recovery"
    metrics = subject.metrics_snapshot()
    assert metrics["reference_dimensions"] == metrics["current_dimensions"] == (640, 480)
    assert metrics["resolution_change_count"] == 2
    assert metrics["cumulative_person_detections"] == 5
    assert metrics["observed_track_count"] == 1
    assert metrics["parameters"]["adaptive_resolution_enabled"] is True
    assert metrics["parameters"]["aspect_ratio_relative_tolerance"] == .01
    assert json.loads(json.dumps(metrics))["current_dimensions"] == [640, 480]


def test_codec_resize_does_not_rearm_a_reported_omission_episode():
    subject = SessionTracker(adaptive_resolution=True, temporal_evidence=True, recovery_seconds=.5)
    for index, timestamp in enumerate((0., .25, .5)):
        subject.update(scene(hardhat=False, index=index), timestamp)
    assert len(subject.events_snapshot()) == 1
    for index, (width, height) in enumerate(((480, 360), (320, 240), (640, 480)), start=3):
        result = subject.update(scene(width, height, hardhat=False, index=index), .5 + (index - 2) * .2)
        assert result.tracks[0].local_id == 1
        assert result.tracks[0].status == "check_hardhat"
        assert result.tracks[0].temporal.phase == "confirmed_review"
    assert len(subject.events_snapshot()) == 1
    assert subject.metrics_snapshot()["resolution_change_count"] == 3


def test_legacy_fixed_resolution_still_rejects_a_changed_source():
    subject = SessionTracker()
    subject.update(scene(), 0)
    with pytest.raises(ValueError, match="Source resolution or producing model changed"):
        subject.update(scene(480, 360, index=1), .2)
    assert subject.metrics_snapshot()["parameters"]["adaptive_resolution_enabled"] is False
    assert subject.metrics_snapshot()["resolution_change_count"] == 0


def test_codec_rounding_within_one_percent_is_accepted_in_current_coordinates():
    subject = SessionTracker(adaptive_resolution=True)
    initial = subject.update(scene(), 0)
    rounded = scene(478, 360, index=1)
    result = subject.update(rounded, .2)
    assert result.tracks[0].session_track_id == initial.tracks[0].session_track_id
    assert result.tracks[0].bbox == rounded.compliance.people[0].person.bbox
    assert subject.metrics_snapshot()["current_dimensions"] == (478, 360)


def test_aspect_ratio_change_requires_a_new_session_and_does_not_advance_metrics():
    subject = SessionTracker(adaptive_resolution=True)
    subject.update(scene(), 0)
    with pytest.raises(ValueError, match="aspect ratio changed.*stop and start"):
        subject.update(scene(640, 360, index=1), .2)
    metrics = subject.metrics_snapshot()
    assert metrics["updates"] == 1 and metrics["resolution_change_count"] == 0
    assert metrics["current_dimensions"] == (640, 480)


@pytest.mark.parametrize("change", [{"sha256": "new-model"}, {"input_size": 640}, {"checkpoint": "best_v2.pt"}])
def test_adaptive_resolution_never_accepts_a_changed_producing_model(change):
    subject = SessionTracker(adaptive_resolution=True)
    original = scene()
    subject.update(original, 0)
    metadata = {**original.model_info, **change}
    with pytest.raises(ValueError, match="producing model changed"):
        subject.update(scene(480, 360, index=1, model=metadata), .2)
    assert subject.metrics_snapshot()["updates"] == 1


@pytest.mark.parametrize("width,height", [(0, 480), (640, 0), (-640, 480), (float('nan'), 480)])
def test_adaptive_coordinates_require_valid_initial_dimensions(width, height):
    subject = SessionTracker(adaptive_resolution=True)
    analysis = scene()
    bad = replace(analysis, inference=replace(analysis.inference, width=width, height=height))
    with pytest.raises(ValueError, match="dimensions must be finite and positive"):
        subject.update(bad, 0)


def test_webcam_explicitly_enables_codec_adaptation_and_disabled_tracking_stays_disabled():
    processor = WebcamProcessor(object(), tracking=True)
    assert processor.tracker.adaptive_resolution is True
    assert processor.metrics_snapshot()["tracking"]["parameters"]["adaptive_resolution_enabled"] is True
    processor.on_ended()
    disabled = WebcamProcessor(object(), tracking=False)
    assert disabled.tracker is None and disabled.metrics_snapshot()["tracking"]["enabled"] is False
    disabled.on_ended()


def test_adaptive_resolution_is_an_explicit_boolean():
    with pytest.raises(ValueError, match="Adaptive resolution.*boolean"):
        SessionTracker(adaptive_resolution="yes")
