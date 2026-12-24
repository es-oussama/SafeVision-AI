"""Real ByteTrack on controlled synthetic boxes; no claims about real-video accuracy."""

from dataclasses import replace
import json
from threading import Lock
from types import SimpleNamespace

import numpy as np
import pytest

from src.compliance import assess_compliance
from src.detector import PPEDetector
from src.pipeline import Analysis, analyze_frame
from src.schemas import Detection, InferenceResult
from src.tracking import SessionTracker, annotate_tracks


def frame(people=(), *, low_people=(), compliant=False, index=0):
    detections = []
    for i, (x, y) in enumerate(people):
        detections.append(Detection(f"F{index}P{i}", 1, .9, (x, y, x + 80, y + 200)))
        if compliant:
            detections += [Detection(f"F{index}H{i}", 0, .9, (x + 20, y, x + 60, y + 30)),
                           Detection(f"F{index}V{i}", 2, .9, (x + 10, y + 60, x + 70, y + 130))]
    raw = tuple(item for item in detections if item.class_id == 1)
    raw += tuple(Detection(f"F{index}L{i}", 1, .15, (x, y, x + 80, y + 200))
                 for i, (x, y) in enumerate(low_people))
    compliance = assess_compliance(tuple(detections), (640, 480))
    return Analysis(InferenceResult(tuple(detections), 640, 480, 1, 2), compliance,
                    np.zeros((480, 640, 3), np.uint8), 3, f"synthetic-{index}", .25, .45,
                    tracking_detections=raw)


def test_movement_and_sessions_keep_local_ids_separate_from_detection_counts():
    first, second = SessionTracker(), SessionTracker()
    for index in range(4):
        analysis = frame([(20 + index * 3, 20), (300 + index * 2, 20)], index=index)
        a = first.update(analysis, index * .2)
        b = second.update(analysis, index * .2)
        assert [track.local_id for track in a.tracks] == [1, 2]
        assert [track.local_id for track in b.tracks] == [1, 2]
        assert set(a.track_ids.values()).isdisjoint(b.track_ids.values())
    assert a.cumulative_person_detections == 8
    assert a.observed_track_count == 2
    assert json.loads(json.dumps(a.as_dict()))["scope"].startswith("observed_person_track_fragments")


def test_short_occlusion_retains_id_and_empty_frames_create_no_alert():
    tracker = SessionTracker(lost_seconds=2.)
    original = tracker.update(frame([(20, 20)]), 0).tracks[0].session_track_id
    tracker.update(frame([(23, 20)], index=1), .2)
    empty = tracker.update(frame(index=2), .4)
    assert empty.tracks == () and empty.new_events == ()
    recovered = tracker.update(frame([(26, 20)], index=3), .6)
    assert recovered.tracks[0].session_track_id == original
    assert recovered.observed_track_count == 1
    assert tracker.events_snapshot() == []


def test_low_confidence_stage_recovers_existing_track_without_compliance_event():
    tracker = SessionTracker(confirmation_seconds=.1, min_review_observations=2)
    original = tracker.update(frame([(20, 20)]), 0).tracks[0].session_track_id
    recovered = tracker.update(frame(low_people=[(23, 20)], index=1), .2)
    assert recovered.tracks[0].session_track_id == original
    assert recovered.tracks[0].is_low_confidence and recovered.tracks[0].status is None
    assert recovered.track_ids == {} and recovered.cumulative_person_detections == 1
    assert recovered.new_events == ()
    high = tracker.update(frame([(26, 20)], index=2), .4)
    assert high.tracks[0].session_track_id == original
    assert high.new_events == ()  # low-score interval broke confirmation
    new_low = SessionTracker().update(frame(low_people=[(100, 20)]), 0)
    assert new_low.observed_track_count == 0  # low boxes do not start tracks


def test_long_gap_fragments_track_instead_of_claiming_same_verified_person():
    tracker = SessionTracker(lost_seconds=1.)
    original = tracker.update(frame([(20, 20)]), 0).tracks[0].session_track_id
    tracker.update(frame(index=1), .3)
    tracker.update(frame([(20, 20)], index=2), 2.)
    returned = tracker.update(frame([(20, 20)], index=3), 2.2)
    assert returned.tracks[0].session_track_id != original
    assert returned.observed_track_count == 2
    assert returned.cumulative_person_detections == 3


def test_entry_exit_distinct_tracks_and_track_age_use_seconds_not_frame_count():
    tracker = SessionTracker(lost_seconds=.5)
    tracker.update(frame([(20, 20)]), 0)
    tracker.update(frame([(20, 20), (300, 20)], index=1), .1)
    two = tracker.update(frame([(20, 20), (300, 20)], index=2), .2)
    assert two.observed_track_count == 2
    only_second = tracker.update(frame([(300, 20)], index=3), .3)
    assert [t.local_id for t in only_second.tracks] == [2]
    tracker.update(frame([(20, 20), (300, 20)], index=4), 1.0)
    later = tracker.update(frame([(20, 20), (300, 20)], index=5), 1.1)
    assert set(t.local_id for t in later.tracks).isdisjoint({1, 2})
    assert later.observed_track_count == 4


def test_review_events_require_temporal_confirmation_deduplicate_and_cooldown():
    tracker = SessionTracker(confirmation_seconds=.4, min_review_observations=3,
                             cooldown_seconds=2.)
    for index, timestamp in enumerate((0, .2, .4, .6, .8)):
        result = tracker.update(frame([(20, 20)], index=index), timestamp)
    assert tracker.metrics_snapshot()["review_event_count"] == 1
    event = tracker.events_snapshot()[0]
    assert event["status"] == "check_equipment"
    assert event["consecutive_observations"] == 3
    assert "not_proven_non_compliance" in event["scope"]
    tracker.update(frame([(20, 20)], compliant=True, index=5), 1.)
    for index, timestamp in enumerate((1.1, 1.3, 1.5), start=6):
        tracker.update(frame([(20, 20)], index=index), timestamp)
    assert tracker.metrics_snapshot()["review_event_count"] == 1
    after_cooldown = tracker.update(frame([(20, 20)], index=9), 2.5)
    assert len(after_cooldown.new_events) == 1
    assert tracker.metrics_snapshot()["review_event_count"] == 2


def test_event_retention_is_bounded_while_total_counter_is_preserved():
    tracker = SessionTracker(confirmation_seconds=0, min_review_observations=2,
                             cooldown_seconds=0, max_events=2)
    time = 0
    for episode in range(4):
        for compliant in (False, False, True):
            tracker.update(frame([(20, 20)], compliant=compliant, index=episode), time)
            time += .1
    assert len(tracker.events_snapshot()) == 2
    assert tracker.metrics_snapshot()["review_event_count"] == 4
    assert tracker.metrics_snapshot()["retained_review_event_count"] == 2


def test_timestamp_and_threshold_changes_fail_explicitly():
    tracker = SessionTracker()
    analysis = frame([(20, 20)])
    tracker.update(analysis, 1)
    with pytest.raises(ValueError, match="non-decreasing"):
        tracker.update(analysis, .5)
    with pytest.raises(ValueError, match="finite"):
        tracker.update(analysis, float("nan"))
    with pytest.raises(ValueError, match="new tracking session"):
        tracker.update(replace(analysis, confidence=.4), 2)
    with pytest.raises(ValueError, match="resolution or producing model"):
        tracker.update(replace(analysis, inference=replace(analysis.inference, width=320)), 2)
    with pytest.raises(ValueError, match="resolution or producing model"):
        tracker.update(replace(analysis, model_info={"sha256": "different-model"}), 2)


def test_missing_dependency_fails_before_tracker_import_or_implicit_install(monkeypatch):
    from src import tracking

    monkeypatch.setattr(tracking.util, "find_spec", lambda package: None)
    with pytest.raises(tracking.TrackingUnavailableError, match="explicitly installed"):
        SessionTracker()


def test_annotation_preserves_source_ids_and_never_draws_low_only_person():
    tracker = SessionTracker()
    analysis = frame([(20, 20)])
    result = tracker.update(analysis, 0)
    original_id = analysis.compliance.people[0].person.id
    rendered = annotate_tracks(np.zeros((480, 640, 3), np.uint8), analysis, result, "fr")
    assert rendered.shape == (480, 640, 3) and np.any(rendered)
    assert analysis.compliance.people[0].person.id == original_id
    low_analysis = frame(low_people=[(22, 20)], index=1)
    low_result = tracker.update(low_analysis, .2)
    rendered_low = annotate_tracks(np.zeros((480, 640, 3), np.uint8), low_analysis, low_result)
    assert not np.any(rendered_low)


def test_one_low_threshold_forward_pass_keeps_weak_boxes_out_of_compliance():
    class Rows:
        def cpu(self):
            return self

        def numpy(self):
            return np.array([[20, 20, 100, 220, .9, 1], [200, 20, 280, 220, .15, 1],
                             [30, 20, 60, 50, .2, 0], [30, 80, 80, 150, .2, 2]], dtype=np.float32)

    calls = []

    class Model:
        def predict(self, **kwargs):
            calls.append(kwargs)
            return [SimpleNamespace(boxes=SimpleNamespace(data=Rows()), speed={"inference": 1})]

    detector = PPEDetector.__new__(PPEDetector)
    detector._lock, detector._input_size, detector.model = Lock(), 416, Model()
    detector.threads = 4  # This controlled double bypasses the constructor's CPU budget.
    detector._metadata = {"checkpoint": "controlled_test_double"}
    analysis = analyze_frame(detector, np.zeros((480, 640, 3), np.uint8), tracking=True)
    assert len(calls) == 1 and calls[0]["conf"] == .1
    assert len(analysis.inference.detections) == 1
    assert len(analysis.tracking_detections) == 2
    assert len(analysis.compliance.people) == 1
    assert analysis.compliance.people[0].status == "check_equipment"
    assert all(item.confidence >= .25 for item in analysis.inference.detections)


@pytest.mark.integration
def test_real_checkpoint_tracking_forward_is_single_and_thresholded(detector, monkeypatch):
    from src.utils import ROOT, load_image

    original = detector.model.predict
    calls = []

    def counted(**kwargs):
        calls.append(kwargs["conf"])
        return original(**kwargs)

    monkeypatch.setattr(detector.model, "predict", counted)
    rgb = load_image((ROOT / "assets/v3/monitoring.png").read_bytes())
    analysis = analyze_frame(detector, rgb, tracking=True)
    assert calls == [.1]
    assert analysis.tracking_detections is not None
    assert all(item.class_id == 1 for item in analysis.tracking_detections)
    assert all(item.confidence >= .25 for item in analysis.inference.detections)
    result = SessionTracker().update(analysis, 0)
    assert result.low_confidence_available and result.observed_track_count >= 1
