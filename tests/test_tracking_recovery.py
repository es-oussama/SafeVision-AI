"""Confirmed event recovery changes alerts only, never instantaneous PPE evidence."""

import json

import numpy as np
import pytest

from src.compliance import assess_compliance
from src.pipeline import Analysis
from src.schemas import Detection, InferenceResult
from src.tracking import SessionTracker


def scene(status="check_hardhat", *, weak=False, empty=False):
    person = Detection("P", 1, .15 if weak else .9, (20, 20, 100, 220))
    helmet = Detection("H", 0, .9, (40, 20, 80, 50))
    vest = Detection("V", 2, .9, (30, 80, 90, 150))
    detections = [] if weak or empty else [person]
    if detections:
        if status in ("detected_compliant", "check_vest"):
            detections.append(helmet)
        if status in ("detected_compliant", "check_hardhat"):
            detections.append(vest)
    comp = assess_compliance(tuple(detections), (320, 240))
    return Analysis(InferenceResult(tuple(detections), 320, 240, 1, 2), comp,
                    np.zeros((240, 320, 3), np.uint8), 3, "controlled", .25, .45,
                    tracking_detections=() if empty else (person,))


def apply(tracker, status, timestamps):
    results = []
    for timestamp in timestamps:
        analysis = scene(status)
        result = tracker.update(analysis, timestamp)
        assert analysis.compliance.people[0].status == status
        assert all(track.status == status for track in result.tracks)
        results.append(result)
    return results


def test_single_compliant_frame_does_not_rearm_a_continuing_review_episode():
    tracker = SessionTracker(recovery_seconds=.5, cooldown_seconds=0)
    apply(tracker, "check_hardhat", (0, .25, .5))
    assert tracker.metrics_snapshot()["review_event_count"] == 1
    compliant = scene("detected_compliant")
    current = tracker.update(compliant, .75)
    # The instantaneous result does change immediately; only event rearming waits.
    assert compliant.compliance.people[0].status == "detected_compliant"
    assert current.tracks[0].status == "detected_compliant"
    apply(tracker, "check_hardhat", (1, 1.25, 1.5, 1.75))
    assert tracker.metrics_snapshot()["review_event_count"] == 1


@pytest.mark.parametrize("recovery_times", [(1., 1.6), (1., 1.1, 1.2)])
def test_recovery_needs_both_three_observations_and_half_a_second(recovery_times):
    tracker = SessionTracker(recovery_seconds=.5, cooldown_seconds=0)
    apply(tracker, "check_hardhat", (0, .25, .5))
    apply(tracker, "detected_compliant", recovery_times)
    start = recovery_times[-1] + .1
    apply(tracker, "check_hardhat", (start, start + .25, start + .5, start + .75))
    assert tracker.metrics_snapshot()["review_event_count"] == 1


def test_confirmed_recovery_rearms_but_preserves_per_reason_cooldown():
    tracker = SessionTracker(recovery_seconds=.5, cooldown_seconds=2.)
    apply(tracker, "check_hardhat", (0, .25, .5))
    apply(tracker, "detected_compliant", (.6, .9, 1.2))
    apply(tracker, "check_hardhat", (1.3, 1.6, 1.9))
    assert tracker.metrics_snapshot()["review_event_count"] == 1
    result = tracker.update(scene("check_hardhat"), 2.5)
    assert len(result.new_events) == 1
    assert result.new_events[0].status == "check_hardhat"
    assert result.observed_track_count == 1
    assert tracker.metrics_snapshot()["review_event_count"] == 2


def test_reason_flicker_does_not_rearm_old_reason_or_suppress_confirmed_new_reason():
    tracker = SessionTracker(recovery_seconds=.5, cooldown_seconds=10.)
    apply(tracker, "check_hardhat", (0, .25, .5))
    tracker.update(scene("check_vest"), .7)  # Brief different reason does not confirm.
    apply(tracker, "check_hardhat", (.9, 1.2, 1.5))
    assert tracker.metrics_snapshot()["review_event_count"] == 1
    changed = apply(tracker, "check_vest", (1.7, 2., 2.3))[-1]
    assert [event.status for event in changed.new_events] == ["check_vest"]
    assert [event["status"] for event in tracker.events_snapshot()] == ["check_hardhat", "check_vest"]
    # Returning to an already-reported reason does not rearm it, even after
    # cooldown, unless compliant recovery was actually confirmed.
    for index in range(36):
        tracker.update(scene("check_hardhat"), 2.5 + index * .25)
    assert tracker.metrics_snapshot()["review_event_count"] == 2


@pytest.mark.parametrize("gap", ["empty", "weak"])
def test_unknown_or_low_confidence_breaks_recovery_without_inventing_ppe(gap):
    tracker = SessionTracker(recovery_seconds=.5, cooldown_seconds=0)
    apply(tracker, "check_hardhat", (0, .25, .5))
    apply(tracker, "detected_compliant", (.7, 1.))
    unknown = scene(empty=gap == "empty", weak=gap == "weak")
    result = tracker.update(unknown, 1.1)
    assert not unknown.compliance.people and not result.new_events
    assert all(track.status is None for track in result.tracks)
    apply(tracker, "detected_compliant", (1.2, 1.5))
    apply(tracker, "check_hardhat", (1.6, 1.9, 2.2))
    assert tracker.metrics_snapshot()["review_event_count"] == 1


def test_legacy_default_and_new_policy_are_explicit_in_exportable_parameters():
    legacy = SessionTracker(cooldown_seconds=0)
    apply(legacy, "check_hardhat", (0, .25, .5))
    legacy.update(scene("detected_compliant"), .75)
    apply(legacy, "check_hardhat", (1., 1.25, 1.5))
    assert legacy.metrics_snapshot()["review_event_count"] == 2
    assert legacy.parameters["event_recovery_policy"] == "legacy_single_compliant_observation"
    new = SessionTracker(recovery_seconds=.5, min_recovery_observations=3)
    parameters = json.loads(json.dumps(new.parameters))
    assert parameters["recovery_seconds"] == .5 and parameters["min_recovery_observations"] == 3
    assert parameters["event_recovery_policy"] == "per_reason_episode_until_confirmed_compliant_recovery"
    assert parameters["cooldown_scope"] == "per_reason"
    assert parameters["instantaneous_status_smoothing"] is False


@pytest.mark.parametrize("settings", [{"recovery_seconds": .49}, {"recovery_seconds": -1},
                                      {"recovery_seconds": float("nan")}, {"recovery_seconds": float("inf")},
                                      {"min_recovery_observations": 2}, {"min_recovery_observations": True}])
def test_recovery_policy_rejects_inadequate_or_nonfinite_confirmation(settings):
    with pytest.raises(ValueError, match="recovery"):
        SessionTracker(**settings)
