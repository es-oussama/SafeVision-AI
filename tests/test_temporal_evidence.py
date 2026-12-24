"""Current evidence and temporal confirmation stay distinct; no neural inference.

The controlled scenes specify current associations deliberately. Geometric
association quality is tested separately in test_compliance.py.
"""
from dataclasses import FrozenInstanceError
import json

import numpy as np
import pytest

from src.pipeline import Analysis
from src.schemas import ComplianceResult, Detection, InferenceResult, PersonCompliance
from src.tracking import SessionTracker


def scene(status="detected_compliant", *, frame=0, weak=False, ambiguous=False,
          partial=False, small=False, empty=False):
    person = Detection(f"P{frame}", 1, .15 if weak else .9, (50, 30, 130, 230))
    helmet = Detection(f"H{frame}", 0, .9, (70, 30, 110, 60))
    vest = Detection(f"V{frame}", 2, .9, (60, 90, 120, 160))
    hardhat = helmet if status in {"detected_compliant", "check_vest"} else None
    high_vest = vest if status in {"detected_compliant", "check_hardhat"} else None
    detections = (() if weak or empty else
                  tuple(item for item in (person, hardhat, high_vest) if item is not None))
    people = (() if weak or empty else
              (PersonCompliance(person, hardhat, high_vest, ambiguous, partial, small),))
    return Analysis(InferenceResult(detections, 640, 480, 1., 2.),
                    ComplianceResult(people, (), ()), np.zeros((480, 640, 3), np.uint8),
                    3., f"controlled-{frame}", .25, .45,
                    tracking_detections=() if empty else (person,))


def tracker(**kwargs):
    return SessionTracker(temporal_evidence=True, recovery_seconds=.5, **kwargs)


def observe(subject, status, timestamps, **kwargs):
    result = None
    for index, timestamp in enumerate(timestamps):
        result = subject.update(scene(status, frame=index, **kwargs), timestamp)
    return result


def test_temporal_evidence_is_explicit_opt_in_and_does_not_change_legacy_status():
    subject = SessionTracker()
    analysis = scene("check_hardhat")
    result = subject.update(analysis, 0)
    assert result.tracks[0].status == "check_hardhat"
    assert result.tracks[0].temporal is None
    assert subject.metrics_snapshot()["parameters"]["temporal_evidence_enabled"] is False
    assert analysis.compliance.people[0].hardhat is None


def test_first_current_omission_immediately_removes_positive_temporal_confirmation():
    subject = tracker()
    confirmed = observe(subject, "detected_compliant", (0., .25, .5))
    assert confirmed.tracks[0].temporal.phase == "confirmed_current"
    missing = scene("check_hardhat", frame=3)
    changed = subject.update(missing, .6)
    assert changed.tracks[0].session_track_id == confirmed.tracks[0].session_track_id
    assert changed.tracks[0].status == "check_hardhat"
    assert changed.tracks[0].temporal.phase == "pending_review"
    assert changed.tracks[0].temporal.candidate_status == "check_hardhat"
    assert changed.new_events == ()
    assert missing.compliance.people[0].hardhat is None
    assert not missing.compliance.compliant_count


def test_single_omission_then_return_exposes_pending_recovery_without_fabricating_ppe():
    subject = tracker()
    observe(subject, "detected_compliant", (0., .25, .5))
    subject.update(scene("check_vest", frame=3), .6)
    first_return = subject.update(scene(frame=4), .7)
    assert first_return.tracks[0].status == "detected_compliant"  # Actual current detections.
    assert first_return.tracks[0].temporal.phase == "pending_recovery"
    assert first_return.tracks[0].temporal.consecutive_observations == 1
    subject.update(scene(frame=5), .95)
    recovered = subject.update(scene(frame=6), 1.2)
    assert recovered.tracks[0].temporal.phase == "confirmed_current"
    assert subject.events_snapshot() == []  # One omission did not become an alert.


def test_sustained_current_removal_becomes_confirmed_review_and_deduplicates():
    subject = tracker()
    observe(subject, "detected_compliant", (0., .25, .5))
    removed = observe(subject, "check_hardhat", (.6, .85, 1.1, 1.4, 1.7))
    assert removed.tracks[0].temporal.phase == "confirmed_review"
    assert removed.tracks[0].status == "check_hardhat"
    assert len(subject.events_snapshot()) == 1
    assert subject.events_snapshot()[0]["status"] == "check_hardhat"
    assert removed.tracks[0].temporal.equipment_source == "current_frame_only"


@pytest.mark.parametrize("times", [(0., .6), (0., .1, .2)])
def test_positive_temporal_confirmation_needs_both_time_and_observations(times):
    result = observe(tracker(), "detected_compliant", times)
    assert result.tracks[0].temporal.phase == "pending_confirmation"


@pytest.mark.parametrize("partial,small", [(True, False), (False, True), (True, True)])
def test_partial_and_small_are_context_not_automatic_rejection_of_current_valid_ppe(partial, small):
    result = observe(tracker(), "detected_compliant", (0., .25, .5), partial=partial, small=small)
    evidence = result.tracks[0].temporal
    assert evidence.phase == "confirmed_current"
    assert evidence.uncertainty_flags == ()
    assert ("partial" in evidence.context_flags) is partial
    assert ("small" in evidence.context_flags) is small
    assert result.tracks[0].status == "detected_compliant"


def test_ambiguous_current_association_cannot_create_positive_temporal_evidence():
    result = observe(tracker(), "detected_compliant", (0., .25, .5), ambiguous=True)
    assert result.tracks[0].status == "detected_compliant"  # Canonical current status is preserved.
    assert result.tracks[0].temporal.phase == "uncertain"
    assert "ambiguous" in result.tracks[0].temporal.uncertainty_flags
    assert result.tracks[0].temporal.consecutive_observations == 0


@pytest.mark.parametrize("enabled,expected_events", [(True, 1), (False, 2)])
def test_only_opt_in_temporal_policy_prevents_ambiguous_positive_event_rearming(enabled, expected_events):
    subject = SessionTracker(temporal_evidence=enabled, recovery_seconds=.5, cooldown_seconds=0.)
    observe(subject, "check_hardhat", (0., .25, .5))
    uncertain = observe(subject, "detected_compliant", (.6, .85, 1.1), ambiguous=True)
    assert uncertain.tracks[0].status == "detected_compliant"
    observe(subject, "check_hardhat", (1.2, 1.45, 1.7))
    assert subject.metrics_snapshot()["review_event_count"] == expected_events


def test_weak_person_recovery_retains_only_id_not_a_current_ppe_status():
    subject = tracker()
    original = observe(subject, "detected_compliant", (0., .25, .5)).tracks[0]
    recovered = subject.update(scene(frame=3, weak=True), .6).tracks[0]
    assert recovered.session_track_id == original.session_track_id
    assert recovered.is_low_confidence and recovered.status is None
    assert recovered.temporal.phase == "uncertain"
    assert "low_confidence" in recovered.temporal.uncertainty_flags
    assert recovered.temporal.candidate_status is None
    assert subject.metrics_snapshot()["review_event_count"] == 0


def test_missing_person_produces_no_phantom_track_and_interrupts_confirmation():
    subject = tracker()
    observe(subject, "detected_compliant", (0., .25, .5))
    missing = subject.update(scene(frame=3, empty=True), .6)
    assert missing.tracks == () and missing.active_track_count == 0
    returned = subject.update(scene(frame=4), .7)
    assert returned.tracks[0].temporal.phase != "confirmed_current"
    assert returned.tracks[0].temporal.consecutive_observations == 1


def test_temporal_information_is_session_isolated_and_expires_with_the_track():
    first, second = tracker(lost_seconds=1.), tracker(lost_seconds=1.)
    confirmed = observe(first, "detected_compliant", (0., .25, .5))
    isolated = second.update(scene(), 0)
    assert isolated.tracks[0].temporal.phase == "pending_confirmation"
    assert isolated.tracks[0].session_track_id != confirmed.tracks[0].session_track_id
    first.update(scene(frame=3, empty=True), .6)
    first.update(scene(frame=4), 2.)
    returned = first.update(scene(frame=5), 2.1)
    assert returned.tracks[0].session_track_id != confirmed.tracks[0].session_track_id
    assert returned.tracks[0].temporal.phase != "confirmed_current"


def test_temporal_payload_is_immutable_json_safe_and_has_explicit_parameters():
    subject = tracker()
    result = observe(subject, "detected_compliant", (0., .25, .5))
    evidence = result.tracks[0].temporal
    with pytest.raises(FrozenInstanceError):
        evidence.phase = "invented"
    payload = json.loads(json.dumps(result.as_dict(), allow_nan=False))
    assert payload["tracks"][0]["temporal"]["equipment_source"] == "current_frame_only"
    assert payload["parameters"]["temporal_evidence_enabled"] is True
    assert payload["parameters"]["instantaneous_status_smoothing"] is False
    assert payload["parameters"]["temporal_confirmation_seconds"] >= .5
    assert payload["parameters"]["temporal_min_observations"] >= 3


@pytest.mark.parametrize("value", [1, "true", None])
def test_temporal_evidence_flag_rejects_ambiguous_configuration(value):
    with pytest.raises(ValueError, match="boolean"):
        SessionTracker(temporal_evidence=value)
