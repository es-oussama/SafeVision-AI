"""Real detection regressions and conservative geometry; no checkpoint or camera."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.diagnose_video_frames import association_trace, geometry_trace
from src.compliance import (
    ASSOCIATION_POLICY, MIN_SCORE, association_evidence, association_score, assess_compliance,
)
from src.schemas import Detection


FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "association_video3s.json").read_text(encoding="utf-8"))


def real_case(frame_index):
    case = next(case for case in FIXTURE["cases"] if case["frame_index"] == frame_index)
    detections = tuple(Detection(item["id"], item["class_id"], item["confidence"], tuple(item["bbox"]))
                       for item in case["detections"])
    return case, detections


def torso_scene():
    # A torso-only detection wholly inside the image, so image-edge padding alone cannot help.
    return (Detection("P", 1, .92, (100, 200, 220, 380)),
            Detection("H", 0, .90, (132, 125, 184, 172)),
            Detection("V", 2, .87, (110, 205, 210, 375)))


@pytest.mark.parametrize("frame_index,person_id,helmet_id,vest_id", [
    (115, "D003", "D001", "D002"), (569, "D001", "D002", "D003"),
    (576, "D001", "D002", "D003"),
])
def test_observed_video3_torso_boxes_recover_only_their_own_detected_ppe(frame_index, person_id, helmet_id, vest_id):
    case, detections = real_case(frame_index)
    before = tuple((item.id, item.class_id, item.confidence, item.bbox) for item in detections)
    result = assess_compliance(detections, (case["width"], case["height"]))
    person = next(person for person in result.people if person.person.id == person_id)
    assert person.status == "detected_compliant"
    assert (person.hardhat.id, person.vest.id) == (helmet_id, vest_id)
    assert not person.ambiguous and person.partial
    used = [item.id for person in result.people for item in (person.hardhat, person.vest) if item]
    assert len(used) == len(set(used))
    # The right worker's missed/occluded helmet must never be filled from the left worker.
    other = next(other for other in result.people if other.person.id != person_id)
    assert other.hardhat is None and other.status == "check_hardhat"
    assert before == tuple((item.id, item.class_id, item.confidence, item.bbox) for item in detections)


def test_exact_user_report_92_90_87_has_traceable_source_pixels_and_weights():
    case, detections = real_case(569)
    by_id = {item.id: item for item in detections}
    assert [round(by_id[key].confidence * 100) for key in ("D001", "D002", "D003")] == [92, 90, 87]
    assert case["timestamp_seconds"] == pytest.approx(23.732041666666667)
    assert len(case["rgb_sha256"]) == 64
    assert FIXTURE["source_video_sha256"] == "df2f645caad8d90eee93ad1c5b012de4394981e5eeabd92e37bfc16101ea2fa4"
    assert FIXTURE["model_sha256"] == "a2be9dc1802016ba356589570fac89963a0cec60dcbc003f1160f878b6c540bc"


@pytest.mark.parametrize("frame_index", [0, 230, 346, 461])
def test_observed_ordinary_associations_and_duplicate_orphan_are_preserved(frame_index):
    case, detections = real_case(frame_index)
    result = assess_compliance(detections, (case["width"], case["height"]))
    observed = {person.person.id: (person.status, person.hardhat.id if person.hardhat else None,
                                  person.vest.id if person.vest else None) for person in result.people}
    expected = {person["id"]: (person["status"], person["hardhat_id"], person["vest_id"])
                for person in case["baseline_people"]}
    assert observed == expected
    assert len(result.unassigned) == case["baseline_unassigned_count"]


def test_ordinary_scores_remain_the_measured_baseline_values():
    _, detections = real_case(0)
    by_id = {item.id: item for item in detections}
    # Golden scores recorded before the correction, rather than a second copy of its formula.
    for person_id, equipment_id, baseline_score in [
        ("D001", "D003", .984101970733369), ("D001", "D002", .85379827125358),
        ("D004", "D005", .9347327488330882),
    ]:
        evidence = association_evidence(by_id[person_id], by_id[equipment_id])
        assert evidence["rule"] == "ordinary"
        assert evidence["score"] == pytest.approx(baseline_score, abs=1e-12)


def test_internal_torso_box_has_explainable_bounded_recovery_without_moving_detections():
    person, helmet, vest = torso_scene()
    result = assess_compliance([person, helmet, vest], (640, 480))
    assert result.people[0].status == "detected_compliant" and not result.people[0].partial
    vest_evidence = association_evidence(person, vest)
    helmet_evidence = association_evidence(person, helmet, supporting_vest=vest)
    assert vest_evidence["rule"] == "strong_torso_vest"
    assert vest_evidence["initial_rejection_reasons"] == ["equipment_size_ratio_rejected"]
    assert vest_evidence["actual_containment"] == 1
    assert helmet_evidence["rule"] == "vest_corroborated_upper_helmet"
    assert helmet_evidence["supporting_vest_id"] == vest.id
    assert helmet_evidence["initial_rejection_reasons"] == ["equipment_center_outside_vertical_region"]
    assert helmet_evidence["reference_bbox_xyxy"] == [100, 125, 220, 380]
    assert helmet_evidence["original_geometry"]["reference_bbox_xyxy"] == list(person.bbox)
    assert helmet_evidence["score"] < helmet_evidence["score_before_penalty"]
    assert json.loads(json.dumps(helmet_evidence, allow_nan=False))["policy"] == ASSOCIATION_POLICY
    assert result.people[0].person is person and result.people[0].hardhat is helmet


def test_recovery_does_not_invent_a_missing_person_vest_or_helmet():
    person, helmet, vest = torso_scene()
    no_person = assess_compliance([helmet, vest])
    assert not no_person.people and set(no_person.unassigned) == {helmet, vest}
    no_vest = assess_compliance([person, helmet])
    assert no_vest.people[0].status == "check_equipment" and no_vest.unassigned == (helmet,)
    no_helmet = assess_compliance([person, vest])
    assert no_helmet.people[0].status == "check_hardhat" and not no_helmet.unassigned


def test_removed_or_occluded_equipment_has_no_memory_in_current_association():
    person, helmet, vest = torso_scene()
    results = [assess_compliance(items) for items in
               ([person, helmet, vest], [person, vest], [person], [person, helmet, vest])]
    assert [result.people[0].status for result in results] == [
        "detected_compliant", "check_hardhat", "check_equipment", "detected_compliant"]
    assert results[1].people[0].hardhat is None and results[2].people[0].vest is None


def test_nearby_torso_workers_keep_exclusive_equipment_owners():
    person, helmet, vest = torso_scene()
    other = Detection("P2", 1, .9, (190, 200, 310, 380))
    other_helmet = Detection("H2", 0, .9, (222, 125, 274, 172))
    other_vest = Detection("V2", 2, .9, (200, 205, 300, 375))
    result = assess_compliance([person, helmet, vest, other, other_helmet, other_vest])
    assert [(person.hardhat.id, person.vest.id) for person in result.people] == [("H", "V"), ("H2", "V2")]
    assert result.compliant_count == 2 and not result.unassigned


def test_ambiguous_vest_cannot_corroborate_a_helmet_above_duplicate_people():
    person, helmet, vest = torso_scene()
    duplicate = Detection("P2", 1, .99, person.bbox)
    result = assess_compliance([person, duplicate, helmet, vest])
    assert all(person.ambiguous and person.status == "check_equipment" for person in result.people)
    assert result.ambiguous_equipment == ("V",)
    assert set(result.unassigned) == {helmet, vest}


def test_two_distinct_vests_do_not_force_a_shared_upper_helmet_owner():
    p1 = Detection("P1", 1, .9, (100, 200, 260, 400))
    p2 = Detection("P2", 1, .9, (140, 200, 300, 400))
    v1 = Detection("V1", 2, .9, (110, 205, 250, 395))
    v2 = Detection("V2", 2, .9, (150, 205, 290, 395))
    helmet = Detection("H", 0, .99, (178, 125, 222, 170))
    result = assess_compliance([p1, p2, v1, v2, helmet])
    assert [person.vest.id for person in result.people] == ["V1", "V2"]
    assert all(person.hardhat is None and person.ambiguous for person in result.people)
    assert result.ambiguous_equipment == ("H",) and result.unassigned == (helmet,)


@pytest.mark.parametrize("bbox", [
    (140, 340, 190, 380),  # Helmet at the feet / lower torso.
    (225, 125, 277, 172),  # An adjacent person's or held helmet, outside the torso.
    (132, -200, 184, -153),  # A distant helmet above a different vertical level.
])
def test_high_confidence_helmet_with_incompatible_geometry_stays_unassigned(bbox):
    person, _, vest = torso_scene()
    helmet = Detection("H", 0, .999, bbox)
    result = assess_compliance([person, helmet, vest])
    assert result.people[0].status == "check_hardhat" and result.unassigned == (helmet,)


def test_aligned_but_disconnected_helmet_is_not_attached_to_a_torso():
    person = Detection("P", 1, .9, (100, 200, 300, 400))
    vest = Detection("V", 2, .9, (120, 205, 280, 395))
    helmet = Detection("H", 0, .99, (180, 100, 220, 130))
    result = assess_compliance([person, vest, helmet])
    assert result.people[0].status == "check_hardhat" and result.unassigned == (helmet,)


@pytest.mark.parametrize("person_bbox,vest_bbox", [
    ((100, 200, 220, 380), (60, 195, 260, 380)),  # Much wider than the person.
    ((100, 200, 220, 380), (100, 360, 220, 540)),  # Below, rather than covering the torso.
    ((100, 100, 180, 500), (110, 110, 170, 490)),  # Implausibly long, narrow "vest".
])
def test_torso_recovery_refuses_uncontained_or_implausibly_proportioned_vest(person_bbox, vest_bbox):
    person = Detection("P", 1, .99, person_bbox)
    vest = Detection("V", 2, .99, vest_bbox)
    result = assess_compliance([person, vest])
    assert result.people[0].vest is None and result.unassigned == (vest,)


@pytest.mark.parametrize("scale", [.1, 10.])
def test_real_recovery_is_scale_invariant_and_independent_of_detection_order(scale):
    case, detections = real_case(569)
    original = assess_compliance(detections, (case["width"], case["height"]))
    resized = tuple(Detection(item.id, item.class_id, item.confidence,
                              tuple(value * scale for value in item.bbox)) for item in reversed(detections))
    result = assess_compliance(resized, (case["width"] * scale, case["height"] * scale))
    signature = lambda result: {person.person.id: (person.status, person.hardhat.id if person.hardhat else None,
                                                  person.vest.id if person.vest else None) for person in result.people}
    assert signature(result) == signature(original)
    assert {item.id for item in result.unassigned} == {item.id for item in original.unassigned}


def test_diagnostic_reads_the_actual_corroboration_context_and_candidate_score():
    person, helmet, vest = torso_scene()
    detections = (person, helmet, vest)
    result = assess_compliance(detections)
    analysis = SimpleNamespace(inference=SimpleNamespace(detections=detections), compliance=result)
    trace = association_trace(analysis)
    row = next(row for row in trace["equipment"] if row["equipment"]["id"] == "H")
    assert row["outcome"] == "assigned" and row["assigned_person_id"] == "P"
    evidence = geometry_trace(person, helmet, supporting_vest=vest)
    assert row["pairs"] == [evidence]
    assert evidence["score"] == association_score(person, helmet, supporting_vest=vest) >= MIN_SCORE
    assert association_score(person, helmet) == 0  # Corroboration is explicit, not hidden state.


def test_previously_observed_istock_orphans_stay_separate_from_structure_false_positives():
    # Actual Detailed frame200 / Balanced frame100 at .25 from the earlier immutable diagnostics.
    scenes = [
        (Detection("P", 1, .356358, (657.25, .059, 768, 366.14)),
         Detection("H", 0, .421963, (312.1, 127.55, 356.34, 155.5))),
        (Detection("P", 1, .34857, (690.2, .69, 732.1, 56.58)),
         Detection("V", 2, .461871, (318.2, 170.6, 395.9, 247.4))),
    ]
    for person, equipment in scenes:
        result = assess_compliance([person, equipment], (768, 432))
        assert result.people[0].status == "check_equipment" and result.unassigned == (equipment,)
