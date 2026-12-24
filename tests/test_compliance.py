import pytest

from src.compliance import assess_compliance
from src.schemas import Detection


def detection(identifier, class_id, bbox, confidence=.9):
    return Detection(identifier, class_id, confidence, bbox)


PERSON = detection("P1", 1, (100, 80, 200, 380))
HELMET = detection("H1", 0, (130, 70, 170, 120))
VEST = detection("V1", 2, (118, 150, 182, 260))


@pytest.mark.parametrize("items,status", [
    ([HELMET, VEST], "detected_compliant"),
    ([HELMET], "check_vest"),
    ([VEST], "check_hardhat"),
    ([], "check_equipment"),
])
def test_required_statuses(items, status):
    result = assess_compliance([PERSON, *items])
    assert result.people[0].status == status
    assert result.compliant_count == (1 if status == "detected_compliant" else 0)
    assert result.review_count + result.compliant_count == 1


def test_equipment_without_person_and_no_false_100_percent():
    result = assess_compliance([HELMET, VEST])
    assert result.people == ()
    assert len(result.unassigned) == 2
    assert result.detected_rate is None


def test_empty_detections():
    result = assess_compliance([])
    assert result.detected_rate is None
    assert result.compliant_count == result.review_count == 0


def test_several_workers_with_distinct_equipment():
    other = detection("P2", 1, (300, 80, 400, 380))
    helmet = detection("H2", 0, (330, 70, 370, 120))
    vest = detection("V2", 2, (318, 150, 382, 260))
    result = assess_compliance([PERSON, HELMET, VEST, other, helmet, vest])
    assert result.compliant_count == 2
    assert not result.unassigned
    assert result.people[0].hardhat.id != result.people[1].hardhat.id


def test_equipment_has_only_one_owner_when_boxes_overlap():
    p1 = detection("P1", 1, (10, 10, 110, 310))
    p2 = detection("P2", 1, (60, 10, 160, 310))
    hardhat = detection("H1", 0, (30, 12, 60, 50))
    vest = detection("V1", 2, (20, 100, 60, 200))
    result = assess_compliance([p1, p2, hardhat, vest])
    assert result.people[0].status == "detected_compliant"
    assert result.people[1].status == "check_equipment"
    used = [item.id for p in result.people for item in (p.hardhat, p.vest) if item]
    assert len(used) == len(set(used)) == 2


def test_equal_competing_owners_are_ambiguous_instead_of_false_compliance():
    duplicate_person = detection("P2", 1, PERSON.bbox)
    result = assess_compliance([PERSON, duplicate_person, HELMET, VEST])
    assert result.compliant_count == 0
    assert all(p.ambiguous for p in result.people)
    assert set(result.ambiguous_equipment) == {"H1", "V1"}
    assert len(result.unassigned) == 2


def test_partial_person_with_detected_ppe():
    person = detection("P", 1, (100, 0, 180, 160))
    helmet = detection("H", 0, (120, 0, 160, 30))
    vest = detection("V", 2, (112, 40, 174, 120))
    result = assess_compliance([person, helmet, vest], (640, 480))
    assert result.people[0].partial
    assert result.people[0].status == "detected_compliant"


def test_partial_person_does_not_invent_invisible_equipment():
    person = detection("P", 1, (100, 0, 180, 160))
    vest = detection("V", 2, (112, 40, 174, 120))
    result = assess_compliance([person, vest], (640, 480))
    assert result.people[0].partial
    assert result.people[0].status == "check_hardhat"


def test_flexible_regions_fix_brittle_body_cutoffs():
    person = detection("P", 1, (100, 100, 200, 300))
    # Helmet centre at 35% of height: outside a naive 25%-head zone.
    helmet = detection("H", 0, (130, 150, 170, 190))
    vest = detection("V", 2, (120, 190, 180, 270))
    result = assess_compliance([person, helmet, vest])
    assert result.people[0].status == "detected_compliant"


def test_helmet_at_person_feet_is_rejected():
    helmet = detection("H", 0, (130, 330, 170, 370))
    result = assess_compliance([PERSON, helmet, VEST])
    assert result.people[0].status == "check_hardhat"
    assert helmet in result.unassigned


def test_nearby_but_outside_equipment_is_rejected():
    helmet = detection("H", 0, (195, 80, 235, 120))
    result = assess_compliance([PERSON, helmet])
    assert result.people[0].hardhat is None


def test_distant_worker_is_scale_invariant():
    scale = lambda d: Detection(d.id, d.class_id, d.confidence, tuple(v / 10 for v in d.bbox))
    result = assess_compliance([scale(d) for d in (PERSON, HELMET, VEST)])
    assert result.people[0].small
    assert result.people[0].status == "detected_compliant"


def test_only_one_helmet_per_person_and_orphan_is_counted():
    spare = detection("H2", 0, (132, 72, 168, 118), .6)
    result = assess_compliance([PERSON, HELMET, spare, VEST])
    assert result.compliant_count == 1
    assert len(result.unassigned) == 1


def test_duplicate_detection_ids_are_invalid():
    with pytest.raises(ValueError, match="unique"):
        assess_compliance([PERSON, PERSON])


@pytest.mark.parametrize("bbox", [(1, 1, 0, 2), (0, 0, 0, 1), (0, 0, float('nan'), 2)])
def test_invalid_boxes_rejected(bbox):
    with pytest.raises(ValueError):
        detection("bad", 1, bbox)
