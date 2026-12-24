"""Conservative one-to-one geometric PPE association (no absence classifier)."""

from math import hypot

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.schemas import ComplianceResult, Detection, PersonCompliance

MIN_SCORE = 0.52
AMBIGUITY_MARGIN = 0.09
ASSOCIATION_POLICY = "conservative_geometry_v2_torso_corroboration"


def _ordinary_evidence(person: Detection, equipment: Detection, *,
                       max_height: float | None = None,
                       min_containment: float = 0.60) -> dict:
    """The original full-body rule, also used on an explicitly bounded envelope."""
    px1, py1, px2, py2 = person.bbox
    ex1, ey1, ex2, ey2 = equipment.bbox
    w, h = px2 - px1, py2 - py1
    ew, eh = ex2 - ex1, ey2 - ey1
    cx, cy = equipment.center
    rx, ry = (cx - px1) / w, (cy - py1) / h
    if equipment.class_id == 0:
        low, high, ideal, xpad, ypad, height_limit = -0.18, 0.42, 0.10, 0.08, 0.18, 0.5
    elif equipment.class_id == 2:
        low, high, ideal, xpad, ypad, height_limit = 0.12, 0.82, 0.43, 0.05, 0.04, 0.85
    else:
        return {"person_id": person.id, "equipment_id": equipment.id, "score": 0.0,
                "rule": "ordinary", "eligible_before_ambiguity_and_global_assignment": False,
                "rejection_reasons": ["not_equipment"], "limits": {}}
    height_limit = height_limit if max_height is None else max_height
    reasons, score, containment = [], 0.0, None
    if ew / w > 1.15 or eh / h > height_limit:
        reasons.append("equipment_size_ratio_rejected")
    elif not -xpad <= rx <= 1 + xpad or not low <= ry <= high:
        if not -xpad <= rx <= 1 + xpad:
            reasons.append("equipment_center_outside_horizontal_region")
        if not low <= ry <= high:
            reasons.append("equipment_center_outside_vertical_region")
    else:
        # Intersection / equipment area: PPE is small relative to a person.
        ix = max(0.0, min(px2 + xpad * w, ex2) - max(px1 - xpad * w, ex1))
        iy = max(0.0, min(py2, ey2) - max(py1 - ypad * h, ey1))
        containment = ix * iy / (ew * eh)
        if containment < min_containment:
            reasons.append(f"equipment_containment_below_{min_containment:.2f}")
        else:
            vertical = max(0.0, 1 - abs(ry - ideal) / (high - low))
            distance = max(0.0, 1 - hypot((rx - 0.5) * 1.4, ry - ideal))
            score = 0.45 * containment + 0.25 * vertical + 0.25 * distance + 0.05 * equipment.confidence
            if score < MIN_SCORE:
                reasons.append("association_score_below_minimum")
    return {"person_id": person.id, "equipment_id": equipment.id,
            "score": score, "rule": "ordinary",
            "eligible_before_ambiguity_and_global_assignment": score >= MIN_SCORE,
            "rejection_reasons": reasons,
            "relative_equipment_center": [rx, ry],
            "equipment_to_person_size": [ew / w, eh / h], "containment": containment,
            "reference_bbox_xyxy": list(person.bbox),
            "limits": {"max_width_ratio": 1.15, "max_height_ratio": height_limit,
                       "relative_x": [-xpad, 1 + xpad], "relative_y": [low, high],
                       "min_containment": min_containment, "min_score": MIN_SCORE}}


def _actual_containment(person: Detection, equipment: Detection) -> float:
    """Unpadded overlap; recovery needs stronger evidence than the ordinary rule."""
    px1, py1, px2, py2 = person.bbox
    ex1, ey1, ex2, ey2 = equipment.bbox
    ix = max(0.0, min(px2, ex2) - max(px1, ex1))
    iy = max(0.0, min(py2, ey2) - max(py1, ey1))
    return ix * iy / ((ex2 - ex1) * (ey2 - ey1))


def _penalized_recovery(evidence: dict, ordinary: dict, rule: str, penalty: float) -> dict:
    evidence.update(rule=rule, initial_rejection_reasons=ordinary["rejection_reasons"],
                    original_geometry={key: ordinary[key] for key in
                                       ("relative_equipment_center", "equipment_to_person_size",
                                        "containment", "reference_bbox_xyxy", "limits")},
                    score_before_penalty=evidence["score"], score_penalty=penalty)
    evidence["score"] = max(0.0, evidence["score"] - penalty)
    evidence["eligible_before_ambiguity_and_global_assignment"] = evidence["score"] >= MIN_SCORE
    if evidence["score"] < MIN_SCORE:
        evidence["rejection_reasons"] = ["association_score_below_minimum"]
    return evidence


def association_evidence(person: Detection, equipment: Detection, *,
                         supporting_vest: Detection | None = None) -> dict:
    """Explain one candidate without claiming ownership or physical compliance.

    The ordinary rule is unchanged. A torso-sized Person box can contain almost
    an entire vest: that specific height rejection is recoverable only with
    strong actual overlap, matching extents and plausible proportions. A helmet
    above such a box additionally needs an already, uniquely assigned vest.
    Recovery uses a temporary scoring envelope; it never edits detected boxes or
    manufactures detections. Ambiguity and one-to-one ownership are handled by
    assess_compliance, after all candidate scores have been computed.
    """
    ordinary = _ordinary_evidence(person, equipment)
    ordinary["policy"] = ASSOCIATION_POLICY
    if ordinary["score"] >= MIN_SCORE or equipment.class_id not in (0, 2):
        return ordinary
    px1, py1, px2, py2 = person.bbox
    ex1, ey1, ex2, ey2 = equipment.bbox
    w, h, ew, eh = px2 - px1, py2 - py1, ex2 - ex1, ey2 - ey1
    rx, ry = ((ex1 + ex2) / 2 - px1) / w, ((ey1 + ey2) / 2 - py1) / h
    if equipment.class_id == 2:
        actual_containment = _actual_containment(person, equipment)
        torso = (0.50 <= ew / w <= 1.15 and 0.85 < eh / h <= 1.10
                 and actual_containment >= 0.85 and 0.20 <= rx <= 0.80
                 and 0.30 <= ry <= 0.70 and eh / ew <= 2.5
                 and abs(ey1 - py1) <= 0.20 * h and abs(ey2 - py2) <= 0.20 * h)
        if torso:
            recovered = _ordinary_evidence(person, equipment, max_height=1.10, min_containment=0.85)
            if recovered["score"] >= MIN_SCORE + 0.08:
                recovered = _penalized_recovery(recovered, ordinary, "strong_torso_vest", 0.08)
                recovered.update(policy=ASSOCIATION_POLICY, actual_containment=actual_containment,
                                 recovery_limits={"min_actual_containment": 0.85,
                                                  "width_ratio": [0.50, 1.15],
                                                  "height_ratio": [0.85, 1.10],
                                                  "center_x": [0.20, 0.80], "center_y": [0.30, 0.70],
                                                  "max_vest_height_to_width": 2.5,
                                                  "max_top_or_bottom_offset_ratio": 0.20})
                return recovered
        return ordinary
    if supporting_vest is None or supporting_vest.class_id != 2:
        return ordinary
    vest_evidence = association_evidence(person, supporting_vest)
    vx1, vy1, vx2, _ = supporting_vest.bbox
    vw, vcx = vx2 - vx1, (vx1 + vx2) / 2
    horizontal_containment = max(0.0, min(px2, ex2) - max(px1, ex1)) / ew
    extension, neck_gap = py1 - ey1, vy1 - ey2
    corroborated = (vest_evidence["score"] >= 0.70 and ry < 0
                    and 0.15 <= rx <= 0.85 and 0.15 <= ew / w <= 0.65
                    and 0.20 <= ew / vw <= 0.85 and horizontal_containment >= 0.90
                    and 0 < extension <= 0.75 * min(w, h)
                    and -0.20 * eh <= neck_gap <= eh
                    and abs((ex1 + ex2) / 2 - vcx) <= 0.35 * vw
                    and abs(vy1 - py1) <= 0.20 * h)
    if not corroborated:
        return ordinary
    reference = Detection(person.id, person.class_id, person.confidence, (px1, ey1, px2, py2))
    recovered = _ordinary_evidence(reference, equipment)
    if recovered["score"] < MIN_SCORE + 0.10:
        return ordinary
    recovered = _penalized_recovery(recovered, ordinary, "vest_corroborated_upper_helmet", 0.10)
    recovered.update(policy=ASSOCIATION_POLICY, supporting_vest_id=supporting_vest.id,
                     supporting_vest_score=vest_evidence["score"],
                     recovery_limits={"min_supporting_vest_score": 0.70,
                                      "helmet_person_width_ratio": [0.15, 0.65],
                                      "helmet_vest_width_ratio": [0.20, 0.85],
                                      "min_horizontal_containment": 0.90,
                                      "max_upper_extension_to_min_person_dimension": 0.75,
                                      "neck_gap_to_helmet_height": [-0.20, 1.0],
                                      "max_center_offset_to_vest_width": 0.35,
                                      "max_vest_top_offset_to_person_height": 0.20})
    return recovered


def association_score(person: Detection, equipment: Detection, *,
                      supporting_vest: Detection | None = None) -> float:
    """Candidate score; high detector confidence never overrides failed geometry."""
    return association_evidence(person, equipment, supporting_vest=supporting_vest)["score"]


def assess_compliance(detections: tuple[Detection, ...] | list[Detection],
                      image_size: tuple[int, int] | None = None) -> ComplianceResult:
    """Globally assign each equipment type, rejecting competing plausible owners.

    Hungarian assignment maximizes total score with dummy (unassigned) columns.
    If two people have nearly equal scores for an item, the item is withheld.
    """
    if len({d.id for d in detections}) != len(detections):
        raise ValueError("Detection IDs must be unique within a frame.")
    people = [d for d in detections if d.class_id == 1]
    equipment = [d for d in detections if d.class_id != 1]
    assigned: dict[tuple[int, int], Detection] = {}
    ambiguous_people: set[int] = set()
    ambiguous_items: set[str] = set()
    # An assigned vest can corroborate a helmet outside a truncated torso box.
    # Never use an ambiguous or merely nearby vest as that supporting evidence.
    for class_id in (2, 0):
        items = [d for d in equipment if d.class_id == class_id]
        if not people or not items:
            continue
        scores = np.array([[association_score(p, e, supporting_vest=assigned.get((i, 2)))
                            for e in items] for i, p in enumerate(people)])
        for j, item in enumerate(items):
            candidates = np.flatnonzero(scores[:, j] >= MIN_SCORE)
            if len(candidates) > 1:
                ordered = sorted(candidates, key=lambda i: scores[i, j], reverse=True)
                if scores[ordered[0], j] - scores[ordered[1], j] < AMBIGUITY_MARGIN:
                    ambiguous_items.add(item.id)
                    ambiguous_people.update(int(i) for i in candidates)
                    scores[:, j] = 0
        scores[scores < MIN_SCORE] = 0
        padded = np.column_stack((scores, np.zeros((len(people), len(people)))))
        rows, columns = linear_sum_assignment(-padded)
        for i, j in zip(rows, columns):
            if j < len(items) and scores[i, j] >= MIN_SCORE:
                assigned[(int(i), class_id)] = items[j]
    used = {d.id for d in assigned.values()}
    results = []
    for i, person in enumerate(people):
        x1, y1, x2, y2 = person.bbox
        partial = bool(image_size and (x1 <= 2 or y1 <= 2 or x2 >= image_size[0] - 2 or y2 >= image_size[1] - 2))
        results.append(PersonCompliance(person, assigned.get((i, 0)), assigned.get((i, 2)),
                                        i in ambiguous_people, partial, y2 - y1 < 60))
    return ComplianceResult(tuple(results), tuple(e for e in equipment if e.id not in used),
                            tuple(sorted(ambiguous_items)))
