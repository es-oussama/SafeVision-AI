"""Prediction stability controls without loading Torch or model weights."""

from scripts.benchmark_cpu_threads import compare_predictions


def detection(identity, x, score=.8, class_id=1):
    return {"id": identity, "class_id": class_id, "confidence": score, "bbox": [x, 20., x + 60, 180.]}


def test_thread_comparison_matches_geometry_when_nms_rows_and_ids_change():
    baseline = [detection("D001", 10.), detection("D002", 150.)]
    reordered = [detection("D001", 150.), detection("D009", 10.0001)]
    result = compare_predictions(reordered, baseline)
    assert result["detections_equivalent_within_tolerances"]
    assert result["max_bbox_absolute_delta_px_for_matched_pairs"] > 0
    assert [pair["baseline_id"] for pair in result["matched_pairs"]] == ["D002", "D001"]


def test_thread_comparison_exposes_score_change_without_claiming_box_change():
    result = compare_predictions([detection("D001", 10., .81)], [detection("D001", 10., .8)])
    assert result["class_counts_equal"] and result["boxes_equivalent_within_tolerance"]
    assert not result["scores_equivalent_within_tolerance"]
    assert not result["detections_equivalent_within_tolerances"]
    assert result["max_confidence_absolute_delta_for_matched_pairs"] > .009


def test_thread_comparison_keeps_class_changes_and_distant_boxes_unmatched():
    baseline = [detection("D001", 10.)]
    different_class = compare_predictions([detection("D001", 10., class_id=0)], baseline)
    assert not different_class["class_counts_equal"]
    assert different_class["matched_pairs"] == []
    far_away = compare_predictions([detection("D001", 400.)], baseline)
    assert far_away["class_counts_equal"] and not far_away["boxes_equivalent_within_tolerance"]
    assert len(far_away["unmatched_baseline"]) == len(far_away["unmatched_candidate"]) == 1
    assert far_away["matched_pairs"] == []  # No invented confidence delta between different objects.
