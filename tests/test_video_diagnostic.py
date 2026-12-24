"""Diagnostic evidence integrity: no checkpoints, camera, or network required."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.diagnose_video_frames import (
    PredictionCapture, association_trace, compare_detections, extract_frames,
    geometry_trace, pre_nms_candidates,
)
from src.compliance import assess_compliance
from src.schemas import Detection


def analysis_of(*detections):
    return SimpleNamespace(inference=SimpleNamespace(detections=detections),
                           compliance=assess_compliance(detections, (640, 480)))


def test_orphan_trace_distinguishes_missing_person_geometry_ambiguity_and_assignment():
    helmet = Detection("H", 0, .9, (125, 105, 150, 130))
    no_person = association_trace(analysis_of(helmet))
    assert no_person["equipment"][0]["outcome"] == "no_detected_person_at_user_threshold"

    person = Detection("P", 1, .9, (100, 100, 200, 350))
    wrong_position = Detection("V", 2, .9, (400, 160, 440, 230))
    rejected = association_trace(analysis_of(person, wrong_position))["equipment"][0]
    assert rejected["outcome"] == "no_geometrically_eligible_owner"
    assert "equipment_center_outside_horizontal_region" in rejected["pairs"][0]["rejection_reasons"]

    other = Detection("P2", 1, .9, person.bbox)
    ambiguous = association_trace(analysis_of(person, other, helmet))["equipment"][0]
    assert ambiguous["outcome"] == "ambiguous_owners_withheld"
    assert ambiguous["top_two_eligible_score_gap"] == 0

    competing_helmet = Detection("H2", 0, .8, (126, 107, 151, 132))
    competition = association_trace(analysis_of(person, helmet, competing_helmet))["equipment"]
    assert {entry["outcome"] for entry in competition} == {
        "assigned", "not_selected_by_global_one_to_one_assignment"}
    assert all(entry["pairs"][0]["eligible_before_ambiguity_and_global_assignment"] for entry in competition)


def test_geometry_trace_explains_size_and_containment_rejections():
    person = Detection("P", 1, .9, (100, 100, 200, 300))
    too_wide = Detection("V", 2, .9, (80, 130, 220, 230))
    assert geometry_trace(person, too_wide)["rejection_reasons"] == ["equipment_size_ratio_rejected"]
    partly_outside = Detection("H", 0, .9, (51, 100, 151, 140))
    trace = geometry_trace(person, partly_outside)
    assert trace["rejection_reasons"] == ["equipment_containment_below_0.60"]
    assert trace["containment"] == pytest.approx(.59)


def test_comparison_ignores_call_local_ids_but_detects_a_changed_person_box():
    original = Detection("D001", 1, .8, (10, 20, 70, 180))
    renamed = Detection("D009", 1, .8, original.bbox)
    equivalent = compare_detections((original,), (renamed,))
    assert equivalent["exact_class_score_boxes"] and not equivalent["same_row_ids"]
    moved = Detection("D001", 1, .8, (11, 20, 71, 180))
    assert not compare_detections((original,), (moved,))["equivalent_class_score_boxes"]
    assert not compare_detections((original,), ())["equivalent_class_score_boxes"]


def test_pre_nms_trace_preserves_class_scores_and_does_not_invent_suppression_reasons():
    raw = np.array([[[50, 100, 150, 200], [30, 50, 100, 120], [10, 10, 10, 10], [10, 10, 10, 10],
                     [.05, .7, .02, .95], [.9, .8, .04, .85], [.1, .01, .03, .02]]], dtype=np.float32)
    capture = SimpleNamespace(network_outputs=[raw],
        nms_outputs=[np.array([[45, 25, 55, 35, .9, 1]], dtype=np.float32)],
        nms_inputs=[{"conf": .1, "end2end": False}])
    result = pre_nms_candidates(capture, top_per_class=3)
    entries = result["candidates"]
    assert [entry["nms_outcome"] for entry in entries] == ["retained_post_nms",
        "eligible_but_not_retained_post_nms", "best_class_score_not_above_nms_confidence",
        "eligible_but_not_retained_post_nms"]
    assert entries[1]["class_scores_hardhat_person_vest"] == pytest.approx([.7, .8, .01])
    assert result["nms_eligible_best_class_counts"] == {"0": 1, "1": 2, "2": 0}
    assert result["person_class_score_above_threshold_anchors"] == 3
    assert result["person_score_above_threshold_but_equipment_class_wins_anchors"] == 1
    assert not entries[3]["person_is_best_class"]  # A high Person score is not enough when an EPI class wins.
    assert not result["max_det_reached"]


def test_sequential_video_extraction_keeps_rgb_pixels_and_skipped_source_indices(tmp_path, monkeypatch):
    import cv2
    from src import video_processor
    from src.utils import load_image
    originals = [np.full((4, 6, 3), [11 + index, 73, 219], dtype=np.uint8) for index in range(3)]

    class Capture:
        position, released = 0, False

        def isOpened(self):
            return True

        def read(self):
            value = originals[self.position].copy()
            self.position += 1
            return True, value

        def get(self, _):
            return self.position * 40.

        def release(self):
            self.released = True

    capture = Capture()
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)
    monkeypatch.setattr(video_processor, "_probe_media", lambda _: {
        "frames": 3, "timestamps": [1., 1.04, 1.08], "first_timestamp_seconds": 1.})
    output = tmp_path / "evidence"
    output.mkdir()
    frames, _ = extract_frames(tmp_path / "source.mp4", [0, 2], output)
    assert capture.position == 3 and capture.released
    assert [frame[3]["frame_index_zero_based"] for frame in frames] == [0, 2]
    rgb = load_image((output / "frame_000002" / "original.png").read_bytes())
    assert rgb[0, 0].tolist() == [219, 73, 13]  # Production BGR->RGB; no extra swap on PNG load.
    assert np.array_equal(rgb, frames[1][1]) and np.array_equal(rgb, frames[1][2])


@pytest.mark.parametrize("requested_quantize", [None, 16])
def test_predictor_capture_copies_before_coordinate_scaling_and_restores_on_error(requested_quantize):
    class Tensor:
        def __init__(self, values):
            self.values = np.array(values, dtype=np.float32)
            self.shape = self.values.shape

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.values

    rows = Tensor([[10, 20, 30, 40, .9, 1]])

    class Predictor:
        args = SimpleNamespace(conf=.25, iou=.45, agnostic_nms=False, max_det=300,
            classes=None, task="detect", rect=False, augment=False, quantize=requested_quantize)
        model = SimpleNamespace(end2end=False, fp16=False)

        def construct_results(self, preds, img, orig_imgs):
            preds[0].values[:, :4] *= 2  # Fake coordinate scaling mutates rows in place, as production does.
            return [SimpleNamespace(boxes=SimpleNamespace(data=preds[0]))]

        def postprocess(self, preds, img, orig_imgs, **kwargs):
            return self.construct_results([rows], img, orig_imgs)

    predictor = Predictor()

    class Model:
        def __init__(self):
            self.predictor = predictor

        def predict(self, **kwargs):
            return predictor.postprocess(Tensor(np.zeros((1, 7, 1))), Tensor(np.zeros((1, 3, 4, 4))), [])

    model = Model()
    original_predict, original_postprocess = model.predict, predictor.postprocess
    with pytest.raises(RuntimeError, match="interrupted"):
        with PredictionCapture(SimpleNamespace(model=model)) as capture:
            model.predict(source=np.zeros((4, 4, 3), dtype=np.uint8), conf=.25)
            capture.assert_single_forward()
            assert capture.nms_outputs[0][0, :4].tolist() == [10, 20, 30, 40]
            assert capture.post_scaled[0][0, :4].tolist() == [20, 40, 60, 80]
            assert not hasattr(predictor.args, "half")  # Mirrors the actual installed config migration.
            assert capture.nms_inputs[0]["half"] is False  # Effective CPU backend, not the requested precision.
            assert capture.nms_inputs[0]["quantize"] == requested_quantize
            assert capture.nms_inputs[0]["precision_flag_source"].startswith("predictor.model.fp16")
            raise RuntimeError("interrupted")
    assert model.predict == original_predict and predictor.postprocess == original_postprocess
