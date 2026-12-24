"""Real checkpoint/resolution/media and provenance tests for final model modes."""

import asyncio
import base64
from dataclasses import FrozenInstanceError, replace
import json
import re
import zlib

import av
import cv2
import numpy as np
import pytest

from src import detector as detector_module
from src.detector import ModelValidationError, PPEDetector, validate_architecture
from src.model_registry import DEFAULT_MODE, PROFILES, get_profile
from src.pipeline import analyze_frame
from src.reporting import csv_bytes, json_bytes, pdf_bytes
from src.utils import ROOT, load_image, png_bytes, sha256_file
from src.video_processor import process_video
from src.webcam import WebcamProcessor


@pytest.fixture(scope="module", params=list(PROFILES))
def selected_detector(request):
    return PPEDetector(mode=request.param, threads=4)


def test_profiles_are_explicit_immutable_and_reject_unknown_modes():
    assert DEFAULT_MODE == "balanced"
    assert [(p.filename, p.architecture, p.input_size) for p in PROFILES.values()] == [
        ("best_v1.pt", "YOLOv8n", 416), ("best_v2.pt", "YOLOv8n", 640),
        ("best_v3.pt", "YOLOv8s", 640)]
    with pytest.raises(FrozenInstanceError):
        get_profile().input_size = 416
    with pytest.raises(TypeError):
        PROFILES["balanced"] = get_profile("fast")
    with pytest.raises(ValueError, match="Unknown detection mode"):
        PPEDetector(mode="not-a-mode")
    with pytest.raises(ValueError, match="not both"):
        PPEDetector(ROOT / "models/best.pt", mode="balanced")


def test_selected_missing_checkpoint_fails_without_fallback(monkeypatch, tmp_path):
    missing = replace(get_profile("balanced"), path=tmp_path / "best_v2.pt")
    monkeypatch.setattr(detector_module, "get_profile", lambda mode: missing)
    with pytest.raises(ModelValidationError, match="No fallback"):
        PPEDetector(mode="balanced")


@pytest.mark.integration
def test_loaded_profile_actual_weights_and_network_tensor_shape(selected_detector):
    detector = selected_detector
    profile = detector.profile
    assert detector.path == profile.path.resolve()
    assert detector.metadata["checkpoint"] == profile.filename
    assert detector.metadata["sha256"] == sha256_file(profile.path)
    assert detector.metadata["architecture"] == profile.architecture
    assert detector.metadata["stem_channels"] == (32 if profile.key == "detailed" else 16)
    assert detector.metadata["input_size"] == profile.input_size
    assert detector.metadata["threads"] == 4
    assert detector.provenance() == detector.metadata
    with pytest.raises(TypeError):
        detector.metadata["input_size"] = 1
    with pytest.raises(TypeError):
        detector.metadata["classes"][0] = "Wrong class"
    with pytest.raises(AttributeError):
        detector.input_size = 1
    shapes = []
    handle = detector.model.model.register_forward_pre_hook(
        lambda module, arguments: shapes.append(tuple(arguments[0].shape)))
    try:
        rgb = load_image((ROOT / "assets/demo/bus.jpg").read_bytes())
        analysis = analyze_frame(detector, rgb)
    finally:
        handle.remove()
    assert shapes and all(shape[-2:] == (profile.input_size, profile.input_size) for shape in shapes)
    assert detector.model.predictor.args.imgsz == profile.input_size
    assert detector.model.predictor.args.rect is False
    assert analysis.inference.width == rgb.shape[1] and analysis.inference.height == rgb.shape[0]
    assert analysis.model_info["checkpoint"] == profile.filename
    assert analysis.inference.inference_ms > 0 and analysis.total_ms >= analysis.inference.inference_ms
    assert png_bytes(analysis.annotated).startswith(b"\x89PNG")
    assert csv_bytes(analysis).startswith(b"\xef\xbb\xbf")


@pytest.mark.integration
def test_no_person_image_all_modes_has_no_false_compliance(selected_detector):
    analysis = analyze_frame(selected_detector, np.zeros((120, 160, 3), np.uint8))
    assert analysis.compliance.people == ()
    assert analysis.compliance.detected_rate is None
    assert analysis.compliance.compliant_count == 0


@pytest.mark.integration
def test_architecture_validation_rejects_renamed_scale(selected_detector):
    # Uses the actual model tensors: declaring n as s (or vice versa) must fail.
    wrong = "YOLOv8n" if selected_detector.profile.key == "detailed" else "YOLOv8s"
    with pytest.raises(ModelValidationError, match="architecture mismatch"):
        validate_architecture(selected_detector.model, wrong)


@pytest.mark.integration
def test_each_mode_video_preserves_frames_and_export_model(selected_detector, tmp_path):
    source, target = tmp_path / "source.mp4", tmp_path / "out.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    assert writer.isOpened()
    try:
        for value in (0, 20, 40, 60):
            writer.write(np.full((120, 160, 3), value, np.uint8))
    finally:
        writer.release()
    result = process_video(selected_detector, source, target, confidence=.31, iou=.42, every_n=2)
    assert result.frames_written == 4 and result.frames_analyzed == 2
    payload = json.loads(result.json_bytes())
    assert payload["model"]["checkpoint"] == selected_detector.profile.filename
    assert payload["model"]["input_size"] == selected_detector.profile.input_size
    assert payload["model"]["sha256"] == selected_detector.metadata["sha256"]
    assert payload["parameters"] == {"confidence": .31, "nms_iou": .42, "every_n": 2}
    with pytest.raises(TypeError):
        result.parameters["confidence"] = .9
    assert [frame["frame_index"] for frame in payload["frames"]] == [0, 2]
    capture = cv2.VideoCapture(str(target))
    try:
        assert capture.isOpened() and capture.read()[0]
        assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 4
    finally:
        capture.release()


@pytest.mark.integration
def test_each_mode_webrtc_callback_uses_selected_weights(selected_detector):
    processor = WebcamProcessor(selected_detector)
    frame = av.VideoFrame.from_ndarray(np.zeros((120, 160, 3), np.uint8), format="rgb24")
    processor.recv(frame)
    analysis, _, error = processor.snapshot()
    assert error is None
    assert analysis.model_info["checkpoint"] == selected_detector.profile.filename
    assert analysis.model_info["input_size"] == selected_detector.profile.input_size
    assert len(asyncio.run(processor.recv_queued([frame]))) == 1
    processor.on_ended()
    assert processor.snapshot() == (None, 0.0, None)


def _pdf_text_streams(report):
    streams = []
    for stream in re.findall(rb"stream\r?\n(.*?)endstream", report, re.S):
        try:
            streams.append(zlib.decompress(base64.a85decode(stream.strip(), adobe=True)))
        except (ValueError, zlib.error):
            pass
    return b"\n".join(streams)


@pytest.mark.integration
def test_old_analysis_exports_keep_producing_model_after_mode_change():
    balanced = PPEDetector(mode="balanced")
    rgb = np.zeros((120, 160, 3), np.uint8)
    analysis = analyze_frame(balanced, rgb)
    current = PPEDetector(mode="detailed")
    payload = json.loads(json_bytes(analysis, current.metadata, "old.png"))
    assert payload["model"]["checkpoint"] == "best_v2.pt"
    assert payload["model"]["sha256"] == balanced.metadata["sha256"]
    assert payload["model"]["input_size"] == 640
    report = pdf_bytes(analysis, rgb, current.metadata, "old.png", "en")
    assert report.startswith(b"%PDF-")
    content = _pdf_text_streams(report)
    assert b"best_v2.pt" in content and b"best_v3.pt" not in content
    assert b"640" in content and b"416" not in content


def test_provenance_snapshot_is_independent_of_mutable_test_double():
    from src.schemas import InferenceResult

    class FakeDetector:
        metadata = {"checkpoint": "producing.pt", "input_size": 640, "classes": {0: "Hardhat"}}

        def predict(self, rgb, confidence, iou):
            return InferenceResult((), rgb.shape[1], rgb.shape[0], 1, 2)

    detector = FakeDetector()
    result = analyze_frame(detector, np.zeros((20, 20, 3), np.uint8))
    detector.metadata["checkpoint"] = "later.pt"
    detector.metadata["classes"][0] = "Changed"
    assert result.model_info["checkpoint"] == "producing.pt"
    assert result.model_info["classes"][0] == "Hardhat"


def test_video_parameters_snapshot_and_legacy_constructor_remain_compatible(tmp_path):
    from src.video_processor import VideoResult

    parameters = {"confidence": .31, "nms_iou": .42, "every_n": 2}
    result = VideoResult(tmp_path / "video.mp4", 160, 120, 10, 4, 2, 1, [], parameters=parameters)
    parameters.update(confidence=.9, nms_iou=.8, every_n=30)
    assert json.loads(result.json_bytes())["parameters"] == {"confidence": .31, "nms_iou": .42, "every_n": 2}
    legacy = VideoResult(tmp_path / "legacy.mp4", 160, 120, 10, 4, 2, 1, [])
    payload = json.loads(legacy.json_bytes())
    assert payload["parameters"] is None and payload["model"] is None
    assert payload["frames_written"] == 4 and payload["source_fps"] == 10
