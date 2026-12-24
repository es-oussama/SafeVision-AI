"""Actual codecs/timestamps/audio and independent session IDs, without YOLO loads."""

from fractions import Fraction
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import av
import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
import pytest

from src.schemas import Detection
from src.video_processor import process_video, _probe_media


class FixedDetector:
    calls = 0

    def predict(self, rgb, confidence=.25, iou=.45, *, tracking=False):
        self.calls += 1
        detections = (Detection("P1", 1, .95, (35, 10, 110, 115)),
                      Detection("H1", 0, .9, (52, 10, 80, 30)),
                      Detection("V1", 2, .9, (45, 35, 98, 85)))
        return SimpleNamespace(detections=detections, width=rgb.shape[1], height=rgb.shape[0],
            inference_ms=2., detector_ms=3., tracking_detections=(detections[0],) if tracking else None)


def cfr_source(path, frames=12, fps=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120))
    assert writer.isOpened()
    try:
        for index in range(frames):
            writer.write(np.full((120, 160, 3), 40 + index * 5, np.uint8))
    finally:
        writer.release()
    return path


def vfr_source(path):
    pts, durations = [0, 40, 100, 140, 240, 280], [40, 60, 40, 100, 40, 40]
    durations_by_pts = dict(zip(pts, durations))
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=25)
        stream.width, stream.height, stream.pix_fmt = 160, 120, "yuv420p"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        stream.codec_context.max_b_frames = 0
        stream.options = {"bf": "0", "preset": "fast"}
        for index, (timestamp, duration) in enumerate(zip(pts, durations)):
            frame = av.VideoFrame.from_ndarray(np.full((120, 160, 3), index * 30, np.uint8), format="bgr24")
            frame.pts, frame.time_base, frame.duration = timestamp, Fraction(1, 1000), duration
            for packet in stream.encode(frame):
                packet.duration = durations_by_pts[packet.pts]
                container.mux(packet)
        for packet in stream.encode():
            packet.duration = durations_by_pts[packet.pts]
            container.mux(packet)
    return path


def add_audio(source, destination, duration):
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
        "-i", str(source), "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-map", "0:v:0", "-map", "1:a:0",
        "-t", str(duration), "-c:v", "copy", "-c:a", "aac", str(destination)], check=True, capture_output=True, timeout=30)
    return destination


@pytest.mark.parametrize("every_n", [1, 3])
def test_cfr_audio_duration_sampling_and_stage_metrics(tmp_path, every_n):
    plain = cfr_source(tmp_path / "plain.mp4")
    source = add_audio(plain, tmp_path / "source.mp4", 1.2)
    detector = FixedDetector()
    result = process_video(detector, source, tmp_path / "out.mp4", every_n=every_n)
    assert result.frames_written == 12 and result.frames_analyzed == 12 // every_n
    assert detector.calls == result.frames_analyzed
    assert result.durations["source_video_seconds"] == pytest.approx(1.2, abs=.001)
    assert result.durations["output_video_seconds"] == pytest.approx(1.2, abs=.001)
    assert result.media_info["source_fps_measured_from_pts"] == pytest.approx(10)
    assert result.media_info["output_fps_measured_from_pts"] == pytest.approx(10)
    assert result.media_info["source_audio_streams"] == result.media_info["output_audio_streams"] == 1
    assert abs(result.durations["source_container_seconds"] - result.durations["output_container_seconds"]) <= .025
    with av.open(str(result.output_path)) as container:
        assert any(np.any(frame.to_ndarray()) for frame in container.decode(audio=0))
    timings = result.timing_metrics
    assert timings["network_inference_mean_ms"] == 2
    assert timings["network_inference_throughput_fps"] == 500
    for key in ("opencv_decode_seconds", "final_encoding_seconds", "intermediate_write_seconds", "output_validation_seconds"):
        assert timings[key] > 0
    assert result.detection_totals["person"] == result.frames_analyzed
    assert result.detection_totals["hardhat"] == result.frames_analyzed
    assert result.detection_totals["safety_vest"] == result.frames_analyzed
    assert result.as_dict()["scope"] == "detections_per_analyzed_frame_no_unique_worker_count"
    assert not list(tmp_path.glob("safevision-*"))


@pytest.mark.parametrize("audio", [False, True])
def test_vfr_preserves_every_presentation_timestamp_last_duration_and_audio(tmp_path, audio):
    plain = vfr_source(tmp_path / "vfr-plain.mp4")
    source = add_audio(plain, tmp_path / "vfr.mp4", .32) if audio else plain
    before = _probe_media(source)
    assert before["variable_frame_rate"]
    result = process_video(FixedDetector(), source, tmp_path / "out.mp4", every_n=2)
    after = _probe_media(result.output_path)
    assert after["frames"] == 6
    assert after["timestamps"] == pytest.approx(before["timestamps"], abs=.0001)
    assert after["video_duration_seconds"] == pytest.approx(.32, abs=.0001)
    assert after["audio_streams"] == int(audio)
    assert result.media_info["frame_timing"].startswith("VFR_preserved")
    assert [row["timestamp_seconds"] for row in result.frame_records] == pytest.approx([0, .1, .24])
    assert result.durations["duration_error_seconds"] == pytest.approx(0, abs=.0001)
    assert not list(tmp_path.glob("safevision-*"))


def test_tracking_ids_deduplicate_across_frames_but_are_isolated_per_video(tmp_path):
    source = cfr_source(tmp_path / "source.mp4")
    results = [process_video(FixedDetector(), source, tmp_path / f"out-{i}.mp4", every_n=2, tracking=True) for i in (1, 2)]
    ids = []
    for result in results:
        exported = json.loads(result.json_bytes())
        assert exported["tracking"]["enabled"]
        assert exported["tracking"]["observed_person_track_count"] == 1
        assert exported["detection_totals"]["person"] == 6
        track_ids = {p["track_id"] for frame in exported["frames"] for p in frame["people_details"]}
        assert len(track_ids) == 1
        ids.append(track_ids)
        assert {p["track_display_id"] for frame in exported["frames"] for p in frame["people_details"]} == {"T0001"}
        csv = pd.read_csv(__import__('io').BytesIO(result.csv_bytes()))
        assert "observed_person_track_ids" in csv
        assert {json.loads(value)[0] for value in csv.observed_person_track_ids} == track_ids
        assert "not_unique_workers" in exported["scope"]
    assert not ids[0] & ids[1]


def test_processing_failure_releases_open_writer_and_removes_temporary_files(tmp_path):
    source = cfr_source(tmp_path / "source.mp4")

    class BrokenDetector:
        def predict(self, *args, **kwargs):
            raise RuntimeError("detector failure")

    with pytest.raises(RuntimeError, match="detector failure"):
        process_video(BrokenDetector(), source, tmp_path / "out.mp4")
    assert not (tmp_path / "out.mp4").exists()
    assert not list(tmp_path.glob("safevision-*"))


def test_skipped_frame_never_reuses_detection_annotations(tmp_path, monkeypatch):
    source = cfr_source(tmp_path / "source.mp4", frames=4)
    import src.video_processor as module
    real_mark = module.mark_unanalyzed
    skipped = []

    def record_skipped(frame, language):
        skipped.append(frame.copy())
        return real_mark(frame, language)

    monkeypatch.setattr(module, "mark_unanalyzed", record_skipped)
    result = process_video(FixedDetector(), source, tmp_path / "out.mp4", every_n=2, tracking=True)
    assert result.frames_written == 4 and result.frames_analyzed == 2
    assert len(skipped) == 2
    # Inputs to mark_unanalyzed are original decoded frames, without boxes.
    assert all(np.max(frame) - np.min(frame) <= 5 for frame in skipped)
