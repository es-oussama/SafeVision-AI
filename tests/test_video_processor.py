import cv2
import numpy as np
import pytest

from src.video_processor import process_video


@pytest.mark.integration
def test_real_short_video_preserves_frames_resolution_and_speed(detector, tmp_path):
    source, output = tmp_path / "source.mp4", tmp_path / "annotated.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    assert writer.isOpened()
    try:
        for i in range(6):
            writer.write(np.full((120, 160, 3), 20 * i, np.uint8))
    finally:
        writer.release()
    progress_frames = []
    result = process_video(detector, source, output, every_n=2,
                           progress=lambda done, expected, frame, record: progress_frames.append(done))
    assert result.frames_written == 6 and result.frames_analyzed == 3
    assert [r["frame_index"] for r in result.frame_records] == [0, 2, 4]
    assert result.processing_fps > 0
    assert result.as_dict()["scope"] == "detections_per_analyzed_frame_no_unique_worker_count"
    capture = cv2.VideoCapture(str(output))
    try:
        assert capture.isOpened()
        assert capture.get(cv2.CAP_PROP_FRAME_WIDTH) == 160
        assert capture.get(cv2.CAP_PROP_FRAME_HEIGHT) == 120
        assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 6
        assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(10, abs=.01)
        assert capture.read()[0]
    finally:
        capture.release()
    assert output.stat().st_size > 0
    assert not list(tmp_path.glob("safevision-*"))
    assert progress_frames[-1] == 6


def test_invalid_video_has_no_leftover_output(tmp_path):
    source, output = tmp_path / "bad.mp4", tmp_path / "out.mp4"
    source.write_bytes(b"invalid MP4")
    with pytest.raises(ValueError, match="cannot read"):
        process_video(None, source, output)
    assert not output.exists()


def test_output_is_never_allowed_to_overwrite_input(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"preserve me")
    with pytest.raises(ValueError, match="distinct"):
        process_video(None, source, source)
    assert source.read_bytes() == b"preserve me"
