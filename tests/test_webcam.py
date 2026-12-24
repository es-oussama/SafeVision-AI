import av
import asyncio
import numpy as np
import pytest

from src.webcam import WebcamProcessor


@pytest.mark.integration
def test_webrtc_callback_with_synthetic_frame_does_not_validate_physical_camera(detector):
    processor = WebcamProcessor(detector)
    frame = av.VideoFrame.from_ndarray(np.zeros((120, 160, 3), np.uint8), format="rgb24")
    returned = processor.recv(frame)
    latest, fps, error = processor.snapshot()
    assert returned.width == 160 and returned.height == 120
    assert latest is not None and error is None
    assert fps == 0
    queued = asyncio.run(processor.recv_queued([frame, frame]))
    assert len(queued) == 1
    processor.on_ended()
    assert processor.snapshot() == (None, 0.0, None)


def test_callback_surfaces_model_errors_without_crashing_media_thread():
    class BrokenDetector:
        def predict(self, *args):
            raise RuntimeError("intentional model failure")
    processor = WebcamProcessor(BrokenDetector())
    frame = av.VideoFrame.from_ndarray(np.zeros((120, 160, 3), np.uint8), format="rgb24")
    assert processor.recv(frame) is frame
    assert "intentional model failure" in processor.snapshot()[2]
