"""Deterministic track-stop concurrency checks, without weights or camera access."""

from threading import Event, Thread

import av
import numpy as np
import pytest

from src.schemas import InferenceResult
from src.webcam import WebcamProcessor


@pytest.mark.parametrize("fails", [False, True])
def test_stopping_during_inference_discards_late_results_and_errors(fails):
    entered, release = Event(), Event()

    class WaitingDetector:
        calls = 0

        def predict(self, rgb, confidence, iou):
            self.calls += 1
            entered.set()
            assert release.wait(5), "Test did not release the waiting detector"
            if fails:
                raise RuntimeError("late inference error")
            return InferenceResult((), rgb.shape[1], rgb.shape[0], 1, 2)

    detector = WaitingDetector()
    processor = WebcamProcessor(detector)
    frame = av.VideoFrame.from_ndarray(np.zeros((20, 20, 3), np.uint8), format="rgb24")
    returned = []
    thread = Thread(target=lambda: returned.append(processor.recv(frame)))
    thread.start()
    try:
        assert entered.wait(5), "Inference never started"
        processor.on_ended()
        assert processor.snapshot() == (None, 0.0, None)
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    assert returned == [frame]
    assert processor.snapshot() == (None, 0.0, None)
    # A stopped processor must not perform another inference on subsequent callbacks.
    assert processor.recv(frame) is frame
    assert detector.calls == 1
    assert processor.snapshot() == (None, 0.0, None)
