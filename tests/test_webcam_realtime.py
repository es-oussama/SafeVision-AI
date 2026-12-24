"""Backpressure, clock scopes and session isolation without a physical camera."""

import asyncio
import builtins
from fractions import Fraction
from threading import Event
from time import perf_counter, sleep

import av
import numpy as np
import pytest

from src.schemas import Detection, InferenceResult
from src.webcam import WebcamProcessor


def frame(value=0, pts=0):
    result = av.VideoFrame.from_ndarray(np.full((96, 128, 3), value, np.uint8), format="rgb24")
    result.pts, result.time_base = pts, Fraction(1, 90000)
    return result


class Clock:
    def __init__(self):
        self.value = 1000.0

    def __call__(self):
        return self.value


class FixedDetector:
    """One stationary person, no inferred claim that missing PPE is absent."""
    def __init__(self, clock=None):
        self.values = []
        self.clock = clock

    def predict(self, rgb, confidence=.25, iou=.45, **kwargs):
        self.values.append(int(rgb[0, 0, 0]))
        if self.clock is not None:
            self.clock.value += .02
        person = Detection(f"D{len(self.values):03d}", 1, .9, (30, 10, 90, 90))
        return InferenceResult((person,), rgb.shape[1], rgb.shape[0], 10, 12)


class BlockingDetector(FixedDetector):
    def __init__(self):
        super().__init__()
        self.entered, self.release = Event(), Event()

    def predict(self, *args, **kwargs):
        self.entered.set()
        if not self.release.wait(4):
            raise RuntimeError("Test inference was never released.")
        return super().predict(*args, **kwargs)


def wait_until(condition, timeout=3):
    deadline = perf_counter() + timeout
    while not condition():
        if perf_counter() >= deadline:
            raise AssertionError("Timed out waiting for the inference worker.")
        sleep(.005)


def test_source_media_pts_are_preserved_and_never_subtracted_from_monotonic_clock():
    processor = WebcamProcessor(FixedDetector())
    source = frame(20, pts=9_000_000_000_000)
    try:
        returned = processor.recv(source)
        assert returned.pts == source.pts and returned.time_base == source.time_base
        assert len(processor.snapshot()) == 3 and processor.snapshot()[2] is None
        metrics = processor.metrics_snapshot()
        assert metrics["latest_source_pts"] == 9_000_000_000_000
        assert metrics["latest_source_time_base"] == "1/90000"
        assert 0 <= metrics["latest_latency_ms"] < 10000
        assert metrics["frames_received"] == metrics["frames_analyzed"] == metrics["frames_emitted"] == 1
        assert metrics["arrival_fps"] == metrics["analysis_fps"] == metrics["server_emit_fps"] == 0
        assert metrics["inference_capacity_fps"] == 100
        assert "browser_display_fps" not in metrics and "physical_capture_fps" not in metrics
    finally:
        processor.on_ended()


def test_measured_rates_have_separate_scopes_and_expire_when_idle():
    clock = Clock()
    detector = FixedDetector(clock)
    processor = WebcamProcessor(detector, max_fps=8, clock=clock)
    try:
        processor.recv(frame(1))
        clock.value = 1000.03
        processor.recv(frame(2))  # Deliberately throttled, still a received/emitted frame.
        clock.value = 1000.20
        processor.recv(frame(3))
        metrics = processor.metrics_snapshot()
        assert detector.values == [1, 3]
        assert metrics["frames_received"] == metrics["frames_emitted"] == 3
        assert metrics["frames_analyzed"] == 2 and metrics["frames_dropped"] == 1
        assert metrics["arrival_fps"] == pytest.approx(2 / .22)
        assert metrics["analysis_fps"] == pytest.approx(1 / .20)
        assert metrics["server_emit_fps"] == pytest.approx(2 / .20)
        assert metrics["inference_capacity_fps"] == 100
        assert metrics["latest_latency_ms"] == pytest.approx(20)
        clock.value += 10
        idle = processor.metrics_snapshot()
        assert idle["arrival_fps"] == idle["analysis_fps"] == idle["server_emit_fps"] == 0
        assert idle["frames_analyzed"] == 2
    finally:
        processor.on_ended()


def test_background_inference_backpressure_retains_only_newest_pending_frame():
    detector = BlockingDetector()
    processor = WebcamProcessor(detector, background=True, max_fps=1000)
    try:
        started = perf_counter()
        processor.recv(frame(0, pts=1))
        assert perf_counter() - started < .5
        assert detector.entered.wait(2)
        for value in range(1, 40):
            processor.recv(frame(value, pts=value + 1))
            metrics = processor.metrics_snapshot()
            assert metrics["pending_frames"] <= 1 and metrics["in_flight_frames"] == 1
        blocked = processor.metrics_snapshot()
        assert blocked["frames_received"] == blocked["frames_emitted"] == 40
        assert blocked["pending_frames"] == blocked["in_flight_frames"] == blocked["queue_capacity"] == 1
        assert blocked["frames_dropped"] == 38
        detector.release.set()
        wait_until(lambda: processor.metrics_snapshot()["frames_analyzed"] == 2)
        assert detector.values == [0, 39]
        done = processor.metrics_snapshot()
        assert done["pending_frames"] == done["in_flight_frames"] == 0
        assert done["latest_source_pts"] == 40
        assert done["frames_received"] == done["frames_analyzed"] + done["frames_dropped"]
    finally:
        detector.release.set()
        processor.on_ended()


def test_stop_during_inference_discards_pending_and_late_results_without_resuming():
    detector = BlockingDetector()
    processor = WebcamProcessor(detector, background=True)
    try:
        processor.recv(frame(1))
        assert detector.entered.wait(2)
        processor.recv(frame(2))
        started = perf_counter()
        processor.on_ended()
        assert perf_counter() - started < .7
        assert processor.snapshot() == (None, 0.0, None)
        assert processor.tracking_snapshot() is None
        assert processor.metrics_snapshot()["pending_frames"] == 0
        detector.release.set()
        processor._worker.join(timeout=2)
        assert not processor._worker.is_alive()
        assert processor.snapshot() == (None, 0.0, None)
        metrics = processor.metrics_snapshot()
        assert metrics["ended"] and metrics["frames_analyzed"] == 0
        assert metrics["frames_dropped"] == 2
        assert metrics["in_flight_frames"] == 0
        assert metrics["arrival_fps"] == metrics["analysis_fps"] == metrics["server_emit_fps"] == 0
        assert processor.events_snapshot() == []
        source = frame(3)
        assert processor.recv(source) is source
        assert processor.metrics_snapshot()["frames_received"] == 2
        processor.on_ended()  # Idempotent.
    finally:
        detector.release.set()
        processor.on_ended()


def test_repeated_output_is_its_own_source_image_and_expires_to_current_raw_frame():
    clock = Clock()
    processor = WebcamProcessor(FixedDetector(), background=True, max_fps=1, clock=clock,
                                max_result_age=.5)
    try:
        processor.recv(frame(10, pts=10))
        wait_until(lambda: processor.snapshot()[0] is not None)
        clock.value += .1
        returned = processor.recv(frame(200, pts=200))
        assert int(returned.to_ndarray(format="rgb24")[0, 0, 0]) == 10
        assert returned.pts == 200
        assert processor.metrics_snapshot()["latest_source_pts"] == 10
        clock.value += .1
        processor.recv(frame(201, pts=201))
        assert processor.metrics_snapshot()["frames_repeated"] == 1
        clock.value += .5
        current = frame(202, pts=202)
        assert processor.recv(current) is current
        assert processor.metrics_snapshot()["frames_raw_emitted"] >= 2
    finally:
        processor.on_ended()


def test_queued_compatibility_uses_latest_and_accounts_for_discarded_frames():
    detector = FixedDetector()
    processor = WebcamProcessor(detector)
    try:
        result = asyncio.run(processor.recv_queued([frame(1), frame(2), frame(3)]))
        assert len(result) == 1 and detector.values == [3]
        metrics = processor.metrics_snapshot()
        assert metrics["frames_received"] == 3 and metrics["frames_dropped"] == 2
        assert metrics["frames_analyzed"] == metrics["frames_emitted"] == 1
        assert asyncio.run(processor.recv_queued([])) == []
    finally:
        processor.on_ended()


def test_tracks_and_temporally_confirmed_review_events_are_session_isolated():
    clock = Clock()
    shared_detector = FixedDetector()
    first = WebcamProcessor(shared_detector, max_fps=1000, clock=clock)
    second = WebcamProcessor(shared_detector, max_fps=1000, clock=clock)
    try:
        first_ids = []
        for elapsed in (0, .3, .7, 1.2):
            clock.value = 1000 + elapsed
            first.recv(frame(10))
            tracked = first.tracking_snapshot()
            assert tracked is not None
            first_ids.append(tuple(tracked.track_ids.values()))
        assert all(ids == first_ids[0] for ids in first_ids)
        assert len(first_ids[0]) == 1
        assert len(first.events_snapshot()) == 1
        event = first.events_snapshot()[0]
        assert event["session_id"] == first.session_id and event["status"] == "check_equipment"
        assert "not_proven_non_compliance" in event["scope"]
        second.recv(frame(10))
        assert second.session_id != first.session_id
        assert set(second.tracking_snapshot().track_ids.values()).isdisjoint(first_ids[0])
        assert second.events_snapshot() == []
        assert first.metrics_snapshot()["tracking"]["cumulative_person_detections"] == 4
        assert first.metrics_snapshot()["tracking"]["observed_track_count"] == 1
    finally:
        first.on_ended()
        second.on_ended()


def test_tracking_can_be_disabled_without_importing_the_optional_tracking_backend(monkeypatch):
    original_import = builtins.__import__
    def guarded_import(name, *args, **kwargs):
        if name == "src.tracking":
            raise ImportError("The tracking backend is deliberately unavailable.")
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded_import)
    processor = WebcamProcessor(FixedDetector(), tracking=False)
    try:
        processor.recv(frame(10))
        assert processor.snapshot()[0] is not None and processor.snapshot()[2] is None
        assert processor.tracking_snapshot() is None and processor.events_snapshot() == []
        assert processor.metrics_snapshot()["tracking"] == {"enabled": False, "scope": "tracking_disabled"}
    finally:
        processor.on_ended()


def test_ended_metrics_clear_active_tracks_without_erasing_session_totals():
    clock = Clock()
    processor = WebcamProcessor(FixedDetector(), max_fps=1000, clock=clock)
    for elapsed in (0, .3, .7):
        clock.value = 1000 + elapsed
        processor.recv(frame(10))
    before = processor.metrics_snapshot()
    assert before["tracking"]["active_track_count"] == 1
    assert before["tracking"]["cumulative_person_detections"] == 3
    assert before["review_event_count"] == 1
    processor.on_ended()
    ended = processor.metrics_snapshot()
    assert ended["ended"] and ended["tracking"]["active_track_count"] == 0
    for field in ("cumulative_person_detections", "observed_track_count", "review_event_count",
                  "retained_review_event_count"):
        assert ended["tracking"][field] == before["tracking"][field]
    assert len(processor.events_snapshot()) == before["review_event_count"]
    assert processor.snapshot() == (None, 0.0, None)


@pytest.mark.parametrize("tracking", [False, True])
def test_background_path_renders_once_with_or_without_tracking(monkeypatch, tracking):
    from src import pipeline, tracking as tracking_module
    original_plain, original_tracked = pipeline.annotate, tracking_module.annotate_tracks
    calls = {"plain": 0, "tracked": 0}
    def plain(*args, **kwargs):
        calls["plain"] += 1
        return original_plain(*args, **kwargs)
    def tracked(*args, **kwargs):
        calls["tracked"] += 1
        return original_tracked(*args, **kwargs)
    monkeypatch.setattr(pipeline, "annotate", plain)
    monkeypatch.setattr(tracking_module, "annotate_tracks", tracked)
    processor = WebcamProcessor(FixedDetector(), background=True, tracking=tracking)
    try:
        processor.recv(frame(10))
        wait_until(lambda: processor.snapshot()[0] is not None)
        assert calls == ({"plain": 0, "tracked": 1} if tracking else {"plain": 1, "tracked": 0})
        latest = processor.snapshot()[0]
        assert (latest.annotated is None) == tracking
        metrics = processor.metrics_snapshot()
        assert metrics["frames_analyzed"] == 1 and metrics["latest_stage_ms"]["final_render"] >= 0
        assert metrics["latest_stage_ms"]["network_inference"] == 10
        assert metrics["latest_stage_ms"]["receipt_to_result"] == metrics["latest_latency_ms"]
    finally:
        processor.on_ended()


@pytest.mark.parametrize("setting", [{"max_fps": 0}, {"max_fps": float("nan")},
                                     {"max_result_age": float("inf")}, {"rate_window": -1}])
def test_invalid_worker_timing_settings_fail_before_start(setting):
    with pytest.raises(ValueError):
        WebcamProcessor(FixedDetector(), **setting)
