"""WebRTC processing with a bounded application queue and honest timing scopes.

Production uses ``background=True`` with streamlit-webrtc's
``async_processing=False``: its callback only replaces one pending frame. One
daemon worker performs inference; a slow model cannot grow this application's
inference queue. aiortc/streamlit-webrtc transport and relay buffers are separate.

Server emissions may repeat a completed annotated source image. They are neither
new analyses nor a measurement of frames displayed by a browser.
"""

from collections import deque
from dataclasses import dataclass
from math import isfinite
from threading import Condition, Lock, Thread, current_thread
from time import perf_counter
from uuid import uuid4

import av

from src.pipeline import analyze_frame


@dataclass(frozen=True)
class _PendingFrame:
    frame: av.VideoFrame
    received_at: float
    sequence: int
    source_pts: int | None
    source_time_base: str | None


class WebcamProcessor:
    def __init__(self, detector, confidence=0.25, iou=0.45, language="fr", max_fps=8,
                 *, background=False, tracking=True, max_result_age=1.5, rate_window=5.0, clock=None,
                 recovery_seconds=.5, min_recovery_observations=3):
        if not all(isfinite(float(value)) and float(value) > 0 for value in (max_fps, max_result_age, rate_window)):
            raise ValueError("Frame rate, result age and rate window must be positive.")
        self.detector = detector
        self.confidence, self.iou, self.language = confidence, iou, language
        self.min_interval = 1 / max_fps
        self.background = bool(background)
        self.max_result_age = float(max_result_age)
        self.rate_window = float(rate_window)
        self._clock = clock or perf_counter
        self._session_started = self._clock()
        self.session_id = uuid4().hex
        self.tracking_enabled = bool(tracking)
        self.tracker = None
        if self.tracking_enabled:
            from src.tracking import SessionTracker
            self.tracker = SessionTracker(confidence=confidence, session_id=self.session_id, source="webcam",
                                          recovery_seconds=recovery_seconds,
                                          min_recovery_observations=min_recovery_observations,
                                          temporal_evidence=True, adaptive_resolution=True)
        self.last_started = 0.0
        self.last_completed = None
        self.lock = Lock()
        self._condition = Condition(self.lock)
        self._ended = False
        self._has_started = False
        self._pending = None
        self._active = None
        self._worker = None
        self._sequence = 0
        self._completed_sequence = None
        self._last_emitted_sequence = None
        self._latest_pixels = None
        self._latest_received_at = None
        self._latest_source_pts = None
        self._latest_source_time_base = None
        self._latest_latency_ms = None
        self._latest_stage_ms = None
        self.latest = None
        self.latest_tracking = None
        self.measured_fps = 0.0  # Backward-compatible analysis throughput, not display FPS.
        self.error = None
        self._counts = {name: 0 for name in ("received", "dropped", "analyzed", "emitted",
                                            "failed", "repeated", "raw_emitted")}
        self._arrival_times = deque(maxlen=4096)
        self._analysis_times = deque(maxlen=4096)
        self._emission_times = deque(maxlen=4096)
        self._network_ms = deque(maxlen=32)

    def _record_arrival_locked(self, frame, arrived):
        self._sequence += 1
        self._counts["received"] += 1
        self._arrival_times.append(arrived)
        return _PendingFrame(frame, arrived, self._sequence, frame.pts,
                             str(frame.time_base) if frame.time_base is not None else None)

    def _rate_locked(self, values, now):
        while values and now - values[0] > self.rate_window:
            values.popleft()
        return ((len(values) - 1) / (now - values[0])
                if len(values) > 1 and now > values[0] else 0.0)

    def _record_emission_locked(self, now, sequence=None):
        self._counts["emitted"] += 1
        self._emission_times.append(now)
        if sequence is None:
            self._counts["raw_emitted"] += 1
        elif sequence == self._last_emitted_sequence:
            self._counts["repeated"] += 1
        self._last_emitted_sequence = sequence

    @staticmethod
    def _output_frame(pixels, source):
        output = av.VideoFrame.from_ndarray(pixels, format="rgb24")
        output.pts = source.pts
        if source.time_base is not None:
            output.time_base = source.time_base
        return output

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        arrived = self._clock()
        with self._condition:
            if self._ended:
                return frame
            item = self._record_arrival_locked(frame, arrived)
            if self.background:
                if self._pending is not None:
                    self._counts["dropped"] += 1
                self._pending = item
                if self._worker is None:
                    self._worker = Thread(target=self._worker_loop,
                                          name="safevision-inference-" + self.session_id[:8], daemon=True)
                    self._worker.start()
                self._condition.notify()
                # Repeat pixels from the analyzed source, never stale boxes on a
                # different moving frame. Fall back to the current raw frame once old.
                fresh = self._result_is_fresh_locked(arrived)
                pixels = self._latest_pixels if fresh else None
                self._record_emission_locked(arrived, self._completed_sequence if fresh else None)
            else:
                if self._active is not None or (self._has_started and arrived - self.last_started < self.min_interval):
                    self._counts["dropped"] += 1
                    self._record_emission_locked(arrived)
                    return frame
                self._active = item
                self.last_started, self._has_started = arrived, True
                pixels = None
        if self.background:
            return self._output_frame(pixels, frame) if pixels is not None else frame
        pixels = self._process(item)
        with self.lock:
            if self._ended:
                return frame
            self._record_emission_locked(self._clock(), item.sequence if pixels is not None else None)
        return self._output_frame(pixels, frame) if pixels is not None else frame

    def _worker_loop(self):
        while True:
            with self._condition:
                while not self._ended and self._pending is None:
                    self._condition.wait()
                if self._ended:
                    return
                remaining = self.min_interval - (self._clock() - self.last_started) if self._has_started else 0
                if remaining > 0:
                    # Wait releases the lock, so a newer arrival can replace the slot.
                    self._condition.wait(timeout=remaining)
                    continue
                item, self._pending = self._pending, None
                self._active = item
                self.last_started, self._has_started = self._clock(), True
            self._process(item)

    def _process(self, item):
        processing_started = self._clock()
        try:
            rgb = item.frame.to_ndarray(format="rgb24")
            # The production background path requests low-confidence tracking
            # candidates in the same forward pass. Legacy synchronous test
            # doubles retain the original three-argument predict contract.
            kwargs = {"tracking": self.background and self.tracking_enabled}
            if kwargs["tracking"]:
                # One final render with stable IDs replaces the preliminary
                # detection-ID render. Other callers retain the legacy default.
                kwargs["render"] = False
            analysis = analyze_frame(self.detector, rgb, self.confidence, self.iou,
                                     self.language, **kwargs)
            with self.lock:
                if self._ended:
                    self._counts["dropped"] += 1
                    self._active = None
                    return None
                tracked = (self.tracker.update(analysis, max(0.0, item.received_at - self._session_started))
                           if self.tracker is not None else None)
            if tracked is not None:
                from src.tracking import annotate_tracks
                render_started = perf_counter()
                pixels = annotate_tracks(rgb, analysis, tracked, self.language)
                render_ms = (perf_counter() - render_started) * 1000
            else:
                pixels = analysis.annotated
                render_ms = getattr(analysis, "render_ms", None)
            completed = self._clock()
            with self.lock:
                self._active = None
                if self._ended:
                    self._counts["dropped"] += 1
                    return None
                self.latest, self.latest_tracking = analysis, tracked
                self._latest_pixels = pixels
                self._latest_received_at = item.received_at
                self._latest_source_pts = item.source_pts
                self._latest_source_time_base = item.source_time_base
                self._latest_latency_ms = max(0.0, (completed - item.received_at) * 1000)
                self._latest_stage_ms = {
                    "network_inference": analysis.inference.inference_ms,
                    "detector_including_network": analysis.inference.detector_ms,
                    "association": getattr(analysis, "association_ms", None),
                    "tracking": tracked.elapsed_ms if tracked is not None else 0.0,
                    "final_render": render_ms,
                    "queue_wait": max(0.0, (processing_started - item.received_at) * 1000),
                    "processing": max(0.0, (completed - processing_started) * 1000),
                    "receipt_to_result": self._latest_latency_ms,
                }
                self._completed_sequence = item.sequence
                self._counts["analyzed"] += 1
                self._analysis_times.append(completed)
                self._network_ms.append(analysis.inference.inference_ms)
                self.measured_fps = self._rate_locked(self._analysis_times, completed)
                self.last_completed = completed
                self.error = None
            return pixels
        except Exception as exc:
            with self.lock:
                self._active = None
                if self._ended:
                    self._counts["dropped"] += 1
                else:
                    self._counts["failed"] += 1
                    self.error = str(exc)
            return None

    def snapshot(self):
        with self.lock:
            self.measured_fps = self._rate_locked(self._analysis_times, self._clock()) if not self._ended else 0.0
            return self.latest, self.measured_fps, self.error

    def tracking_snapshot(self):
        with self.lock:
            return self.latest_tracking

    def events_snapshot(self):
        with self.lock:
            return self.tracker.events_snapshot() if self.tracker is not None else []

    def _result_is_fresh_locked(self, now):
        """One source-age contract for emitted pixels and the current UI summary."""
        return bool(not self._ended and not self.error and self.latest is not None
                    and self._latest_pixels is not None and self.last_completed is not None
                    and self._latest_received_at is not None
                    and 0 <= now - self.last_completed <= self.max_result_age
                    and 0 <= now - self._latest_received_at <= self.max_result_age)

    def metrics_snapshot(self):
        with self.lock:
            now = self._clock()
            mean_network = sum(self._network_ms) / len(self._network_ms) if self._network_ms else None
            rates = {"arrival_fps": self._rate_locked(self._arrival_times, now),
                     "analysis_fps": self._rate_locked(self._analysis_times, now),
                     "server_emit_fps": self._rate_locked(self._emission_times, now)}
            if self._ended:
                rates = {key: 0.0 for key in rates}
            tracking = ({"enabled": True, **self.tracker.metrics_snapshot()} if self.tracker is not None
                        else {"enabled": False, "scope": "tracking_disabled"})
            if self._ended and tracking["enabled"]:
                # Keep historical totals/events, while an ended stream has no
                # active tracks even if the tracker's last observation had some.
                tracking["active_track_count"] = 0
            return {"session_id": self.session_id, "background": self.background, "ended": self._ended,
                    **{"frames_" + key: value for key, value in self._counts.items()}, **rates,
                    "inference_capacity_fps": 1000 / mean_network if mean_network and mean_network > 0 else None,
                    "pending_frames": int(self._pending is not None), "in_flight_frames": int(self._active is not None),
                    "queue_capacity": 1, "latest_latency_ms": self._latest_latency_ms,
                    "latest_stage_ms": dict(self._latest_stage_ms) if self._latest_stage_ms is not None else None,
                    "latest_result_age_ms": max(0.0, (now - self._latest_received_at) * 1000) if self._latest_received_at is not None else None,
                    "max_result_age_ms": self.max_result_age * 1000,
                    "latest_result_is_fresh": self._result_is_fresh_locked(now),
                    "latest_source_pts": self._latest_source_pts, "latest_source_time_base": self._latest_source_time_base,
                    "latest_received_at_seconds": self._latest_received_at - self._session_started if self._latest_received_at is not None else None,
                    "session_elapsed_seconds": max(0.0, now - self._session_started),
                    "tracking": tracking,
                    "review_event_count": tracking.get("review_event_count", 0),
                    "latency_scope": "backend callback receipt through analysis, association, tracking and annotation; excludes browser capture and display",
                    "emission_scope": "processor callback returns; repeated annotated source images are counted; not browser display"}

    async def recv_queued(self, frames):
        if not frames:
            return []
        # Compatibility for external async callers; production bypasses the
        # streamlit-webrtc async queue and uses the bounded background slot.
        with self.lock:
            if not self._ended:
                now = self._clock()
                for frame in frames[:-1]:
                    self._record_arrival_locked(frame, now)
                    self._counts["dropped"] += 1
        return [self.recv(frames[-1])]

    def on_ended(self):
        with self._condition:
            if self._ended:
                return
            self._ended = True
            if self._pending is not None:
                self._counts["dropped"] += 1
                self._pending = None
            self.latest = self.latest_tracking = self._latest_pixels = None
            self.measured_fps = 0.0
            self.last_started = 0.0
            self.last_completed = None
            self.error = None
            self._condition.notify_all()
        # PyTorch cannot be interrupted safely. A late result is discarded and
        # cannot revive this ended session; stop the UI promptly regardless.
        if self._worker is not None and self._worker is not current_thread():
            self._worker.join(timeout=.25)
