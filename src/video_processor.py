"""Bounded OpenCV frame processing, measured stages, optional session tracking.

Presentation timestamps are inspected with PyAV before export. CFR uses the
OpenCV writer; VFR uses a timestamp-aware PyAV encoder. Sampling never omits a
source frame from the output or paints old detections on unanalyzed frames.
"""

from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Callable

import av
import cv2
import imageio_ffmpeg
import pandas as pd

from src.model_registry import freeze_metadata, model_snapshot
from src.pipeline import analyze_frame
from src.reporting import summary
from src.visualization import mark_unanalyzed

MAX_FRAMES = 18_000
MAX_OUTPUT_BYTES = 200 * 1024 * 1024


def _probe_media(path: Path, *, maximum_frames=MAX_FRAMES) -> dict:
    """Decode timestamps to establish the actual presentation cadence and duration."""
    timestamps, durations, exact_times = [], [], []
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise ValueError("Video contains no video stream.")
            stream = container.streams.video[0]
            nominal = float(stream.average_rate) if stream.average_rate else None
            exact_time_base = stream.time_base
            time_base = float(exact_time_base) if exact_time_base else 0.0
            container_duration = float(container.duration / av.time_base) if container.duration is not None else None
            audio_streams = len(container.streams.audio)
            for frame in container.decode(video=0):
                if len(timestamps) >= maximum_frames:
                    raise ValueError(f"Video exceeds the {maximum_frames} frame limit.")
                if frame.pts is None or frame.time_base is None:
                    raise ValueError("Video presentation timestamps are missing; playback timing cannot be verified.")
                timestamps.append(float(frame.pts * frame.time_base))
                exact_times.append(Fraction(frame.pts) * frame.time_base)
                duration = getattr(frame, "duration", 0)
                durations.append(float(duration * frame.time_base) if duration else None)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Cannot inspect video presentation timestamps: {exc}") from exc
    if not timestamps:
        raise ValueError("Video contains no decodable frames.")
    deltas = [right - left for left, right in zip(timestamps, timestamps[1:])]
    if any(not math.isfinite(value) for value in timestamps) or any(delta <= 0 for delta in deltas):
        raise ValueError("Non-monotonic video timestamps cannot be preserved by the CFR exporter.")
    period = median(deltas) if deltas else (durations[0] or (1 / nominal if nominal else None))
    if period is None or not math.isfinite(period) or not 1 / 240 <= period <= 10:
        raise ValueError("Unsupported or missing frame rate.")
    # Allow container time-base quantization, but no genuine cadence changes.
    tolerance = max(time_base * 2.1, period * .001, 1e-7)
    last_duration = durations[-1] or period
    variable = (any(abs(delta - period) > tolerance for delta in deltas)
                or abs(last_duration - period) > tolerance)
    video_duration = timestamps[-1] - timestamps[0] + last_duration
    fps = 1 / period
    normalized_pts = [(value - exact_times[0]) / exact_time_base for value in exact_times]
    if any(value.denominator != 1 for value in normalized_pts):
        raise ValueError("Video timestamps cannot be represented exactly in the source time base.")
    frame_durations = deltas + [last_duration]
    return {"timestamps": timestamps, "normalized_pts": [int(value) for value in normalized_pts],
            "duration_ticks": [max(1, round(value / time_base)) for value in frame_durations],
            "exact_time_base": exact_time_base, "variable_frame_rate": variable,
            "frames": len(timestamps), "fps": fps if not variable else len(timestamps) / video_duration,
            "fps_measured_from_pts": ((len(timestamps) - 1) / (timestamps[-1] - timestamps[0])) if deltas else None,
            "metadata_average_fps": nominal, "video_duration_seconds": video_duration,
            "container_duration_seconds": container_duration, "audio_streams": audio_streams,
            "first_timestamp_seconds": timestamps[0], "time_base_seconds": time_base,
            "cadence": ("VFR_preserved_decoded_presentation_timestamps" if variable
                        else "CFR_verified_from_decoded_presentation_timestamps")}


class _FrameWriter:
    """Keep the simple OpenCV CFR path and preserve VFR PTS with libx264."""

    def __init__(self, path, width, height, probe):
        self.variable = probe["variable_frame_rate"]
        self.container = self.stream = self.writer = None
        self.probe = probe
        self.closed = False
        if self.variable:
            self.container = av.open(str(path), "w")
            try:
                self.stream = self.container.add_stream("libx264", rate=Fraction(probe["fps"]).limit_denominator(100_000))
                self.stream.width, self.stream.height = width, height
                self.stream.pix_fmt = "yuv420p"
                self.stream.time_base = probe["exact_time_base"]
                self.stream.codec_context.time_base = probe["exact_time_base"]
                # No B-frame reordering: packet durations map directly to source PTS.
                self.stream.codec_context.max_b_frames = 0
                self.stream.options = {"crf": "23", "preset": "fast", "bf": "0", "threads": "2"}
                self.duration_by_pts = dict(zip(probe["normalized_pts"], probe["duration_ticks"]))
            except BaseException:
                self.container.close()
                raise
        else:
            self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), probe["fps"], (width, height))

    def isOpened(self):
        return bool(self.container is not None) if self.variable else self.writer.isOpened()

    def _mux(self, packet):
        packet.duration = self.duration_by_pts[packet.pts]
        self.container.mux(packet)

    def write(self, pixels, index):
        if self.variable:
            frame = av.VideoFrame.from_ndarray(pixels, format="bgr24")
            frame.pts = self.probe["normalized_pts"][index]
            frame.time_base = self.probe["exact_time_base"]
            frame.duration = self.probe["duration_ticks"][index]
            for packet in self.stream.encode(frame):
                self._mux(packet)
        else:
            self.writer.write(pixels)

    def release(self):
        if self.closed:
            return
        self.closed = True
        if self.variable:
            try:
                for packet in self.stream.encode():
                    self._mux(packet)
            finally:
                self.container.close()
        else:
            self.writer.release()


@dataclass
class VideoResult:
    output_path: Path
    width: int
    height: int
    source_fps: float
    frames_written: int
    frames_analyzed: int
    elapsed_seconds: float
    frame_records: list[dict]
    model_info: dict | None = None
    parameters: dict | None = None
    timing_metrics: dict | None = None
    durations: dict | None = None
    detection_totals: dict | None = None
    tracking_info: dict | None = None
    media_info: dict | None = None

    def __post_init__(self):
        for field in ("model_info", "parameters", "timing_metrics", "durations", "detection_totals", "tracking_info", "media_info"):
            value = getattr(self, field)
            if value is not None:
                setattr(self, field, freeze_metadata(dict(value)))

    @property
    def processing_fps(self):
        return self.frames_written / self.elapsed_seconds if self.elapsed_seconds else 0.0

    @property
    def analyzed_fps(self):
        return self.frames_analyzed / self.elapsed_seconds if self.elapsed_seconds else 0.0

    def as_dict(self):
        tracking_enabled = bool(self.tracking_info and self.tracking_info.get("enabled"))
        return {
            "scope": ("detections_per_analyzed_frame_and_session_observed_person_tracks_not_unique_workers"
                      if tracking_enabled else "detections_per_analyzed_frame_no_unique_worker_count"),
            "width": self.width, "height": self.height, "source_fps": self.source_fps,
            "frames_written": self.frames_written, "frames_analyzed": self.frames_analyzed,
            "elapsed_seconds_including_encoding": self.elapsed_seconds,
            "processing_fps": self.processing_fps, "analyzed_frames_per_second": self.analyzed_fps,
            "skipped_frames": "preserved without detection boxes and explicitly labeled not analyzed",
            "model": self.model_info, "parameters": self.parameters, "frames": self.frame_records,
            "timing_metrics": self.timing_metrics, "durations": self.durations,
            "detection_totals": self.detection_totals, "tracking": self.tracking_info,
            "media": self.media_info,
        }

    def csv_bytes(self):
        # JSON columns retain all person IDs instead of an ambiguous Python repr.
        rows = []
        for record in self.frame_records:
            row = {key: value for key, value in record.items() if key not in {"people_details", "tracking"}}
            if self.tracking_info and self.tracking_info.get("enabled"):
                people = record.get("people_details", [])
                row["observed_person_track_ids"] = json.dumps([p["track_id"] for p in people if p.get("track_id")])
                row["observed_person_display_ids"] = json.dumps([p["track_display_id"] for p in people if p.get("track_display_id")])
            rows.append(row)
        return pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")

    def json_bytes(self):
        return json.dumps(self.as_dict(), ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")


def process_video(detector, input_path: Path | str, output_path: Path | str,
                  confidence=0.25, iou=0.45, every_n=1, language="fr",
                  progress: Callable | None = None, tracking=False) -> VideoResult:
    if not isinstance(every_n, int) or isinstance(every_n, bool) or not 1 <= every_n <= 30:
        raise ValueError("Frame interval must be an integer from 1 to 30.")
    if not isinstance(tracking, bool):
        raise ValueError("Tracking must be enabled or disabled with a boolean.")
    source, target = Path(input_path).resolve(), Path(output_path).resolve()
    if not source.is_file() or source.suffix.lower() != ".mp4":
        raise ValueError("An existing MP4 file is required.")
    if target.exists() or source == target or target.suffix.lower() != ".mp4":
        raise ValueError("Output must be a new MP4 path, distinct from input.")
    started = perf_counter()
    capture = cv2.VideoCapture(str(source))
    writer, owned_target = None, False
    records, written = [], 0
    timers = {key: 0.0 for key in ("source_probe_seconds", "opencv_decode_seconds", "analysis_seconds_total",
        "tracking_seconds_total", "tracked_annotation_seconds", "association_seconds_total", "standard_annotation_seconds", "intermediate_write_seconds",
        "final_encoding_seconds", "output_validation_seconds", "publish_seconds")}
    totals = {"person": 0, "hardhat": 0, "safety_vest": 0}
    tracker, final_tracking = None, None
    all_track_ids = set()
    try:
        if not capture.isOpened():
            raise ValueError("OpenCV cannot read this video.")
        metadata_fps = float(capture.get(cv2.CAP_PROP_FPS))
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        expected = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(metadata_fps) or not 0 < metadata_fps <= 240:
            raise ValueError("Unsupported or missing frame rate.")
        if width < 2 or height < 2 or width * height > 24_000_000:
            raise ValueError("Unsupported video resolution (maximum 24 megapixels).")
        if width % 2 or height % 2:
            raise ValueError("MP4 export requires even width and height; crop the source by one pixel first.")
        if expected > MAX_FRAMES:
            raise ValueError(f"Video exceeds the {MAX_FRAMES} frame limit.")
        stage = perf_counter()
        source_probe = _probe_media(source)
        timers["source_probe_seconds"] = perf_counter() - stage
        fps, expected = source_probe["fps"], source_probe["frames"]
        # An audio stream with an offset would need timestamp-aware remuxing.
        if source_probe["audio_streams"] and abs(source_probe["first_timestamp_seconds"]) > max(source_probe["time_base_seconds"] * 2, .001):
            raise ValueError("Audio/video with a nonzero video start timestamp requires timestamp-aware normalization before CFR export.")
        if tracking:
            from src.tracking import SessionTracker, annotate_tracks
            tracker = SessionTracker(confidence=confidence, recovery_seconds=.5, min_recovery_observations=3,
                                     temporal_evidence=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="safevision-", dir=target.parent) as temporary:
            intermediate, encoded = Path(temporary) / "frames.mp4", Path(temporary) / "export.mp4"
            writer = _FrameWriter(intermediate, width, height, source_probe)
            try:
                if not writer.isOpened():
                    raise RuntimeError("The MP4 video encoder could not be initialized.")
                while True:
                    stage = perf_counter()
                    ok, bgr = capture.read()
                    timers["opencv_decode_seconds"] += perf_counter() - stage
                    if not ok:
                        break
                    if written >= MAX_FRAMES:
                        raise ValueError(f"Video exceeds the {MAX_FRAMES} frame limit.")
                    if written >= expected:
                        raise ValueError("OpenCV and the timestamp decoder disagree on the source frame count.")
                    timestamp = source_probe["timestamps"][written] - source_probe["first_timestamp_seconds"]
                    if written % every_n == 0:
                        stage = perf_counter()
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        kwargs = {"tracking": True, "render": False} if tracking else {}
                        analysis = analyze_frame(detector, rgb, confidence, iou, language, **kwargs)
                        timers["analysis_seconds_total"] += perf_counter() - stage
                        timers["association_seconds_total"] += (analysis.association_ms or 0) / 1000
                        timers["standard_annotation_seconds"] += (analysis.render_ms or 0) / 1000
                        tracking_result = None
                        if tracker is not None:
                            tracking_result = tracker.update(analysis, timestamp)
                            timers["tracking_seconds_total"] += tracking_result.elapsed_ms / 1000
                            final_tracking = tracking_result
                            all_track_ids.update(observation.session_track_id for observation in tracking_result.tracks)
                            tracking_payload = tracking_result.as_dict()
                            stage = perf_counter()
                            annotated = annotate_tracks(rgb, analysis, tracking_result, language)
                            timers["tracked_annotation_seconds"] += perf_counter() - stage
                        else:
                            annotated = analysis.annotated
                        output = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
                        stats = summary(analysis)
                        totals["person"] += stats["people"]
                        totals["hardhat"] += stats["hardhats"]
                        totals["safety_vest"] += stats["vests"]
                        by_detection = {observation.detection_id: observation for observation in tracking_result.tracks} if tracking_result else {}
                        details = []
                        for person in analysis.compliance.people:
                            observation = by_detection.get(person.person.id)
                            details.append({"id": person.person.id, "status": person.status,
                                "hardhat_id": person.hardhat.id if person.hardhat else None,
                                "vest_id": person.vest.id if person.vest else None, "ambiguous": person.ambiguous,
                                **({"track_id": observation.session_track_id, "track_display_id": observation.display_id} if observation else {})})
                        record = {"frame_index": written, "timestamp_seconds": timestamp, **stats, "people_details": details}
                        if tracking_result is not None:
                            record["tracking"] = tracking_payload
                        records.append(record)
                    else:
                        output = mark_unanalyzed(bgr, language)
                    stage = perf_counter()
                    writer.write(output, written)
                    timers["intermediate_write_seconds"] += perf_counter() - stage
                    written += 1
                    if written % 100 == 0 and intermediate.stat().st_size > MAX_OUTPUT_BYTES:
                        raise ValueError("Annotated video exceeds the 200 MiB export limit.")
                    if progress and (written == 1 or written % every_n == 0):
                        progress(written, expected, output, records[-1])
                if written != expected:
                    raise ValueError(f"Incomplete or corrupted video: decoded {written} of {expected} frames.")
            finally:
                stage = perf_counter()
                if writer is not None:
                    writer.release()
                    writer = None
                timers["intermediate_write_seconds"] += perf_counter() - stage
                capture.release()
            video_codec = (["-c:v", "copy"] if source_probe["variable_frame_rate"] else
                           ["-c:v", "libx264", "-preset", "fast", "-crf", "23", "-threads", "2", "-pix_fmt", "yuv420p"])
            command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
                "-i", str(intermediate), "-i", str(source), "-map", "0:v:0", "-map", "1:a?",
                *video_codec, "-c:a", "aac", "-t",
                format(max(source_probe["container_duration_seconds"] or 0, source_probe["video_duration_seconds"]), ".12g"),
                "-movflags", "+faststart", str(encoded)]
            stage = perf_counter()
            subprocess.run(command, check=True, capture_output=True, timeout=600,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            timers["final_encoding_seconds"] = perf_counter() - stage
            if encoded.stat().st_size > MAX_OUTPUT_BYTES:
                raise ValueError("Annotated video exceeds the 200 MiB export limit.")
            stage = perf_counter()
            output_probe = _probe_media(encoded)
            timers["output_validation_seconds"] = perf_counter() - stage
            tolerance = max(source_probe["time_base_seconds"] * 3, .005)
            duration_error = output_probe["video_duration_seconds"] - source_probe["video_duration_seconds"]
            source_pts = [value - source_probe["first_timestamp_seconds"] for value in source_probe["timestamps"]]
            output_pts = [value - output_probe["first_timestamp_seconds"] for value in output_probe["timestamps"]]
            if (output_probe["frames"] != written or abs(duration_error) > tolerance
                    or any(abs(a - b) > tolerance for a, b in zip(source_pts, output_pts))):
                raise ValueError("Export timing validation failed: frame count, duration or playback rate changed.")
            if source_probe["audio_streams"] != output_probe["audio_streams"]:
                raise ValueError("Export audio validation failed: source audio streams were not retained.")
            stage = perf_counter()
            with target.open("xb") as destination:
                owned_target = True
                with encoded.open("rb") as produced:
                    shutil.copyfileobj(produced, destination, length=1024 * 1024)
            timers["publish_seconds"] = perf_counter() - stage
        network_ms = sum(record["inference_ms"] for record in records)
        provenance = model_snapshot(detector)
        timers.update({"opencv_decode_throughput_fps": written / timers["opencv_decode_seconds"] if timers["opencv_decode_seconds"] else 0.0,
            "network_inference_total_ms": network_ms,
            "network_inference_mean_ms": network_ms / len(records),
            "network_inference_throughput_fps": len(records) * 1000 / network_ms if network_ms else None,
            "detector_seconds_total": sum(record["detector_ms"] for record in records) / 1000,
            "encoding_seconds_total": timers["intermediate_write_seconds"] + timers["final_encoding_seconds"],
            "render_seconds_total": timers["standard_annotation_seconds"] + timers["tracked_annotation_seconds"],
            "model_load_seconds_included": False,
            "checkpoint_load_seconds": (provenance["load_ms"] / 1000 if provenance and provenance.get("load_ms") is not None else None),
            "definitions": "decode throughput times OpenCV reads only; network FPS is reciprocal of summed forward time; analysis_seconds_total covers the shared pipeline (detector and association, plus normal rendering when tracking is off); tracking and final tracked rendering are separate, rendering occurs once; wall processing FPS includes source probing, analysis, tracking, encoding, validation and publication"})
        tracking_info = {"enabled": tracking, "scope": "observed_person_track_ids_not_real_unique_workers",
            "equipment_scope": "cumulative_frame_detections_only_no_unique_equipment_count"}
        if final_tracking is not None:
            tracking_info.update({"observed_person_track_count": final_tracking.observed_track_count,
                "observed_person_track_ids": sorted(all_track_ids),
                "cumulative_person_detections": final_tracking.cumulative_person_detections,
                "events": tracker.events_snapshot(),
                "review_event_count": tracker.metrics_snapshot()["review_event_count"]})
        return VideoResult(target, width, height, fps, written, len(records), perf_counter() - started,
            records, provenance, {"confidence": float(confidence), "nms_iou": float(iou), "every_n": every_n,
                                               **({"tracking": True} if tracking else {})},
            timers, {"source_video_seconds": source_probe["video_duration_seconds"],
                "output_video_seconds": output_probe["video_duration_seconds"], "duration_error_seconds": duration_error,
                "source_container_seconds": source_probe["container_duration_seconds"],
                "output_container_seconds": output_probe["container_duration_seconds"]},
            {**totals, "scope": "sum_of_detections_in_analyzed_frames_not_distinct_objects"}, tracking_info,
            {"frame_timing": source_probe["cadence"], "source_metadata_fps": metadata_fps,
             "source_average_fps": source_probe["metadata_average_fps"],
             "source_fps_measured_from_pts": source_probe["fps_measured_from_pts"],
             "output_fps_measured_from_pts": output_probe["fps_measured_from_pts"],
             "source_audio_streams": source_probe["audio_streams"], "output_audio_streams": output_probe["audio_streams"],
             "vfr_policy": "source_PTS_and_last_frame_duration_preserved_with_PyAV_libx264_then_stream_copy"})
    except BaseException:
        if owned_target:
            target.unlink(missing_ok=True)
        raise
    finally:
        capture.release()
        if writer is not None:
            writer.release()
