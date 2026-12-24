"""Checkpointed before/after validation of existing local PPE videos.

No training. The only model forward is the production predict for each analyzed
frame. A wrapper records thresholded detections and low-score tracking candidates
for later association replay. Counts and track fragments are not accuracy.
Import and --help do not import Torch or load models.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
from threading import Event, Thread
from time import perf_counter, process_time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_video_confidence import (
    BACKEND_FILES, RuntimeThreadVerifier, atomic_json, fingerprint, now,
    power_snapshot, sha256, summarize, timing_anomalies,
)
from scripts.evaluate_video_tracking import cpu_name, write_csv

VERSION = "final_three_videos_raw_predictions_v1"
BACKEND = (*BACKEND_FILES, "src/tracking.py", "src/webcam.py")
HELPERS = ("scripts/benchmark_video_confidence.py", "scripts/evaluate_video_tracking.py")
HISTORICAL_TESTS = ROOT / "outputs/confidence-20261210/tests-final-r2.txt"


class ResourceSampler:
    """Read-only process/RAM samples; native threads can exceed 100% CPU."""
    def __init__(self, process, interval=.5):
        self.process, self.interval = process, interval
        self.samples, self.errors = [], []
        self.stop_event = Event()
        self.thread = Thread(target=self._run, name="final-validation-resources", daemon=True)

    def _run(self):
        self.process.cpu_percent(None)
        while not self.stop_event.wait(self.interval):
            try:
                times = self.process.cpu_times()
                self.samples.append({"elapsed_seconds": perf_counter() - self.started,
                    "rss_bytes": self.process.memory_info().rss,
                    "process_cpu_percent": self.process.cpu_percent(None),
                    "process_user_plus_system_seconds": times.user + times.system,
                    "process_threads": self.process.num_threads()})
            except Exception as exc:
                self.errors.append(type(exc).__name__ + ": " + str(exc))
                break

    def start(self):
        self.started = perf_counter()
        self.initial_rss = self.process.memory_info().rss
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=2)
        return {"interval_seconds": self.interval, "samples": self.samples, "errors": self.errors,
            "initial_rss_bytes": self.initial_rss, "final_rss_bytes": self.process.memory_info().rss,
            "sampled_peak_rss_bytes": max([self.initial_rss] + [x["rss_bytes"] for x in self.samples]),
            "mean_process_cpu_percent": statistics.mean(x["process_cpu_percent"] for x in self.samples) if self.samples else None,
            "scope": "Sampled RSS, not guaranteed true peak. Python process/native-thread CPU may exceed 100%; external FFmpeg child CPU and RAM are excluded. The sampling thread adds small instrumentation overhead."}


class PredictionRecorder:
    def __init__(self, detector, destination):
        self.original = detector.predict
        self.stream = Path(destination).open("x", encoding="utf-8")
        self.pending, self.calls, self.frames = None, 0, 0
        self.capture_seconds = 0.0

    def predict(self, rgb, *args, **kwargs):
        if self.pending is not None:
            raise RuntimeError("More than one predict occurred before its source-frame callback")
        stage = perf_counter()
        pixels_sha = hashlib.sha256(rgb.tobytes()).hexdigest()
        overhead = perf_counter() - stage
        inference = self.original(rgb, *args, **kwargs)
        stage = perf_counter()
        self.pending = {"frame_index": self.calls, "rgb_sha256": pixels_sha,
            "rgb_shape": list(rgb.shape), "rgb_dtype": str(rgb.dtype),
            "width": inference.width, "height": inference.height,
            "detections": [asdict(detection) for detection in inference.detections],
            "tracking_candidates": [asdict(detection) for detection in getattr(inference, "tracking_detections", ())],
            "tracking_candidate_confidence": getattr(inference, "tracking_confidence", None),
            "inference_ms": inference.inference_ms, "detector_ms": inference.detector_ms}
        self.calls += 1
        self.capture_seconds += overhead + perf_counter() - stage
        return inference

    def progress(self, done, expected, pixels, record):
        stage = perf_counter()
        if self.pending is None or self.pending["frame_index"] != record["frame_index"] or done != self.calls:
            raise RuntimeError("Raw prediction trace does not match the ordered analyzed source frame")
        self.pending["timestamp_seconds"] = record["timestamp_seconds"]
        self.pending["analysis"] = record
        self.stream.write(json.dumps(self.pending, ensure_ascii=True, allow_nan=False) + "\n")
        self.stream.flush()  # Coordinator can inspect each completed source frame while later jobs run.
        self.pending = None
        self.frames += 1
        self.capture_seconds += perf_counter() - stage

    def close(self):
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.stream.close()


def source_snapshot(path):
    return {"path": str(path.resolve()), "file_name": path.name,
            "size_bytes": path.stat().st_size, "sha256": sha256(path)}


def file_artifact(path, output):
    return {"path": path.relative_to(output).as_posix(), "size_bytes": path.stat().st_size, "sha256": sha256(path)}


def load_reference(folder):
    if folder is None:
        return None, {}
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if (manifest["config"]["phase"] != "baseline" or summary["status"] != "completed"
            or fingerprint(manifest["config"]) != manifest["config_sha256"]
            or summary["config_sha256"] != manifest["config_sha256"]):
        raise ValueError("The reference must be an intact completed baseline from this runner")
    jobs = {}
    for planned in manifest["jobs"]:
        path = folder / "jobs" / planned["job_id"] / "completed.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["status"] != "completed" or payload["config_sha256"] != manifest["config_sha256"] or payload["job"] != planned:
            raise ValueError("A baseline completed job differs from its manifest")
        for artifact in payload["artifacts"].values():
            target = (folder / artifact["path"]).resolve()
            target.relative_to(folder.resolve())
            if target.stat().st_size != artifact["size_bytes"] or sha256(target) != artifact["sha256"]:
                raise ValueError(f"Baseline artifact changed: {target}")
        jobs[planned["source_sha256"]] = payload
    if len(jobs) != len(manifest["jobs"]) or len(jobs) != summary["completed"]:
        raise ValueError("Baseline jobs must represent distinct complete source files")
    return manifest, jobs


def track_audit(video):
    frames, info = video["frames"], video["tracking"]
    sessions = {frame["tracking"]["session_id"] for frame in frames}
    policies = {fingerprint(frame["tracking"]["parameters"]) for frame in frames}
    if len(sessions) != 1 or len(policies) != 1:
        raise ValueError("One isolated tracking session/policy is required per video")
    sid = next(iter(sessions))
    events = [event for frame in frames for event in frame["tracking"]["new_events"]]
    ids = set(info["observed_person_track_ids"])
    if len(ids) != info["observed_person_track_count"] or len({e["event_id"] for e in events}) != info["review_event_count"]:
        raise ValueError("Per-frame and final tracking totals disagree")
    if any(not identifier.startswith(sid + ":") for identifier in ids):
        raise ValueError("A tracking ID leaked between sessions")
    previous, runs, low, without = {}, Counter(), 0, 0
    for frame in frames:
        high = 0
        for observation in frame["tracking"]["tracks"]:
            identifier = observation["session_track_id"]
            if previous.get(identifier) != frame["frame_index"] - 1:
                runs[identifier] += 1
            previous[identifier] = frame["frame_index"]
            low += bool(observation["is_low_confidence"])
            high += not observation["is_low_confidence"]
        without += frame["people"] - high
    return {"session_id": sid, "parameters": frames[0]["tracking"]["parameters"],
        "observed_track_fragments": len(ids), "observed_track_ids": sorted(ids),
        "review_event_count": len(events), "events": events,
        "within_id_observation_runs": sum(runs.values()), "track_ids_with_gaps": sum(v > 1 for v in runs.values()),
        "low_confidence_track_observations": low, "high_confidence_observations_without_track_id": without,
        "true_unique_workers": None, "ground_truth_fragmentation": None,
        "scope": "Observed track fragments and within-ID observation gaps, not real individuals, identity switches or accuracy. Review events may repeat after a track break creates another ID."}


def compare_jobs(current, old, output, reference):
    left = reference / old["artifacts"]["raw-predictions.jsonl"]["path"]
    right = output / current["artifacts"]["raw-predictions.jsonl"]["path"]
    changed, pixels, low_changed = [], [], []
    old_raw = [json.loads(line) for line in left.read_text(encoding="utf-8").splitlines()]
    new_raw = [json.loads(line) for line in right.read_text(encoding="utf-8").splitlines()]
    if len(old_raw) != len(new_raw):
        raise ValueError("Source frame count differs from the baseline raw trace")
    for a, b in zip(old_raw, new_raw):
        index = b["frame_index"]
        if (a["frame_index"], a["rgb_sha256"], a["rgb_shape"], a["rgb_dtype"], a["timestamp_seconds"]) != (
                index, b["rgb_sha256"], b["rgb_shape"], b["rgb_dtype"], b["timestamp_seconds"]):
            pixels.append(index)
        if a["detections"] != b["detections"]:
            changed.append(index)
        if a["tracking_candidates"] != b["tracking_candidates"]:
            low_changed.append(index)
    def normalized(people):
        return [{key: value for key, value in person.items() if not key.startswith("track")} for person in people]
    associations, counts, track_memberships = [], [], []
    fields = ("people", "hardhats", "vests", "detected_compliant", "to_review", "unassigned_equipment")
    for a, b in zip(old["video"]["frames"], current["video"]["frames"]):
        if any(a[key] != b[key] for key in fields):
            counts.append(b["frame_index"])
        if normalized(a["people_details"]) != normalized(b["people_details"]):
            associations.append(b["frame_index"])
        # Local IDs may be compared as an algorithm trace; session UUIDs must differ.
        def local_members(frame):
            return [(item["detection_id"], item["local_id"], item["is_low_confidence"]) for item in frame["tracking"]["tracks"]]
        if local_members(a) != local_members(b):
            track_memberships.append(b["frame_index"])
    old_a, new_a = old["tracking_audit"], current["tracking_audit"]
    if old_a["session_id"] == new_a["session_id"]:
        raise ValueError("Baseline and after measurements reused a tracking UUID")
    return {"source_sha256": current["job"]["source_sha256"], "baseline_job_id": old["job"]["job_id"],
        "same_source_pixels_and_timestamps": not pixels, "pixel_or_timestamp_difference_frames": pixels,
        "exact_thresholded_predictions_equal": not changed, "prediction_difference_frames": changed,
        "exact_tracking_candidates_equal": not low_changed, "tracking_candidate_difference_frames": low_changed,
        "count_or_status_difference_frames": counts, "association_difference_frames": associations,
        "local_track_membership_difference_frames": track_memberships,
        "session_ids_distinct": True, "baseline_track_fragments": old_a["observed_track_fragments"],
        "after_track_fragments": new_a["observed_track_fragments"],
        "baseline_review_events": old_a["review_event_count"], "after_review_events": new_a["review_event_count"],
        "baseline_tracker_parameters": old_a["parameters"], "after_tracker_parameters": new_a["parameters"],
        "baseline_summary": old["summary"], "after_summary": current["summary"],
        "scope": "Exact raw numerical comparison and descriptive changes only. Changed associations/events are not automatically improvements; they require review against manually annotated evidence. Timing differences between single sequential passes do not establish causal speedup."}


def checkpoint(output, manifest, jobs, status="running", error=None):
    rows = [job["summary"] for job in jobs]
    if rows:
        write_csv(output / "results.csv", rows, list(rows[0]))
    atomic_json(output / "summary.json", {"schema_version": 1, "updated_at": now(), "status": status,
        "completed": len(jobs), "expected": len(manifest["jobs"]), "config_sha256": manifest["config_sha256"],
        "error": error, "results": rows, "comparisons": [job["comparison"] for job in jobs if job.get("comparison")],
        "scope": "Single source-frame observations, conservative associations, session track fragments and raw timings; not accuracy, recall, MOTA or actual unique workers."})


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Refusing any existing output directory: {args.output}")
    reference_manifest, reference_jobs = load_reference(args.reference)
    sources = [source_snapshot(path) for path in args.videos]
    if len({source["sha256"] for source in sources}) != len(sources):
        raise ValueError("Videos must contain distinct source bytes")
    # Runtime imports below are deliberately absent from --help and module import.
    import psutil
    from src.model_registry import PROFILES
    profile = PROFILES[args.mode]
    model = {"mode": args.mode, "path": str(profile.path.resolve()), "sha256": sha256(profile.path),
             "architecture": profile.architecture, "input_size": profile.input_size}
    params = {"mode": args.mode, "threads": args.threads, "confidence": .25, "nms_iou": .45,
              "every_n": 1, "tracking": True, "warmup_runs": 2, "language": "fr"}
    config = {"experiment_version": VERSION, "phase": args.phase, "sources": sources, "model": model,
        "parameters": params, "backend_sha256": {name: sha256(ROOT / name) for name in BACKEND},
        "helper_sha256": {name: sha256(ROOT / name) for name in HELPERS}, "script_sha256": sha256(__file__),
        "cpu": cpu_name(), "physical_cores": psutil.cpu_count(logical=False), "logical_cores": psutil.cpu_count(),
        "os": platform.platform(), "python": platform.python_version(),
        "packages": {name: metadata.version(name) for name in ("torch", "ultralytics", "opencv-python", "av", "numpy", "scipy", "lap", "psutil")},
        "historical_168_tests": {"path": str(HISTORICAL_TESTS), "sha256": sha256(HISTORICAL_TESTS)},
        "test_sources_sha256_at_start": {path.relative_to(ROOT).as_posix(): sha256(path) for path in sorted((ROOT / "tests").glob("*.py"))}}
    if reference_manifest:
        previous = reference_manifest["config"]
        for key in ("model", "parameters", "sources", "cpu", "physical_cores", "logical_cores", "os", "python", "packages"):
            if config[key] != previous[key]:
                raise ValueError(f"After/reference configuration mismatch: {key}")
        config["reference"] = {"path": str(args.reference.resolve()), "manifest_sha256": sha256(args.reference / "manifest.json"),
            "config_sha256": reference_manifest["config_sha256"],
            "changed_backend_files": [name for name, digest in config["backend_sha256"].items() if digest != previous["backend_sha256"].get(name)]}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "historical-tests-168.txt").write_bytes(HISTORICAL_TESTS.read_bytes())
    manifest = {"schema_version": 1, "created_at": now(), "config": config, "config_sha256": fingerprint(config),
        "jobs": [{"order": index + 1, "mode": args.mode, "confidence": .25,
            "job_id": f"{index + 1:02d}-" + source["sha256"][:12], "source_sha256": source["sha256"], "source": source}
            for index, source in enumerate(sources)],
        "timing_scope": "Production process_video including source probing, decoding, inference, association, tracking, one rendering, encoding, validation, publication AND raw-trace callback/hash instrumentation. Model loading, two warm-ups, final report/artifact hashing are excluded. Instrumentation cost is separately recorded; FPS is not directly comparable to uninstrumented campaigns.",
        "raw_scope": "Production post-NMS thresholded detections and low-confidence person candidates from the same single forward, not raw pre-NMS network tensors. Input fingerprints describe source-resolution RGB pixels.",
        "process_cpu_scope": "Python process and native/sampling threads; external FFmpeg child CPU is excluded."}
    atomic_json(output / "manifest.json", manifest)
    completed, sessions = [], set()
    checkpoint(output, manifest, completed)
    directory, recorder, verifier, sampler = None, None, None, None
    runtime = {"started_at": now(), "power_snapshot": power_snapshot()}
    try:
        import cv2
        import torch
        from src.detector import PPEDetector
        from src.pipeline import analyze_frame
        from src.video_processor import process_video
        loaded = perf_counter()
        detector = PPEDetector(mode=args.mode, threads=args.threads)
        runtime.update(model_constructor_seconds=perf_counter() - loaded, model=detector.metadata)
        if detector.metadata["sha256"] != model["sha256"] or detector.input_size != model["input_size"]:
            raise ValueError("Loaded model does not match the immutable snapshot")
        atomic_json(output / "runtime.json", runtime)
        for job in manifest["jobs"]:
            directory = output / "jobs" / job["job_id"]
            directory.mkdir(parents=True, exist_ok=False)
            source = Path(job["source"]["path"])
            for name, expected in config["backend_sha256"].items():
                if sha256(ROOT / name) != expected:
                    raise ValueError(f"Production code changed during this phase: {name}")
            if sha256(source) != job["source_sha256"] or sha256(profile.path) != model["sha256"]:
                raise ValueError("Source or model changed during this phase")
            print(f"[{job['order']}/{len(manifest['jobs'])}] {source.name} {args.phase} START", flush=True)
            started_at = now()
            capture = cv2.VideoCapture(str(source))
            try:
                ok, bgr = capture.read()
                if not ok:
                    raise ValueError("Cannot decode the first source frame")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            finally:
                capture.release()
            verifier = RuntimeThreadVerifier(args.threads, torch.get_num_threads)
            warm_started = perf_counter()
            for index in range(2):
                analyze_frame(detector, rgb, .25, .45, "fr", tracking=True, render=False)
                verifier.warmup(index + 1)
            warm_seconds = perf_counter() - warm_started
            recorder = PredictionRecorder(detector, directory / "raw-predictions.jsonl")
            detector.predict = recorder.predict
            def progress(done, expected, pixels, record):
                verifier.progress(done, expected, pixels, record)
                recorder.progress(done, expected, pixels, record)
            sampler = ResourceSampler(psutil.Process())
            sampler.start()
            cpu_started = process_time()
            try:
                result = process_video(detector, source, directory / "annotated.mp4", confidence=.25,
                    iou=.45, every_n=1, language="fr", tracking=True, progress=progress)
                cpu_seconds = process_time() - cpu_started
            finally:
                resources = sampler.stop()
                sampler = None
                detector.predict = recorder.original
                recorder.close()
            proof = verifier.finalize(result, 2)
            if recorder.calls != result.frames_analyzed or recorder.frames != result.frames_written or recorder.pending is not None:
                raise ValueError("Raw trace must cover every measured source frame exactly once")
            for name, expected in config["backend_sha256"].items():
                if sha256(ROOT / name) != expected:
                    raise ValueError(f"Production code changed while measuring: {name}")
            if sha256(source) != job["source_sha256"] or sha256(profile.path) != model["sha256"]:
                raise ValueError("Source or model changed while measuring")
            video = result.as_dict()
            audit = track_audit(video)
            if audit["session_id"] in sessions:
                raise ValueError("A tracking UUID was reused across videos")
            sessions.add(audit["session_id"])
            row = summarize(result, job, {"source": job["source"], "nms_iou": .45}, args.phase,
                warm_seconds, process_cpu_seconds=cpu_seconds, thread_verification=proof)
            row.update(tracking=True, source_file_name=source.name, phase=args.phase, session_id=audit["session_id"],
                observed_track_fragments=audit["observed_track_fragments"], review_event_count=audit["review_event_count"],
                tracking_seconds=result.timing_metrics["tracking_seconds_total"],
                tracking_mean_ms=result.timing_metrics["tracking_seconds_total"] * 1000 / result.frames_analyzed,
                within_id_observation_runs=audit["within_id_observation_runs"], track_ids_with_gaps=audit["track_ids_with_gaps"],
                high_confidence_observations_without_track_id=audit["high_confidence_observations_without_track_id"],
                instrumentation_capture_seconds=recorder.capture_seconds, raw_prediction_frames=recorder.frames,
                sampled_peak_rss_bytes=resources["sampled_peak_rss_bytes"], mean_process_cpu_percent=resources["mean_process_cpu_percent"])
            (directory / "frames.csv").write_bytes(result.csv_bytes())
            (directory / "video-result.json").write_bytes(result.json_bytes())
            atomic_json(directory / "resources.json", resources)
            atomic_json(directory / "tracking-audit.json", audit)
            payload = {"schema_version": 1, "status": "completed", "config_sha256": manifest["config_sha256"],
                "job": job, "started_at": started_at, "completed_at": now(), "warmup_seconds": warm_seconds,
                "process_cpu_seconds": cpu_seconds, "thread_verification": proof, "summary": row, "video": video,
                "tracking_audit": audit, "resources": resources, "measurement_anomalies": timing_anomalies(result),
                "raw_measurements_filtered": False,
                "artifacts": {name: file_artifact(directory / name, output) for name in
                    ("annotated.mp4", "frames.csv", "video-result.json", "raw-predictions.jsonl", "resources.json", "tracking-audit.json")}}
            if reference_jobs:
                payload["comparison"] = compare_jobs(payload, reference_jobs[job["source_sha256"]], output, args.reference)
                atomic_json(directory / "comparison.json", payload["comparison"])
                payload["artifacts"]["comparison.json"] = file_artifact(directory / "comparison.json", output)
            atomic_json(directory / "completed.json", payload)
            completed.append(payload)
            checkpoint(output, manifest, completed)
            print(f"DONE {result.frames_analyzed} frames, {result.processing_fps:.3f} complete FPS, "
                  f"{audit['observed_track_fragments']} observed fragments; checkpoint committed", flush=True)
            recorder, verifier = None, None
        runtime.update(status="completed", completed_at=now())
        atomic_json(output / "runtime.json", runtime)
        checkpoint(output, manifest, completed, status="completed")
        return 0
    except BaseException as exc:
        failure = {"failed_at": now(), "error_type": type(exc).__name__, "error": str(exc),
            "thread_verification": verifier.snapshot() if verifier else None,
            "last_uncommitted_raw_prediction": recorder.pending if recorder else None}
        atomic_json((directory or output) / "failure.json", failure)
        checkpoint(output, manifest, completed, status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, nargs="+", required=True)
    parser.add_argument("--mode", choices=("fast", "balanced", "detailed"), default="balanced")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("baseline", "after"), required=True)
    parser.add_argument("--reference", type=Path, help="Completed baseline folder; required for phase after")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if any(not path.is_file() or path.suffix.lower() != ".mp4" for path in args.videos):
        parser.error("--videos must name existing local MP4 files")
    if len(args.videos) != 3 or len({path.resolve() for path in args.videos}) != 3:
        parser.error("Exactly three distinct source videos are required")
    if not 1 <= args.threads <= (os.cpu_count() or 1):
        parser.error("Invalid CPU thread budget")
    if (args.phase == "after") != (args.reference is not None):
        parser.error("Use --reference only and always with --phase after")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
