"""Evaluate production video tracking against the completed confidence baseline.

One full source video per model, two excluded warm-ups, N=1 and verified real
CPU threads. Exports and all raw timings are retained. Observed track fragments
and review events are descriptive; they are not accuracy, MOTA or real people.
The module and --help use only the standard library; models load only in run().
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter, process_time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_video_confidence import (
    EXPERIMENT_VERSION as BASELINE_VERSION, MODES, RuntimeThreadVerifier,
    atomic_json, completed_jobs, fingerprint, now, power_snapshot, sha256,
    summarize, timing_anomalies,
)

EXPERIMENT_VERSION = "production_tracking_verified_threads_v1"
HELPER_FILE = ROOT / "scripts/benchmark_video_confidence.py"
TRACKER_FILE = ROOT / "src/tracking.py"
TRACKLET_COLUMNS = ["session_track_id", "local_id", "display_id", "first_frame", "last_frame",
    "first_source_seconds", "last_source_seconds", "observations", "high_confidence_observations",
    "low_confidence_observations", "within_id_observation_runs", "max_gap_source_seconds", "source_span_seconds"]
EVENT_COLUMNS = ["event_id", "session_id", "session_track_id", "local_id", "timestamp_seconds",
    "first_observed_seconds", "status", "consecutive_observations", "scope"]
COMPARISON_FIELDS = ["frames_written", "frames_analyzed", "actual_threads", "verified_frames", "verified_warmups",
    "wall_seconds", "processing_fps", "process_cpu_seconds", "warmup_seconds", "network_mean_ms", "network_median_ms",
    "network_p95_ms", "network_max_ms", "network_total_seconds", "network_capacity_fps", "detector_mean_ms",
    "detector_total_seconds", "analysis_mean_ms", "analysis_total_seconds", "decode_seconds", "association_seconds",
    "render_seconds", "tracking_seconds", "tracking_mean_ms", "tracking_p95_ms", "tracking_max_ms",
    "decode_mean_ms", "association_mean_ms", "render_mean_ms", "encoding_mean_ms", "output_validation_mean_ms",
    "encoding_seconds_total", "output_validation_seconds",
    "source_video_seconds", "output_video_seconds", "duration_error_seconds", "source_audio_streams", "output_audio_streams",
    "person_observations", "hardhat_observations", "safety_vest_observations", "unassigned_equipment_observations",
    "compliant_person_observations", "review_person_observations", "observed_track_fragments", "review_event_count",
    "timing_anomaly_count"]


def write_csv(path, rows, columns):
    """Atomic checkpoints; an empty event export still has a documented header."""
    path = Path(path)
    temporary = path.with_name(path.name + ".writing")
    with temporary.open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
        destination.flush()
        os.fsync(destination.fileno())
    os.replace(temporary, path)


def cpu_name():
    # Do not import scripts.benchmark: that module imports the detector eagerly.
    if sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor()


def read_primary(args):
    """Reject a live, superseded, incomplete or checksum-inconsistent baseline."""
    primary = args.primary.resolve()
    if (primary / "SUPERSEDED.json").exists():
        raise ValueError("The primary directory is marked superseded")
    if (primary / ".benchmark.lock").exists():
        raise ValueError("The primary campaign still has a lock; run tracking after it has finished")
    manifest = json.loads((primary / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    if fingerprint(config) != manifest["config_sha256"] or config.get("experiment_version") != BASELINE_VERSION:
        raise ValueError("The primary manifest must be the unmodified verified-thread confidence campaign")
    expected = {"tracking": False, "every_n": 1, "threads": args.threads,
                "nms_iou": args.iou, "warmup_runs_per_job": args.warmup}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Primary settings differ from the requested tracking comparison")
    if not config.get("runtime_thread_verification"):
        raise ValueError("The baseline does not prove actual runtime CPU threads")
    jobs = completed_jobs(primary, manifest, verify=True)
    if len(jobs) != len(manifest["jobs"]):
        raise ValueError("Finish every primary job before starting this separate tracking experiment")
    selected = {}
    for mode in args.modes:
        matches = [job for job in jobs if job["job"]["mode"] == mode
                   and math.isclose(job["job"]["confidence"], args.confidence, abs_tol=1e-9)]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one primary {mode} job at confidence {args.confidence}")
        selected[mode] = matches[0]
    return manifest, selected


def build_config(args, primary_manifest, primary_jobs):
    import psutil
    from src.model_registry import PROFILES
    baseline = primary_manifest["config"]
    source = {"path": str(args.video.resolve()), "file_name": args.video.name,
              "size_bytes": args.video.stat().st_size, "sha256": sha256(args.video)}
    if source != baseline["source"]:
        raise ValueError("The source path, size or SHA256 differs from the primary campaign")
    backend = {name: sha256(ROOT / name) for name in baseline["backend_sha256"]}
    if backend != baseline["backend_sha256"]:
        raise ValueError("Production modules changed since the primary campaign; comparisons would mix backends")
    models = {}
    for mode in args.modes:
        profile = PROFILES[mode]
        observed = {"version": {"fast": "V1", "balanced": "V2", "detailed": "V3"}[mode],
            "checkpoint": profile.filename, "path": str(profile.path.resolve()), "architecture": profile.architecture,
            "input_size": profile.input_size, "size_bytes": profile.path.stat().st_size, "sha256": sha256(profile.path)}
        if observed != baseline["models"][mode]:
            raise ValueError(f"The immutable {mode} model differs from the primary campaign")
        models[mode] = observed
    environment = {"cpu": cpu_name(), "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(), "ram_bytes": psutil.virtual_memory().total,
        "python": platform.python_version(), "os": platform.platform(),
        "packages": {name: metadata.version(name) for name in baseline["packages"]}}
    differences = [name for name, value in environment.items() if value != baseline.get(name)]
    if differences:
        raise ValueError("Environment differs from the primary campaign: " + ", ".join(differences))
    return {"experiment_version": EXPERIMENT_VERSION, "source": source, "models": models,
        "modes": args.modes, "confidence": args.confidence, "nms_iou": args.iou, "every_n": 1,
        "tracking": True, "threads": args.threads, "warmup_runs_per_job": args.warmup,
        "runtime_thread_verification": "torch.get_num_threads_after_every_warmup_and_frame",
        "tracker_policy_required": {"recovery_seconds": .5, "min_recovery_observations": 3,
            "event_recovery_policy": "per_reason_episode_until_confirmed_compliant_recovery"},
        "anomaly_threshold_ms": args.anomaly_ms, "repetitions": 1, "language": baseline["language"],
        **environment, "backend_sha256": backend, "tracking_module_sha256": sha256(TRACKER_FILE),
        "helper_script_sha256": sha256(HELPER_FILE), "script_sha256": sha256(__file__),
        "tracking_package_versions": {name: metadata.version(name) for name in ("ultralytics", "lap", "scipy")},
        "primary_manifest": str((args.primary.resolve() / "manifest.json")),
        "primary_manifest_sha256": sha256(args.primary / "manifest.json"),
        "primary_config_sha256": primary_manifest["config_sha256"],
        "primary_jobs": {mode: {"job_id": job["job"]["job_id"],
            "completed_json": str(args.primary.resolve() / "jobs" / job["job"]["job_id"] / "completed.json"),
            "completed_json_sha256": sha256(args.primary / "jobs" / job["job"]["job_id"] / "completed.json")}
            for mode, job in primary_jobs.items()}}


def verify_inputs(config):
    """Guard all frozen inputs again at each measurement boundary."""
    paths = {config["source"]["path"]: config["source"]["sha256"],
        str(TRACKER_FILE): config["tracking_module_sha256"], str(HELPER_FILE): config["helper_script_sha256"],
        str(Path(__file__)): config["script_sha256"], config["primary_manifest"]: config["primary_manifest_sha256"]}
    paths.update({str(ROOT / name): digest for name, digest in config["backend_sha256"].items()})
    paths.update({model["path"]: model["sha256"] for model in config["models"].values()})
    paths.update({job["completed_json"]: job["completed_json_sha256"] for job in config["primary_jobs"].values()})
    for path, digest in paths.items():
        if sha256(path) != digest:
            raise ValueError(f"An immutable experiment input changed: {path}")


def tracking_audit(video):
    """Describe observed IDs and their gaps without guessing real identities."""
    frames = video["frames"]
    sessions = {frame["tracking"]["session_id"] for frame in frames}
    parameters = {fingerprint(frame["tracking"]["parameters"]) for frame in frames}
    if len(sessions) != 1 or len(parameters) != 1:
        raise ValueError("A video must retain one isolated session and one tracker parameter set")
    session_id = next(iter(sessions))
    policy = frames[0]["tracking"]["parameters"]
    if (policy.get("recovery_seconds") != .5 or policy.get("min_recovery_observations") != 3
            or policy.get("event_recovery_policy") != "per_reason_episode_until_confirmed_compliant_recovery"):
        raise ValueError("The production confirmed-recovery policy differs from the required 0.5s / 3 observations")
    tracks, previous, statuses, events = {}, {}, Counter(), {}
    untracked_high, low_observations = 0, 0
    for frame in frames:
        tracking = frame["tracking"]
        if tracking["frame_index"] != frame["frame_index"]:
            raise ValueError("Tracking updates must cover every ordered source frame")
        high = 0
        for observation in tracking["tracks"]:
            identifier = observation["session_track_id"]
            if not identifier.startswith(session_id + ":"):
                raise ValueError("An observed track ID belongs to a different session")
            if identifier not in tracks:
                tracks[identifier] = {"session_track_id": identifier, "local_id": observation["local_id"],
                    "display_id": observation["display_id"], "first_frame": frame["frame_index"],
                    "last_frame": frame["frame_index"], "first_source_seconds": frame["timestamp_seconds"],
                    "last_source_seconds": frame["timestamp_seconds"], "observations": 0,
                    "high_confidence_observations": 0, "low_confidence_observations": 0,
                    "within_id_observation_runs": 1, "max_gap_source_seconds": 0.0}
            track = tracks[identifier]
            if identifier in previous:
                old_frame, old_time = previous[identifier]
                if frame["frame_index"] != old_frame + 1:
                    track["within_id_observation_runs"] += 1
                    track["max_gap_source_seconds"] = max(track["max_gap_source_seconds"], frame["timestamp_seconds"] - old_time)
            previous[identifier] = frame["frame_index"], frame["timestamp_seconds"]
            track.update(last_frame=frame["frame_index"], last_source_seconds=frame["timestamp_seconds"])
            track["observations"] += 1
            low = bool(observation["is_low_confidence"])
            track["low_confidence_observations" if low else "high_confidence_observations"] += 1
            low_observations += int(low)
            high += int(not low)
            if not low:
                statuses[str(observation.get("status"))] += 1
        if high > frame["people"]:
            raise ValueError("Tracked high-confidence observations exceed thresholded person detections")
        untracked_high += frame["people"] - high
        for event in tracking["new_events"]:
            if event["event_id"] in events or event["session_id"] != session_id:
                raise ValueError("Review events must be unique and belong to this isolated session")
            events[event["event_id"]] = event
    for track in tracks.values():
        track["source_span_seconds"] = track["last_source_seconds"] - track["first_source_seconds"]
    info = video["tracking"]
    if (set(tracks) != set(info["observed_person_track_ids"])
            or len(tracks) != info["observed_person_track_count"]
            or len(events) != info["review_event_count"]
            or info["cumulative_person_detections"] != sum(frame["people"] for frame in frames)):
        raise ValueError("Per-frame tracking audit disagrees with final production tracking totals")
    return {"session_id": session_id, "parameters": policy, "source": frames[0]["tracking"]["source"],
        "observed_track_fragments": len(tracks), "tracklets": list(tracks.values()),
        "high_confidence_track_fragments": sum(track["high_confidence_observations"] > 0 for track in tracks.values()),
        "low_confidence_only_track_fragments": sum(track["high_confidence_observations"] == 0 for track in tracks.values()),
        "high_confidence_observations_without_track_id": untracked_high,
        "low_confidence_track_observations": low_observations,
        "tracked_status_observations": dict(statuses), "review_event_count": len(events),
        "events": list(events.values()), "retained_production_events": len(info["events"]),
        "within_id_observation_runs": sum(track["within_id_observation_runs"] for track in tracks.values()),
        "track_ids_with_observation_gaps": sum(track["within_id_observation_runs"] > 1 for track in tracks.values()),
        "ground_truth_id_fragmentation": None, "ground_truth_id_switches": None,
        "scope": "Observed session-qualified track fragments, including low-confidence recovery observations; no appearance ReID or verified unique worker count.",
        "gap_definition": "A run starts when an observed ID was absent from the preceding source frame. Gaps are descriptive continuity counts, not ground-truth fragmentation or identity-switch errors.",
        "events_scope": "All per-frame emitted events retained for this audit; the production final event history remains bounded by max_retained_events."}


def comparison_row(tracked, baseline):
    base = dict(baseline["summary"])
    # Median is computed from unchanged raw baseline frames, not a rerun.
    base["network_median_ms"] = statistics.median(frame["inference_ms"] for frame in baseline["video"]["frames"])
    for name, total in (("decode", "decode_seconds"), ("association", "association_seconds"),
                        ("render", "render_seconds"), ("encoding", "encoding_seconds_total"),
                        ("output_validation", "output_validation_seconds")):
        base[f"{name}_mean_ms"] = base[total] * 1000 / base["frames_analyzed"] if base.get(total) is not None else None
    row = {"mode": tracked["mode"], "confidence": tracked["confidence"], "nms_iou": tracked["nms_iou"],
        "primary_job_id": baseline["job"]["job_id"], "tracking_session_id": tracked["session_id"],
        "baseline_timing_anomaly_present": bool(baseline["measurement_anomalies"]),
        "tracked_timing_anomaly_present": tracked["timing_anomaly_present"]}
    for field in COMPARISON_FIELDS:
        old, new = base.get(field), tracked.get(field)
        row[f"baseline_{field}"] = old
        row[f"tracked_{field}"] = new
        row[f"delta_{field}"] = new - old if isinstance(old, (int, float)) and isinstance(new, (int, float)) else None
    return row


def checkpoint(output, manifest, completed, status="running", error=None):
    rows = [job["summary"] for job in completed]
    comparisons = [job["comparison_to_primary"] for job in completed]
    if rows:
        write_csv(output / "results.csv", rows, list(rows[0]))
        write_csv(output / "comparison_to_primary.csv", comparisons, list(comparisons[0]))
    atomic_json(output / "summary.json", {"schema_version": 1, "experiment_version": EXPERIMENT_VERSION,
        "updated_at": now(), "status": status, "completed": len(completed), "expected": len(manifest["jobs"]),
        "config_sha256": manifest["config_sha256"], "error": error, "results": rows,
        "comparison_to_primary": comparisons,
        "comparison_scope": "Sequential descriptive measurements, one repetition per mode. Tracking enables low-score person candidates and persistent IDs; time deltas do not isolate ByteTrack cost or prove a speedup. Raw anomalies remain included.",
        "identity_scope": "Observed track fragments and temporally confirmed review events, not actual unique workers, accuracy, MOTA or ID-switch scores. Baseline identity/event fields are null because tracking was disabled."})


def run(args):
    # Validate all evidence before importing Torch or constructing any model.
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite any existing output directory: {args.output}")
    primary_manifest, baseline_jobs = read_primary(args)
    config = build_config(args, primary_manifest, baseline_jobs)
    verify_inputs(config)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": 1, "created_at": now(), "config": config, "config_sha256": fingerprint(config),
        "jobs": [{"order": index + 1, "mode": mode, "confidence": args.confidence,
                  "job_id": f"{index + 1:02d}-{mode}-tracking"} for index, mode in enumerate(args.modes)],
        "timing_scope": "process_video wall time includes PTS probing, OpenCV reads, detector, association, one tracked rendering, ByteTrack, encoding, validation and publication. Model loading, two warm-ups and report serialization are excluded.",
        "cpu_scope": "process_time for Python and native threads during process_video; excludes external FFmpeg child CPU, loading, warm-up and export/report serialization.",
        "unavailable_timings": {"nms_seconds": "not separately exposed by production"},
        "ordering_scope": "One repetition per requested mode in recorded order; no claim that separate runs remove thermal, power, scheduling or order effects."}
    atomic_json(output / "manifest.json", manifest)
    completed, sessions = [], set()
    runtime = {"started_at": now(), "model_loads": {}, "power_snapshot_before": power_snapshot()}
    atomic_json(output / "runtime.json", runtime)
    checkpoint(output, manifest, completed)
    verifier, directory = None, None
    try:
        import cv2
        import torch
        from src.detector import PPEDetector
        from src.pipeline import analyze_frame
        from src.video_processor import process_video
        capture = cv2.VideoCapture(str(args.video))
        try:
            ok, bgr = capture.read()
            if not ok:
                raise ValueError("Cannot decode the first source frame")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        finally:
            capture.release()
        # Match the primary runner: construct/cache all three architectures first.
        detectors = {}
        for mode in args.modes:
            loaded = perf_counter()
            detector = PPEDetector(mode=mode, threads=args.threads)
            model = config["models"][mode]
            if (detector.metadata["sha256"] != model["sha256"] or detector.input_size != model["input_size"]
                    or detector.metadata["architecture"] != model["architecture"]
                    or detector.metadata.get("thread_budget_enforced") is not True):
                raise ValueError("Loaded model or thread-enforcement policy differs from the immutable experiment")
            detectors[mode] = detector
            runtime["model_loads"][mode] = {"constructor_seconds": perf_counter() - loaded,
                "checkpoint_load_ms": detector.metadata["load_ms"], "model": detector.metadata}
            atomic_json(output / "runtime.json", runtime)
        for job in manifest["jobs"]:
            verify_inputs(config)
            directory = output / "jobs" / job["job_id"]
            directory.mkdir(parents=True, exist_ok=False)
            started_at = now()
            print(f"[{job['order']}/{len(manifest['jobs'])}] {job['mode']} tracking=True START", flush=True)
            detector = detectors[job["mode"]]
            verifier = RuntimeThreadVerifier(args.threads, torch.get_num_threads)
            warm_started = perf_counter()
            for index in range(args.warmup):
                analyze_frame(detector, rgb, args.confidence, args.iou, config["language"], tracking=True, render=False)
                verifier.warmup(index + 1)
            warm_seconds = perf_counter() - warm_started
            verify_inputs(config)
            cpu_started = process_time()
            result = process_video(detector, args.video, directory / "annotated.mp4", confidence=args.confidence,
                iou=args.iou, every_n=1, language=config["language"], tracking=True, progress=verifier.progress)
            cpu_seconds = process_time() - cpu_started
            proof = verifier.finalize(result, args.warmup)
            verify_inputs(config)
            video = result.as_dict()
            audit = tracking_audit(video)
            if audit["session_id"] in sessions:
                raise ValueError("Tracking session leaked between model/video runs")
            sessions.add(audit["session_id"])
            if (result.model_info["sha256"] != config["models"][job["mode"]]["sha256"]
                    or result.frames_written != baseline_jobs[job["mode"]]["video"]["frames_written"]
                    or result.frames_analyzed != result.frames_written):
                raise ValueError("Tracked export differs from the expected model or complete source frame count")
            # Shared scalar summary preserves the primary timing/count definitions;
            # its historical tracking=False default is explicitly replaced here.
            row = summarize(result, job, config, "isolated-tracking-" + audit["session_id"], warm_seconds,
                process_cpu_seconds=cpu_seconds, thread_verification=proof, anomaly_ms=args.anomaly_ms)
            row.update(tracking=True, session_id=audit["session_id"],
                observed_track_fragments=audit["observed_track_fragments"],
                high_confidence_track_fragments=audit["high_confidence_track_fragments"],
                low_confidence_only_track_fragments=audit["low_confidence_only_track_fragments"],
                high_confidence_observations_without_track_id=audit["high_confidence_observations_without_track_id"],
                low_confidence_track_observations=audit["low_confidence_track_observations"],
                within_id_observation_runs=audit["within_id_observation_runs"],
                track_ids_with_observation_gaps=audit["track_ids_with_observation_gaps"],
                review_event_count=audit["review_event_count"], retained_production_events=audit["retained_production_events"],
                network_median_ms=statistics.median(frame["inference_ms"] for frame in result.frame_records),
                tracking_seconds=result.timing_metrics["tracking_seconds_total"],
                tracking_mean_ms=result.timing_metrics["tracking_seconds_total"] * 1000 / result.frames_analyzed,
                tracked_annotation_seconds=result.timing_metrics["tracked_annotation_seconds"],
                recovery_seconds=audit["parameters"]["recovery_seconds"],
                min_recovery_observations=audit["parameters"]["min_recovery_observations"])
            tracker_times = sorted(frame["tracking"]["elapsed_ms"] for frame in result.frame_records)
            point = (len(tracker_times) - 1) * .95
            row["tracking_p95_ms"] = (tracker_times[math.floor(point)] +
                (tracker_times[math.ceil(point)] - tracker_times[math.floor(point)]) * (point - math.floor(point)))
            row["tracking_max_ms"] = max(tracker_times)
            for name, total in (("decode", "decode_seconds"), ("association", "association_seconds"),
                                ("render", "render_seconds"), ("encoding", "encoding_seconds_total"),
                                ("output_validation", "output_validation_seconds")):
                row[f"{name}_mean_ms"] = row[total] * 1000 / result.frames_analyzed if row[total] is not None else None
            (directory / "frames.csv").write_bytes(result.csv_bytes())
            (directory / "video-result.json").write_bytes(result.json_bytes())
            write_csv(directory / "tracklets.csv", audit["tracklets"], TRACKLET_COLUMNS)
            write_csv(directory / "events.csv", audit["events"], EVENT_COLUMNS)
            artifacts = {name: {"path": (directory / name).relative_to(output).as_posix(),
                "size_bytes": (directory / name).stat().st_size, "sha256": sha256(directory / name)}
                for name in ("annotated.mp4", "frames.csv", "video-result.json", "tracklets.csv", "events.csv")}
            payload = {"schema_version": 1, "status": "completed", "config_sha256": manifest["config_sha256"],
                "job": job, "started_at": started_at, "completed_at": now(), "warmup_runs": args.warmup,
                "warmup_seconds": warm_seconds, "process_cpu_seconds": cpu_seconds, "thread_verification": proof,
                "measurement_anomalies": timing_anomalies(result, args.anomaly_ms), "raw_measurements_filtered": False,
                "summary": row, "tracking_audit": audit, "artifacts": artifacts, "video": video,
                "comparison_to_primary": comparison_row(row, baseline_jobs[job["mode"]])}
            atomic_json(directory / "completed.json", payload)
            completed.append(payload)
            checkpoint(output, manifest, completed)
            print(f"[{job['order']}/{len(manifest['jobs'])}] DONE {result.processing_fps:.3f} FPS; "
                  f"{audit['observed_track_fragments']} observed fragments, {audit['review_event_count']} review events; checkpoint saved", flush=True)
        runtime.update(ended_at=now(), power_snapshot_after=power_snapshot(), status="completed")
        atomic_json(output / "runtime.json", runtime)
        checkpoint(output, manifest, completed, status="completed")
        print(f"Completed {len(completed)} tracked videos. Results: {output / 'summary.json'}", flush=True)
        return 0
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        failure = {"failed_at": now(), "error_type": type(exc).__name__, "error": str(exc),
                   "thread_verification": verifier.snapshot() if verifier else None}
        atomic_json((directory or output) / "failure.json", failure)
        runtime.update(ended_at=now(), status=status, error=str(exc))
        atomic_json(output / "runtime.json", runtime)
        checkpoint(output, manifest, completed, status=status, error=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=ROOT / "assets/demo/istockphoto-1165368204-640_adpp_is.mp4")
    parser.add_argument("--primary", "--baseline", dest="primary", type=Path,
                        default=ROOT / "outputs/video-confidence-2026-12-10-verified")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/video-tracking-2026-12-10")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--iou", type=float, default=.45)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--anomaly-ms", type=float, default=5000., help="Flag raw forward durations above this threshold; do not discard them")
    args = parser.parse_args()
    if not args.video.is_file() or args.video.suffix.lower() != ".mp4":
        parser.error("--video must be an existing MP4")
    if not (args.primary / "manifest.json").is_file():
        parser.error("--primary must contain the completed verified confidence campaign")
    if len(set(args.modes)) != len(args.modes):
        parser.error("Modes must be distinct")
    if (not 1 <= args.threads <= (os.cpu_count() or 1) or not 1 <= args.warmup <= 20
            or not math.isfinite(args.confidence) or not 0 < args.confidence <= 1
            or not math.isfinite(args.iou) or not 0 < args.iou <= 1
            or not math.isfinite(args.anomaly_ms) or args.anomaly_ms <= 0):
        parser.error("Invalid confidence, IoU, CPU threads, warm-up or anomaly threshold")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
