"""Replay recorded final-video tracking without decoding or neural inference.

Reconstructs current-frame Analysis objects from immutable YOLO detections and
replays the real SessionTracker with its default fixed-resolution video policy.
Compares every observation, temporal phase, counter and event, ignoring only
session UUIDs, execution timing and explicitly verified additive policy metadata.
Never constructs a detector or loads a checkpoint; neural forwards are blocked.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ADDITIVE_PARAMETERS = {
    "adaptive_resolution_enabled": False,
    "coordinate_policy": "fixed_source_pixel_dimensions",
    "aspect_ratio_relative_tolerance": 0.0,
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def normalize(value):
    """Remove nondeterministic namespaces/timing; preserve all scientific values."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key in {"session_id", "elapsed_ms", "parameters"}:
                continue
            if key in {"session_track_id", "event_id"}:
                result[key] = item.rsplit(":", 1)[-1]
            else:
                result[key] = normalize(item)
        return result
    if isinstance(value, (list, tuple)):
        return [normalize(item) for item in value]
    return value


def differences(expected, actual, path="", limit=30):
    """Small explicit error proof; equality itself is checked on the complete value."""
    output = []
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(expected.keys() | actual.keys()):
            if key not in expected or key not in actual:
                output.append({"path": f"{path}/{key}", "expected": expected.get(key), "actual": actual.get(key)})
            else:
                output.extend(differences(expected[key], actual[key], f"{path}/{key}", limit))
            if len(output) >= limit:
                break
    elif isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            output.append({"path": path + "/length", "expected": len(expected), "actual": len(actual)})
        for index, (left, right) in enumerate(zip(expected, actual)):
            output.extend(differences(left, right, f"{path}/{index}", limit))
            if len(output) >= limit:
                break
    elif expected != actual:
        output.append({"path": path, "expected": expected, "actual": actual})
    return output[:limit]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def replay_job(bundle, output, frame_rows):
    from src.compliance import assess_compliance
    from src.detector import TrackingInferenceResult
    from src.pipeline import Analysis
    from src.schemas import Detection
    from src.tracking import SessionTracker

    completed, raw = bundle["completed"], bundle["raw"]
    job, video = completed["job"], completed["video"]
    parameters = video["parameters"]
    if not parameters["tracking"] or parameters["every_n"] != 1:
        raise ValueError("Replay requires the recorded all-frame tracking campaign.")
    tracker = SessionTracker(confidence=parameters["confidence"], session_id="fixed-policy-replay-" + job["job_id"],
                             source="video", recovery_seconds=.5, min_recovery_observations=3,
                             temporal_evidence=True)
    # Deliberately omit adaptive_resolution: this proves the production default,
    # rather than merely proving that an explicit False happens to work.
    if any(tracker.parameters.get(key) != value for key, value in ADDITIVE_PARAMETERS.items()):
        raise ValueError("The new tracker no longer defaults to fixed source coordinates.")
    expected_hash, actual_hash = hashlib.sha256(), hashlib.sha256()
    mismatch_frames, association_mismatch_frames, samples = [], [], []
    parameter_mismatch_frames = []
    observations, temporal_observations, event_count = 0, 0, 0
    destination = output / job["job_id"]
    destination.mkdir()
    with (destination / "replayed-tracking.jsonl").open("x", encoding="utf-8") as handle:
        for row in raw:
            detections = tuple(Detection(item["id"], item["class_id"], item["confidence"], tuple(item["bbox"]))
                               for item in row["detections"])
            candidates = tuple(Detection(item["id"], item["class_id"], item["confidence"], tuple(item["bbox"]))
                               for item in row["tracking_candidates"])
            inference = TrackingInferenceResult(detections, row["width"], row["height"],
                row["inference_ms"], row["detector_ms"], candidates, row["tracking_candidate_confidence"])
            compliance = assess_compliance(detections, (row["width"], row["height"]))
            analysis = Analysis(inference, compliance, None, 0., "recorded-source-association-replay",
                                parameters["confidence"], parameters["nms_iou"], video["model"], candidates)
            original_people = {person["id"]: (person["status"], person["hardhat_id"], person["vest_id"], person["ambiguous"])
                               for person in row["analysis"]["people_details"]}
            replayed_people = {person.person.id: (person.status, person.hardhat.id if person.hardhat else None,
                person.vest.id if person.vest else None, person.ambiguous) for person in compliance.people}
            if (original_people != replayed_people
                    or len(compliance.unassigned) != row["analysis"]["unassigned_equipment"]):
                association_mismatch_frames.append(row["frame_index"])
            result = tracker.update(analysis, row["timestamp_seconds"]).as_dict()
            recorded = row["analysis"]["tracking"]
            old_parameters, new_parameters = recorded["parameters"], result["parameters"]
            additional = {key: value for key, value in new_parameters.items() if key not in old_parameters}
            if (additional != ADDITIVE_PARAMETERS
                    or any(new_parameters.get(key) != value for key, value in old_parameters.items())):
                parameter_mismatch_frames.append(row["frame_index"])
            expected, actual = normalize(recorded), normalize(result)
            expected_line, actual_line = canonical(expected) + "\n", canonical(actual) + "\n"
            expected_hash.update(expected_line.encode("utf-8"))
            actual_hash.update(actual_line.encode("utf-8"))
            equal = expected == actual
            if not equal:
                mismatch_frames.append(row["frame_index"])
                if len(samples) < 10:
                    samples.append({"frame_index": row["frame_index"], "differences": differences(expected, actual)})
            observations += len(result["tracks"])
            temporal_observations += sum(track.get("temporal") is not None for track in result["tracks"])
            event_count += len(result["new_events"])
            handle.write(canonical({"source_frame_index": row["frame_index"], "tracking": actual}) + "\n")
            frame_rows.append({"job_id": job["job_id"], "frame_index": row["frame_index"],
                "timestamp_seconds": row["timestamp_seconds"], "exact_tracking_equal": equal,
                "track_observations": len(result["tracks"]), "new_events": len(result["new_events"]),
                "cumulative_person_detections": result["cumulative_person_detections"],
                "observed_track_count": result["observed_track_count"],
                "expected_normalized_sha256": hashlib.sha256(expected_line.encode("utf-8")).hexdigest(),
                "replayed_normalized_sha256": hashlib.sha256(actual_line.encode("utf-8")).hexdigest()})
    metrics, events = tracker.metrics_snapshot(), tracker.events_snapshot()
    reference = video["tracking"]
    summary_equal = (metrics["observed_track_count"] == reference["observed_person_track_count"]
                     and metrics["cumulative_person_detections"] == reference["cumulative_person_detections"]
                     and metrics["review_event_count"] == reference["review_event_count"]
                     and normalize(events) == normalize(reference["events"]))
    passed = not (mismatch_frames or association_mismatch_frames or parameter_mismatch_frames) and summary_equal
    report = {"job_id": job["job_id"], "source": job["source"], "model": video["model"],
        "parameters": parameters, "frames_replayed": len(raw), "passed": passed,
        "track_observations_compared": observations, "temporal_observations_compared": temporal_observations,
        "review_events_compared": event_count, "observed_track_fragments": metrics["observed_track_count"],
        "cumulative_person_detections": metrics["cumulative_person_detections"],
        "tracking_difference_frames": mismatch_frames, "association_difference_frames": association_mismatch_frames,
        "parameter_difference_frames": parameter_mismatch_frames, "difference_samples": samples,
        "final_counts_and_normalized_events_equal": summary_equal,
        "expected_normalized_tracking_sha256": expected_hash.hexdigest(),
        "replayed_normalized_tracking_sha256": actual_hash.hexdigest(),
        "additive_parameters_verified_separately": ADDITIVE_PARAMETERS,
        "current_final_metrics": metrics, "recorded_source": bundle["provenance"],
        "replayed_trace_sha256": sha256(destination / "replayed-tracking.jsonl")}
    write_json(destination / "comparison.json", report)
    print(f"{job['source']['file_name']}: {len(raw)} frames, exact_tracking={not mismatch_frames}, "
          f"associations={not association_mismatch_frames}, fragments={metrics['observed_track_count']}, "
          f"events={metrics['review_event_count']}", flush=True)
    return report


def run(args):
    from scripts.analyze_final_tracking import load_job
    from src.utils import configure_runtime
    configure_runtime()
    manifest_path = args.campaign / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    archive_path = args.archived_source / "manifest.json"
    archive = json.loads(archive_path.read_text(encoding="utf-8"))
    if args.output.exists():
        raise ValueError("Choose a new output folder; recorded evidence is never overwritten.")
    inputs = [manifest_path, args.campaign / "summary.json", archive_path, Path(__file__).resolve()]
    preserved_sources = []
    for item in archive["files"]:
        path = args.archived_source / Path(item["source"]).name
        recorded_key = item["source"].replace("\\", "/")
        if sha256(path) != item["sha256"] or manifest["config"]["backend_sha256"][recorded_key] != item["sha256"]:
            raise ValueError("Archived pre-adaptation source differs from the measured campaign.")
        inputs.append(path)
        preserved_sources.append({**item, "recorded_key": recorded_key, "archived_file_verified": True})
    source_names = [job["source"]["file_name"] for job in manifest["jobs"]]
    bundles = [load_job(args.campaign, name) for name in source_names]
    for bundle in bundles:
        job_path = args.campaign / "jobs" / bundle["completed"]["job"]["job_id"]
        inputs.extend((job_path / "completed.json", job_path / "raw-predictions.jsonl"))
    backend = {name: sha256(ROOT / name) for name in manifest["config"]["backend_sha256"]}
    recorded_backend = manifest["config"]["backend_sha256"]
    changed_backend = [name for name, value in backend.items() if value != recorded_backend[name]]
    if set(changed_backend) - {"src/tracking.py", "src/webcam.py"}:
        raise ValueError(f"An unapproved backend changed since the measured after campaign: {changed_backend}")
    inputs.extend(ROOT / name for name in backend)
    fingerprints = {str(path.resolve()): sha256(path) for path in inputs}
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "recorded-after-fingerprints.json", {
        "after_manifest_sha256": sha256(manifest_path), "after_config_sha256": manifest["config_sha256"],
        "recorded_backend_sha256": recorded_backend, "current_backend_sha256": backend,
        "changed_backend_files": changed_backend, "preserved_pre_adaptation_sources": preserved_sources,
        "input_sha256_before_replay": fingerprints})
    import torch
    torch.set_num_threads(1)  # This is a lightweight tracker replay, not a neural benchmark.
    from src.detector import PPEDetector
    forward_calls = 0

    def forbidden_forward(*_args, **_kwargs):
        nonlocal forward_calls
        forward_calls += 1
        raise RuntimeError("Neural forwards are forbidden during recorded tracking replay.")

    reports, frame_rows = [], []
    with patch.object(torch.nn.Module, "_call_impl", new=forbidden_forward), patch.object(
            PPEDetector, "__init__", side_effect=RuntimeError("Checkpoint construction is forbidden during replay.")):
        for bundle in bundles:
            reports.append(replay_job(bundle, args.output, frame_rows))
    with (args.output / "frames.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(frame_rows[0]))
        writer.writeheader()
        writer.writerows(frame_rows)
    unchanged = all(sha256(path) == value for path, value in fingerprints.items())
    passed = all(report["passed"] for report in reports) and unchanged and forward_calls == 0
    proof = {"schema_version": 1, "status": "passed" if passed else "differences_found",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "fixed-resolution video tracking equivalence after webcam-only opt-in resolution adaptation; no video decode, checkpoint loading or new neural inference; not accuracy or an updated performance benchmark",
        "frames_replayed": sum(report["frames_replayed"] for report in reports),
        "track_observations_compared": sum(report["track_observations_compared"] for report in reports),
        "review_events_compared": sum(report["review_events_compared"] for report in reports),
        "neural_forward_calls": forward_calls, "neural_forward_guard_enabled": True,
        "detector_construction_guard_enabled": True, "checkpoint_loaded": False,
        "source_and_code_files_unchanged_during_replay": unchanged,
        "ignored_nondeterministic_fields": ["session_id", "UUID prefix of session_track_id/event_id", "elapsed_ms"],
        "additive_parameters_verified_separately": ADDITIVE_PARAMETERS,
        "model_weights_sha256": manifest["config"]["model"]["sha256"],
        "recorded_backend_sha256": recorded_backend, "current_backend_sha256": backend,
        "changed_backend_files": changed_backend, "preserved_pre_adaptation_sources": preserved_sources,
        "input_sha256_before_replay": fingerprints, "python": platform.python_version(),
        "packages": {name: version(name) for name in ("torch", "ultralytics", "lap", "numpy", "scipy")},
        "jobs": reports, "frames_csv_sha256": sha256(args.output / "frames.csv")}
    write_json(args.output / "proof.json", proof)
    print(f"{proof['status']}: {proof['frames_replayed']} frames; neural forwards={forward_calls}; {args.output}", flush=True)
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=ROOT / "outputs/final-validation-20261210/after")
    parser.add_argument("--archived-source", type=Path, default=ROOT / "outputs/final-validation-20261210/pre-adaptive-source")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.campaign, args.archived_source, args.output = args.campaign.resolve(), args.archived_source.resolve(), args.output.resolve()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
