"""Resumable 3-model × 5-confidence full-video CPU benchmark; no training.

Actual process_video exports are retained. Completed jobs are committed separately
and verified before resume. Counts describe repeated detections/observations, not
accuracy, physical unique objects, identities, or a ground-truth evaluation.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
from time import perf_counter, process_time
from uuid import uuid4
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EXPERIMENT_VERSION = "confidence_sweep_enforced_threads_v2"
MODES = ("fast", "balanced", "detailed")
CONFIDENCES = (.10, .15, .20, .25, .35)
BACKEND_FILES = ("src/detector.py", "src/model_registry.py", "src/pipeline.py", "src/schemas.py",
                 "src/compliance.py", "src/visualization.py", "src/video_processor.py", "src/reporting.py", "src/utils.py")
COUNT_FIELDS = {"person": "people", "hardhat": "hardhats", "safety_vest": "vests", "unassigned_equipment": "unassigned_equipment"}
BASE_COLUMNS = ["order", "job_id", "mode", "architecture", "input_size", "confidence", "nms_iou", "tracking", "every_n",
    "segment_id", "source_sha256", "model_sha256", "frames_written", "frames_analyzed", "wall_seconds", "processing_fps",
    "process_cpu_seconds", "actual_threads", "verified_frames", "verified_warmups", "timing_anomaly_present", "timing_anomaly_count", "timing_anomaly_threshold_ms",
    "source_fps", "source_fps_measured_from_pts", "output_fps_measured_from_pts", "source_video_seconds", "output_video_seconds",
    "duration_error_seconds", "source_audio_streams", "output_audio_streams", "warmup_seconds", "network_mean_ms", "network_max_ms",
    "network_p95_ms", "network_total_seconds", "network_capacity_fps", "detector_mean_ms", "detector_max_ms", "detector_total_seconds",
    "analysis_mean_ms", "analysis_max_ms", "analysis_total_seconds", "decode_seconds", "decode_throughput_fps", "source_probe_seconds",
    "intermediate_write_seconds", "final_encoding_seconds", "encoding_seconds_total", "output_validation_seconds", "publish_seconds",
    "nms_seconds", "association_seconds", "render_seconds", "unassigned_nonzero_frames", "frames_with_person", "frames_no_person",
    "compliant_person_observations", "review_person_observations", "completed_at"]
COLUMNS = BASE_COLUMNS + [f"{name}_{stat}" for name in COUNT_FIELDS for stat in ("observations", "mean_per_analyzed_frame", "max_per_analyzed_frame")]


def now():
    return datetime.now(ZoneInfo("Africa/Casablanca")).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".writing")
    with temporary.open("w", encoding="utf-8") as destination:
        json.dump(value, destination, ensure_ascii=False, indent=2, allow_nan=False)
        destination.write("\n")
        destination.flush()
        os.fsync(destination.fileno())
    os.replace(temporary, path)


def plan_jobs(modes=MODES, confidences=CONFIDENCES):
    """Nonmonotonic confidence blocks; model positions balanced to within one job."""
    priority = (.25, .10, .35, .15, .20)
    thresholds = [value for value in priority if value in confidences] + sorted(set(confidences) - set(priority))
    permutations = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0), (1, 0, 2))
    jobs = []
    for block, confidence in enumerate(thresholds):
        order = [MODES[index] for index in permutations[block % len(permutations)] if MODES[index] in modes]
        for mode in order:
            jobs.append({"order": len(jobs) + 1, "mode": mode, "confidence": confidence,
                         "job_id": f"{len(jobs) + 1:02d}-{mode}-conf-{confidence:.4f}".replace(".", "p")})
    return jobs


def _percentile(values, quantile):
    values = sorted(values)
    index = (len(values) - 1) * quantile
    low, high = math.floor(index), math.ceil(index)
    return values[low] + (values[high] - values[low]) * (index - low)


class RuntimeThreadVerifier:
    """Observe real PyTorch intra-op settings after every measured frame, not metadata."""

    def __init__(self, requested, getter):
        self.requested, self.getter = requested, getter
        self.warmups, self.frames = [], []

    def _check(self, actual):
        if actual != self.requested:
            raise RuntimeError(f"Runtime CPU thread verification failed: requested {self.requested}, actual torch.get_num_threads()={actual}")

    def warmup(self, index):
        actual = int(self.getter())
        self.warmups.append({"warmup_index": index, "actual_threads": actual})
        self._check(actual)

    def progress(self, done, expected, output_pixels, frame_record):
        actual = int(self.getter())
        self.frames.append({"frame_index": done - 1, "actual_threads": actual})
        self._check(actual)
        if done != len(self.frames) or frame_record["frame_index"] != done - 1:
            raise RuntimeError("Runtime thread proof requires one ordered callback per analyzed/written frame")

    def finalize(self, result, expected_warmups):
        if (len(self.frames) != result.frames_written or len(self.frames) != result.frames_analyzed
                or len(self.warmups) != expected_warmups):
            raise RuntimeError("Runtime thread verification does not cover every warm-up and analyzed frame")
        return self.snapshot()

    def snapshot(self):
        counts = sorted({item["actual_threads"] for item in self.warmups + self.frames})
        return {"requested_threads": self.requested, "observed_thread_counts": counts,
                "verified_frames": len(self.frames), "verified_warmups": len(self.warmups),
                "warmup_observations": self.warmups, "frame_observations": self.frames,
                "measurement": "torch.get_num_threads after each warm-up and each frame; not detector metadata"}


def power_snapshot():
    """Optional read-only scheme information; it does not identify every power overlay."""
    import psutil
    observed = {"scope": "active Windows power scheme, not every vendor/Windows performance overlay", "available": False}
    if os.name == "nt":
        try:
            result = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            observed.update(available=result.returncode == 0, raw_output=result.stdout.strip(), return_code=result.returncode)
            match = re.search(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", result.stdout)
            observed["scheme_guid"] = match.group(0).lower() if match else None
        except (OSError, subprocess.TimeoutExpired) as exc:
            observed["error"] = type(exc).__name__
    battery = psutil.sensors_battery()
    if battery is not None:
        observed["battery"] = {"power_plugged": battery.power_plugged, "percent": battery.percent}
    return observed


def timing_anomalies(result, threshold_ms=5000.):
    return [{"frame_index": frame["frame_index"], "timestamp_source_seconds": frame["timestamp_seconds"],
             "network_inference_ms_raw": frame["inference_ms"], "detector_ms_raw": frame["detector_ms"],
             "analysis_ms_raw": frame["total_ms"], "cause": "not_established", "excluded_from_raw_statistics": False}
            for frame in result.frame_records if frame["inference_ms"] > threshold_ms]


def summarize(result, job, config, segment_id, warmup_seconds, *, process_cpu_seconds=None, thread_verification=None, anomaly_ms=5000.):
    frames = result.frame_records
    timing, duration, media = result.timing_metrics, result.durations, result.media_info
    model = result.model_info
    runtime = thread_verification or {}
    anomalies = timing_anomalies(result, anomaly_ms)
    row = {"order": job["order"], "job_id": job["job_id"], "mode": job["mode"], "architecture": model["architecture"],
        "input_size": model["input_size"], "confidence": job["confidence"], "nms_iou": config["nms_iou"], "tracking": False,
        "every_n": 1, "segment_id": segment_id, "source_sha256": config["source"]["sha256"], "model_sha256": model["sha256"],
        "frames_written": result.frames_written, "frames_analyzed": result.frames_analyzed,
        "wall_seconds": result.elapsed_seconds, "processing_fps": result.processing_fps, "source_fps": result.source_fps,
        "process_cpu_seconds": process_cpu_seconds,
        "actual_threads": runtime.get("observed_thread_counts", [None])[0] if len(runtime.get("observed_thread_counts", [])) == 1 else None,
        "verified_frames": runtime.get("verified_frames"), "verified_warmups": runtime.get("verified_warmups"),
        "timing_anomaly_present": bool(anomalies), "timing_anomaly_count": len(anomalies), "timing_anomaly_threshold_ms": anomaly_ms,
        "source_fps_measured_from_pts": media.get("source_fps_measured_from_pts"),
        "output_fps_measured_from_pts": media.get("output_fps_measured_from_pts"),
        "source_video_seconds": duration["source_video_seconds"], "output_video_seconds": duration["output_video_seconds"],
        "duration_error_seconds": duration["duration_error_seconds"], "source_audio_streams": media["source_audio_streams"],
        "output_audio_streams": media["output_audio_streams"], "warmup_seconds": warmup_seconds,
        "network_mean_ms": statistics.mean(frame["inference_ms"] for frame in frames),
        "network_max_ms": max(frame["inference_ms"] for frame in frames),
        "network_p95_ms": _percentile([frame["inference_ms"] for frame in frames], .95),
        "network_total_seconds": timing["network_inference_total_ms"] / 1000,
        "network_capacity_fps": timing["network_inference_throughput_fps"],
        "detector_mean_ms": statistics.mean(frame["detector_ms"] for frame in frames),
        "detector_max_ms": max(frame["detector_ms"] for frame in frames), "detector_total_seconds": timing["detector_seconds_total"],
        "analysis_mean_ms": statistics.mean(frame["total_ms"] for frame in frames),
        "analysis_max_ms": max(frame["total_ms"] for frame in frames), "analysis_total_seconds": timing["analysis_seconds_total"],
        "decode_seconds": timing["opencv_decode_seconds"], "decode_throughput_fps": timing["opencv_decode_throughput_fps"],
        "source_probe_seconds": timing["source_probe_seconds"], "intermediate_write_seconds": timing["intermediate_write_seconds"],
        "final_encoding_seconds": timing["final_encoding_seconds"], "encoding_seconds_total": timing["encoding_seconds_total"],
        "output_validation_seconds": timing["output_validation_seconds"], "publish_seconds": timing["publish_seconds"],
        "nms_seconds": None, "association_seconds": timing.get("association_seconds_total"), "render_seconds": timing.get("render_seconds_total"),
        "unassigned_nonzero_frames": sum(frame["unassigned_equipment"] > 0 for frame in frames),
        "frames_with_person": sum(frame["people"] > 0 for frame in frames), "frames_no_person": sum(frame["people"] == 0 for frame in frames),
        "compliant_person_observations": sum(frame["detected_compliant"] for frame in frames),
        "review_person_observations": sum(frame["to_review"] for frame in frames), "completed_at": now()}
    for name, field in COUNT_FIELDS.items():
        counts = [frame[field] for frame in frames]
        row.update({f"{name}_observations": sum(counts), f"{name}_mean_per_analyzed_frame": statistics.mean(counts),
                    f"{name}_max_per_analyzed_frame": max(counts)})
    return row


def acquire_lock(output):
    import psutil
    path = output / ".benchmark.lock"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        try:
            process = psutil.Process(previous["pid"])
            alive = abs(process.create_time() - previous["process_created"]) < .01
        except psutil.NoSuchProcess:
            alive = False
        if alive:
            raise RuntimeError(f"This benchmark directory is already locked by process {previous['pid']}")
        path.unlink()  # Exact stale lease file; completed evidence is never removed.
    lease = {"pid": os.getpid(), "process_created": psutil.Process().create_time(), "token": uuid4().hex}
    with path.open("x", encoding="utf-8") as destination:
        json.dump(lease, destination)
    return path, lease


def completed_jobs(output, manifest, *, verify=True):
    completed = []
    for planned in manifest["jobs"]:
        path = output / "jobs" / planned["job_id"] / "completed.json"
        if not path.exists():
            continue
        job = json.loads(path.read_text(encoding="utf-8"))
        if job["config_sha256"] != manifest["config_sha256"] or job["job"] != planned or job["status"] != "completed":
            raise ValueError(f"Completed job configuration mismatch: {planned['job_id']}")
        if manifest["config"].get("runtime_thread_verification"):
            proof = job["thread_verification"]
            if (proof["observed_thread_counts"] != [manifest["config"]["threads"]]
                    or proof["verified_frames"] != job["video"]["frames_written"]
                    or proof["verified_frames"] != job["video"]["frames_analyzed"]
                    or proof["verified_warmups"] != manifest["config"]["warmup_runs_per_job"]
                    or len(proof["frame_observations"]) != proof["verified_frames"]
                    or len(proof["warmup_observations"]) != proof["verified_warmups"]
                    or [item["frame_index"] for item in proof["frame_observations"]] != list(range(proof["verified_frames"]))
                    or any(item["actual_threads"] != manifest["config"]["threads"] for item in proof["frame_observations"] + proof["warmup_observations"])):
                raise ValueError(f"Completed job lacks full runtime thread verification: {planned['job_id']}")
        if verify:
            for item in job["artifacts"].values():
                artifact = (output / item["path"]).resolve()
                artifact.relative_to(output.resolve())
                if artifact.stat().st_size != item["size_bytes"] or sha256(artifact) != item["sha256"]:
                    raise ValueError(f"Completed export changed: {artifact}")
        completed.append(job)
    return completed


def checkpoint(output, manifest, completed):
    temporary = output / "results.csv.writing"
    with temporary.open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(job["summary"] for job in completed)
        destination.flush()
        os.fsync(destination.fileno())
    os.replace(temporary, output / "results.csv")
    atomic_json(output / "progress.json", {"updated_at": now(), "completed": len(completed), "expected": len(manifest["jobs"]),
        "status": "completed" if len(completed) == len(manifest["jobs"]) else "partial",
        "config_sha256": manifest["config_sha256"], "completed_job_ids": [job["job"]["job_id"] for job in completed]})


def plot_comparisons(output):
    """Regenerate scientific plots from committed measurements only; no inference."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    jobs = completed_jobs(output, manifest, verify=False)
    if not jobs:
        return []
    rows = [job["summary"] for job in jobs]
    plots = output / "plots"
    plots.mkdir(exist_ok=True)
    colors = {"fast": "#2563EB", "balanced": "#0F766E", "detailed": "#B45309"}
    labels = {mode: f"{config['version']} / {mode.title()} / {config['input_size']} px"
              for mode, config in manifest["config"]["models"].items()}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    saved = []

    def curves(ax, field, title, unit):
        for mode in manifest["config"]["modes"]:
            selected = sorted((row for row in rows if row["mode"] == mode), key=lambda row: row["confidence"])
            ax.plot([row["confidence"] for row in selected], [row[field] for row in selected],
                    marker="o", linewidth=2, color=colors[mode], label=labels[mode])
        ax.set(title=title, xlabel="Seuil de confiance", ylabel=unit)
        ax.set_xticks(sorted(manifest["config"]["confidences"]))
        ax.grid(alpha=.2)
        ax.set_ylim(bottom=0)

    def save(figure, name):
        figure.suptitle(f"{manifest['config']['source']['file_name']} · {len(jobs)}/{len(manifest['jobs'])} jobs terminés · suivi désactivé", fontsize=13)
        figure.supxlabel("Mesures CPU locales · aucune vérité terrain : les comptes ne sont pas des scores de précision", fontsize=9)
        for extension in ("png", "svg"):
            destination = plots / f"{name}.{extension}"
            figure.savefig(destination, dpi=170, facecolor="white")
            saved.append(destination.relative_to(output).as_posix())
        plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    for ax, field, title, unit in zip(axes.flat,
        ("processing_fps", "network_mean_ms", "wall_seconds", "encoding_seconds_total"),
        ("Débit complet, encodage et validation inclus", "Passage réseau moyen", "Temps complet par vidéo", "Écriture intermédiaire + encodage final"),
        ("FPS", "ms", "s", "s")):
        curves(ax, field, title, unit)
    axes[0, 0].legend(fontsize=9)
    save(figure, "performance")
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    titles = {"person": "Personnes", "hardhat": "Casques", "safety_vest": "Gilets", "unassigned_equipment": "Équipements non associés"}
    for ax, (name, title) in zip(axes.flat, titles.items()):
        curves(ax, f"{name}_observations", title + " · observations cumulées", "Détections répétées sur les frames")
    axes[0, 0].legend(fontsize=9)
    save(figure, "cumulative_detections")
    figure, axes = plt.subplots(2, 4, figsize=(17, 8), layout="constrained")
    for column, (name, title) in enumerate(titles.items()):
        curves(axes[0, column], f"{name}_mean_per_analyzed_frame", title + " · moyenne", "Par frame analysée")
        curves(axes[1, column], f"{name}_max_per_analyzed_frame", title + " · maximum", "Par frame analysée")
        axes[1, column].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0, 0].legend(fontsize=8)
    save(figure, "per_frame_counts")
    figure, axes = plt.subplots(len(manifest["config"]["modes"]), 1, figsize=(13, 3.2 * len(manifest["config"]["modes"])),
                                squeeze=False, layout="constrained")
    for ax, mode in zip(axes.flat, manifest["config"]["modes"]):
        for job in sorted((job for job in jobs if job["job"]["mode"] == mode), key=lambda job: job["job"]["confidence"]):
            frames = job["video"]["frames"]
            ax.plot([frame["timestamp_seconds"] for frame in frames], [frame["unassigned_equipment"] for frame in frames],
                    label=f"Confiance {job['job']['confidence']:.2f}", linewidth=1.2, alpha=.85)
        ax.set(title=labels[mode], xlabel="Timestamp source (s)", ylabel="EPI non associés / frame")
        ax.grid(alpha=.2)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(ncol=5, fontsize=9)
    save(figure, "unassigned_timeline")
    atomic_json(plots / "manifest.json", {"generated_at": now(), "source": "committed completed.json measurements",
        "completed_jobs": len(jobs), "expected_jobs": len(manifest["jobs"]), "files": saved})
    return saved


def build_config(args):
    import psutil
    from scripts.benchmark import cpu_name
    from src.model_registry import PROFILES
    versions = {}
    for name in ("torch", "torchvision", "ultralytics", "opencv-python", "av", "numpy", "pandas", "imageio-ffmpeg", "scipy", "psutil"):
        versions[name] = metadata.version(name)
    models = {}
    for mode in args.modes:
        profile = PROFILES[mode]
        models[mode] = {"version": {"fast": "V1", "balanced": "V2", "detailed": "V3"}[mode],
            "checkpoint": profile.filename, "path": str(profile.path.resolve()), "architecture": profile.architecture,
            "input_size": profile.input_size, "size_bytes": profile.path.stat().st_size, "sha256": sha256(profile.path)}
    return {"experiment_version": EXPERIMENT_VERSION,
        "source": {"path": str(args.video.resolve()), "file_name": args.video.name,
        "size_bytes": args.video.stat().st_size, "sha256": sha256(args.video)},
        "models": models, "modes": args.modes, "confidences": sorted(args.confidences), "threads": args.threads,
        "nms_iou": args.iou, "every_n": 1, "tracking": False, "warmup_runs_per_job": args.warmup,
        "runtime_thread_verification": "torch.get_num_threads_after_every_warmup_and_frame",
        "anomaly_threshold_ms": args.anomaly_ms,
        "repetitions": 1, "language": "fr", "cpu": cpu_name(), "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(), "ram_bytes": psutil.virtual_memory().total,
        "os": platform.platform(), "python": platform.python_version(), "packages": versions,
        "backend_sha256": {name: sha256(ROOT / name) for name in BACKEND_FILES}}


def run(args):
    import cv2
    import psutil
    from src.detector import PPEDetector
    from src.pipeline import analyze_frame
    from src.video_processor import process_video
    output = args.output.resolve()
    if args.resume:
        if not (output / "manifest.json").is_file():
            raise ValueError("--resume requires an existing benchmark manifest")
    else:
        output.mkdir(parents=True, exist_ok=False)
    lock, lease = acquire_lock(output)
    segment_path = None
    try:
        config = build_config(args)
        if args.resume:
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            if (fingerprint(manifest["config"]) != manifest["config_sha256"]
                    or manifest["jobs"] != plan_jobs(args.modes, args.confidences)):
                raise ValueError("Resume rejected: the saved manifest or job order was changed")
            if config != manifest["config"]:
                differences = [key for key in config if config[key] != manifest["config"].get(key)]
                raise ValueError("Resume rejected: parameters, source, weights, backend or environment differ: " + ", ".join(differences))
        else:
            manifest = {"schema_version": 1, "created_at": now(), "config": config, "config_sha256": fingerprint(config),
                "jobs": plan_jobs(args.modes, args.confidences), "script_sha256_at_creation": sha256(__file__),
                "order_scope": "nonmonotonic threshold blocks and model positions balanced within one job; one repetition, no claim of eliminating thermal/order effects",
                "timing_scope": "process_video wall time includes source timestamp probing, OpenCV decoding, inference, association, rendering, encoding, validation and publication; excludes model construction, warm-up and report serialization",
                "process_cpu_scope": "time.process_time for the Python process and its native threads during process_video; excludes external FFmpeg child process CPU, model loading, warm-up and report serialization",
                "unavailable_timings": {"nms_seconds": "not separately exposed by the current production API"},
                "scope": "repeated detection observations and latency; NOT accuracy, true unique people/equipment or ground-truth evaluation"}
            atomic_json(output / "manifest.json", manifest)
        completed = completed_jobs(output, manifest)
        checkpoint(output, manifest, completed)
        done = {job["job"]["job_id"] for job in completed}
        pending = [job for job in manifest["jobs"] if job["job_id"] not in done]
        if not pending:
            print("All jobs already committed and export checksums verified; no inference performed.", flush=True)
            if not args.no_plots:
                plot_comparisons(output)
            return 0
        segment_id = datetime.now(ZoneInfo("Africa/Casablanca")).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8]
        (output / "segments").mkdir(exist_ok=True)
        segment_path = output / "segments" / f"{segment_id}.json"
        segment = {"segment_id": segment_id, "started_at": now(), "resumed": args.resume, "status": "running",
            "already_completed": len(completed), "job_ids": [], "model_loads": {}, "script_sha256": sha256(__file__),
            "cpu_percent_at_start": psutil.cpu_percent(interval=None), "available_ram_bytes": psutil.virtual_memory().available,
            "power_snapshot": power_snapshot()}
        atomic_json(segment_path, segment)
        capture = cv2.VideoCapture(str(args.video))
        try:
            ok, bgr = capture.read()
            if not ok:
                raise ValueError("Cannot decode the first source frame")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        finally:
            capture.release()
        detectors = {}
        for mode in args.modes:
            if any(job["mode"] == mode for job in pending):
                started = perf_counter()
                detector = PPEDetector(mode=mode, threads=args.threads)
                if (detector.metadata["sha256"] != config["models"][mode]["sha256"]
                        or detector.input_size != config["models"][mode]["input_size"]):
                    raise ValueError("Loaded checkpoint does not match the immutable benchmark configuration")
                detectors[mode] = detector
                segment["model_loads"][mode] = {"constructor_seconds": perf_counter() - started,
                    "checkpoint_load_ms": detector.metadata["load_ms"], "model": detector.metadata}
                atomic_json(segment_path, segment)
        for planned in pending:
            if sha256(args.video) != config["source"]["sha256"]:
                raise ValueError("Source video changed since benchmark configuration; no further job will run")
            directory = output / "jobs" / planned["job_id"]
            directory.mkdir(parents=True, exist_ok=True)
            attempt_number = 1 + len(list(directory.glob("attempt-*")))
            attempt = directory / f"attempt-{attempt_number:03d}"
            attempt.mkdir()
            print(f"[{planned['order']}/{len(manifest['jobs'])}] {planned['mode']} confidence={planned['confidence']:.2f} START", flush=True)
            started_at = now()
            detector = detectors[planned["mode"]]
            import torch
            verifier = RuntimeThreadVerifier(args.threads, torch.get_num_threads)
            try:
                warm_started = perf_counter()
                for index in range(args.warmup):
                    analyze_frame(detector, rgb, planned["confidence"], args.iou, "fr")
                    verifier.warmup(index + 1)
                warm_seconds = perf_counter() - warm_started
                cpu_started = process_time()
                result = process_video(detector, args.video, attempt / "annotated.mp4", confidence=planned["confidence"],
                    iou=args.iou, every_n=1, language="fr", tracking=False, progress=verifier.progress)
                cpu_seconds = process_time() - cpu_started
                thread_verification = verifier.finalize(result, args.warmup)
                (attempt / "frames.csv").write_bytes(result.csv_bytes())
                row = summarize(result, planned, config, segment_id, warm_seconds, process_cpu_seconds=cpu_seconds,
                                thread_verification=thread_verification, anomaly_ms=args.anomaly_ms)
                artifacts = {name: {"path": (attempt / name).relative_to(output).as_posix(),
                    "size_bytes": (attempt / name).stat().st_size, "sha256": sha256(attempt / name)}
                    for name in ("annotated.mp4", "frames.csv")}
                payload = {"schema_version": 1, "status": "completed", "config_sha256": manifest["config_sha256"],
                    "job": planned, "started_at": started_at, "completed_at": now(), "warmup_runs": args.warmup,
                    "warmup_seconds": warm_seconds, "process_cpu_seconds": cpu_seconds,
                    "thread_verification": thread_verification, "measurement_anomalies": timing_anomalies(result, args.anomaly_ms),
                    "raw_measurements_filtered": False, "summary": row, "artifacts": artifacts, "video": result.as_dict()}
                atomic_json(directory / "completed.json", payload)
                completed.append(payload)
                completed.sort(key=lambda job: job["job"]["order"])
                checkpoint(output, manifest, completed)
                segment["job_ids"].append(planned["job_id"])
                atomic_json(segment_path, segment)
                print(f"[{planned['order']}/{len(manifest['jobs'])}] DONE {result.processing_fps:.3f} FPS, {result.elapsed_seconds:.2f}s; checkpoint saved", flush=True)
            except BaseException as exc:
                atomic_json(attempt / "failure.json", {"job": planned, "failed_at": now(), "error_type": type(exc).__name__,
                    "error": str(exc), "thread_verification": verifier.snapshot()})
                raise
            if args.stop_after and len(segment["job_ids"]) >= args.stop_after:
                break
        segment.update(status="completed" if len(completed) == len(manifest["jobs"]) else "paused_at_job_boundary", ended_at=now())
        atomic_json(segment_path, segment)
        if not args.no_plots:
            plot_comparisons(output)
        print(f"Committed {len(completed)}/{len(manifest['jobs'])} jobs. Results: {output / 'results.csv'}", flush=True)
        return 0
    except BaseException as exc:
        if segment_path is not None:
            segment.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", ended_at=now(), error=str(exc))
            atomic_json(segment_path, segment)
        raise
    finally:
        if lock.exists() and json.loads(lock.read_text(encoding="utf-8")).get("token") == lease["token"]:
            lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=ROOT / "assets/demo/istockphoto-1165368204-640_adpp_is.mp4")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/video-confidence-2026-12-10-verified")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--confidences", nargs="+", type=float, default=list(CONFIDENCES))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--iou", type=float, default=.45)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--anomaly-ms", type=float, default=5000., help="Flag raw forward timings above this threshold; never remove them")
    parser.add_argument("--resume", action="store_true", help="Verify exact configuration/source/weights/backend/environment and skip checksum-verified completed jobs")
    parser.add_argument("--plots-only", action="store_true", help="Recreate PNG/SVG figures from committed jobs; no model loading or inference")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--stop-after", type=int, help="Stop cleanly after N newly completed jobs, then continue with --resume")
    args = parser.parse_args()
    if args.plots_only:
        print(json.dumps({"plots": plot_comparisons(args.output)}, indent=2))
        return 0
    if not args.video.is_file() or args.video.suffix.lower() != ".mp4":
        parser.error("--video must be an existing MP4")
    if (not 1 <= args.threads <= (os.cpu_count() or 1) or not 1 <= args.warmup <= 20
            or not 0 < args.iou <= 1 or not math.isfinite(args.anomaly_ms) or args.anomaly_ms <= 0
            or any(not math.isfinite(value) or not 0 < value <= 1 for value in args.confidences)):
        parser.error("Invalid threads, warm-up, IoU or confidence value")
    if len(set(args.modes)) != len(args.modes) or len(set(args.confidences)) != len(args.confidences):
        parser.error("Modes and confidence thresholds must be distinct")
    if args.stop_after is not None and args.stop_after < 1:
        parser.error("--stop-after must be positive")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
