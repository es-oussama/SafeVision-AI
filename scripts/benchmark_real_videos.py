"""Measure real-video processing/tracking; this is not an accuracy/MOTA evaluation.

Models load once and remain cached in this process. Each video gets a separate
tracker. Repetitions rotate model order and use identical source pixels, threads,
thresholds, warm-up and sampling. All actual JSON/CSV/MP4 exports are retained.
"""

from argparse import ArgumentParser
from datetime import datetime
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
from zoneinfo import ZoneInfo

import cv2
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.benchmark import cpu_name
from src.detector import PPEDetector
from src.model_registry import PROFILES
from src.pipeline import analyze_frame
from src.tracking import SessionTracker
from src.utils import sha256_file
from src.video_processor import process_video


def _first_frame(path):
    capture = cv2.VideoCapture(str(path))
    try:
        success, frame = capture.read()
        if not success:
            raise ValueError(f"Cannot decode the first frame: {path.name}")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()


def _write_json(path, payload):
    with path.open("x", encoding="utf-8") as output:
        json.dump(payload, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--videos", nargs="+", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=list(PROFILES), default=list(PROFILES))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--every-n", type=int, default=1)
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--iou", type=float, default=.45)
    parser.add_argument("--warmup", type=int, default=2, help="Excluded warm-up passes per model and input video's first frame")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--baseline-fast-no-tracking", action="store_true", help="Also process each source with Fast and tracking disabled")
    parser.add_argument("--output", type=Path, required=True, help="New directory for actual MP4/CSV/JSON exports and summary.json")
    parser.add_argument("--summary", type=Path, help="Optional second summary JSON path, e.g. docs/streaming_benchmark.json")
    args = parser.parse_args()
    if not 1 <= args.threads <= (psutil.cpu_count() or 1) or not 1 <= args.every_n <= 30:
        parser.error("Invalid thread count or frame interval")
    if not 1 <= args.warmup <= 20 or not 1 <= args.repeats <= 10:
        parser.error("Use --warmup 1..20 and --repeats 1..10")
    if not 0 < args.confidence <= 1 or not 0 < args.iou <= 1:
        parser.error("Confidence and IoU must be in (0, 1]")
    if len(set(args.modes)) != len(args.modes) or len({path.resolve() for path in args.videos}) != len(args.videos):
        parser.error("Modes and source paths must be distinct")
    if args.output.exists() or (args.summary and args.summary.exists()):
        parser.error("Output directory or summary already exists; choose new paths to preserve previous evidence")
    for path in args.videos:
        if not path.is_file() or path.suffix.lower() != ".mp4":
            parser.error(f"An existing MP4 source is required: {path}")
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [{"id": f"video_{index + 1}", "path": str(path.resolve()), "file_name": path.name,
                "sha256": sha256_file(path), "size_bytes": path.stat().st_size}
               for index, path in enumerate(args.videos)]
    modes = list(args.modes)
    load_modes = list(dict.fromkeys(modes + (["fast"] if args.baseline_fast_no_tracking else [])))
    detectors, load_times, warmups = {}, {}, []
    for mode in load_modes:
        started = perf_counter()
        detectors[mode] = PPEDetector(mode=mode, threads=args.threads)
        load_times[mode] = {"constructor_seconds": perf_counter() - started,
                            "checkpoint_load_ms": detectors[mode].metadata["load_ms"]}
        print(f"Loaded {mode}: {detectors[mode].path.name}, {detectors[mode].input_size}px", flush=True)
    started = perf_counter()
    SessionTracker(confidence=args.confidence)  # Import/initialize ByteTrack before any measured job.
    tracker_backend_warmup_seconds = perf_counter() - started
    for mode, detector in detectors.items():
        for path, source in zip(args.videos, sources):
            rgb = _first_frame(path)
            started = perf_counter()
            for _ in range(args.warmup):
                analyze_frame(detector, rgb, args.confidence, args.iou, tracking=True)
            warmups.append({"mode": mode, "source_id": source["id"], "runs": args.warmup,
                            "elapsed_seconds": perf_counter() - started})
    jobs, orders = [], []
    for repetition in range(args.repeats):
        order = modes[repetition % len(modes):] + modes[:repetition % len(modes)]
        orders.append(order)
        configurations = [(mode, True) for mode in order]
        if args.baseline_fast_no_tracking:
            configurations.append(("fast", False))
        for mode, tracking in configurations:
            for path, source in zip(args.videos, sources):
                identifier = f"{source['id']}-{mode}-tracking-{str(tracking).lower()}-repeat-{repetition + 1}"
                folder = args.output / identifier
                folder.mkdir()
                print(f"Processing {identifier}: {path.name}", flush=True)
                try:
                    result = process_video(detectors[mode], path, folder / "annotated.mp4", confidence=args.confidence,
                        iou=args.iou, every_n=args.every_n, language="fr", tracking=tracking)
                    (folder / "analysis.csv").write_bytes(result.csv_bytes())
                    (folder / "analysis.json").write_bytes(result.json_bytes())
                    jobs.append({"id": identifier, "status": "passed", "source_id": source["id"], "mode": mode,
                        "tracking_enabled": tracking, "repetition": repetition + 1,
                        "model": result.model_info, "parameters": result.parameters,
                        "frames_written": result.frames_written, "frames_analyzed": result.frames_analyzed,
                        "wall_seconds": result.elapsed_seconds, "processing_fps": result.processing_fps,
                        "analyzed_frames_per_second": result.analyzed_fps, "media": result.media_info,
                        "durations": result.durations, "timing_metrics": result.timing_metrics,
                        "detection_totals": result.detection_totals, "tracking": result.tracking_info,
                        "exports": {name: str((folder / name).resolve()) for name in ("annotated.mp4", "analysis.csv", "analysis.json")}})
                    print(f"Completed: {result.frames_written} frames, {result.processing_fps:.2f} wall FPS", flush=True)
                except Exception as exc:
                    jobs.append({"id": identifier, "status": "failed", "source_id": source["id"], "mode": mode,
                        "tracking_enabled": tracking, "repetition": repetition + 1, "error": str(exc)})
                    print(f"FAILED {identifier}: {exc}", flush=True)
    payload = {"schema_version": 1, "measured_at": datetime.now(ZoneInfo("Africa/Casablanca")).isoformat(),
        "measurement_origin": "this_local_computer_NOT_Colab", "scope": "real_video_function_and_latency_NOT_accuracy_MOTA_or_true_unique_worker_evaluation",
        "cpu": cpu_name(), "threads": args.threads, "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(), "ram_gib": round(psutil.virtual_memory().total / 1024**3, 1),
        "os": platform.platform(), "python": platform.python_version(), "confidence": args.confidence,
        "nms_iou": args.iou, "every_n": args.every_n, "warmup_runs_per_model_per_source": args.warmup,
        "model_loading_excluded_from_processing_fps": True, "models_loaded_once_and_reused": True,
        "model_load_times": load_times, "tracker_backend_warmup_seconds": tracker_backend_warmup_seconds,
        "warmups": warmups, "repetitions": args.repeats, "mode_orders": orders, "sources": sources, "jobs": jobs,
        "limitations": "No ground-truth identities, object labels or review-event labels were supplied. Observed track IDs are fragments, not verified unique people. Repeated detections and distinct observed tracks are different counts. Tracking also changes the candidate confidence pool; tracking-on/off differences are an end-to-end pipeline comparison, not isolated ByteTrack CPU cost. Loading/warm-up is separate; actual processing FPS includes decoding, probing, annotation, encoding, output validation and publication. Video codecs and media timestamps are validated locally."}
    _write_json(args.output / "summary.json", payload)
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        _write_json(args.summary, payload)
    print(f"Summary: {(args.output / 'summary.json').resolve()}")
    return 1 if any(job["status"] != "passed" for job in jobs) else 0


if __name__ == "__main__":
    raise SystemExit(main())
