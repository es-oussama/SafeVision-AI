"""Optional warmed tracking overhead comparison on samples from a real video.

Run alone, after tests/browser workloads stop. No generated imagery is selected
implicitly. Source pixels, inference and full tracked rendering are timed apart.
The real full-video campaign remains the main throughput measurement.
"""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
from zoneinfo import ZoneInfo

import cv2
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.benchmark import cpu_name, distribution
from src.detector import PPEDetector
from src.model_registry import PROFILES
from src.pipeline import analyze_frame
from src.tracking import SessionTracker, annotate_tracks
from src.utils import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Real local video; no download performed")
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--frame-step", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--modes", nargs="+", choices=list(PROFILES), default=list(PROFILES))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 2 <= args.frames <= 60 or not 1 <= args.frame_step <= 300 or not 2 <= args.rounds <= 10:
        parser.error("Use frames 2..60, frame-step 1..300, rounds 2..10")
    if not 1 <= args.warmup <= 20 or not 1 <= args.threads <= (psutil.cpu_count() or 1):
        parser.error("Invalid warmup/threads")
    if args.output.exists():
        parser.error("Choose a new output path; existing benchmark evidence is never overwritten")
    if not args.video.is_file():
        parser.error("A local real video is required")
    capture = cv2.VideoCapture(str(args.video))
    samples, sample_bytes = [], 0
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not capture.isOpened() or not 0 < fps <= 240:
            parser.error("Cannot decode a supported video FPS")
        index = 0
        while len(samples) < args.frames:
            ok, bgr = capture.read()
            if not ok:
                break
            if index % args.frame_step == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                sample_bytes += rgb.nbytes
                if sample_bytes > 128 * 1024**2:
                    parser.error("Decoded sample cache exceeds 128 MiB; use fewer/smaller frames")
                samples.append((index, rgb))
            index += 1
    finally:
        capture.release()
    if len(samples) < 2:
        parser.error("At least two sampled source frames are required")
    models = {}
    for mode in args.modes:
        print(f"Loading/warming {mode}", flush=True)
        detector = PPEDetector(mode=mode, threads=args.threads)
        for enabled in (False, True):
            for index in range(args.warmup):
                analyze_frame(detector, samples[index % len(samples)][1], tracking=enabled)
        measurements = {"off": [], "on": []}
        for round_index in range(args.rounds):
            states = (False, True) if round_index % 2 == 0 else (True, False)
            for enabled in states:
                tracker = SessionTracker() if enabled else None
                for source_index, rgb in samples:
                    started = perf_counter()
                    analysis = analyze_frame(detector, rgb, tracking=enabled)
                    tracker_ms, rendered_ms = 0., 0.
                    if tracker:
                        result = tracker.update(analysis, source_index / fps)
                        tracker_ms = result.elapsed_ms
                        rendered = perf_counter()
                        annotate_tracks(rgb, analysis, result)
                        rendered_ms = (perf_counter() - rendered) * 1000
                    wall_ms = (perf_counter() - started) * 1000
                    measurements["on" if enabled else "off"].append({
                        "round": round_index + 1, "source_frame": source_index,
                        "network_ms": analysis.inference.inference_ms,
                        "detector_ms": analysis.inference.detector_ms,
                        "analysis_ms": analysis.total_ms, "byte_track_ms": tracker_ms,
                        "tracked_annotation_ms": rendered_ms, "wall_analysis_ms": wall_ms,
                        "high_confidence_people": len(analysis.compliance.people)})
        results = {"model": detector.metadata, "measurements": measurements, "distributions": {}}
        for state, records in measurements.items():
            results["distributions"][state] = {
                field: distribution([record[field] for record in records])
                for field in ("network_ms", "detector_ms", "analysis_ms", "byte_track_ms",
                              "tracked_annotation_ms", "wall_analysis_ms")}
        on = results["distributions"]["on"]["wall_analysis_ms"]["mean_ms"]
        off = results["distributions"]["off"]["wall_analysis_ms"]["mean_ms"]
        results["paired_protocol_mean_overhead_ms"] = on - off
        results["paired_protocol_mean_overhead_percent"] = (on / off - 1) * 100
        models[mode] = results
    payload = {"schema_version": 1, "measurement_origin": "this_local_computer_NOT_Colab",
        "measured_at": datetime.now(ZoneInfo("Africa/Casablanca")).isoformat(),
        "cpu": cpu_name(), "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(), "ram_gib": psutil.virtual_memory().total / 1024**3,
        "os": platform.platform(), "python": platform.python_version(), "threads": args.threads,
        "source": {"file_name": args.video.name, "sha256": sha256_file(args.video),
                   "declared_kind": "user_selected_real_video_NOT_accuracy_evaluation",
                   "nominal_fps": fps,
                   "samples": [{"frame": i, "dimensions": [rgb.shape[1], rgb.shape[0]],
                                "pixels_sha256": hashlib.sha256(rgb.tobytes()).hexdigest()}
                               for i, rgb in samples]},
        "protocol": {"rounds": args.rounds, "warmup_passes_per_state_per_mode": args.warmup,
                     "on_off_order_alternates": True, "confidence": .25, "nms_iou": .45,
                     "tracking_candidate_confidence": .1, "decode_and_load_excluded": True,
                     "tracker_initialization_excluded": True},
        "models": models,
        "limitations": "Samples benchmark latency only, not full video FPS or identity accuracy. "
                       "Tracking mode changes the single detector pass to low-score candidates and adds ByteTrack plus a second ID render. "
                       "Sparse frames may fragment IDs. Source time uses nominal CFR FPS; complete-video validation is separate. "
                       "Concurrent workloads and thermal variation affect the difference of means."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({mode: {key: value for key, value in result.items() if "overhead" in key}
                      for mode, result in models.items()}, indent=2))
    print(f"Evidence: {args.output.resolve()}")


if __name__ == "__main__":
    main()
