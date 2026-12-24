"""Controlled local CPU comparison of all three supplied PPE checkpoints.

Identical decoded pixels, confidence, NMS, threads, warm-up and run counts.
Round order rotates to reduce systematic first/last-model bias. This measures
latency, not detection accuracy; ground-truth annotations are not available here.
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

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.benchmark import cpu_name, distribution
from src.detector import PPEDetector
from src.model_registry import PROFILES
from src.pipeline import analyze_frame
from src.utils import ROOT, load_image, sha256_file


def aggregate(records):
    total = [record["total_ms"] for record in records]
    return {
        "network_inference": distribution([record["inference_ms"] for record in records]),
        "complete_detector": distribution([record["detector_ms"] for record in records]),
        "analysis_including_association_and_annotation": distribution(total),
        "analysis_throughput_fps": 1000 / float(np.mean(total)),
        "measured_runs": len(records),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", nargs="+", type=Path,
                        default=[ROOT / "assets/demo/bus.jpg", ROOT / "assets/v3/inspection.png",
                                 ROOT / "assets/v3/monitoring.png"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=4, help="Warm-up runs per model and per input image")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--runs", type=int, default=5, help="Measured runs per image, per model, per round")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/local_models_benchmark.json")
    args = parser.parse_args()
    if not 1 <= args.threads <= (psutil.cpu_count() or 1):
        parser.error("--threads must be positive and at most the logical CPU count")
    if not 1 <= args.warmup <= 100 or not 2 <= args.rounds <= 20 or not 2 <= args.runs <= 100:
        parser.error("Use --warmup 1..100, --rounds 2..20 and --runs 2..100")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}. Choose a new output path to preserve previous evidence.")
    if len({path.resolve() for path in args.images}) != len(args.images):
        parser.error("Each input image must be distinct")
    images = []
    for index, path in enumerate(args.images):
        rgb = load_image(path.read_bytes())
        images.append((f"image_{index + 1}", rgb, {
            "id": f"image_{index + 1}", "file_name": path.name,
            "file_sha256": sha256_file(path), "pixels_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "dimensions": [rgb.shape[1], rgb.shape[0]],
            "kind": "AI_generated_illustration" if path.parent.resolve() == (ROOT / "assets/v3").resolve()
                    else "local_image_NOT_accuracy_evaluation",
        }))
    modes = list(PROFILES)
    detectors, loading, first_analysis = {}, {}, {}
    for mode in modes:
        started = perf_counter()
        detectors[mode] = PPEDetector(mode=mode, threads=args.threads)
        loading[mode] = (perf_counter() - started) * 1000
    for mode in modes:
        print(f"Warming {mode} ({detectors[mode].input_size} px)...", flush=True)
        first_analysis[mode] = analyze_frame(detectors[mode], images[0][1]).total_ms
        for _, rgb, _ in images:
            for _ in range(args.warmup):
                analyze_frame(detectors[mode], rgb)
    measured = {mode: [] for mode in modes}
    orders = []
    for round_index in range(args.rounds):
        order = modes[round_index % len(modes):] + modes[:round_index % len(modes)]
        orders.append(order)
        for mode in order:
            print(f"Round {round_index + 1}/{args.rounds}: {mode}", flush=True)
            for image_id, rgb, _ in images:
                for run_index in range(args.runs):
                    result = analyze_frame(detectors[mode], rgb)
                    measured[mode].append({"round": round_index + 1, "image_id": image_id,
                                           "run": run_index + 1, "inference_ms": result.inference.inference_ms,
                                           "detector_ms": result.inference.detector_ms,
                                           "total_ms": result.total_ms,
                                           "detections": len(result.inference.detections)})
    payload = {
        "schema_version": 1,
        "measured_at": datetime.now(ZoneInfo("Africa/Casablanca")).isoformat(),
        "measurement_origin": "this_local_computer_NOT_Colab",
        "python": platform.python_version(), "os": platform.platform(), "cpu": cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False), "logical_cores": psutil.cpu_count(),
        "ram_gib": round(psutil.virtual_memory().total / 1024**3, 1), "device": "cpu",
        "threads": args.threads, "confidence": .25, "nms_iou": .45,
        "warmup_runs_per_model_per_input": args.warmup,
        "additional_first_run_per_model_excluded": True,
        "rounds": args.rounds, "runs_per_input_per_round": args.runs,
        "round_orders": orders, "inputs": [image[2] for image in images],
        "timing_scope": {
            "network_inference": "Ultralytics measured forward pass only",
            "complete_detector": "locked predictor, preprocessing, forward, NMS and conversion",
            "analysis_including_association_and_annotation": "detector, spatial PPE association and annotation",
            "excluded": "file decoding, model loading, warm-up, Streamlit rendering, report exports and video encoding",
        },
        "models": {},
        "limitations": "Latency comparison only. Generated illustrations are not ground-truth accuracy evidence. "
                       "Colab timings use different hardware/protocol and are not local measurements. "
                       "Other processes, thermals and thread scheduling affect repeatability; live/video FPS also includes capture/encoding.",
    }
    for mode in modes:
        records = measured[mode]
        payload["models"][mode] = {
            "model": detectors[mode].metadata,
            "network_input": [detectors[mode].input_size, detectors[mode].input_size],
            "model_load_ms": loading[mode], "first_analysis_ms": first_analysis[mode],
            **aggregate(records),
            "per_input": {image_id: aggregate([r for r in records if r["image_id"] == image_id])
                          for image_id, _, _ in images},
            "runs": records,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps({mode: {"network_ms": payload["models"][mode]["network_inference"]["mean_ms"],
                             "analysis_ms": payload["models"][mode]["analysis_including_association_and_annotation"]["mean_ms"],
                             "analysis_fps": payload["models"][mode]["analysis_throughput_fps"]}
                      for mode in modes}, indent=2))
    print(f"Evidence: {args.output.resolve()}")


if __name__ == "__main__":
    main()
