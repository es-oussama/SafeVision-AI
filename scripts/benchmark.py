"""Reproducible warmed CPU benchmark. Synthetic input is explicitly labeled."""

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
from src.detector import PPEDetector
from src.model_registry import PROFILES
from src.pipeline import analyze_frame
from src.utils import ROOT, load_image


def distribution(values):
    return {"mean_ms": float(np.mean(values)), "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95)), "min_ms": float(np.min(values)),
            "max_ms": float(np.max(values))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--mode", choices=["legacy", *PROFILES], default="legacy",
                        help="Legacy default preserves the historical benchmark protocol; use benchmark_models.py for all modes.")
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "local_benchmark.json")
    args = parser.parse_args()
    if not 5 <= args.runs <= 1000:
        parser.error("--runs must be from 5 to 1000")
    if args.image:
        rgb = load_image(args.image.read_bytes())
        input_kind = "image_file_NOT_accuracy_evaluation"
    else:
        rgb = np.random.default_rng(42).integers(0, 256, (416, 416, 3), dtype=np.uint8)
        input_kind = "synthetic_seeded_noise_NOT_accuracy_evaluation"
    loaded = perf_counter()
    detector = (PPEDetector(threads=args.threads) if args.mode == "legacy"
                else PPEDetector(mode=args.mode, threads=args.threads))
    load_ms = (perf_counter() - loaded) * 1000
    first = analyze_frame(detector, rgb)
    for _ in range(3):
        analyze_frame(detector, rgb)
    results = [analyze_frame(detector, rgb) for _ in range(args.runs)]
    payload = {
        "measured_at": datetime.now(ZoneInfo("Africa/Casablanca")).isoformat(),
        "python": platform.python_version(), "os": platform.platform(), "cpu": cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False), "logical_cores": psutil.cpu_count(),
        "ram_gib": round(psutil.virtual_memory().total / 1024**3, 1),
        "device": "cpu", "torch": detector.metadata["torch"], "ultralytics": detector.metadata["ultralytics"],
        "threads": detector.threads, "model_sha256": detector.metadata["sha256"],
        "input_kind": input_kind, "input_dimensions": [rgb.shape[1], rgb.shape[0]],
        "input_file_name": args.image.name if args.image else None,
        "input_pixels_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
        "network_input": [detector.input_size, detector.input_size], "mode": args.mode,
        "model": detector.metadata, "confidence": .25, "nms_iou": .45,
        "warmup_runs": 4, "measured_runs": args.runs, "model_load_ms": load_ms,
        "first_analysis_ms": first.total_ms,
        "network_inference": distribution([a.inference.inference_ms for a in results]),
        "complete_detector": distribution([a.inference.detector_ms for a in results]),
        "analysis_including_association_and_annotation": distribution([a.total_ms for a in results]),
        "analysis_throughput_fps": 1000 / float(np.mean([a.total_ms for a in results])),
        "detections_per_run": [len(a.inference.detections) for a in results],
        "limitations": "Latency benchmark only, without annotated ground truth or PPE accuracy evaluation; "
                       "real scenes and videos can be slower. Excludes image decoding and report generation.",
        "colab_reference_cpu_ms_per_image": 86.09 if args.mode == "legacy" else None,
        "colab_reference_scope": "historical legacy checkpoint only; see archived CSV for V1/V2/V3",
        "colab_comparison": "Different CPU and input/protocol; not a controlled speedup comparison.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


def cpu_name():
    if sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor()


if __name__ == "__main__":
    main()
