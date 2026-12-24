"""Controlled local 1/2/4-thread benchmark on exact decoded real video frames.

Run alone after the reference video/diagnostic campaigns. Defaults produce 108
measured analyses and 18 excluded warmup analyses. ByteTrack is always disabled.
Checkpoint loading, decoding, JSON/CSV/plot generation are outside timed calls.
Prediction differences against 4 threads measure stability, never accuracy.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gc
from importlib.metadata import PackageNotFoundError, version
import math
import os
from pathlib import Path
import platform
from statistics import fmean, median
import sys
from time import perf_counter
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diagnose_video_frames import array_info, extract_frames, file_sha256, write_json


def distribution(values):
    """Milliseconds, P95 by linear interpolation, not a confidence interval."""
    ordered = sorted(float(value) for value in values)
    if not ordered or any(not math.isfinite(value) or value < 0 for value in ordered):
        raise ValueError("A distribution requires finite nonnegative observations.")
    position = (len(ordered) - 1) * .95
    low, high = math.floor(position), math.ceil(position)
    return {"count": len(ordered), "mean_ms": fmean(ordered), "median_ms": median(ordered),
            "p95_ms": ordered[low] + (ordered[high] - ordered[low]) * (position - low),
            "min_ms": ordered[0], "max_ms": ordered[-1]}


def class_counts(detections):
    return {str(class_id): sum(item["class_id"] == class_id for item in detections) for class_id in (0, 1, 2)}


def box_iou(first, second):
    intersection = max(0., min(first[2], second[2]) - max(first[0], second[0])) * max(
        0., min(first[3], second[3]) - max(first[1], second[1]))
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (first_area + second_area - intersection) if intersection else 0.


def compare_predictions(candidate, baseline, bbox_tolerance=1e-3, score_tolerance=1e-5):
    """Match same-class detections geometrically; IDs/order are not identities.

    Hungarian matching minimizes sum of maximum coordinate deviations by class.
    Very distant pairs (IoU < .5 and boxes farther than the tolerance) are reported
    as unmatched, not used to invent a confidence delta for different objects.
    This is prediction-to-prediction stability, with no ground-truth labels.
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    matches, matched_candidate, matched_baseline = [], set(), set()
    for class_id in (0, 1, 2):
        left = [(index, item) for index, item in enumerate(candidate) if item["class_id"] == class_id]
        right = [(index, item) for index, item in enumerate(baseline) if item["class_id"] == class_id]
        if not left or not right:
            continue
        costs = np.array([[max(abs(a - b) for a, b in zip(first["bbox"], second["bbox"]))
                           for _, second in right] for _, first in left])
        rows, columns = linear_sum_assignment(costs)
        for row, column in zip(rows, columns):
            first_index, first = left[int(row)]
            second_index, second = right[int(column)]
            deltas = [abs(a - b) for a, b in zip(first["bbox"], second["bbox"])]
            overlap = box_iou(first["bbox"], second["bbox"])
            if overlap < .5 and max(deltas) > bbox_tolerance:
                continue
            matched_candidate.add(first_index)
            matched_baseline.add(second_index)
            matches.append({"class_id": class_id, "candidate_id": first["id"], "baseline_id": second["id"],
                "candidate_bbox": first["bbox"], "baseline_bbox": second["bbox"],
                "coordinate_absolute_deltas_px": deltas, "max_bbox_absolute_delta_px": max(deltas),
                "candidate_confidence": first["confidence"], "baseline_confidence": second["confidence"],
                "confidence_absolute_delta": abs(first["confidence"] - second["confidence"]), "box_iou": overlap})
    missing = [item for index, item in enumerate(baseline) if index not in matched_baseline]
    added = [item for index, item in enumerate(candidate) if index not in matched_candidate]
    max_bbox = max((item["max_bbox_absolute_delta_px"] for item in matches), default=0.)
    max_score = max((item["confidence_absolute_delta"] for item in matches), default=0.)
    counts_equal = class_counts(candidate) == class_counts(baseline)
    boxes_equal = not missing and not added and max_bbox <= bbox_tolerance
    scores_equal = not missing and not added and max_score <= score_tolerance
    return {"candidate_counts": class_counts(candidate), "baseline_counts": class_counts(baseline),
        "class_counts_equal": counts_equal, "boxes_equivalent_within_tolerance": boxes_equal,
        "scores_equivalent_within_tolerance": scores_equal,
        "detections_equivalent_within_tolerances": counts_equal and boxes_equal and scores_equal,
        "bbox_absolute_tolerance_px": bbox_tolerance, "score_absolute_tolerance": score_tolerance,
        "max_bbox_absolute_delta_px_for_matched_pairs": max_bbox,
        "max_confidence_absolute_delta_for_matched_pairs": max_score,
        "matched_pairs": matches, "unmatched_baseline": missing, "unmatched_candidate": added,
        "scope": "same-frame prediction stability, not ground-truth precision/recall"}


def prediction_records(analysis):
    return [{"id": item.id, "class_id": item.class_id, "confidence": item.confidence,
             "bbox": list(item.bbox)} for item in analysis.inference.detections]


def aggregate_runs(records):
    aggregates = {name: distribution([record[field] for record in records]) for name, field in (
        ("network", "network_ms"), ("detector", "detector_ms"), ("analysis", "analysis_ms"),
        ("pipeline_reported", "pipeline_reported_total_ms"))}
    aggregates["analysis_reciprocal_mean_fps_not_full_video_fps"] = 1000 / aggregates["analysis"]["mean_ms"]
    return aggregates


def export_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_tables(output, payload):
    summary, runs, differences = [], [], []
    for config in payload["configurations"]:
        summary.append({"mode": config["mode"], "threads": config["threads"],
            "measured_runs": config["aggregates"]["analysis"]["count"],
            **{f"{stage}_{statistic}": config["aggregates"][stage][statistic]
               for stage in ("network", "detector", "analysis")
               for statistic in ("mean_ms", "median_ms", "p95_ms")},
            "prediction_cases_different_from_4_threads": config["stability_vs_4_threads"]["different_cases"],
            "max_bbox_delta_px_matched": config["stability_vs_4_threads"]["max_bbox_delta_px_matched"],
            "max_confidence_delta_matched": config["stability_vs_4_threads"]["max_confidence_delta_matched"]})
        for record in config["runs"]:
            runs.append({key: value for key, value in record.items() if key not in {"detections", "counts"}} |
                        {"people": record["counts"]["1"], "hardhats": record["counts"]["0"], "vests": record["counts"]["2"]})
        for case in config["prediction_comparisons_vs_4_threads"]:
            differences.append({"mode": config["mode"], "threads": config["threads"],
                "reference_threads": 4, "round": case["round"], "frame_index": case["frame_index"],
                "class_counts_equal": case["class_counts_equal"],
                "boxes_equivalent_within_0_001px": case["boxes_equivalent_within_tolerance"],
                "scores_equivalent_within_0_00001": case["scores_equivalent_within_tolerance"],
                "detections_equivalent": case["detections_equivalent_within_tolerances"],
                "max_bbox_delta_px_matched": case["max_bbox_absolute_delta_px_for_matched_pairs"],
                "max_confidence_delta_matched": case["max_confidence_absolute_delta_for_matched_pairs"],
                "unmatched_reference": len(case["unmatched_baseline"]), "unmatched_candidate": len(case["unmatched_candidate"])})
    export_csv(output / "summary.csv", summary)
    export_csv(output / "measurements.csv", runs)
    export_csv(output / "prediction_comparisons.csv", differences)


def export_plot(output, payload):
    # Import only after every measured call. Font initialization cannot affect the campaign.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    modes = payload["protocol"]["modes"]
    fig, axes = plt.subplots(1, len(modes), figsize=(max(4.1, len(modes) * 3.6), 4.1),
                             squeeze=False, layout="constrained")
    colors = {1: "#64748b", 2: "#0f766e", 4: "#2563eb"}
    for axis, mode in zip(axes[0], modes):
        configs = sorted((config for config in payload["configurations"] if config["mode"] == mode),
                         key=lambda config: config["threads"])
        positions = list(range(len(configs)))
        means = [config["aggregates"]["analysis"]["mean_ms"] for config in configs]
        bars = axis.bar(positions, means, color=[colors[config["threads"]] for config in configs], width=.58, label="Mean")
        axis.scatter(positions, [config["aggregates"]["analysis"]["median_ms"] for config in configs],
                     marker="_", s=140, color="#0f172a", label="Median", zorder=3)
        axis.scatter(positions, [config["aggregates"]["analysis"]["p95_ms"] for config in configs],
                     marker="D", s=28, color="#b45309", label="P95", zorder=3)
        axis.bar_label(bars, fmt="%.1f", padding=4, fontsize=8)
        axis.set(title=mode.capitalize(), xticks=positions,
                 xticklabels=[str(config["threads"]) for config in configs],
                 xlabel="PyTorch CPU threads", ylabel="Complete analysis (ms)", ylim=(0, None))
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.18)
        axis.set_axisbelow(True)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("SafeVision AI · real-frame CPU thread comparison", fontsize=13)
    fig.supxlabel(f"{payload['protocol']['frames']} real source frames × {payload['protocol']['rounds']} rounds per configuration · "
                  f"confidence {payload['protocol']['confidence']:.2f} · IoU {payload['protocol']['nms_iou']:.2f} · tracking off\n"
                  "Decoding, model loading, warmup and exports excluded; P95 is an observed percentile, not a confidence interval.", fontsize=8)
    for extension in ("png", "svg"):
        fig.savefig(output / f"cpu_threads.{extension}", dpi=170, facecolor="white")
    plt.close(fig)


def attach_comparisons(payload):
    references = {(record["mode"], record["round"], record["frame_index"]): record
                  for config in payload["configurations"] if config["threads"] == 4 for record in config["runs"]}
    for config in payload["configurations"]:
        cases = []
        for record in config["runs"]:
            baseline = references[(record["mode"], record["round"], record["frame_index"])]
            cases.append({"round": record["round"], "frame_index": record["frame_index"],
                **compare_predictions(record["detections"], baseline["detections"])})
        config["prediction_comparisons_vs_4_threads"] = cases
        config["stability_vs_4_threads"] = {"reference_configuration": config["threads"] == 4,
            "cases": len(cases), "different_cases": sum(not case["detections_equivalent_within_tolerances"] for case in cases),
            "different_class_count_cases": sum(not case["class_counts_equal"] for case in cases),
            "different_box_cases": sum(not case["boxes_equivalent_within_tolerance"] for case in cases),
            "different_score_cases": sum(not case["scores_equivalent_within_tolerance"] for case in cases),
            "max_bbox_delta_px_matched": max(case["max_bbox_absolute_delta_px_for_matched_pairs"] for case in cases),
            "max_confidence_delta_matched": max(case["max_confidence_absolute_delta_for_matched_pairs"] for case in cases)}
    # Reference-to-itself comparisons above are intentionally zero. Separately
    # expose any 4-thread variation across repeated rounds on identical pixels.
    payload["four_thread_repeat_stability"] = [{"mode": mode, "round": round_index,
        "frame_index": frame_index, **compare_predictions(record["detections"], references[(mode, 1, frame_index)]["detections"])}
        for (mode, round_index, frame_index), record in references.items() if round_index != 1]


def run_benchmark(args, output, payload):
    import cv2
    import torch
    from src.detector import PPEDetector
    from src.pipeline import analyze_frame
    extracted, probe = extract_frames(args.video, args.frames, output)
    samples = [(info["frame_index_zero_based"], rgb, info) for _, rgb, _, info in extracted]
    del extracted
    for _, rgb, _ in samples:
        rgb.setflags(write=False)
    payload["source_probe"] = probe
    payload["source_frames"] = [info for _, _, info in samples]
    expected_checkpoints = {}
    for mode_index, mode in enumerate(args.modes):
        order = args.threads[mode_index % len(args.threads):] + args.threads[:mode_index % len(args.threads)]
        payload["protocol"]["configuration_order"].append({"mode": mode, "threads": order})
        for threads in order:
            print(f"{mode}: {threads} CPU threads, {args.warmup} excluded warmups then {args.rounds} rounds", flush=True)
            loaded = perf_counter()
            detector = PPEDetector(mode=mode, threads=threads)
            load_wall_ms = (perf_counter() - loaded) * 1000
            if detector.threads != threads or torch.get_num_threads() != threads:
                raise RuntimeError("Actual PyTorch thread count does not match this configuration.")
            opencv_threads = cv2.getNumThreads()
            if payload["protocol"].setdefault("opencv_threads_during_measurement", opencv_threads) != opencv_threads:
                raise RuntimeError("OpenCV thread configuration changed across measured configurations.")
            if expected_checkpoints.setdefault(mode, detector.metadata["sha256"]) != detector.metadata["sha256"]:
                raise RuntimeError("Checkpoint identity changed across thread configurations.")
            if detector.metadata.get("thread_budget_enforced") is not True:
                raise RuntimeError("The detector must enforce its budget after lazy backend setup.")
            warmups = []
            for index in range(args.warmup):
                frame_index, rgb, _ = samples[0 if index % 2 == 0 else -1]
                before = perf_counter()
                warmed = analyze_frame(detector, rgb, args.confidence, args.iou, args.language, tracking=False)
                warmups.append({"frame_index": frame_index, "analysis_wall_ms": (perf_counter() - before) * 1000,
                                "actual_torch_intraop_threads": torch.get_num_threads()})
                if warmed.tracking_detections is not None or torch.get_num_threads() != threads:
                    raise RuntimeError("Tracking/thread configuration was not respected during warmup.")
            records = []
            for round_index in range(args.rounds):
                round_samples = samples if round_index % 2 == 0 else list(reversed(samples))
                for frame_index, rgb, _ in round_samples:
                    before = perf_counter()
                    analysis = analyze_frame(detector, rgb, args.confidence, args.iou, args.language, tracking=False)
                    wall_ms = (perf_counter() - before) * 1000
                    # Serialization/counting/comparison occur AFTER the wall timer.
                    if analysis.tracking_detections is not None or torch.get_num_threads() != threads:
                        raise RuntimeError("Tracking/thread configuration changed during a measured call.")
                    predictions = prediction_records(analysis)
                    records.append({"mode": mode, "threads": threads, "round": round_index + 1,
                        "frame_index": frame_index, "network_ms": analysis.inference.inference_ms,
                        "detector_ms": analysis.inference.detector_ms, "analysis_ms": wall_ms,
                        "actual_torch_intraop_threads": torch.get_num_threads(),
                        "pipeline_reported_total_ms": analysis.total_ms,
                        "counts": class_counts(predictions), "detections": predictions})
            if any(array_info(rgb) != info["rgb_pixels"] for _, rgb, info in samples):
                raise RuntimeError("Cached source pixels changed during the campaign.")
            if file_sha256(detector.path) != detector.metadata["sha256"]:
                raise RuntimeError("Checkpoint file changed during the campaign.")
            payload["configurations"].append({"mode": mode, "threads": threads, "model": dict(detector.metadata),
                "actual_torch_intraop_threads": torch.get_num_threads(),
                "actual_torch_interop_threads": torch.get_num_interop_threads(),
                "actual_opencv_threads": opencv_threads,
                "model_load_wall_ms_excluded": load_wall_ms, "warmup_analyses_excluded": warmups,
                "thread_budget_enforced_by_detector": detector.metadata["thread_budget_enforced"],
                "aggregates": aggregate_runs(records), "runs": records,
                "cached_source_rgb_unchanged": True, "checkpoint_sha256_unchanged": True})
            write_json(output / "benchmark.json", payload)
            del detector, analysis, warmed
            gc.collect()  # Between configurations, never included in measured calls.
    attach_comparisons(payload)
    payload["total_measured_analyses"] = sum(len(config["runs"]) for config in payload["configurations"])
    payload["total_excluded_warmup_analyses"] = sum(len(config["warmup_analyses_excluded"]) for config in payload["configurations"])
    payload["tracking_module_imported"] = "src.tracking" in sys.modules


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for JSON/CSV/PNG/SVG evidence")
    parser.add_argument("--frames", nargs="+", type=int, default=[0, 50, 100, 150, 200, 291])
    parser.add_argument("--modes", nargs="+", choices=["fast", "balanced", "detailed"], default=["fast", "balanced", "detailed"])
    parser.add_argument("--threads", nargs="+", type=int, choices=[1, 2, 4], default=[1, 2, 4])
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=2, help="Excluded complete analyses per mode/thread configuration")
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--iou", type=float, default=.45)
    parser.add_argument("--language", choices=["fr", "en"], default="fr")
    args = parser.parse_args(argv)
    args.video, args.output = args.video.resolve(), args.output.resolve()
    if not args.video.is_file() or args.video.suffix.lower() != ".mp4" or args.output.exists():
        parser.error("Use an existing local MP4 and a new output directory.")
    if not 1 <= len(args.frames) <= 30 or any(index < 0 for index in args.frames):
        parser.error("Select 1..30 nonnegative frame indices.")
    if 4 not in args.threads or max(args.threads) > (os.cpu_count() or 1):
        parser.error("Include the four-thread reference, supported by this CPU.")
    if not 2 <= args.rounds <= 10 or not 2 <= args.warmup <= 20:
        parser.error("Use 2..10 rounds and 2..20 warmup analyses per configuration.")
    if not 0 < args.confidence <= 1 or not 0 < args.iou <= 1:
        parser.error("Confidence and IoU must be in (0, 1].")
    args.frames, args.threads, args.modes = sorted(set(args.frames)), sorted(set(args.threads)), list(dict.fromkeys(args.modes))
    return args


def main(argv=None):
    args = parse_args(argv)
    # No model construction or inference before parsing/new-output checks.
    import cv2
    import psutil
    from scripts.benchmark import cpu_name
    code_files = ["scripts/benchmark_cpu_threads.py", "scripts/diagnose_video_frames.py", "scripts/benchmark.py",
        "src/detector.py", "src/pipeline.py", "src/compliance.py", "src/model_registry.py", "src/utils.py",
        "src/schemas.py", "src/visualization.py", "src/i18n.py"]
    packages = {}
    for package in ("torch", "ultralytics", "numpy", "scipy", "Pillow", "opencv-python-headless", "opencv-python", "av", "matplotlib", "psutil"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            pass
    args.output.mkdir(parents=True, exist_ok=False)
    process = psutil.Process()
    payload = {"schema_version": 1, "status": "running", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "measurement_origin": "this_local_computer_NOT_Colab", "device": "cpu",
        "machine": {"cpu": cpu_name(), "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(), "ram_gib": psutil.virtual_memory().total / 1024**3,
            "platform": platform.platform(), "python": platform.python_version(),
            "process_id": os.getpid(), "cpu_affinity": process.cpu_affinity() if hasattr(process, "cpu_affinity") else None,
            "opencv_threads_before_ultralytics_initialization": cv2.getNumThreads()},
        "packages": packages, "source_video": str(args.video), "source_video_sha256": file_sha256(args.video),
        "source_code_sha256": {name: file_sha256(ROOT / name) for name in code_files},
        "thread_environment": {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_WAIT_POLICY")},
        "protocol": {"modes": args.modes, "thread_candidates": args.threads, "frames": len(args.frames),
            "source_frame_indices_zero_based": args.frames, "rounds": args.rounds,
            "warmup_analyses_per_configuration": args.warmup, "confidence": args.confidence,
            "nms_iou": args.iou, "language": args.language, "tracking": False,
            "nms_candidate_confidence": args.confidence, "agnostic_nms": False, "max_det": 300,
            "rect": False, "half": False, "configuration_order": [],
            "frame_round_order": "ascending indices in odd rounds, descending in even rounds; identical across configurations",
            "warmup_frame_order": "first selected frame then last, alternating if more than two warmups",
            "thread_budget_control": "production detector runtime lock and official on_predict_start callback enforce requested threads after lazy setup; actual budget checked and recorded after every warmup and measured call; no benchmark-only callback",
            "expected_measured_analyses": len(args.modes) * len(args.threads) * len(args.frames) * args.rounds,
            "expected_excluded_warmup_analyses": len(args.modes) * len(args.threads) * args.warmup,
            "baseline_threads": 4, "bbox_absolute_tolerance_px": 1e-3, "score_absolute_tolerance": 1e-5,
            "p95_definition": "linear interpolation on sorted observed times, index (n-1)*0.95; not a confidence interval"},
        "timing_scope": {"network_ms": "Ultralytics forward inference timer only",
            "detector_ms": "PPEDetector wall timer, including predictor lock/preprocess/network/NMS/box conversion",
            "analysis_ms": "outer wall timer around analyze_frame: detector + association + one annotation + Analysis construction",
            "pipeline_reported_total_ms": "pipeline timer ends before timestamp/provenance/Analysis construction; supplemental only",
            "excluded": ["video probe and frame decoding", "PNG extraction/round-trip and input hashes", "model loading",
                "two warmup analyses and internal predictor initialization per configuration", "prediction serialization and comparison",
                "JSON/CSV/plot export", "video encoding", "Streamlit/browser/WebRTC", "garbage collection between configurations"]},
        "configurations": [],
        "limitations": "Six selected real frames and two repeated rounds are a small local latency/stability sample, not an accuracy evaluation or full-video FPS. "
            "Each model rotates the thread order, but mode order, OS scheduling, concurrent workloads and thermals can still bias the result. "
            "Run isolated; this script does not stop other processes. No production default is changed. A lower latency is not evidence of better detections."}
    write_json(args.output / "benchmark.json", payload)
    try:
        run_benchmark(args, args.output, payload)
        payload["source_video_sha256_unchanged"] = file_sha256(args.video) == payload["source_video_sha256"]
        payload["source_code_sha256_unchanged"] = all(file_sha256(ROOT / name) == digest
            for name, digest in payload["source_code_sha256"].items())
        payload["status"] = "completed" if payload["source_video_sha256_unchanged"] and payload["source_code_sha256_unchanged"] else "completed_integrity_changed"
        payload["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        export_tables(args.output, payload)
        export_plot(args.output, payload)
        payload["artifacts"] = {name: file_sha256(args.output / name) for name in
            ("summary.csv", "measurements.csv", "prediction_comparisons.csv", "cpu_threads.png", "cpu_threads.svg")}
        write_json(args.output / "benchmark.json", payload)
        for config in payload["configurations"]:
            timing = config["aggregates"]["analysis"]
            print(f"{config['mode']:8} {config['threads']} threads: mean {timing['mean_ms']:.2f} ms, "
                  f"median {timing['median_ms']:.2f}, P95 {timing['p95_ms']:.2f}; "
                  f"different prediction cases {config['stability_vs_4_threads']['different_cases']}/{timing['count']}")
        print(f"Evidence: {args.output}", flush=True)
        return 0 if payload["status"] == "completed" else 1
    except Exception as error:
        payload.update(status="failed", error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        write_json(args.output / "benchmark.json", payload)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
