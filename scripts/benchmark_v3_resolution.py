"""External V3 CPU resolution study; application profiles remain unchanged.

Thirty original PNGs, three Latin-ordered resolution rounds, two confidence
thresholds: 540 timed predictions and 18 excluded warmups. Import, --help and
--validate-only never import Torch or load a checkpoint. Only the operator runs
the neural campaign, with other inference processes stopped.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
from importlib import metadata as package_metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import struct
import sys
from time import perf_counter
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VERSION = "v3_cpu_resolution_original_frames_v1"
SIZES = (640, 960, 1280)
CONFIDENCES = (.15, .25)
LATIN_ORDERS = ((640, 960, 1280), (960, 1280, 640), (1280, 640, 960))
IOU = .45
CODE_FILES = (
    "src/detector.py", "src/model_registry.py", "src/pipeline.py",
    "src/compliance.py", "src/schemas.py", "src/utils.py",
    "src/visualization.py", "src/reporting.py", "src/i18n.py",
    "scripts/benchmark_v3_resolution.py",
)
COUNT_FIELDS = (
    "people", "hardhats", "vests", "detected_compliant", "to_review",
    "unassigned_equipment", "ambiguous_equipment", "ambiguous_people",
)
TIMING_FIELDS = ("network_ms", "detector_ms", "analysis_ms", "association_ms")
CSV_FIELDS = [
    "case_id", "source_id", "frame_index", "timestamp_seconds", "image_file",
    "image_path", "source_sha256", "rgb_sha256", "source_video_sha256",
    "width", "height", "input_size", "confidence", "nms_iou", "mode",
    "checkpoint", "model_sha256", "architecture", "threads", "tracking",
] + [f"{name}_r{repeat}" for name in TIMING_FIELDS for repeat in (1, 2, 3)] + [
    f"{name.removesuffix('_ms')}_{stat}_ms"
    for name in TIMING_FIELDS for stat in ("mean", "median", "p95")
] + list(COUNT_FIELDS) + [
    "prediction_sha256_r1", "prediction_sha256_r2", "prediction_sha256_r3",
    "repeated_predictions_equal", "report_json", "prediction_path", "annotation_path",
]


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(value):
    """Exact JSON floats and detection order are retained in prediction hashes."""
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
        allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def write_jsonl(handle, value):
    handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    handle.flush()


def distribution(values):
    """P95 uses a linear percentile over the actual observations, in ms."""
    values = sorted(float(value) for value in values)
    if not values or any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Timing samples must be nonempty, finite and nonnegative")
    position = (len(values) - 1) * .95
    low, high = math.floor(position), math.ceil(position)
    p95 = values[low] + (values[high] - values[low]) * (position - low)
    return {"n": len(values), "mean": statistics.fmean(values),
        "median": statistics.median(values), "p95": p95,
        "min": values[0], "max": values[-1]}


def load_cases(pack):
    """Validate frozen PNG bytes using the standard library; no RGB cache."""
    pack = Path(pack).resolve()
    path = pack / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    images_root = (pack / "images").resolve()
    cases, seen_frames, seen_pixels = [], set(), set()
    for image in manifest["images"]:
        file_path = (images_root / image["image_file"]).resolve()
        if not file_path.is_relative_to(images_root) or file_path.suffix.lower() != ".png":
            raise ValueError("Each source must be a PNG inside the frozen pack/images directory")
        file_hash = sha256(file_path)
        if file_hash != image["file_sha256"]:
            raise ValueError(f"PNG checksum mismatch: {file_path}")
        with file_path.open("rb") as handle:
            header = handle.read(24)
        if header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
            raise ValueError(f"Invalid original PNG header: {file_path}")
        dimensions = struct.unpack(">II", header[16:24])
        if dimensions != (image["width"], image["height"]):
            raise ValueError(f"PNG dimensions differ from pack manifest: {file_path}")
        frame_key = (image["source_id"], image["frame_index"])
        pixel_hash = image["rgb_sha256"]
        if frame_key in seen_frames or pixel_hash in seen_pixels:
            raise ValueError("The 30-frame pack must contain no duplicate frame or RGB pixels")
        seen_frames.add(frame_key)
        seen_pixels.add(pixel_hash)
        cases.append({"case_id": f"{image['source_id']}-{image['frame_index']:06d}",
            "source_id": image["source_id"], "frame_index": image["frame_index"],
            "timestamp_seconds": image["timestamp_seconds"], "image_file": image["image_file"],
            "image_path": str(file_path), "source_sha256": file_hash,
            "rgb_sha256": pixel_hash, "source_video_sha256": image["source_video_sha256"],
            "width": image["width"], "height": image["height"],
            "selection_type": image.get("selection_type"),
            "selection_reasons": image.get("selection_reasons", [])})
    if len(cases) != 30 or manifest.get("total_frames") != 30:
        raise ValueError("This frozen protocol requires exactly 30 unique original PNGs")
    if sum(case["source_id"] == "video3" and case["frame_index"] == 576 for case in cases) != 1:
        raise ValueError("video3 frame 576 must occur exactly once")
    return cases, {"path": str(path), "sha256": sha256(path), "status": manifest.get("status"),
        "images_directory": str(images_root), "frame_count": len(cases)}


def machine_snapshot():
    """Environment/RAM evidence collected outside neural timing scopes."""
    versions = {}
    for name in ("torch", "ultralytics", "numpy", "Pillow", "scipy", "lap"):
        try:
            versions[name] = package_metadata.version(name)
        except package_metadata.PackageNotFoundError:
            versions[name] = None
    result = {"recorded_at": now(), "platform": platform.platform(),
        "python": sys.version, "python_executable": sys.executable,
        "logical_cpu_count": os.cpu_count(), "processor": platform.processor(),
        "package_versions": versions}
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
                (name, ctypes.c_ulonglong) for name in ("total_phys", "avail_phys",
                "total_page", "avail_page", "total_virtual", "avail_virtual", "avail_extended")]
        memory = MemoryStatus()
        memory.length = ctypes.sizeof(memory)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            result["memory"] = {"total_physical_bytes": int(memory.total_phys),
                "available_physical_bytes": int(memory.avail_phys), "load_percent": int(memory.load)}
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                    r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                result["processor_name"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return result


def make_study_detector_class(base, runtime_lock, freeze):
    """Runner-only subclass; it never mutates the application's global profiles."""
    class V3ResolutionStudyDetector(base):
        def __init__(self, threads=4):
            super().__init__(mode="detailed", threads=threads)
            self._study_base_metadata = self.metadata
            self._study_base_profile = self.profile
            if self._study_base_profile.input_size != 640:
                raise ValueError("The application Detailed default must remain 640")

        def configure_resolution(self, size):
            if size not in SIZES:
                raise ValueError(f"Study resolution must be one of {SIZES}")
            with runtime_lock, self._lock:
                self._profile = replace(self._study_base_profile, input_size=size)
                self._input_size = size
                self._metadata = freeze({**self._study_base_metadata,
                    "input_size": size, "profile_default_input_size": 640,
                    "resolution_scope": "external_v3_resolution_study_only",
                    "application_profiles_unchanged": True})
    return V3ResolutionStudyDetector


class ForwardVerifier:
    """Assert actual network input and process thread budget on every forward."""
    def __init__(self, torch, detector, threads):
        self.torch, self.detector, self.threads = torch, detector, threads
        self.observations = []
        self.total_forwards = 0
        # Ultralytics setup_model deep-copies the Torch module, including its
        # hook dictionary. A bound method would recursively copy this verifier,
        # its imported torch module and the detector's locks (not picklable).
        # Functions retain identity under deepcopy, so the copied model reports
        # to this same verifier without copying the closure's captured state.
        def before_forward(module, inputs):
            self._before_forward(module, inputs)
        self.handle = detector.model.model.register_forward_pre_hook(before_forward)

    def _before_forward(self, _module, inputs):
        tensor = inputs[0]
        observation = {"shape": list(tensor.shape), "device": str(tensor.device),
            "dtype": str(tensor.dtype), "threads": int(self.torch.get_num_threads())}
        expected = [1, 3, self.detector.input_size, self.detector.input_size]
        if (observation["shape"] != expected or tensor.device.type != "cpu"
                or tensor.dtype != self.torch.float32 or observation["threads"] != self.threads):
            raise RuntimeError(f"Actual forward violates the study protocol: {observation}; expected {expected}")
        self.observations.append(observation)
        self.total_forwards += 1

    def begin(self):
        self.observations = []

    def finish(self, confidence):
        if len(self.observations) != 1:
            raise RuntimeError(f"Expected exactly one forward per prediction, got {len(self.observations)}")
        detector = self.detector
        if self.torch.get_num_threads() != self.threads:
            raise RuntimeError("CPU thread budget changed after a prediction")
        args = detector.model.predictor.args
        expected = {"rect": False, "augment": False, "conf": confidence,
            "iou": IOU, "agnostic_nms": False, "max_det": 300}
        for name, value in expected.items():
            if not hasattr(args, name) or getattr(args, name) != value:
                raise RuntimeError(f"Actual predictor option {name} differs from {value!r}")
        if detector.model.predictor.model.fp16:
            raise RuntimeError("Half precision must be disabled in this CPU study")
        if not (detector.profile.input_size == detector.input_size == detector.metadata["input_size"]):
            raise RuntimeError("Profile, detector and provenance resolution disagree")
        return self.observations[0]

    def close(self):
        self.handle.remove()


def config_key(size, confidence):
    return f"s{size:04d}-c{round(confidence * 100):03d}"


def case_paths(size, confidence, case_id):
    directory = f"cases/{config_key(size, confidence)}/{case_id}"
    return {"report_json": directory + "/report.json", "prediction_path": directory + "/predictions.json",
        "annotation_path": directory + "/annotated.png"}


def checked_rgb(case, load_image):
    """Decode only this image; all bytes and pixels are checked outside timing."""
    path = Path(case["image_path"])
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != case["source_sha256"]:
        raise ValueError(f"Original PNG changed: {path}")
    rgb = load_image(data)
    if (rgb.shape != (case["height"], case["width"], 3)
            or hashlib.sha256(rgb.tobytes()).hexdigest() != case["rgb_sha256"]):
        raise ValueError(f"Decoded original RGB pixels changed: {path}")
    return rgb


def counts(analysis):
    compliance = analysis.compliance
    detections = analysis.inference.detections
    return {"people": len(compliance.people), "hardhats": sum(d.class_id == 0 for d in detections),
        "vests": sum(d.class_id == 2 for d in detections),
        "detected_compliant": compliance.compliant_count, "to_review": compliance.review_count,
        "unassigned_equipment": len(compliance.unassigned),
        "ambiguous_equipment": len(compliance.ambiguous_equipment),
        "ambiguous_people": sum(person.ambiguous for person in compliance.people)}


def make_case_row(case, size, confidence, samples, first_analysis):
    samples = sorted(samples, key=lambda sample: sample["repeat"])
    model = first_analysis.model_info
    row = {name: case[name] for name in CSV_FIELDS if name in case}
    row.update({"input_size": size, "confidence": confidence, "nms_iou": IOU,
        "mode": "detailed", "checkpoint": model["checkpoint"], "model_sha256": model["sha256"],
        "architecture": model["architecture"], "threads": model["threads"], "tracking": False,
        **counts(first_analysis), **case_paths(size, confidence, case["case_id"])})
    for name in TIMING_FIELDS:
        for repeat in (1, 2, 3):
            match = next((sample for sample in samples if sample["repeat"] == repeat), None)
            row[f"{name}_r{repeat}"] = match[name] if match else None
        for stat in ("mean", "median", "p95"):
            row[f"{name.removesuffix('_ms')}_{stat}_ms"] = distribution([sample[name] for sample in samples])[stat]
    hashes = []
    for repeat in (1, 2, 3):
        match = next((sample for sample in samples if sample["repeat"] == repeat), None)
        value = match["prediction_sha256"] if match else None
        row[f"prediction_sha256_r{repeat}"] = value
        if value is not None:
            hashes.append(value)
    row["repeated_predictions_equal"] = len(set(hashes)) == 1 if len(hashes) == 3 else None
    return row


def write_cases_csv(path, rows):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def make_summary(rows, measurements, status, started_at):
    configs = []
    for size in SIZES:
        for confidence in CONFIDENCES:
            selected_rows = [row for row in rows if row["input_size"] == size and row["confidence"] == confidence]
            selected_samples = [sample for sample in measurements if sample["input_size"] == size and sample["confidence"] == confidence]
            configs.append({"input_size": size, "confidence": confidence, "nms_iou": IOU,
                "n_cases": len(selected_rows), "n_timed_calls": len(selected_samples),
                "timings": {name: distribution([sample[name] for sample in selected_samples])
                    for name in TIMING_FIELDS} if selected_samples else {},
                "counts_first_pass": {name: sum(row[name] for row in selected_rows) for name in COUNT_FIELDS},
                "divergent_case_ids": [row["case_id"] for row in selected_rows
                    if row["repeated_predictions_equal"] is False]})
    return {"schema_version": 1, "version": VERSION, "status": status,
        "started_at": started_at, "updated_at": now(), "expected_cases": 180,
        "expected_timed_calls": 540, "completed_cases": len(rows), "completed_timed_calls": len(measurements),
        "timing_unit": "milliseconds", "percentile_method": "linear interpolation at (n-1)*p",
        "timing_scope": {"network_ms": "Ultralytics reported inference; actual forward verification hook included",
            "detector_ms": "production detector: RGB-to-BGR, square letterbox/tensor preprocessing, network, NMS, original-coordinate detections",
            "analysis_ms": "production analysis: detector and current-frame geometric association; render=False",
            "association_ms": "current-frame production geometric association only",
            "excluded": ["checkpoint loading", "18 warmups", "image decoding and RGB/SHA verification",
                "JSON/CSV exports", "PNG annotation and encoding", "tracking"]},
        "configs": configs,
        "scope": "Unannotated original frames. Detection/association counts and timing comparisons are not accuracy, precision or recall; no ground truth supplied."}


def run(args):
    if args.threads != 4 or args.repeats != 3:
        raise ValueError("This fixed protocol requires --threads 4 --repeats 3")
    cases, pack_info = load_cases(args.pack)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing an existing output directory: {output}")
    checkpoint = ROOT / "models/best_v3.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    code_hashes = {name: sha256(ROOT / name) for name in CODE_FILES}
    plan = {"version": VERSION, "pack": pack_info, "cases": cases,
        "checkpoint": {"path": str(checkpoint), "sha256": sha256(checkpoint), "size_bytes": checkpoint.stat().st_size},
        "code_sha256": code_hashes, "parameters": {"mode": "detailed", "architecture": "YOLOv8s",
            "device": "cpu", "threads": args.threads, "repeats": args.repeats,
            "input_sizes": SIZES, "confidence_thresholds": CONFIDENCES, "nms_iou": IOU,
            "tracking": False, "augment": False, "half": False, "rect": False,
            "max_det": 300, "agnostic_nms": False, "render_during_timing": False,
            "resolution_orders_by_repeat": LATIN_ORDERS,
            "warmups_per_resolution_block": 2, "excluded_warmup_calls": 18,
            "warmup_confidences": CONFIDENCES, "timed_calls": 540,
            "decode_policy": "one original RGB image at a time; both confidences reuse those exact pixels; no all-image RGB cache",
            "png_policy": "all 180 original-size annotated PNGs rendered only after all timed neural calls"},
        "csv_fields": CSV_FIELDS, "output": str(output)}
    if args.validate_only:
        print(json.dumps({"status": "validated_no_torch_no_inference_no_output_created",
            "cases": len(cases), "pack_sha256": pack_info["sha256"],
            "checkpoint_sha256": plan["checkpoint"]["sha256"], "expected_cases": 180,
            "expected_timed_calls": 540, "excluded_warmup_calls": 18,
            "output": str(output)}, ensure_ascii=False, indent=2))
        return
    output.mkdir(parents=True, exist_ok=False)
    started_at = now()
    manifest = {"schema_version": 1, "status": "initializing", "created_at": started_at,
        "config_sha256": fingerprint(plan), "config": plan,
        "machine_start": machine_snapshot(), "weights_loads": 0}
    preflight = output.parent / "preflight.json"
    if preflight.is_file():
        manifest["external_preflight"] = {"path": str(preflight), "sha256": sha256(preflight)}
    atomic_json(output / "manifest.json", manifest)
    measurements, warmups, first_analyses = [], [], {}
    verifier = None
    try:
        import torch
        from src.detector import PPEDetector, _CPU_RUNTIME_LOCK
        from src.model_registry import freeze_metadata, PROFILES
        from src.pipeline import analyze_frame
        from src.reporting import json_bytes
        from src.utils import load_image, png_bytes
        from src.visualization import annotate

        original_profiles = dict(PROFILES)
        StudyDetector = make_study_detector_class(PPEDetector, _CPU_RUNTIME_LOCK, freeze_metadata)
        load_start = perf_counter()
        detector = StudyDetector(threads=args.threads)
        manifest["constructor_ms_excluded"] = (perf_counter() - load_start) * 1000
        manifest["weights_loads"] = 1
        manifest["loaded_model"] = detector.metadata
        if (detector.metadata["sha256"] != plan["checkpoint"]["sha256"]
                or detector.metadata["architecture"] != "YOLOv8s" or detector.threads != 4):
            raise RuntimeError("Actual loaded model differs from the frozen V3/CPU/4-thread study")
        manifest["machine_after_load"] = machine_snapshot()
        manifest["status"] = "timed_inference_running"
        atomic_json(output / "manifest.json", manifest)
        verifier = ForwardVerifier(torch, detector, args.threads)

        def one_call(rgb, confidence):
            verifier.begin()
            analysis = analyze_frame(detector, rgb, confidence, IOU, "fr", tracking=False, render=False)
            proof = verifier.finish(confidence)
            if analysis.tracking_detections is not None or analysis.annotated is not None or analysis.render_ms != 0:
                raise RuntimeError("Tracking or annotation unexpectedly ran during timing")
            return analysis, proof

        def current_rows():
            return [make_case_row(case, size, confidence,
                [sample for sample in measurements if sample["case_id"] == case["case_id"]
                    and sample["input_size"] == size and sample["confidence"] == confidence],
                first_analyses[(case["case_id"], size, confidence)])
                for case in cases for size in SIZES for confidence in CONFIDENCES
                if (case["case_id"], size, confidence) in first_analyses]

        def assert_frozen_sources():
            for name, expected in code_hashes.items():
                if sha256(ROOT / name) != expected:
                    raise RuntimeError(f"Source code changed during the campaign: {name}")
            if sha256(checkpoint) != plan["checkpoint"]["sha256"] or sha256(args.pack / "manifest.json") != pack_info["sha256"]:
                raise RuntimeError("Checkpoint or source pack manifest changed during the campaign")
            if dict(PROFILES) != original_profiles:
                raise RuntimeError("Application profiles changed during this external study")

        with (output / "measurements.jsonl").open("x", encoding="utf-8") as timings_handle, \
                (output / "warmups.jsonl").open("x", encoding="utf-8") as warmup_handle:
            for repeat, resolution_order in enumerate(LATIN_ORDERS, 1):
                for block, size in enumerate(resolution_order, 1):
                    assert_frozen_sources()
                    detector.configure_resolution(size)
                    first_rgb = checked_rgb(cases[0], load_image)
                    for confidence in CONFIDENCES:
                        analysis, proof = one_call(first_rgb, confidence)
                        record = {"repeat": repeat, "resolution_block": block, "input_size": size,
                            "confidence": confidence, "nms_iou": IOU, "excluded_from_statistics": True,
                            "source_case_id": cases[0]["case_id"], "actual_forward": proof,
                            "network_ms": analysis.inference.inference_ms,
                            "detector_ms": analysis.inference.detector_ms, "analysis_ms": analysis.total_ms}
                        warmups.append(record)
                        write_jsonl(warmup_handle, record)
                    del first_rgb
                    for case in cases:
                        rgb = checked_rgb(case, load_image)
                        for confidence in CONFIDENCES:
                            analysis, proof = one_call(rgb, confidence)
                            detections = [asdict(item) for item in analysis.inference.detections]
                            prediction_sha = fingerprint(detections)
                            record = {"sequence": len(measurements) + 1, "repeat": repeat,
                                "resolution_block": block, "case_id": case["case_id"], "input_size": size,
                                "confidence": confidence, "nms_iou": IOU, "tracking": False,
                                "rgb_sha256": case["rgb_sha256"], "model_sha256": analysis.model_info["sha256"],
                                "actual_forward": proof, "network_ms": analysis.inference.inference_ms,
                                "detector_ms": analysis.inference.detector_ms, "analysis_ms": analysis.total_ms,
                                "association_ms": analysis.association_ms, "prediction_sha256": prediction_sha,
                                "detections": detections, "counts": counts(analysis)}
                            measurements.append(record)
                            write_jsonl(timings_handle, record)
                            key = (case["case_id"], size, confidence)
                            if repeat == 1:
                                first_analyses[key] = analysis
                                paths = case_paths(size, confidence, case["case_id"])
                                directory = (output / paths["report_json"]).parent
                                directory.mkdir(parents=True, exist_ok=False)
                                payload = json.loads(json_bytes(analysis, analysis.model_info, case["image_file"], "fr"))
                                payload["timing_scope"] = "Detector and current-frame association; render=False. Excludes original PNG decoding, file verification, exports and later PNG annotation."
                                payload["study"] = {"version": VERSION, "source": case, "repeat": 1,
                                    "actual_forward": proof, "prediction_sha256": prediction_sha,
                                    "application_profile_default_input_size": 640, "tracking": False,
                                    "annotation_path": paths["annotation_path"],
                                    "unannotated_input_not_ground_truth": True}
                                atomic_json(output / paths["report_json"], payload)
                                atomic_json(output / paths["prediction_path"], {"schema_version": 1,
                                    "case_id": case["case_id"], "source": case,
                                    "model": analysis.model_info, "confidence": confidence, "nms_iou": IOU,
                                    "prediction_sha256": prediction_sha, "detections": detections})
                        del rgb
                    rows = current_rows()
                    write_cases_csv(output / "cases.csv", rows)
                    atomic_json(output / "summary.json", make_summary(rows, measurements, "timed_inference_running", started_at))
                    manifest.update({"completed_timed_calls": len(measurements), "completed_warmup_calls": len(warmups),
                        "last_completed_block": {"repeat": repeat, "input_size": size}, "updated_at": now()})
                    atomic_json(output / "manifest.json", manifest)
                    print(f"Timed {len(measurements)}/540; warmups {len(warmups)}/18; repeat {repeat}, resolution {size}", flush=True)

        if len(measurements) != 540 or len(warmups) != 18 or verifier.total_forwards != 558 or len(first_analyses) != 180:
            raise RuntimeError("Campaign call/case counts do not match the frozen protocol")
        assert_frozen_sources()
        manifest.update({"status": "neural_measurements_complete_rendering_png", "nn_completed_at": now(),
            "actual_verified_forwards": verifier.total_forwards, "machine_after_neural_calls": machine_snapshot()})
        atomic_json(output / "manifest.json", manifest)
        verifier.close()
        verifier = None
        # No prediction calls below this point. One decoded original at a time.
        rendered = 0
        for case in cases:
            rgb = checked_rgb(case, load_image)
            for size in SIZES:
                for confidence in CONFIDENCES:
                    analysis = first_analyses[(case["case_id"], size, confidence)]
                    path = output / case_paths(size, confidence, case["case_id"])["annotation_path"]
                    path.write_bytes(png_bytes(annotate(rgb, analysis.compliance, "fr")))
                    rendered += 1
            del rgb
        rows = current_rows()
        write_cases_csv(output / "cases.csv", rows)
        final_summary = make_summary(rows, measurements, "completed", started_at)
        final_summary["completed_annotated_pngs"] = rendered
        final_summary["warmup_calls_excluded"] = len(warmups)
        final_summary["actual_verified_forwards"] = 558
        final_summary["model"] = manifest["loaded_model"]
        final_summary["model_resolution_note"] = "The loaded_model record is the application's 640 baseline; each configuration and report records its actual tested size. The checkpoint is loaded once."
        atomic_json(output / "summary.json", final_summary)
        assert_frozen_sources()
        manifest.update({"status": "completed", "completed_at": now(), "completed_cases": len(rows),
            "completed_timed_calls": len(measurements), "completed_warmup_calls": len(warmups),
            "completed_annotated_pngs": rendered, "machine_end": machine_snapshot(),
            "repeated_prediction_divergences": sum(row["repeated_predictions_equal"] is False for row in rows),
            "application_profiles_unchanged": True,
            "result_files": {name: {"sha256": sha256(output / name), "size_bytes": (output / name).stat().st_size}
                for name in ("cases.csv", "summary.json", "measurements.jsonl", "warmups.jsonl")}})
        atomic_json(output / "manifest.json", manifest)
        print(json.dumps({"status": "completed", "cases": len(rows), "timed_calls": len(measurements),
            "excluded_warmups": len(warmups), "annotated_pngs": rendered,
            "divergent_cases": manifest["repeated_prediction_divergences"], "output": str(output)}, indent=2), flush=True)
    except BaseException as exc:
        manifest.update({"status": "failed", "failed_at": now(), "error": f"{type(exc).__name__}: {exc}",
            "completed_timed_calls": len(measurements), "completed_warmup_calls": len(warmups),
            "traceback": traceback.format_exc()})
        atomic_json(output / "manifest.json", manifest)
        raise
    finally:
        if verifier is not None:
            verifier.close()


def parser():
    result = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument("--output", type=Path, required=True, help="New directory; existing paths are refused")
    result.add_argument("--pack", type=Path,
        default=ROOT / "outputs/final-validation-20261210/annotation-pack", help="Frozen 30-original-PNG annotation pack")
    result.add_argument("--threads", type=int, default=4, choices=(4,), help="Fixed verified CPU intra-op thread budget")
    result.add_argument("--repeats", type=int, default=3, choices=(3,), help="Fixed three Latin resolution rounds")
    result.add_argument("--validate-only", action="store_true", help="Validate inputs/SHAs using only standard library; no output folder or inference")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
