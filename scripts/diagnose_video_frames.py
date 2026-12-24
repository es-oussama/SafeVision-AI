"""Compare lossless video frames through SafeVision's image/video inference paths.

No checkpoint is trained or rewritten. Heavy imports and model construction occur
only after extraction, and never for --help / --extract-only. Each selected frame
uses the same sequential OpenCV decoder and BGR->RGB conversion as process_video.
The image input is that exact frame saved as PNG and decoded by load_image.

Instrumentation copies predictions; it neither re-runs NMS nor changes its inputs.
Raw network outputs are decoded YOLOv8 xywh/class-score tensors BEFORE NMS, not
training logits. Post-NMS boxes are saved both before and after coordinate scaling.
These diagnostics are not a performance benchmark or an accuracy evaluation.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import platform
import sys
import traceback
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_info(array):
    """Hash decoded pixels/tensors with their layout, not a lossy image encoding."""
    import numpy as np
    contiguous = np.ascontiguousarray(array)
    return {"shape": list(contiguous.shape), "dtype": str(contiguous.dtype),
            "sha256_bytes_c_order": hashlib.sha256(contiguous.tobytes()).hexdigest()}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def detection_dict(item):
    return {"id": item.id, "class_id": item.class_id, "confidence": item.confidence,
            "bbox_xyxy_original_pixels": list(item.bbox)}


def geometry_trace(person, equipment, *, supporting_vest=None):
    """Read the production evidence rather than maintain a second geometry rule.

    An upper helmet can use only the vest actually assigned to that person.
    Ownership and ambiguity below still come from the real ComplianceResult.
    """
    from src.compliance import association_evidence
    if equipment.class_id not in (0, 2):
        raise ValueError("Association tracing accepts hardhats and vests only.")
    return association_evidence(person, equipment, supporting_vest=supporting_vest)


def association_trace(analysis):
    from src.compliance import AMBIGUITY_MARGIN, ASSOCIATION_POLICY, MIN_SCORE
    people = analysis.compliance.people
    owners = {item.id: person.person.id for person in people
              for item in (person.hardhat, person.vest) if item is not None}
    entries = []
    for equipment in analysis.inference.detections:
        if equipment.class_id == 1:
            continue
        pairs = [geometry_trace(person.person, equipment, supporting_vest=person.vest) for person in people]
        eligible = sorted((pair for pair in pairs if pair["score"] >= MIN_SCORE),
                          key=lambda pair: pair["score"], reverse=True)
        ambiguous = equipment.id in analysis.compliance.ambiguous_equipment
        gap = eligible[0]["score"] - eligible[1]["score"] if len(eligible) > 1 else None
        if equipment.id in owners:
            outcome = "assigned"
        elif not people:
            outcome = "no_detected_person_at_user_threshold"
        elif ambiguous:
            outcome = "ambiguous_owners_withheld"
        elif not eligible:
            outcome = "no_geometrically_eligible_owner"
        else:
            outcome = "not_selected_by_global_one_to_one_assignment"
        entries.append({"equipment": detection_dict(equipment), "outcome": outcome,
                        "assigned_person_id": owners.get(equipment.id),
                        "ambiguous": ambiguous, "top_two_eligible_score_gap": gap,
                        "pairs": pairs})
    return {"scope": "actual_high_confidence_detections_only_not_ground_truth", "policy": ASSOCIATION_POLICY,
            "minimum_score": MIN_SCORE, "ambiguity_margin": AMBIGUITY_MARGIN,
            "people": [{"detection": detection_dict(person.person), "status": person.status,
                        "hardhat_id": person.hardhat.id if person.hardhat else None,
                        "vest_id": person.vest.id if person.vest else None,
                        "ambiguous": person.ambiguous, "partial": person.partial, "small": person.small}
                       for person in people], "equipment": entries}


def compare_detections(left, right, tolerance=1e-5):
    """Compare class/score/coordinates independently of per-call row ID labels."""
    def canonical(items):
        return sorted(([item.class_id, *item.bbox, item.confidence] for item in items), key=tuple)
    a, b = canonical(left), canonical(right)
    same_counts = len(a) == len(b)
    deltas = [max(abs(x - y) for x, y in zip(first[1:], second[1:]))
              for first, second in zip(a, b) if first[0] == second[0]]
    equivalent = same_counts and all(first[0] == second[0] and
        all(abs(x - y) <= tolerance for x, y in zip(first[1:], second[1:]))
        for first, second in zip(a, b))
    return {"equivalent_class_score_boxes": equivalent,
            "exact_class_score_boxes": a == b, "same_row_ids": [d.id for d in left] == [d.id for d in right],
            "left_count": len(a), "right_count": len(b), "absolute_tolerance": tolerance,
            "max_absolute_delta_for_corresponding_same_class_rows": max(deltas, default=0.) if same_counts else None,
            "left": a, "right": b}


class PredictionCapture:
    """Temporary, per-process copies at the existing predictor's real boundaries.

    One initialized detector is owned by this CLI only. No global monkeypatch,
    cached app detector, second NMS or second model forward is used for capture.
    Copies add overhead, so recorded timings are explicitly non-benchmark values.
    """
    def __init__(self, detector):
        self.detector = detector
        self.network_outputs, self.tensor_inputs, self.nms_inputs, self.nms_outputs = [], [], [], []
        self.predict_calls, self.post_scaled = [], []
        self.stack = ExitStack()

    def __enter__(self):
        predictor = self.detector.model.predictor
        if predictor is None:
            raise RuntimeError("Initialize the predictor with warmup before capture.")
        original_predict = self.detector.model.predict
        original_postprocess = predictor.postprocess
        original_construct = predictor.construct_results

        def recorded_predict(*args, **kwargs):
            self.predict_calls.append({key: value for key, value in kwargs.items() if key != "source"})
            self.predict_calls[-1]["source_bgr"] = array_info(kwargs["source"])
            results = original_predict(*args, **kwargs)
            self.post_scaled.append(results[0].boxes.data.detach().cpu().numpy().copy())
            return results

        def recorded_postprocess(preds, img, orig_imgs, **kwargs):
            torch_runtime = sys.modules.get("torch")
            raw = preds[0] if isinstance(preds, (tuple, list)) else preds
            self.network_outputs.append(raw.detach().cpu().numpy().copy())
            self.tensor_inputs.append(array_info(img.detach().cpu().numpy()))
            self.nms_inputs.append({"conf": float(predictor.args.conf), "iou": float(predictor.args.iou),
                "agnostic_nms": bool(predictor.args.agnostic_nms), "max_det": int(predictor.args.max_det),
                "classes": predictor.args.classes, "task": predictor.args.task,
                "rect": bool(predictor.args.rect), "input_shape_bchw": list(img.shape),
                "augment": bool(predictor.args.augment),
                # Installed 8.4.219 removes legacy `half` from args, mapping it
                # to quantize. The backend flag controls the real tensor dtype;
                # a CPU backend can remain FP32 even when quantize requests 16.
                "quantize": predictor.args.quantize, "half": bool(predictor.model.fp16),
                "precision_flag_source": "predictor.model.fp16 (effective backend flag)",
                "actual_torch_intraop_threads": torch_runtime.get_num_threads() if torch_runtime is not None else None,
                "declared_detector_threads": getattr(self.detector, "threads", None),
                "end2end": bool(predictor.model.end2end)})
            return original_postprocess(preds, img, orig_imgs, **kwargs)

        def recorded_construct(preds, img, orig_imgs):
            self.nms_outputs.append(preds[0].detach().cpu().numpy().copy())
            return original_construct(preds, img, orig_imgs)

        try:
            self.stack.enter_context(patch.object(self.detector.model, "predict", new=recorded_predict))
            self.stack.enter_context(patch.object(predictor, "postprocess", new=recorded_postprocess))
            self.stack.enter_context(patch.object(predictor, "construct_results", new=recorded_construct))
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *error):
        return self.stack.__exit__(*error)

    def assert_single_forward(self):
        # Warmup has completed before instrumentation; exactly one postprocess is expected.
        if any(len(values) != 1 for values in (self.predict_calls, self.network_outputs,
                                               self.tensor_inputs, self.nms_outputs, self.post_scaled)):
            raise RuntimeError("Expected one image prediction/postprocess per diagnostic call.")


def pre_nms_candidates(capture, top_per_class=20):
    """Summarize all NMS-eligible anchors plus top class-specific score anchors.

    The full tensor is retained in NPZ. Non-retained anchors are not automatically
    called suppressed: max_det, NMS and implementation limits can all remove one.
    """
    import numpy as np
    raw, kept = capture.network_outputs[0], capture.nms_outputs[0]
    if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] != 7 or capture.nms_inputs[0]["end2end"]:
        raise RuntimeError(f"Expected supplied YOLOv8 three-class BCN tensor, got {raw.shape}.")
    anchors = raw[0].T
    best_classes, scores = anchors[:, 4:].argmax(axis=1), anchors[:, 4:].max(axis=1)
    threshold = capture.nms_inputs[0]["conf"]
    selected = set(np.flatnonzero(scores > threshold).tolist())
    for class_id in (0, 1, 2):
        selected.update(np.argsort(-anchors[:, 4 + class_id], kind="stable")[:top_per_class].tolist())
    entries = []
    for index in sorted(selected):
        cx, cy, width, height = (float(value) for value in anchors[index, :4])
        xyxy = np.asarray([cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2])
        score, class_id = float(scores[index]), int(best_classes[index])
        # NMS performs xywh->xyxy in float32, so allow a small arithmetic tolerance.
        matches = np.flatnonzero((kept[:, 5] == class_id) & (np.abs(kept[:, 4] - score) <= 1e-6)
                                & (np.max(np.abs(kept[:, :4] - xyxy), axis=1) <= 1e-3)) if len(kept) else []
        if score <= threshold:
            outcome = "best_class_score_not_above_nms_confidence"
        elif len(matches):
            outcome = "retained_post_nms"
        else:
            outcome = "eligible_but_not_retained_post_nms"
        entries.append({"anchor_index": index, "xywh_network_pixels": anchors[index, :4].tolist(),
            "best_class_id": class_id, "best_class_score": score,
            "class_scores_hardhat_person_vest": anchors[index, 4:].tolist(),
            "person_is_best_class": class_id == 1, "nms_outcome": outcome,
            "post_nms_row_index": int(matches[0]) if len(matches) else None})
    return {"scope": "decoded_network_xywh_and_sigmoid_class_scores_before_nms_not_training_logits",
        "shape": list(raw.shape), "anchor_count": len(anchors),
        "actual_nms_confidence_strict_greater_than": threshold,
        "all_above_threshold_anchors_included": True, "top_per_class_included": top_per_class,
        "nms_eligible_best_class_counts": {str(class_id): int(np.count_nonzero((best_classes == class_id) &
                                              (scores > threshold))) for class_id in (0, 1, 2)},
        "person_class_score_above_threshold_anchors": int(np.count_nonzero(anchors[:, 5] > threshold)),
        "person_score_above_threshold_but_equipment_class_wins_anchors": int(np.count_nonzero(
            (anchors[:, 5] > threshold) & (best_classes != 1))),
        "post_nms_total_rows": len(kept),
        "post_nms_class_counts": {str(class_id): int(np.count_nonzero(kept[:, 5] == class_id)) for class_id in (0, 1, 2)},
        "max_det": int(capture.nms_inputs[0].get("max_det", 300)),
        "max_det_reached": len(kept) >= int(capture.nms_inputs[0].get("max_det", 300)),
        "maximum_class_scores": {str(class_id): float(anchors[:, 4 + class_id].max()) for class_id in (0, 1, 2)},
        "note": "NMS selects the best class for each anchor; a Person score that loses to another class is not a Person candidate. Raw NPZ contains every anchor. A missing detection alone is not proof of absence or a measured false negative.",
        "candidates": entries}


def analysis_payload(analysis, capture):
    accepted = {item.id for item in analysis.inference.detections}
    tracker_ids = {item.id for item in analysis.tracking_detections or ()}
    post_nms = []
    for index, row in enumerate(capture.post_scaled[0]):
        detection_id = f"D{index + 1:03d}"
        valid_area = bool(row[2] > row[0] and row[3] > row[1])
        outcome = ("discarded_nonpositive_area" if not valid_area else
                   "kept_for_compliance" if detection_id in accepted else
                   "tracking_only_low_confidence_person" if detection_id in tracker_ids else
                   "below_user_confidence_not_used_for_compliance")
        post_nms.append({"row_index": index, "detection_id": detection_id, "class_id": int(row[5]),
            "confidence": float(row[4]), "bbox_xyxy_original_pixels": row[:4].tolist(),
            "positive_area": valid_area, "kept_for_compliance": detection_id in accepted,
            "kept_for_tracker": detection_id in tracker_ids, "application_outcome": outcome})
    expected_size = analysis.model_info["input_size"]
    actual_shape = capture.nms_inputs[0]["input_shape_bchw"]
    return {"model": analysis.model_info, "thresholds": {"user_confidence": analysis.confidence,
        "nms_iou": analysis.iou}, "actual_predict_arguments": capture.predict_calls[0],
        "actual_nms_arguments": capture.nms_inputs[0], "network_input_tensor": capture.tensor_inputs[0],
        "input_shape_matches_profile": actual_shape == [1, 3, expected_size, expected_size],
        "post_nms_coordinate_scope": "xyxy scaled and clipped by Ultralytics to original image pixels",
        "raw_post_nms_original_rows": capture.post_scaled[0].tolist(),
        "raw_post_nms_network_rows": capture.nms_outputs[0].tolist(), "post_nms_application_trace": post_nms,
        "detections": [detection_dict(item) for item in analysis.inference.detections],
        "tracking_person_candidates": [detection_dict(item) for item in analysis.tracking_detections or ()],
        "counts": {"people": len(analysis.compliance.people),
            "hardhats": sum(item.class_id == 0 for item in analysis.inference.detections),
            "vests": sum(item.class_id == 2 for item in analysis.inference.detections),
            "unassigned_equipment": len(analysis.compliance.unassigned)},
        "timing_scope": "instrumented diagnostic; copies/hashes add overhead; not a benchmark",
        "association": association_trace(analysis)}


def extract_frames(source, frame_indices, output):
    """Use production's sequential OpenCV decode, never seek/re-encode to JPEG."""
    import cv2
    import numpy as np
    from src.utils import load_image, png_bytes
    from src.video_processor import _probe_media
    source_probe = _probe_media(source)
    if max(frame_indices) >= source_probe["frames"]:
        raise ValueError(f"Frame index outside source range 0..{source_probe['frames'] - 1}.")
    capture = cv2.VideoCapture(str(source))
    selected, frames = set(frame_indices), []
    saved_rgb_bytes = 0
    try:
        if not capture.isOpened():
            raise ValueError("OpenCV cannot decode this video.")
        for index in range(max(frame_indices) + 1):
            ok, bgr = capture.read()
            if not ok:
                raise ValueError(f"OpenCV decoding ended before selected frame {index}.")
            if index not in selected:
                continue
            if (bgr.ndim != 3 or bgr.shape[2] != 3 or min(bgr.shape[:2]) < 2
                    or bgr.shape[0] * bgr.shape[1] > 24_000_000):
                raise ValueError("Unsupported decoded frame dimensions (maximum 24 megapixels).")
            saved_rgb_bytes += int(bgr.nbytes) * 2
            if saved_rgb_bytes > 256 * 1024 * 1024:
                raise ValueError("Selected decoded RGB pairs exceed the 256 MiB diagnostic memory limit; select fewer frames.")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frame_dir = output / f"frame_{index:06d}"
            frame_dir.mkdir()
            image_path = frame_dir / "original.png"
            image_path.write_bytes(png_bytes(rgb))
            image_rgb = load_image(image_path.read_bytes())
            if not np.array_equal(rgb, image_rgb):
                raise RuntimeError("Lossless PNG round-trip changed source RGB pixels.")
            description = {"frame_index_zero_based": index,
                "source_timestamp_seconds": source_probe["timestamps"][index],
                "timestamp_seconds_from_first_frame": source_probe["timestamps"][index] - source_probe["first_timestamp_seconds"],
                "opencv_position_msec_after_read": float(capture.get(cv2.CAP_PROP_POS_MSEC)),
                "rgb_pixels": array_info(rgb), "bgr_pixels": array_info(bgr),
                "png_file_sha256": file_sha256(image_path), "png_round_trip_pixels_identical": True,
                "extraction": "sequential OpenCV read -> cvtColor BGR2RGB -> PNG; no resize/crop/JPEG",
                "original_png": str(image_path.relative_to(output))}
            write_json(frame_dir / "source.json", description)
            frames.append((frame_dir, rgb, image_rgb, description))
    finally:
        capture.release()
    # Avoid copying every PTS to the top-level manifest; selected frames retain exact source times.
    probe_summary = {key: value for key, value in source_probe.items()
                     if key not in {"timestamps", "pts", "durations", "normalized_pts", "duration_ticks"}}
    # Probe includes Fractions used internally by the VFR writer; serialize exact strings.
    probe_summary = json.loads(json.dumps(probe_summary, default=str))
    return frames, probe_summary


def diagnose(args, frames, output, manifest):
    import numpy as np
    from src.detector import PPEDetector
    from src.pipeline import analyze_frame
    from src.utils import png_bytes
    tracking_settings = [False, True] if args.tracking == "both" else [args.tracking == "on"]
    manifest["models"] = {}
    all_pairs_equivalent = True
    for mode in args.modes:
        detector = PPEDetector(mode=mode, threads=args.threads)
        detector.warmup()  # Initialize/fuse predictor before copying diagnostic boundaries.
        manifest["models"][mode] = dict(detector.metadata)
        for frame_dir, video_rgb, image_rgb, source_info in frames:
            analyses, captures, pairs = {}, {}, []
            for tracking in tracking_settings:
                setting = "tracking_on" if tracking else "tracking_off"
                for input_kind, rgb in (("video_frame", video_rgb), ("image_png", image_rgb)):
                    destination = frame_dir / mode / setting / input_kind
                    destination.mkdir(parents=True)
                    # Mirrors production video kwargs; image_png/tracking_on is an
                    # explicit diagnostic control, not the normal image UI setting.
                    kwargs = {"tracking": True} if tracking else {}
                    with PredictionCapture(detector) as capture:
                        analysis = analyze_frame(detector, rgb, args.confidence, args.iou, args.language, **kwargs)
                    capture.assert_single_forward()
                    np.savez_compressed(destination / "raw_network_output.npz", prediction=capture.network_outputs[0])
                    payload = analysis_payload(analysis, capture)
                    payload["input_kind"] = input_kind
                    payload["tracking_enabled_for_candidate_collection"] = tracking
                    payload["source_rgb_pixels"] = source_info["rgb_pixels"]
                    payload["raw_network_output_npz_sha256"] = file_sha256(destination / "raw_network_output.npz")
                    write_json(destination / "prediction.json", payload)
                    write_json(destination / "pre_nms_candidates.json", pre_nms_candidates(capture, args.top_candidates))
                    (destination / "annotated.png").write_bytes(png_bytes(analysis.annotated))
                    analyses[(tracking, input_kind)], captures[(tracking, input_kind)] = analysis, capture
                left, right = analyses[(tracking, "image_png")], analyses[(tracking, "video_frame")]
                first, second = captures[(tracking, "image_png")], captures[(tracking, "video_frame")]
                comparison = compare_detections(left.inference.detections, right.inference.detections, args.tolerance)
                comparison.update({"tracking_enabled": tracking,
                    "same_network_input_tensor": first.tensor_inputs[0] == second.tensor_inputs[0],
                    "same_raw_network_predictions": bool(np.array_equal(first.network_outputs[0], second.network_outputs[0])),
                    "same_post_nms_rows": bool(np.array_equal(first.post_scaled[0], second.post_scaled[0])),
                    "same_association_results": association_trace(left) == association_trace(right)})
                comparison["pair_passed"] = all(comparison[key] for key in ("equivalent_class_score_boxes",
                    "same_network_input_tensor", "same_association_results"))
                all_pairs_equivalent = all_pairs_equivalent and comparison["pair_passed"]
                pairs.append(comparison)
            result = {"frame_index_zero_based": source_info["frame_index_zero_based"], "mode": mode,
                "same_configuration_image_vs_video_pairs": pairs}
            if len(tracking_settings) == 2:
                result["normal_image_vs_tracking_video"] = {
                    "scope": "same pixels/profile/user confidence/IoU; candidate NMS confidence intentionally differs",
                    "image_nms_confidence": captures[(False, "image_png")].nms_inputs[0]["conf"],
                    "video_nms_confidence": captures[(True, "video_frame")].nms_inputs[0]["conf"],
                    "comparison": compare_detections(analyses[(False, "image_png")].inference.detections,
                                                      analyses[(True, "video_frame")].inference.detections, args.tolerance)}
            write_json(frame_dir / mode / "comparison.json", result)
            manifest["comparisons"].append(result)
            write_json(output / "manifest.json", manifest)
            print(f"{mode}: frame {source_info['frame_index_zero_based']} captured ({len(tracking_settings) * 2} calls)", flush=True)
        if file_sha256(detector.path) != detector.metadata["sha256"]:
            raise RuntimeError("Checkpoint checksum changed during diagnostics.")
        manifest["models"][mode]["checkpoint_sha256_unchanged_after_diagnostic"] = True
        del detector
    return all_pairs_equivalent


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--frames", type=int, nargs="+", default=[0], help="Zero-based exact frame indices; sequential decoding.")
    parser.add_argument("--modes", choices=["fast", "balanced", "detailed"], nargs="+", default=["balanced"])
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--iou", type=float, default=.45)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tracking", choices=["off", "on", "both"], default="both")
    parser.add_argument("--language", choices=["fr", "en"], default="fr")
    parser.add_argument("--output", type=Path, required=True, help="New evidence directory; existing directories are refused.")
    parser.add_argument("--extract-only", action="store_true", help="PNG/PTS/pixel checks only; never loads Torch or weights.")
    parser.add_argument("--top-candidates", type=int, default=20, help="Top anchors per class to summarize in addition to every NMS-eligible anchor.")
    parser.add_argument("--tolerance", type=float, default=1e-5, help="Absolute comparison tolerance; exact equality also reported.")
    args = parser.parse_args(argv)
    args.video, args.output = args.video.resolve(), args.output.resolve()
    if not args.video.is_file() or args.video.suffix.lower() != ".mp4":
        parser.error("--video must name an existing local MP4.")
    if args.output.exists():
        parser.error("--output must be a new directory, preserving previous evidence.")
    if any(index < 0 for index in args.frames) or len(args.frames) > 30:
        parser.error("Select at most 30 nonnegative frame indices.")
    if not 0 < args.confidence <= 1 or not 0 < args.iou <= 1:
        parser.error("Confidence and IoU must be in (0, 1].")
    if not 1 <= args.threads <= 4 or not 1 <= args.top_candidates <= 1000:
        parser.error("Use 1..4 threads and 1..1000 top candidates.")
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("Tolerance must be finite and nonnegative.")
    args.frames, args.modes = sorted(set(args.frames)), list(dict.fromkeys(args.modes))
    return args


def main(argv=None):
    args = parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    code_paths = ["scripts/diagnose_video_frames.py", "src/detector.py", "src/pipeline.py",
                  "src/compliance.py", "src/utils.py", "src/video_processor.py", "src/model_registry.py",
                  "src/schemas.py", "src/visualization.py", "src/ui/workspace.py", "src/ui/media.py"]
    packages = {}
    for package in ("numpy", "opencv-python-headless", "opencv-python", "av", "Pillow", "torch", "ultralytics"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            pass
    manifest = {"schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running", "source_video": str(args.video), "source_video_sha256": file_sha256(args.video),
        "source_video_bytes": args.video.stat().st_size,
        "command_arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "python": platform.python_version(), "platform": platform.platform(), "packages": packages,
        "source_code_sha256": {name: file_sha256(ROOT / name) for name in code_paths},
        "comparisons": [], "scope": "selected decoded frames; exact PNG controls; not full export, tracking-ID continuity, ground-truth recall, accuracy or performance measurement",
        "source_rights": "local user-provided source; no redistribution or license claim is made by this script"}
    write_json(args.output / "manifest.json", manifest)
    try:
        frames, source_probe = extract_frames(args.video, args.frames, args.output)
        manifest["source_probe"] = source_probe
        manifest["extracted_frames"] = [description for _, _, _, description in frames]
        manifest["torch_imported_after_extraction"] = "torch" in sys.modules
        if args.extract_only:
            if manifest["torch_imported_after_extraction"]:
                raise RuntimeError("Extraction-only mode unexpectedly imported Torch.")
            passed = True
            manifest["status"] = "extracted_only_no_model_loaded"
        else:
            passed = diagnose(args, frames, args.output, manifest)
            manifest["status"] = "completed_pairs_equal" if passed else "completed_pair_differences_found"
        manifest["source_video_sha256_unchanged_after_diagnostic"] = file_sha256(args.video) == manifest["source_video_sha256"]
        manifest["source_code_sha256_unchanged_after_diagnostic"] = all(
            file_sha256(ROOT / name) == expected for name, expected in manifest["source_code_sha256"].items())
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(args.output / "manifest.json", manifest)
        print(f"{manifest['status']}: {args.output}", flush=True)
        return 0 if (passed and manifest["source_video_sha256_unchanged_after_diagnostic"]
                     and manifest["source_code_sha256_unchanged_after_diagnostic"]) else 1
    except Exception as error:
        manifest.update(status="failed", error_type=type(error).__name__, error=str(error),
                        traceback=traceback.format_exc())
        write_json(args.output / "manifest.json", manifest)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
