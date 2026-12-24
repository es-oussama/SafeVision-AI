"""Detection evaluation gated by complete, independently verified human GT.

No model or Torch import occurs during import, --help, validation, archive
evaluation or matching. --infer is an explicit future operation after the same
30-image GT gate. This is fixed-threshold detection evaluation, not COCO mAP.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GT_FORMAT = "safevision_human_ground_truth_v1"
PREDICTION_FORMAT = "safevision_predictions_for_human_evaluation_v1"
CLASSES = {"0": "Hardhat", "1": "Person", "2": "Safety Vest"}
PROFILES = {"fast": ("best_v1.pt", "YOLOv8n", 416),
    "balanced": ("best_v2.pt", "YOLOv8n", 640),
    "detailed": ("best_v3.pt", "YOLOv8s", 640)}
CONFIDENCES = (.15, .25)
NMS_IOU = .45
EVALUATION_IOU = .50
SOURCE_FIELDS = ("image_file", "file_sha256", "width", "height", "rgb_sha256",
    "source_id", "source_video_sha256", "frame_index", "timestamp_seconds",
    "selection_type", "selection_reasons")
MATCHING_RULE = "class-specific; descending confidence then ID; best-IoU unmatched real GT first; duplicate real-GT overlaps are FP; same-class ignore IoU>=0.50 only afterwards; one-to-one real GT"


class AnnotationValidationError(ValueError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
        allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise AnnotationValidationError(message)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_bbox(bbox, width, height):
    require(isinstance(bbox, (list, tuple)) and len(bbox) == 4
        and all(finite_number(value) for value in bbox), "BBox must contain four finite numbers")
    x1, y1, x2, y2 = bbox
    require(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height,
        "BBox must have positive area inside the original image")
    return [float(value) for value in bbox]


def parse_date(value):
    require(text(value), "Annotation/review date must be an ISO8601 string with timezone")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise AnnotationValidationError("Invalid ISO8601 annotation/review date") from exc
    require(parsed.tzinfo is not None and parsed.utcoffset() is not None,
        "Annotation/review date must include a timezone")
    return parsed


def normalized_attributes(obj, item):
    attributes = obj.get("attributes", {})
    require(isinstance(attributes, dict), "Object attributes must be a mapping")
    result = dict(attributes)
    for name, allowed in (("helmet_color", {"dark", "light", "other", "unknown"}),
            ("orientation", {"front", "back", "side", "unknown"}),
            ("occlusion", {"none", "partial", "heavy", "unknown"})):
        value = attributes.get(name, "unknown")
        require(isinstance(value, str) and value in allowed, f"Invalid {name} attribute")
        result[name] = value
    require(obj["class_id"] == 0 or result["helmet_color"] == "unknown",
        "Helmet color can only describe a Hardhat GT object")
    require(obj["class_id"] == 1 or result["orientation"] == "unknown",
        "Orientation can only describe a Person GT object")
    if "truncated" in attributes:
        require(type(attributes["truncated"]) is bool, "Explicit truncated tag must be boolean")
    result["truncated"] = attributes.get("truncated")  # absent remains unknown
    require(isinstance(attributes.get("notes", ""), str), "Object notes must be text")
    result["notes"] = attributes.get("notes", "")
    if obj["ignore"]:
        require(text(result["notes"]) or text(item.get("notes")),
            "An ignored object requires a human uncertainty note")
    return result


def validate_annotations(document, pack_path, *, reference_mode="strict"):
    """Validate source/objects without mutation; strict human review by default.

    Preliminary is explicit and used by a separate CLI. It accepts completed
    drafts as provisional references, never inserts signatures or changes status.
    """
    require(reference_mode in ("strict", "preliminary"), "Unknown reference validation mode")
    require(isinstance(document, dict), "Ground truth must be a JSON object")
    require(type(document.get("schema_version")) is int and document["schema_version"] == 1 and document.get("format") == GT_FORMAT,
        f"Expected {GT_FORMAT} schema_version=1; old/unannotated templates are not GT")
    require(document.get("classes") == CLASSES, "Class mapping must be exactly 0 Hardhat,1 Person,2 Safety Vest")
    require(text(document.get("annotation_policy")), "Human annotation_policy must be a nonempty string")
    pack_path = Path(pack_path).resolve()
    manifest = json.loads((pack_path / "manifest.json").read_text(encoding="utf-8"))
    expected = manifest.get("images")
    require(isinstance(expected, list) and len(expected) == 30 and manifest.get("total_frames") == 30,
        "Official evaluation requires the full frozen 30-image source manifest")
    require(all(isinstance(source, dict) and all(field in source for field in SOURCE_FIELDS)
        for source in expected), "Source manifest image metadata is incomplete")
    items = document.get("items")
    require(isinstance(items, list) and len(items) == 30,
        "Official evaluation requires all 30 verified items, without subsets")
    require(all(isinstance(item, dict) for item in items), "Every annotation item must be a mapping")
    ids = [item.get("image_id") for item in items]
    require(all(type(value) is int for value in ids) and len(set(ids)) == 30,
        "Image IDs must be distinct integers matching the source order")
    by_id = {item["image_id"]: item for item in items}
    require(set(by_id) == set(range(1, 31)), "Expected source image IDs 1..30")
    require(len({entry["image_file"] for entry in expected}) == 30
        and len({(entry["source_id"], entry["frame_index"]) for entry in expected}) == 30,
        "Source manifest contains duplicate images/frames")
    normalized = []
    images_root = (pack_path / "images").resolve()
    # Pillow is imported lazily here; neither Torch nor a detector is imported.
    from PIL.PngImagePlugin import PngImageFile
    for image_id, source in enumerate(expected, 1):
        item = by_id[image_id]
        require(all(field in item and item[field] == source[field] for field in SOURCE_FIELDS),
            f"Source metadata differs from frozen manifest for image {image_id}")
        path = (images_root / source["image_file"]).resolve()
        require(path.is_relative_to(images_root) and path.suffix.lower() == ".png", "Source must be an original pack PNG")
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == source["file_sha256"], f"Original PNG SHA mismatch: {path.name}")
        with PngImageFile(io.BytesIO(data)) as probe:
            probe.verify()
        with PngImageFile(io.BytesIO(data)) as image:
            require(image.size == (source["width"], source["height"]), "Original PNG dimensions changed")
            require(image.mode == "RGB", "Frozen source PNG must be RGB, without an implicit conversion")
            require(hashlib.sha256(image.tobytes()).hexdigest() == source["rgb_sha256"], "Original RGB pixel SHA mismatch")
        if reference_mode == "strict":
            require(item.get("annotation_status") == "verified", f"Image {image_id} is not human-verified")
            require(item.get("all_visible_target_objects_reviewed") is True,
                f"Image {image_id} review is incomplete")
        else:
            require(item.get("annotation_status") in ("draft", "submitted", "verified"),
                f"Image {image_id} has no provisional annotation work")
            require(item.get("all_visible_target_objects_reviewed") is None
                or type(item.get("all_visible_target_objects_reviewed")) is bool,
                "Provisional completeness field must be null or boolean")
        objects = item.get("objects")
        require(isinstance(objects, list), f"Image {image_id} objects must be a reviewed list, never null")
        if reference_mode == "strict":
            require(type(item.get("confirmed_empty")) is bool and item["confirmed_empty"] == (len(objects) == 0),
                "confirmed_empty must agree with all objects, including ignored objects")
            require(text(item.get("annotator")) and text(item.get("reviewer")), "Two human names are required")
            annotator = " ".join(item["annotator"].split()).casefold()
            reviewer = " ".join(item["reviewer"].split()).casefold()
            require(annotator != reviewer, "Annotator and reviewer must be distinct people")
            require(parse_date(item.get("reviewed_at")) >= parse_date(item.get("annotated_at")),
                "Review date cannot precede annotation date")
        else:
            empty = item.get("confirmed_empty")
            require(empty is None or type(empty) is bool, "Provisional confirmed_empty must be null or boolean")
            require((empty is None and bool(objects)) or
                (type(empty) is bool and empty == (len(objects) == 0)),
                "An empty provisional image requires an explicit negative confirmation")
        ids, boxes, checked_objects = set(), set(), []
        for obj in objects:
            require(isinstance(obj, dict) and text(obj.get("id")), "Every object needs a nonempty string ID")
            require(obj["id"] not in ids, "Duplicate object ID within an image")
            require(type(obj.get("class_id")) is int and obj["class_id"] in (0, 1, 2), "Invalid object class ID")
            require(type(obj.get("ignore")) is bool, "Every GT object needs an explicit ignore boolean")
            bbox = validate_bbox(obj.get("bbox"), source["width"], source["height"])
            box_key = (obj["class_id"], tuple(bbox))
            require(box_key not in boxes, "Duplicate same-class GT bbox, even with different IDs/ignore flags")
            ids.add(obj["id"]); boxes.add(box_key)
            checked_objects.append({**obj, "bbox": bbox, "attributes": normalized_attributes(obj, item)})
        relations = item.get("person_equipment_relations")
        require(relations is None or isinstance(relations, list), "Relations must be null or a human-reviewed list")
        if relations is not None:
            objects_by_id = {obj["id"]: obj for obj in checked_objects}
            owned = set()
            for relation in relations:
                require(isinstance(relation, dict), "Invalid human relation")
                person, equipment = relation.get("person_id"), relation.get("equipment_id")
                require(text(person) and text(equipment), "Relation IDs must be strings")
                require(person in objects_by_id and equipment in objects_by_id, "Relation references an unknown object")
                require(objects_by_id[person]["class_id"] == 1 and objects_by_id[equipment]["class_id"] in (0, 2),
                    "Relation classes must be Person to Hardhat/Vest")
                require(equipment not in owned, "Equipment has more than one human relation")
                owned.add(equipment)
        normalized.append({**item, "objects": checked_objects, "image_path": str(path)})
    return normalized


def iou(a, b):
    intersection = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.


def metric_counts(tp, fp, fn, ignored_predictions=0, ignored_gt=0):
    precision_denominator, recall_denominator, f1_denominator = tp + fp, tp + fn, 2 * tp + fp + fn
    return {"tp": tp, "fp": fp, "fn": fn, "support": tp + fn,
        "ignored_predictions": ignored_predictions, "ignored_gt": ignored_gt,
        "precision": tp / precision_denominator if precision_denominator else None,
        "recall": tp / recall_denominator if recall_denominator else None,
        "f1": 2 * tp / f1_denominator if f1_denominator else None,
        "precision_denominator": precision_denominator, "recall_denominator": recall_denominator,
        "f1_denominator": f1_denominator}


def match_image(objects, predictions, threshold=EVALUATION_IOU):
    """Greedy, class-aware one-to-one matching; ignored GT can absorb many boxes."""
    records, class_metrics = [], {}
    for class_id in (0, 1, 2):
        real = [obj for obj in objects if obj["class_id"] == class_id and not obj["ignore"]]
        ignored = [obj for obj in objects if obj["class_id"] == class_id and obj["ignore"]]
        ordered = sorted((pred for pred in predictions if pred["class_id"] == class_id),
            key=lambda pred: (-pred["confidence"], pred["id"]))
        matched, tp, fp, excluded = set(), 0, 0, 0
        for prediction in ordered:
            available = [(iou(prediction["bbox"], obj["bbox"]), str(obj["id"]), obj)
                for obj in real if obj["id"] not in matched]
            best = max(available, key=lambda entry: (entry[0], entry[1]), default=None)
            if best is not None and best[0] >= threshold:
                score, _, obj = best
                matched.add(obj["id"]); tp += 1
                records.append({"outcome": "tp", "class_id": class_id, "prediction": prediction,
                    "gt": obj, "iou": score, "reason": "matched_real_gt"})
                continue
            # A duplicate on a real object is not hidden by an overlapping ignore.
            duplicate = max((iou(prediction["bbox"], obj["bbox"]) for obj in real
                if obj["id"] in matched), default=0.) >= threshold
            ignored_matches = [(iou(prediction["bbox"], obj["bbox"]), str(obj["id"]), obj) for obj in ignored]
            ignored_best = max(ignored_matches, key=lambda entry: (entry[0], entry[1]), default=None)
            if not duplicate and ignored_best is not None and ignored_best[0] >= threshold:
                excluded += 1
                records.append({"outcome": "ignored_prediction", "class_id": class_id,
                    "prediction": prediction, "gt": ignored_best[2], "iou": ignored_best[0],
                    "reason": "same_class_ignore_region"})
            else:
                fp += 1
                other_class_overlap = any(obj["class_id"] != class_id and not obj["ignore"]
                    and iou(prediction["bbox"], obj["bbox"]) >= threshold for obj in objects)
                records.append({"outcome": "fp", "class_id": class_id, "prediction": prediction,
                    "gt": None, "iou": None, "reason": "duplicate_real_gt" if duplicate else
                    ("overlaps_other_class_gt" if other_class_overlap else "unmatched_prediction")})
        for obj in real:
            if obj["id"] not in matched:
                records.append({"outcome": "fn", "class_id": class_id, "prediction": None,
                    "gt": obj, "iou": None, "reason": "unmatched_real_gt"})
        class_metrics[class_id] = metric_counts(tp, fp, len(real) - tp, excluded, len(ignored))
    return class_metrics, records


def relative_area(bbox, width, height):
    area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) / (width * height)
    return "lt_0.01" if area < .01 else ("0.01_to_lt_0.10" if area < .1 else "ge_0.10")


def gt_strata(obj, width, height):
    attributes = obj.get("attributes", {})
    tags = {"occlusion": attributes.get("occlusion", "unknown"),
        "truncated": str(attributes["truncated"]).lower() if type(attributes.get("truncated")) is bool else "unknown",
        "relative_area": relative_area(obj["bbox"], width, height)}
    if obj["class_id"] == 0:
        tags["helmet_color"] = attributes.get("helmet_color", "unknown")
    if obj["class_id"] == 1:
        tags["orientation"] = attributes.get("orientation", "unknown")
    return tags


def expected_models(policy):
    """Hash actual local registry checkpoints without deserializing any weights."""
    # Keep this declaration checked against the actual application registry.
    from src.model_registry import PROFILES as registry
    models = {}
    for mode, (filename, architecture, native_size) in PROFILES.items():
        profile = registry[mode]
        require((profile.filename, profile.architecture, profile.input_size) == (filename, architecture, native_size),
            "Application model registry no longer matches the fixed evaluation protocol")
        path = profile.path.resolve()
        models[mode] = {"mode": mode, "checkpoint": filename, "architecture": architecture,
            "input_size": 640 if policy == "controlled640" else native_size,
            "profile_default_input_size": native_size, "sha256": sha256(path)}
    return models


def prediction_parameters(confidences=CONFIDENCES):
    return {"confidences": list(confidences), "nms_iou": NMS_IOU, "tracking": False,
        "device": "cpu", "threads": 4, "half": False, "augment": False, "rect": False,
        "agnostic_nms": False, "max_det": 300}


def prediction_code_sha():
    return {name: sha256(ROOT / name) for name in ("src/detector.py", "src/utils.py", "src/model_registry.py")}


def configure_local_inference_cache(root=ROOT):
    """Only this evaluation process; called after GT gate, before Torch import."""
    import tempfile
    cache = (Path(root).resolve() / ".cache")
    directories = {"TEMP": cache / "tmp", "TMP": cache / "tmp", "TMPDIR": cache / "tmp",
        "TORCH_HOME": cache / "torch", "YOLO_CONFIG_DIR": cache / "ultralytics",
        "MPLCONFIGDIR": cache / "matplotlib"}
    for name, path in directories.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    # Pillow/other validation imports may already have cached gettempdir() on C:.
    # Update the Python process cache too; no user/system environment is changed.
    tempfile.tempdir = str(directories["TEMP"])
    return {name: str(path) for name, path in directories.items()}


def validate_predictions(archive, items, pack_manifest_sha, models, policy, expected_code_sha, *, confidences=CONFIDENCES):
    require(isinstance(archive, dict) and type(archive.get("schema_version")) is int and archive["schema_version"] == 1
        and archive.get("format") == PREDICTION_FORMAT, "Unsupported prediction archive format")
    require(archive.get("classes") == CLASSES and archive.get("pack_manifest_sha256") == pack_manifest_sha,
        "Prediction archive class mapping/source manifest mismatch")
    require(archive.get("resolution_policy") == policy and archive.get("models") == models,
        "Prediction archive checkpoint SHA/profile/resolution mismatch")
    require(archive.get("parameters") == prediction_parameters(confidences), "Prediction archive inference parameters differ")
    require(archive.get("prediction_code_sha256") == expected_code_sha, "Prediction archive preprocessing/detector code SHA differs")
    rows = archive.get("items")
    expected_count = len(items) * len(PROFILES) * len(confidences)
    require(isinstance(rows, list) and len(rows) == expected_count,
        f"Expected {expected_count} predictions with exactly the requested operating points")
    expected_keys = {(item["image_id"], mode, confidence) for item in items for mode in PROFILES for confidence in confidences}
    by_image = {item["image_id"]: item for item in items}
    by_key = {}
    for row in rows:
        require(isinstance(row, dict), "Prediction archive row must be a mapping")
        require(type(row.get("image_id")) is int and isinstance(row.get("mode"), str)
            and finite_number(row.get("confidence")), "Invalid prediction configuration types")
        key = (row.get("image_id"), row.get("mode"), row.get("confidence"))
        require(key in expected_keys and key not in by_key, "Missing, duplicate or unexpected prediction configuration")
        item, model = by_image[key[0]], models[key[1]]
        require(all(row.get(field) == item[field] for field in SOURCE_FIELDS), "Prediction row source SHA/frame metadata mismatch")
        require(row.get("model") == model and row.get("nms_iou") == NMS_IOU, "Prediction row model/parameters differ")
        proof = row.get("actual_forward", {})
        require(proof.get("shape") == [1, 3, model["input_size"], model["input_size"]]
            and proof.get("device") == "cpu" and proof.get("dtype") == "torch.float32"
            and proof.get("threads") == 4, "Prediction row lacks matching actual CPU/FP32/shape/thread proof")
        detections = row.get("detections")
        require(isinstance(detections, list), "Prediction detections must be a list")
        ids = set()
        for detection in detections:
            require(isinstance(detection, dict) and text(detection.get("id")) and detection["id"] not in ids,
                "Prediction IDs must be distinct within a frame")
            ids.add(detection["id"])
            require(type(detection.get("class_id")) is int and detection["class_id"] in (0, 1, 2), "Invalid prediction class")
            require(finite_number(detection.get("confidence")) and key[2] <= detection["confidence"] <= 1,
                "Prediction confidence is invalid or below its requested threshold")
            validate_bbox(detection.get("bbox"), item["width"], item["height"])
        by_key[key] = row
    require(set(by_key) == expected_keys, "Prediction archive is incomplete")
    return by_key


def infer_after_gt_gate(items, models, policy, output, pack_sha, *, confidences=CONFIDENCES,
        reference_kind="human_verified", progress=None):
    """Infer only after the caller's explicit strict or preliminary reference gate."""
    runtime_cache = configure_local_inference_cache()
    import torch
    from src.detector import PPEDetector, _CPU_RUNTIME_LOCK
    from src.model_registry import freeze_metadata
    from src.utils import load_image
    from scripts.benchmark_v3_resolution import ForwardVerifier
    class EvaluationDetector(PPEDetector):
        def __init__(self, mode):
            super().__init__(mode=mode, threads=4)
            native = self.input_size
            size = models[mode]["input_size"]
            with _CPU_RUNTIME_LOCK, self._lock:
                self._profile = replace(self.profile, input_size=size)
                self._input_size = size
                self._metadata = freeze_metadata({**self.metadata, "input_size": size,
                    "profile_default_input_size": native,
                    "resolution_scope": reference_kind + "_external_evaluation_" + policy})
    archive = {"format": PREDICTION_FORMAT, "schema_version": 1, "created_at": now(),
        "classes": CLASSES, "pack_manifest_sha256": pack_sha, "resolution_policy": policy,
        "models": models, "parameters": prediction_parameters(confidences), "reference_kind": reference_kind,
        "prediction_code_sha256": prediction_code_sha(), "runtime_cache": runtime_cache, "items": []}
    with (output / "predictions.incremental.jsonl").open("x", encoding="utf-8") as handle:
        for mode in PROFILES:
            if progress:
                progress(f"Loading {mode}: {models[mode]['checkpoint']} at {models[mode]['input_size']} on CPU4")
            detector = EvaluationDetector(mode)
            require(detector.metadata["sha256"] == models[mode]["sha256"]
                and detector.metadata["architecture"] == models[mode]["architecture"]
                and detector.metadata["mode"] == mode and detector.threads == 4,
                "Actual loaded detector differs from the fixed registry")
            verifier = ForwardVerifier(torch, detector, 4)
            try:
                for image_index, item in enumerate(items, 1):
                    data = Path(item["image_path"]).read_bytes()
                    require(hashlib.sha256(data).hexdigest() == item["file_sha256"], "Source PNG changed after GT gate")
                    rgb = load_image(data)
                    require(hashlib.sha256(rgb.tobytes()).hexdigest() == item["rgb_sha256"], "Source RGB changed after GT gate")
                    for confidence in confidences:
                        verifier.begin()
                        inference = detector.predict(rgb, confidence, NMS_IOU)
                        proof = verifier.finish(confidence)
                        row = {"image_id": item["image_id"], **{name: item[name] for name in SOURCE_FIELDS},
                            "mode": mode, "model": models[mode], "confidence": confidence,
                            "nms_iou": NMS_IOU, "actual_forward": proof,
                            "detections": [asdict(detection) for detection in inference.detections]}
                        archive["items"].append(row)
                        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"); handle.flush()
                    del rgb
                    if progress and (image_index % 10 == 0 or image_index == len(items)):
                        progress(f"{mode}: {image_index}/{len(items)} images; {len(archive['items'])} prediction cases recorded")
            finally:
                verifier.close()
            del verifier, detector
    atomic_json(output / "predictions.json", archive)
    return archive


def evaluate(items, predictions, models, policy, *, confidences=CONFIDENCES):
    results, errors, strata_rows, fp_size_rows = [], [], [], []
    for mode in PROFILES:
        for confidence in confidences:
            totals = {class_id: {name: 0 for name in ("tp", "fp", "fn", "ignored_predictions", "ignored_gt")} for class_id in (0, 1, 2)}
            strata, fp_sizes = {}, {}
            for item in items:
                row = predictions[(item["image_id"], mode, confidence)]
                metrics, records = match_image(item["objects"], row["detections"])
                prefix = {"mode": mode, "input_size": models[mode]["input_size"], "resolution_policy": policy,
                    "confidence": confidence, "nms_iou": NMS_IOU, "evaluation_iou": EVALUATION_IOU,
                    "image_id": item["image_id"], "image_file": item["image_file"],
                    "source_id": item["source_id"], "frame_index": item["frame_index"]}
                for class_id, values in metrics.items():
                    for name in totals[class_id]:
                        totals[class_id][name] += values[name]
                for obj in item["objects"]:
                    for tag, value in gt_strata(obj, item["width"], item["height"]).items():
                        bucket = strata.setdefault((obj["class_id"], tag, value), {"tp": 0, "fn": 0, "ignored_gt": 0})
                        if obj["ignore"]:
                            bucket["ignored_gt"] += 1
                for record in records:
                    errors.append({**prefix, **record})
                    if record["outcome"] in ("tp", "fn"):
                        obj = record["gt"]
                        for tag, value in gt_strata(obj, item["width"], item["height"]).items():
                            strata[(obj["class_id"], tag, value)][record["outcome"]] += 1
                    if record["outcome"] == "fp":
                        bucket = (record["class_id"], relative_area(record["prediction"]["bbox"], item["width"], item["height"]))
                        fp_sizes[bucket] = fp_sizes.get(bucket, 0) + 1
            config = {"mode": mode, "input_size": models[mode]["input_size"], "resolution_policy": policy,
                "checkpoint": models[mode]["checkpoint"], "model_sha256": models[mode]["sha256"],
                "confidence": confidence, "nms_iou": NMS_IOU, "evaluation_iou": EVALUATION_IOU}
            for class_id, values in totals.items():
                results.append({**config, "class_id": class_id, "class_name": CLASSES[str(class_id)],
                    **metric_counts(**values)})
            for (class_id, tag, value), values in sorted(strata.items()):
                support = values["tp"] + values["fn"]
                strata_rows.append({**config, "class_id": class_id, "class_name": CLASSES[str(class_id)],
                    "tag": tag, "value": value, **values, "support": support,
                    "recall": values["tp"] / support if support else None,
                    "fp": None, "precision": None, "f1": None,
                    "fp_attribution": "unattributable_to_human_gt_tags; use global FP counts"})
            for (class_id, area_bin), count in sorted(fp_sizes.items()):
                fp_size_rows.append({**config, "class_id": class_id, "class_name": CLASSES[str(class_id)],
                    "predicted_box_relative_area_bin": area_bin, "fp": count,
                    "scope": "Prediction geometry only; not a GT-tag stratum"})
    return {"class_metrics": results, "per_object_records": errors,
        "gt_tag_strata": strata_rows, "false_positive_predicted_size": fp_size_rows}


def write_csv(path, rows):
    with Path(path).open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def run(args):
    annotation_bytes = args.annotations.read_bytes()
    document = json.loads(annotation_bytes)
    # This gate must precede output creation, archive reading and any model work.
    items = validate_annotations(document, args.pack)
    gt_sha = hashlib.sha256(annotation_bytes).hexdigest()
    pack_sha = sha256(args.pack / "manifest.json")
    if args.validate_only:
        print(json.dumps({"status": "all_30_human_verified_gate_passed", "verified_images": 30,
            "ground_truth_sha256": gt_sha, "pack_manifest_sha256": pack_sha,
            "inference_executed": False, "metrics_computed": False}, indent=2))
        return 0
    require(bool(args.infer) != bool(args.predictions), "Select exactly one of --infer or --predictions after GT validation")
    require(args.output is not None, "A new --output directory is required for evaluation")
    require(not args.output.exists(), "Refusing an existing output directory")
    models = expected_models(args.resolution_policy)
    code_sha = prediction_code_sha()
    archive = None
    archive_sha = None
    if args.predictions:
        archive_bytes = args.predictions.read_bytes()
        archive_sha = hashlib.sha256(archive_bytes).hexdigest()
        archive = json.loads(archive_bytes)
        prediction_rows = validate_predictions(archive, items, pack_sha, models, args.resolution_policy, code_sha)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": 1, "status": "running", "created_at": now(),
        "ground_truth": {"path": str(args.annotations.resolve()), "sha256": gt_sha,
            "format": GT_FORMAT, "verified_images": 30, "annotation_policy": document["annotation_policy"],
            "review_gate_limit": "Names and dates enforce procedure; software cannot certify that two humans actually reviewed every box"},
        "pack": {"path": str(args.pack.resolve()), "manifest_sha256": pack_sha,
            "images": [{"image_id": item["image_id"], **{name: item[name] for name in SOURCE_FIELDS}} for item in items]},
        "models": models, "resolution_policy": args.resolution_policy,
        "parameters": prediction_parameters(), "evaluation_iou": EVALUATION_IOU,
        "matching_rule": MATCHING_RULE, "prediction_code_sha256": code_sha,
        "script_sha256": sha256(__file__), "mode": "fresh_inference" if args.infer else "exact_provenance_archive",
        "archive_source": {"path": str(args.predictions.resolve()), "sha256": archive_sha} if args.predictions else None}
    atomic_json(output / "manifest.json", manifest)
    try:
        if args.infer:
            archive = infer_after_gt_gate(items, models, args.resolution_policy, output, pack_sha)
            manifest["process_runtime_cache"] = archive["runtime_cache"]
            prediction_rows = validate_predictions(archive, items, pack_sha, models, args.resolution_policy, code_sha)
        require(sha256(args.annotations) == gt_sha and sha256(args.pack / "manifest.json") == pack_sha,
            "Ground truth or source manifest changed during evaluation")
        require(not args.predictions or sha256(args.predictions) == archive_sha,
            "Prediction archive changed during evaluation")
        # Recheck image bytes and source correspondence before publishing metrics.
        validate_annotations(document, args.pack)
        require(expected_models(args.resolution_policy) == models and prediction_code_sha() == code_sha,
            "Checkpoint or inference source changed during evaluation")
        result = evaluate(items, prediction_rows, models, args.resolution_policy)
        write_csv(output / "class_metrics.csv", result["class_metrics"])
        if result["gt_tag_strata"]:
            write_csv(output / "gt_tag_strata.csv", result["gt_tag_strata"])
        if result["false_positive_predicted_size"]:
            write_csv(output / "false_positive_predicted_size.csv", result["false_positive_predicted_size"])
        atomic_json(output / "per_object_errors.json", {"schema_version": 1, "ground_truth_sha256": gt_sha,
            "matching_rule": MATCHING_RULE, "evaluation_iou": EVALUATION_IOU,
            "records_include": ["tp", "fp", "fn", "ignored_prediction"], "records": result.pop("per_object_records")})
        atomic_json(output / "summary.json", {"schema_version": 1, "status": "completed", "completed_at": now(),
            "ground_truth_sha256": gt_sha, "annotation_policy": document["annotation_policy"],
            "verified_images": 30, "prediction_cases": len(prediction_rows), "models": models,
            "resolution_policy": args.resolution_policy, "evaluation_iou": EVALUATION_IOU,
            "nms_iou": NMS_IOU, "matching_rule": MATCHING_RULE,
            "metric_definition": {"precision": "TP/(TP+FP)", "recall": "TP/(TP+FN)",
                "f1": "2TP/(2TP+FP+FN)", "zero_denominator": "null (N/A), never an invented zero or one",
                "true_negatives": "not defined or counted for object detection"},
            "strata_policy": "One global matching per image/class; GT tags split TP/FN only. FP cannot inherit a missed object's color/orientation/occlusion. Stratum precision/F1 are null; global FP remain counted.",
            "limitations": "Fixed confidence operating points at IoU0.50; not COCO mAP. Thirty selected/correlated frames, partly model-triggered, are not a random industrial validation set. This measures class detection, not PPE ownership, tracking identity or real compliance.",
            **result})
        manifest.update({"status": "completed", "completed_at": now(), "prediction_cases": len(prediction_rows),
            "result_sha256": {path.name: sha256(path) for path in output.iterdir() if path.is_file() and path.name != "manifest.json"}})
        atomic_json(output / "manifest.json", manifest)
        print(json.dumps({"status": "completed", "verified_images": 30, "prediction_cases": 180,
            "class_metric_rows": len(result["class_metrics"]), "output": str(output)}, indent=2))
        return 0
    except BaseException as exc:
        manifest.update({"status": "failed", "failed_at": now(), "error": f"{type(exc).__name__}: {exc}"})
        atomic_json(output / "manifest.json", manifest)
        raise


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--annotations", type=Path, required=True, help="Human-verified annotation JSON; blank/draft files are refused")
    result.add_argument("--pack", type=Path, default=ROOT / "outputs/final-validation-20261210/annotation-pack")
    result.add_argument("--validate-only", action="store_true", help="Validate all30 verified GT and original hashes; no inference, metrics or output")
    group = result.add_mutually_exclusive_group()
    group.add_argument("--predictions", type=Path, help="Full archive with exact source/checkpoint/parameter/actual-forward provenance")
    group.add_argument("--infer", action="store_true", help="Explicitly run V1/V2/V3 CPU4 only after the complete human GT gate")
    result.add_argument("--resolution-policy", choices=("native", "controlled640"), default="native",
        help="native=Fast416/Balanced640/Detailed640; controlled640 is a separate explicitly labelled comparison")
    result.add_argument("--output", type=Path, help="New evaluation directory; no overwrite")
    return result


if __name__ == "__main__":
    try:
        raise SystemExit(run(parser().parse_args()))
    except (AnnotationValidationError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"Evaluation refused: {exc}", file=sys.stderr)
        raise SystemExit(2)
