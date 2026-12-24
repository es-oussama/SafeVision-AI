"""Synthetic, explicitly labelled unit fixtures; never real human ground truth."""
from copy import deepcopy
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import evaluate_human_annotations as evaluation


def obj(object_id="H1", class_id=0, bbox=(1, 1, 10, 10), ignore=False, **attributes):
    return {"id": object_id, "class_id": class_id, "bbox": list(bbox),
        "ignore": ignore, "attributes": attributes}


def pred(object_id="D001", class_id=0, bbox=(1, 1, 10, 10), confidence=.9):
    return {"id": object_id, "class_id": class_id, "bbox": list(bbox), "confidence": confidence}


class MatchingTests(unittest.TestCase):
    def test_confidence_order_one_to_one_duplicate_fp_and_unmatched_gt_fn(self):
        ground_truth = [obj("H1"), obj("H2", bbox=(14, 1, 23, 10))]
        predictions = [pred("lower", confidence=.6), pred("higher", confidence=.9)]
        metrics, records = evaluation.match_image(ground_truth, predictions)
        self.assertEqual((metrics[0]["tp"], metrics[0]["fp"], metrics[0]["fn"]), (1, 1, 1))
        self.assertEqual([record["prediction"]["id"] for record in records if record["outcome"] == "tp"], ["higher"])
        self.assertEqual(next(record for record in records if record["outcome"] == "fp")["reason"], "duplicate_real_gt")
        self.assertEqual(metrics[0]["precision"], .5)
        self.assertEqual(metrics[0]["recall"], .5)
        self.assertEqual(metrics[0]["f1"], .5)

    def test_highest_iou_free_gt_is_used_before_ignores_and_duplicates_stay_fp(self):
        objects = [obj("real", bbox=(0, 0, 10, 10)),
            obj("uncertain", bbox=(0, 0, 20, 10), ignore=True, notes="synthetic uncertainty")]
        predictions = [pred("TP", bbox=(0, 0, 10, 10), confidence=.9),
            pred("duplicate", bbox=(0, 0, 10, 10), confidence=.8),
            pred("ignored", bbox=(10, 0, 20, 10), confidence=.7)]
        metrics, records = evaluation.match_image(objects, predictions)
        self.assertEqual((metrics[0]["tp"], metrics[0]["fp"], metrics[0]["fn"],
            metrics[0]["ignored_predictions"], metrics[0]["ignored_gt"]), (1, 1, 0, 1, 1))
        self.assertEqual([record["outcome"] for record in records], ["tp", "fp", "ignored_prediction"])
        self.assertEqual(records[-1]["iou"], .5)  # inclusive evaluation threshold

    def test_class_confusion_is_fp_and_fn_not_a_cross_class_match(self):
        metrics, records = evaluation.match_image([obj()], [pred(class_id=2)])
        self.assertEqual(metrics[0]["fn"], 1)
        self.assertEqual(metrics[2]["fp"], 1)
        self.assertTrue(any(record["reason"] == "overlaps_other_class_gt" for record in records))

    def test_ignore_only_excludes_same_class_and_can_exclude_multiple_predictions(self):
        ignored = obj(ignore=True, notes="synthetic uncertainty")
        metrics, _ = evaluation.match_image([ignored], [pred("a"), pred("b"), pred("person", class_id=1)])
        self.assertEqual(metrics[0]["ignored_predictions"], 2)
        self.assertEqual(metrics[0]["tp"], 0)
        self.assertEqual(metrics[0]["fn"], 0)
        self.assertEqual(metrics[1]["fp"], 1)

    def test_iou_is_not_nms_and_zero_denominators_are_explicit(self):
        self.assertEqual(evaluation.EVALUATION_IOU, .50)
        self.assertEqual(evaluation.NMS_IOU, .45)
        empty = evaluation.metric_counts(0, 0, 0)
        self.assertIsNone(empty["precision"])
        self.assertIsNone(empty["recall"])
        self.assertIsNone(empty["f1"])
        missed = evaluation.metric_counts(0, 0, 2)
        self.assertIsNone(missed["precision"])
        self.assertEqual((missed["recall"], missed["f1"]), (0., 0.))
        hallucinated = evaluation.metric_counts(0, 2, 0)
        self.assertIsNone(hallucinated["recall"])
        self.assertEqual((hallucinated["precision"], hallucinated["f1"]), (0., 0.))

    def test_gt_tag_strata_do_not_inherit_false_positive_colors(self):
        item = {"image_id": 1, "image_file": "synthetic.png", "source_id": "synthetic",
            "frame_index": 0, "width": 100, "height": 100,
            "objects": [obj("dark", helmet_color="dark"),
                obj("light", bbox=(30, 30, 40, 40), helmet_color="light")]}
        models = {mode: {"input_size": profile[2], "checkpoint": profile[0], "sha256": "synthetic"}
            for mode, profile in evaluation.PROFILES.items()}
        predictions = {(1, mode, confidence): {"detections": [pred(), pred("fp", bbox=(60, 60, 70, 70))]}
            for mode in models for confidence in evaluation.CONFIDENCES}
        result = evaluation.evaluate([item], predictions, models, "native")
        dark = next(row for row in result["gt_tag_strata"] if row["tag"] == "helmet_color" and row["value"] == "dark")
        light = next(row for row in result["gt_tag_strata"] if row["tag"] == "helmet_color" and row["value"] == "light")
        self.assertEqual((dark["tp"], dark["fn"], dark["recall"]), (1, 0, 1.))
        self.assertEqual((light["tp"], light["fn"], light["recall"]), (0, 1, 0.))
        self.assertIsNone(dark["fp"])
        self.assertIsNone(dark["precision"])
        self.assertEqual(result["class_metrics"][0]["fp"], 1)
        self.assertEqual(evaluation.gt_strata(obj(), 100, 100)["truncated"], "unknown")


class AnnotationGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PIL import Image
        cls.temporary = tempfile.TemporaryDirectory()
        cls.pack = Path(cls.temporary.name)
        (cls.pack / "images").mkdir()
        sources, items = [], []
        for index in range(30):
            image = Image.new("RGB", (24, 24), (index, index + 1, index + 2))
            path = cls.pack / "images" / f"synthetic-frame-{index:06d}.png"
            image.save(path)
            source = {"image_file": path.name, "file_sha256": evaluation.sha256(path),
                "width": 24, "height": 24, "rgb_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                "source_id": "synthetic_unit_fixture_not_real_dataset", "source_video_sha256": "a" * 64,
                "frame_index": index, "timestamp_seconds": float(index),
                "selection_type": "synthetic_unit_test", "selection_reasons": ["not a real annotated image"]}
            sources.append(source)
            items.append({"image_id": index + 1, **source, "annotation_status": "verified",
                "objects": [obj()], "confirmed_empty": False, "all_visible_target_objects_reviewed": True,
                "annotator": "Synthetic test actor A", "reviewer": "Synthetic test actor B",
                "annotated_at": "2026-12-13T12:00:00Z", "reviewed_at": "2026-12-13T13:00:00+00:00",
                "person_equipment_relations": None, "notes": "SYNTHETIC UNIT TEST ONLY"})
        (cls.pack / "manifest.json").write_text(json.dumps({"total_frames": 30, "images": sources}), encoding="utf-8")
        cls.document = {"schema_version": 1, "format": evaluation.GT_FORMAT, "classes": evaluation.CLASSES,
            "annotation_policy": "Synthetic unit test fixture only, not a real human convention",
            "items": items}

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_complete_gate_preserves_unknown_attributes_without_mutating_document(self):
        document = deepcopy(self.document)
        verified = evaluation.validate_annotations(document, self.pack)
        self.assertEqual(len(verified), 30)
        self.assertEqual(verified[0]["objects"][0]["attributes"]["helmet_color"], "unknown")
        self.assertIsNone(verified[0]["objects"][0]["attributes"]["truncated"])
        self.assertEqual(document, self.document)

    def test_unverified_null_incomplete_and_empty_without_confirmation_are_refused(self):
        for field, value in (("annotation_status", "draft"), ("annotation_status", "submitted"),
                ("objects", None), ("all_visible_target_objects_reviewed", False),
                ("reviewer", None), ("reviewed_at", None), ("confirmed_empty", True)):
            with self.subTest(field=field, value=value):
                document = deepcopy(self.document); document["items"][0][field] = value
                with self.assertRaises(evaluation.AnnotationValidationError):
                    evaluation.validate_annotations(document, self.pack)
        document = deepcopy(self.document); document["items"][0]["objects"] = []
        with self.assertRaises(evaluation.AnnotationValidationError):
            evaluation.validate_annotations(document, self.pack)
        document["items"][0]["confirmed_empty"] = True
        self.assertEqual(evaluation.validate_annotations(document, self.pack)[0]["objects"], [])

    def test_human_policy_names_timezone_and_second_review_are_required(self):
        for mutate in (lambda d: d.update(annotation_policy=None),
                lambda d: d.update(annotation_policy="  "),
                lambda d: d["items"][0].update(reviewer="  SYNTHETIC test actor A "),
                lambda d: d["items"][0].update(annotated_at="2026-12-13T12:00:00"),
                lambda d: d["items"][0].update(reviewed_at="2026-12-12T12:00:00Z")):
            document = deepcopy(self.document); mutate(document)
            with self.assertRaises(evaluation.AnnotationValidationError):
                evaluation.validate_annotations(document, self.pack)

    def test_all_30_items_unique_and_frozen_provenance_required(self):
        changes = [("frame_index", 999), ("source_video_sha256", "wrong-source"),
            ("file_sha256", "wrong-bytes"), ("rgb_sha256", "wrong-pixels"),
            ("image_file", "wrong.png"), ("width", 999)]
        for field, value in changes:
            with self.subTest(field=field):
                document = deepcopy(self.document); document["items"][0][field] = value
                with self.assertRaises(evaluation.AnnotationValidationError):
                    evaluation.validate_annotations(document, self.pack)
        for mutation in (lambda d: d["items"].pop(),
                lambda d: d["items"].__setitem__(1, deepcopy(d["items"][0])),
                lambda d: d.update(classes={"0": "Person", "1": "Hardhat", "2": "Safety Vest"})):
            document = deepcopy(self.document); mutation(document)
            with self.assertRaises(evaluation.AnnotationValidationError):
                evaluation.validate_annotations(document, self.pack)

    def test_invalid_bboxes_classes_ignore_flags_and_duplicate_annotations_refused(self):
        variants = [obj(bbox=(0, 0, 0, 5)), obj(bbox=(-1, 0, 5, 5)), obj(bbox=(0, 0, 25, 5)),
            obj(bbox=(0, 0, float("nan"), 5)), obj(bbox=(False, 0, 5, 5)),
            {**obj(), "class_id": 3}, {**obj(), "class_id": True}, {**obj(), "ignore": 1}]
        for candidate in variants:
            document = deepcopy(self.document); document["items"][0]["objects"] = [candidate]
            with self.assertRaises(evaluation.AnnotationValidationError):
                evaluation.validate_annotations(document, self.pack)
        for other in (obj(), obj("different-id"), obj("different-id", ignore=True)):
            document = deepcopy(self.document); document["items"][0]["objects"].append(other)
            with self.assertRaises(evaluation.AnnotationValidationError):
                evaluation.validate_annotations(document, self.pack)

    def test_ignored_objects_are_not_confirmed_empty_and_need_uncertainty_notes(self):
        document = deepcopy(self.document)
        document["items"][0].update(objects=[obj(ignore=True)], confirmed_empty=False, notes="")
        with self.assertRaises(evaluation.AnnotationValidationError):
            evaluation.validate_annotations(document, self.pack)
        document["items"][0]["objects"][0]["attributes"]["notes"] = "Synthetic uncertain boundary"
        self.assertTrue(evaluation.validate_annotations(document, self.pack)[0]["objects"][0]["ignore"])
        document["items"][0]["confirmed_empty"] = True
        with self.assertRaises(evaluation.AnnotationValidationError):
            evaluation.validate_annotations(document, self.pack)

    def test_png_changed_on_disk_is_rejected_even_if_annotation_metadata_matches(self):
        path = self.pack / "images" / self.document["items"][0]["image_file"]
        original = path.read_bytes()
        try:
            path.write_bytes(original + b"altered")
            with self.assertRaises(evaluation.AnnotationValidationError):
                evaluation.validate_annotations(deepcopy(self.document), self.pack)
        finally:
            path.write_bytes(original)

    def test_relation_classes_and_unique_equipment_owner_are_checked(self):
        document = deepcopy(self.document)
        document["items"][0]["person_equipment_relations"] = [{"person_id": "H1", "equipment_id": "H1"}]
        with self.assertRaises(evaluation.AnnotationValidationError):
            evaluation.validate_annotations(document, self.pack)

    def test_gt_gate_precedes_output_archive_and_any_inference(self):
        document = deepcopy(self.document); document["items"][0]["annotation_status"] = "draft"
        annotation_path = self.pack / "unverified-test.json"
        annotation_path.write_text(json.dumps(document), encoding="utf-8")
        output = self.pack / "must-not-exist"
        args = SimpleNamespace(annotations=annotation_path, pack=self.pack, validate_only=False,
            infer=True, predictions=None, output=output, resolution_policy="native")
        with patch.object(evaluation, "infer_after_gt_gate", side_effect=AssertionError("Inference must not run")), \
                patch.object(evaluation, "expected_models", side_effect=AssertionError("No model operation before GT gate")), \
                patch.object(evaluation, "configure_local_inference_cache", side_effect=AssertionError("No cache creation before GT gate")):
            with self.assertRaises(evaluation.AnnotationValidationError):
                evaluation.run(args)
        self.assertFalse(output.exists())

    def test_validation_only_never_configures_caches_or_models(self):
        annotation_path = self.pack / "synthetic-unit-validate-only.json"
        annotation_path.write_text(json.dumps(self.document), encoding="utf-8")
        args = SimpleNamespace(annotations=annotation_path, pack=self.pack, validate_only=True)
        with patch.object(evaluation, "configure_local_inference_cache", side_effect=AssertionError("Validation cannot create caches")), \
                patch.object(evaluation, "expected_models", side_effect=AssertionError("Validation cannot load/hash models")), \
                redirect_stdout(io.StringIO()):
            self.assertEqual(evaluation.run(args), 0)

    def test_future_inference_cache_stays_under_workspace_and_updates_cached_tempdir_only_in_process(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.dict(os.environ, {}, clear=False), patch.object(tempfile, "tempdir", "C:/old-cached-temp"):
                directories = evaluation.configure_local_inference_cache(root)
                for name, value in directories.items():
                    self.assertEqual(os.environ[name], value)
                    self.assertTrue(Path(value).is_relative_to(root.resolve() / ".cache"))
                    self.assertTrue(Path(value).is_dir())
                self.assertEqual(tempfile.gettempdir(), str(root.resolve() / ".cache/tmp"))
                self.assertEqual(set((root / ".cache").iterdir()),
                    {root / ".cache" / name for name in ("tmp", "torch", "ultralytics", "matplotlib")})

    def test_cli_refusal_has_nonzero_exit_and_never_creates_output(self):
        document = deepcopy(self.document); document["annotation_policy"] = None
        annotation_path = self.pack / "blank-policy-cli-test.json"
        annotation_path.write_text(json.dumps(document), encoding="utf-8")
        output = self.pack / "cli-must-not-exist"
        result = subprocess.run([sys.executable, "-B", str(Path(evaluation.__file__)),
            "--annotations", str(annotation_path), "--pack", str(self.pack),
            "--infer", "--output", str(output)], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Evaluation refused", result.stderr)
        self.assertNotIn('"precision"', result.stdout)
        self.assertFalse(output.exists())

    def make_archive(self):
        items = evaluation.validate_annotations(deepcopy(self.document), self.pack)
        models = {mode: {"mode": mode, "checkpoint": profile[0], "architecture": profile[1],
            "input_size": profile[2], "profile_default_input_size": profile[2], "sha256": mode + "-test-sha"}
            for mode, profile in evaluation.PROFILES.items()}
        archive = {"schema_version": 1, "format": evaluation.PREDICTION_FORMAT,
            "classes": evaluation.CLASSES, "pack_manifest_sha256": "test-pack-sha", "models": models,
            "resolution_policy": "native", "parameters": evaluation.prediction_parameters(),
            "prediction_code_sha256": {"test": "code-sha"}, "items": []}
        for item in items:
            for mode, model in models.items():
                for confidence in evaluation.CONFIDENCES:
                    archive["items"].append({"image_id": item["image_id"],
                        **{field: item[field] for field in evaluation.SOURCE_FIELDS}, "mode": mode,
                        "model": model, "confidence": confidence, "nms_iou": .45,
                        "actual_forward": {"shape": [1, 3, model["input_size"], model["input_size"]],
                            "device": "cpu", "dtype": "torch.float32", "threads": 4},
                        "detections": [pred()]})
        return archive, items, models

    def test_exact_archive_matches_and_changed_source_model_params_shape_are_refused(self):
        archive, items, models = self.make_archive()
        def validate(candidate):
            return evaluation.validate_predictions(candidate, items, "test-pack-sha", models, "native", {"test": "code-sha"})
        self.assertEqual(len(validate(archive)), 180)
        mutations = [lambda a: a["items"][0].update(frame_index=1234),
            lambda a: a["items"][0].update(source_video_sha256="wrong"),
            lambda a: a["items"][0].update(rgb_sha256="wrong"),
            lambda a: a["items"][0].update(file_sha256="wrong"),
            lambda a: a["items"][0]["model"].update(sha256="other-checkpoint"),
            lambda a: a["parameters"].update(nms_iou=.50),
            lambda a: a["items"][0]["actual_forward"].update(shape=[1, 3, 640, 640]),
            lambda a: a["items"][0]["actual_forward"].update(threads=7),
            lambda a: a["items"][0]["detections"][0].update(confidence=.10),
            lambda a: a["items"].pop()]
        for mutation in mutations:
            candidate = deepcopy(archive); mutation(candidate)
            with self.assertRaises(evaluation.AnnotationValidationError):
                validate(candidate)

    def test_synthetic_archive_end_to_end_exports_counts_nulls_and_exact_gt_binding(self):
        archive, items, models = self.make_archive()
        archive["pack_manifest_sha256"] = evaluation.sha256(self.pack / "manifest.json")
        annotation_path = self.pack / "synthetic-unit-gt.json"
        annotation_path.write_text(json.dumps(self.document), encoding="utf-8")
        archive_path = self.pack / "synthetic-unit-predictions.json"
        archive_path.write_text(json.dumps(archive), encoding="utf-8")
        output = self.pack / "synthetic-unit-evaluation-not-real-results"
        args = SimpleNamespace(annotations=annotation_path, pack=self.pack, validate_only=False,
            infer=False, predictions=archive_path, output=output, resolution_policy="native")
        with patch.object(evaluation, "expected_models", return_value=models), \
                patch.object(evaluation, "prediction_code_sha", return_value={"test": "code-sha"}), \
                patch.object(evaluation, "infer_after_gt_gate", side_effect=AssertionError("Archive evaluation cannot infer")), \
                redirect_stdout(io.StringIO()):
            self.assertEqual(evaluation.run(args), 0)
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(len(summary["class_metrics"]), 18)
        self.assertEqual(summary["ground_truth_sha256"], evaluation.sha256(annotation_path))
        hardhats = [row for row in summary["class_metrics"] if row["class_id"] == 0]
        self.assertTrue(all(row["tp"] == 30 and row["fp"] == row["fn"] == 0 and row["f1"] == 1. for row in hardhats))
        people = [row for row in summary["class_metrics"] if row["class_id"] == 1]
        self.assertTrue(all(row["support"] == 0 and row["recall"] is None and row["f1"] is None for row in people))
        self.assertTrue((output / "class_metrics.csv").is_file())
        errors = json.loads((output / "per_object_errors.json").read_text(encoding="utf-8"))
        self.assertEqual(len(errors["records"]), 180)
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "completed")
        self.assertEqual(manifest["archive_source"]["sha256"], evaluation.sha256(archive_path))


if __name__ == "__main__":
    unittest.main()
