"""External resolution study contracts, using no Torch, weights or inference."""
from dataclasses import dataclass
from copy import deepcopy
from pathlib import Path
from threading import Lock, RLock
from types import MappingProxyType, ModuleType, SimpleNamespace
import unittest

from scripts import benchmark_v3_resolution as study


@dataclass(frozen=True)
class FakeProfile:
    key: str = "detailed"
    filename: str = "best_v3.pt"
    architecture: str = "YOLOv8s"
    input_size: int = 640
    path: Path = Path("models/best_v3.pt")


class FakeBaseDetector:
    loads = 0

    def __init__(self, *, mode, threads):
        if mode != "detailed":
            raise AssertionError("The study must load the actual Detailed family")
        type(self).loads += 1
        self._profile = FakeProfile()
        self._input_size = 640
        self._lock = Lock()
        self._metadata = MappingProxyType({"input_size": 640, "sha256": "unchanged-weights",
            "architecture": "YOLOv8s", "threads": threads, "checkpoint": "best_v3.pt"})

    profile = property(lambda self: self._profile)
    input_size = property(lambda self: self._input_size)
    metadata = property(lambda self: self._metadata)


class ResolutionRunnerTests(unittest.TestCase):
    def test_study_resolution_keeps_provenance_coherent_without_reloading_or_mutating_default(self):
        default = FakeProfile()
        detector_type = study.make_study_detector_class(FakeBaseDetector, RLock(), MappingProxyType)
        detector = detector_type(threads=4)
        saved = []
        for size in (640, 960, 1280, 640):
            detector.configure_resolution(size)
            saved.append(detector.metadata)
            self.assertEqual((detector.input_size, detector.profile.input_size,
                detector.metadata["input_size"]), (size, size, size))
            self.assertEqual(detector.metadata["sha256"], "unchanged-weights")
            self.assertEqual(detector.metadata["profile_default_input_size"], 640)
            self.assertEqual(detector.profile.path, default.path)
        self.assertEqual(detector_type.loads, 1)
        self.assertEqual(default.input_size, 640)
        self.assertEqual([item["input_size"] for item in saved], [640, 960, 1280, 640])
        with self.assertRaises(TypeError):
            saved[1]["input_size"] = 1280
        with self.assertRaises(ValueError):
            detector.configure_resolution(800)

    def test_latin_schedule_has_540_timed_calls_and_18_warmups(self):
        self.assertEqual(len(study.LATIN_ORDERS), 3)
        for index in range(3):
            self.assertEqual(set(order[index] for order in study.LATIN_ORDERS), set(study.SIZES))
        self.assertEqual(sum(30 * len(study.CONFIDENCES) for order in study.LATIN_ORDERS for _ in order), 540)
        self.assertEqual(sum(len(study.CONFIDENCES) for order in study.LATIN_ORDERS for _ in order), 18)

    def test_prediction_hash_preserves_float_differences_and_detection_order(self):
        row = {"id": "D001", "bbox": [1., 2., 3., 4.], "confidence": .25, "class_id": 1}
        other = {**row, "id": "D002", "confidence": .250000001}
        self.assertNotEqual(study.fingerprint([row]), study.fingerprint([other]))
        self.assertNotEqual(study.fingerprint([row, other]), study.fingerprint([other, row]))

    def test_actual_forward_guard_rejects_shape_threads_half_and_multiple_forwards(self):
        handle = SimpleNamespace(remove=lambda: None)
        module = SimpleNamespace(register_forward_pre_hook=lambda callback: handle)
        args = SimpleNamespace(rect=False, augment=False, conf=.15, iou=.45, agnostic_nms=False, max_det=300)
        detector = SimpleNamespace(input_size=960, profile=SimpleNamespace(input_size=960),
            metadata={"input_size": 960}, model=SimpleNamespace(model=module,
                predictor=SimpleNamespace(args=args, model=SimpleNamespace(fp16=False))))
        runtime = SimpleNamespace(float32="float32", get_num_threads=lambda: 4)
        verifier = study.ForwardVerifier(runtime, detector, 4)
        tensor = SimpleNamespace(shape=(1, 3, 960, 960), device=SimpleNamespace(type="cpu"), dtype="float32")
        verifier.begin()
        verifier._before_forward(None, (tensor,))
        self.assertEqual(verifier.finish(.15)["shape"], [1, 3, 960, 960])
        for shape in ((1, 3, 640, 640), (2, 3, 960, 960)):
            tensor.shape = shape
            with self.assertRaises(RuntimeError):
                verifier._before_forward(None, (tensor,))
        tensor.shape = (1, 3, 960, 960)
        runtime.get_num_threads = lambda: 3
        with self.assertRaises(RuntimeError):
            verifier._before_forward(None, (tensor,))
        runtime.get_num_threads = lambda: 4
        verifier.begin()
        verifier._before_forward(None, (tensor,))
        verifier._before_forward(None, (tensor,))
        with self.assertRaises(RuntimeError):
            verifier.finish(.15)
        verifier.begin()
        verifier._before_forward(None, (tensor,))
        detector.model.predictor.model.fp16 = True
        with self.assertRaises(RuntimeError):
            verifier.finish(.15)
        verifier.close()

    def test_frozen_pack_contains_30_unique_originals_and_frame_576_once(self):
        cases, info = study.load_cases(study.ROOT / "outputs/final-validation-20261210/annotation-pack")
        self.assertEqual(len(cases), 30)
        self.assertEqual(len({case["rgb_sha256"] for case in cases}), 30)
        self.assertEqual(sum(case["case_id"] == "video3-000576" for case in cases), 1)
        self.assertEqual(info["frame_count"], 30)

    def test_installed_predictor_deepcopy_keeps_hook_connected_without_copying_module_or_locks(self):
        # setup_model performs deepcopy(model) before any neural forward. Model
        # hooks must survive that operation even though verifier state contains
        # a module object and a detector lock, neither of which is picklable.
        runtime = ModuleType("fake_torch_for_deepcopy_regression")
        runtime.float32 = "float32"
        runtime.get_num_threads = lambda: 4
        hooks = {}
        def register(callback):
            hooks[1] = callback
            return SimpleNamespace(remove=lambda: hooks.pop(1, None))
        args = SimpleNamespace(rect=False, augment=False, conf=.25, iou=.45,
            agnostic_nms=False, max_det=300)
        detector = SimpleNamespace(input_size=640, profile=SimpleNamespace(input_size=640),
            metadata={"input_size": 640}, _lock=Lock(), model=SimpleNamespace(
                model=SimpleNamespace(register_forward_pre_hook=register),
                predictor=SimpleNamespace(args=args, model=SimpleNamespace(fp16=False))))
        verifier = study.ForwardVerifier(runtime, detector, 4)
        # This reproduces the previous instrumentation's exact failure mode.
        with self.assertRaises(TypeError):
            deepcopy(SimpleNamespace(_forward_pre_hooks={1: verifier._before_forward}))
        original = SimpleNamespace(_forward_pre_hooks=hooks)
        copied_model = deepcopy(original)
        self.assertIs(copied_model._forward_pre_hooks[1], hooks[1])
        tensor = SimpleNamespace(shape=(1, 3, 640, 640),
            device=SimpleNamespace(type="cpu"), dtype="float32")
        verifier.begin()
        copied_model._forward_pre_hooks[1](copied_model, (tensor,))
        self.assertEqual(verifier.finish(.25)["shape"], [1, 3, 640, 640])
        self.assertEqual(verifier.total_forwards, 1)
        verifier.close()

    def test_stats_and_csv_contract_have_actual_three_passes_without_averaging_counts(self):
        case = {"case_id": "video3-000576"}
        analysis = SimpleNamespace(model_info={"checkpoint": "best_v3.pt", "sha256": "weights",
            "architecture": "YOLOv8s", "threads": 4},
            inference=SimpleNamespace(detections=()),
            compliance=SimpleNamespace(people=(), unassigned=(), ambiguous_equipment=(), compliant_count=0, review_count=0))
        samples = [{"repeat": repeat, "prediction_sha256": "same" if repeat < 3 else "different",
            **{name: float(repeat) for name in study.TIMING_FIELDS}} for repeat in (1, 2, 3)]
        row = study.make_case_row(case, 1280, .15, samples, analysis)
        self.assertFalse(row["repeated_predictions_equal"])
        self.assertEqual(row["network_median_ms"], 2.)
        self.assertAlmostEqual(row["network_p95_ms"], 2.9)
        self.assertEqual(row["people"], 0)
        self.assertEqual(row["annotation_path"], "cases/s1280-c015/video3-000576/annotated.png")
        self.assertEqual(len(study.CSV_FIELDS), len(set(study.CSV_FIELDS)))
        self.assertTrue(set(row) <= set(study.CSV_FIELDS))


if __name__ == "__main__":
    unittest.main()
