"""CPU-only inference using explicitly selected, validated local PPE weights."""

from pathlib import Path
from dataclasses import dataclass
from threading import Lock, RLock
from time import perf_counter
import os

import numpy as np

from src.schemas import CLASS_NAMES, Detection, InferenceResult
from src.model_registry import freeze_metadata, get_profile
from src.utils import MODEL_PATH, configure_runtime, sha256_file


# torch's intra-op budget is process-wide, including across cached model modes.
# Always take this runtime lock before an instance's predictor lock. Reentrancy
# permits the official predictor-start callback to enforce the same budget after
# Ultralytics' lazy AutoBackend initialization resets it in select_device('cpu').
_CPU_RUNTIME_LOCK = RLock()


class ModelValidationError(RuntimeError):
    pass


@dataclass(frozen=True)
class TrackingInferenceResult(InferenceResult):
    """Low-score person candidates for a session tracker, never PPE compliance."""
    tracking_detections: tuple[Detection, ...] = ()
    tracking_confidence: float = .1


def validate_class_names(names):
    if isinstance(names, (list, tuple)):
        names = dict(enumerate(names))
    normalized = {int(k): " ".join(str(v).split()).casefold() for k, v in names.items()}
    expected = {k: v.casefold() for k, v in CLASS_NAMES.items()}
    if normalized != expected:
        raise ModelValidationError(f"Class mapping mismatch: expected {CLASS_NAMES}, got {names}.")


def validate_architecture(model, expected: str) -> dict:
    """Validate loaded modules/tensor shapes, independently of checkpoint labels."""
    network = model.model
    try:
        layers = network.model
        stem_channels = int(layers[0].conv.weight.shape[0])
        parameters = sum(parameter.numel() for parameter in network.parameters())
        yaml = network.yaml
        backbone = [str(layer[2]) for layer in yaml["backbone"]]
        head = layers[-1]
        if (type(network).__name__ != "DetectionModel" or type(head).__name__ != "Detect"
                or int(head.nc) != len(CLASS_NAMES)
                or "C2f" not in backbone or "SPPF" not in backbone):
            raise ValueError("not the supplied YOLOv8 three-class detection architecture")
        actual = {16: "YOLOv8n", 32: "YOLOv8s"}.get(stem_channels)
        low, high = {"YOLOv8n": (2_500_000, 4_000_000), "YOLOv8s": (9_000_000, 13_000_000)}.get(actual, (0, 0))
        if actual != expected or not low <= parameters <= high:
            raise ValueError(f"expected {expected}, found {actual}, stem={stem_channels}, parameters={parameters}")
        scale = yaml.get("scale")
        if scale and scale != actual[-1]:
            raise ValueError(f"YAML scale {scale!r} conflicts with loaded tensor architecture {actual}")
    except (AttributeError, KeyError, IndexError, TypeError, ValueError) as exc:
        raise ModelValidationError(f"Checkpoint architecture mismatch: {exc}.") from exc
    return {"architecture": actual, "parameters": parameters, "stem_channels": stem_channels,
            "architecture_verified_from": "loaded modules and parameter tensor shapes"}


class PPEDetector:
    def __init__(self, model_path: Path | str | None = None, threads: int = 4, *, mode: str | None = None):
        # Historical no-argument calls remain best.pt/416. App/CLI use explicit modes.
        if mode is not None and model_path is not None:
            raise ValueError("Select a detection mode or a custom model_path, not both.")
        self._profile = get_profile(mode) if mode is not None else None
        self._path = (self._profile.path if self._profile else Path(model_path or MODEL_PATH)).resolve()
        self._input_size = self._profile.input_size if self._profile else 416
        if not self.path.is_file():
            raise ModelValidationError(f"Custom checkpoint missing: {self.path}. No fallback model is used.")
        if self.path.suffix.lower() != ".pt":
            raise ModelValidationError("A local PyTorch .pt checkpoint is required.")
        self.threads = max(1, min(int(threads), os.cpu_count() or 1))
        self._lock = Lock()
        with _CPU_RUNTIME_LOCK:
            configure_runtime()
            import torch
            import ultralytics
            from ultralytics import YOLO, settings

            self._enforce_cpu_thread_budget()
            settings.update({"sync": False})
            started = perf_counter()
            try:
                # Only load this trusted local checkpoint; never request a named pretrained model.
                self.model = YOLO(str(self.path), task="detect")
                validate_class_names(self.model.names)
                actual = validate_architecture(self.model, self.profile.architecture if self.profile else "YOLOv8n")
                self.model.to("cpu")
                self.model.add_callback("on_predict_start", self._enforce_cpu_thread_budget)
            except ModelValidationError:
                raise
            except Exception as exc:
                raise ModelValidationError(f"Cannot load custom PPE checkpoint: {exc}") from exc
            self._metadata = freeze_metadata({
                **actual, "mode": self.profile.key if self.profile else "legacy", "checkpoint": self.path.name,
                "sha256": sha256_file(self.path), "size_bytes": self.path.stat().st_size,
                "classes": dict(self.model.names), "input_size": self.input_size, "device": "cpu",
                "threads": self.threads, "thread_budget_enforced": True,
                "thread_budget_policy": "serialized process CPU runtime; restored before prediction and after lazy backend setup",
                "torch": torch.__version__, "ultralytics": ultralytics.__version__,
                "checkpoint_ultralytics": self.model.ckpt.get("version"),
                "load_ms": (perf_counter() - started) * 1000,
            })

    def _enforce_cpu_thread_budget(self, _predictor=None):
        """Restore only when needed; callback runs before preprocessing/forward."""
        import torch
        with _CPU_RUNTIME_LOCK:
            if torch.get_num_threads() != self.threads:
                torch.set_num_threads(self.threads)

    @property
    def path(self):
        return self._path

    @property
    def profile(self):
        return self._profile

    @property
    def input_size(self):
        return self._input_size

    @property
    def metadata(self):
        return self._metadata

    def provenance(self):
        """Immutable JSON-compatible snapshot identifying these loaded weights."""
        return self._metadata

    def predict(self, rgb: np.ndarray, confidence: float = 0.25, iou: float = 0.45,
                *, tracking: bool = False) -> InferenceResult:
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected an RGB uint8 image with three channels.")
        if rgb.shape[0] < 2 or rgb.shape[1] < 2:
            raise ValueError("Image is too small.")
        if not 0 < confidence <= 1 or not 0 < iou <= 1:
            raise ValueError("Confidence and NMS IoU must be in (0, 1].")
        started = perf_counter()
        # Both global torch settings and each predictor are stateful. Distinct
        # detector instances must not change the process budget during a forward.
        with _CPU_RUNTIME_LOCK, self._lock:
            self._enforce_cpu_thread_budget()
            candidate_confidence = min(.1, confidence / 2) if tracking else confidence
            result = self.model.predict(
                source=np.ascontiguousarray(rgb[:, :, ::-1]), device="cpu",
                imgsz=self.input_size, rect=False, conf=candidate_confidence, iou=iou,
                agnostic_nms=False, max_det=300, half=False, verbose=False, save=False,
            )[0]
            rows = result.boxes.data.cpu().numpy()
            candidates = tuple(
                Detection(f"D{i + 1:03d}", int(row[5]), float(row[4]), tuple(float(v) for v in row[:4]))
                for i, row in enumerate(rows) if row[2] > row[0] and row[3] > row[1]
            )
            inference_ms = float(result.speed["inference"])
            detections = (tuple(item for item in candidates if item.confidence >= confidence)
                          if tracking else candidates)
        if tracking:
            return TrackingInferenceResult(
                detections, rgb.shape[1], rgb.shape[0], inference_ms,
                (perf_counter() - started) * 1000,
                tuple(item for item in candidates if item.class_id == 1), candidate_confidence)
        return InferenceResult(detections, rgb.shape[1], rgb.shape[0], inference_ms,
                               (perf_counter() - started) * 1000)

    def warmup(self):
        self.predict(np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8))
