"""Single-frame analysis orchestration, independent of Streamlit."""

from dataclasses import dataclass
from datetime import datetime
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np

from src.compliance import assess_compliance
from src.model_registry import freeze_metadata, model_snapshot
from src.schemas import ComplianceResult, Detection, InferenceResult
from src.visualization import annotate


@dataclass
class Analysis:
    inference: InferenceResult
    compliance: ComplianceResult
    annotated: np.ndarray | None
    total_ms: float
    analyzed_at: str
    confidence: float
    iou: float
    model_info: dict | None = None
    tracking_detections: tuple[Detection, ...] | None = None
    association_ms: float | None = None
    render_ms: float | None = None

    def __post_init__(self):
        if self.model_info is not None:
            self.model_info = freeze_metadata(dict(self.model_info))


def analyze_frame(detector, rgb: np.ndarray, confidence=0.25, iou=0.45, language="fr",
                  *, tracking=False, render=True) -> Analysis:
    if not isinstance(render, bool):
        raise ValueError("Rendering must be enabled or disabled with a boolean.")
    started = perf_counter()
    inference = (detector.predict(rgb, confidence, iou, tracking=True) if tracking
                 else detector.predict(rgb, confidence, iou))
    stage = perf_counter()
    compliance = assess_compliance(inference.detections, (inference.width, inference.height))
    association_ms = (perf_counter() - stage) * 1000
    stage = perf_counter()
    annotated = annotate(rgb, compliance, language) if render else None
    render_ms = (perf_counter() - stage) * 1000 if render else 0.0
    return Analysis(inference, compliance, annotated, (perf_counter() - started) * 1000,
                    datetime.now(ZoneInfo("Africa/Casablanca")).isoformat(), confidence, iou,
                    model_snapshot(detector), getattr(inference, "tracking_detections", None),
                    association_ms, render_ms)
