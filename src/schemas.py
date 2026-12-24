"""Small, validated data contracts shared by inference, UI and reports."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

CLASS_NAMES = {0: "Hardhat", 1: "Person", 2: "Safety Vest"}
Status = Literal["detected_compliant", "check_hardhat", "check_vest", "check_equipment"]


@dataclass(frozen=True)
class Detection:
    id: str
    class_id: int
    confidence: float
    bbox: tuple[float, float, float, float]

    def __post_init__(self):
        if self.class_id not in CLASS_NAMES:
            raise ValueError(f"Unexpected class ID: {self.class_id}")
        if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1.")
        if len(self.bbox) != 4 or not all(isfinite(v) for v in self.bbox):
            raise ValueError("Bounding boxes must have four finite coordinates.")
        x1, y1, x2, y2 = self.bbox
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Bounding boxes must have a positive area.")

    @property
    def center(self):
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)


@dataclass(frozen=True)
class InferenceResult:
    detections: tuple[Detection, ...]
    width: int
    height: int
    inference_ms: float
    detector_ms: float


@dataclass(frozen=True)
class PersonCompliance:
    person: Detection
    hardhat: Detection | None
    vest: Detection | None
    ambiguous: bool = False
    partial: bool = False
    small: bool = False

    @property
    def status(self) -> Status:
        if self.hardhat and self.vest:
            return "detected_compliant"
        if self.vest:
            return "check_hardhat"
        if self.hardhat:
            return "check_vest"
        return "check_equipment"


@dataclass(frozen=True)
class ComplianceResult:
    people: tuple[PersonCompliance, ...]
    unassigned: tuple[Detection, ...]
    ambiguous_equipment: tuple[str, ...] = ()

    @property
    def compliant_count(self):
        return sum(p.status == "detected_compliant" for p in self.people)

    @property
    def review_count(self):
        return len(self.people) - self.compliant_count

    @property
    def detected_rate(self) -> float | None:
        return self.compliant_count / len(self.people) if self.people else None
