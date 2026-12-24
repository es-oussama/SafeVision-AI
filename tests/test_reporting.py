from datetime import datetime
import io
import json

import numpy as np
import pandas as pd
import pytest

from src.compliance import assess_compliance
from src.pipeline import Analysis
from src.reporting import csv_bytes, json_bytes, pdf_bytes
from src.schemas import Detection, InferenceResult
from src.visualization import annotate


def make_analysis(count=1):
    detections = tuple(Detection(f"P{i}", 1, .9, (10, 10, 50, 90)) for i in range(count))
    comp = assess_compliance(detections)
    image = np.zeros((100, 200, 3), np.uint8)
    return Analysis(InferenceResult(detections, 200, 100, 10, 12), comp, annotate(image, comp),
                    15, "2026-11-26T20:00:00+01:00", .25, .45), image


MODEL = {"architecture": "YOLOv8n", "checkpoint": "best.pt", "ultralytics": "8.4.219",
         "torch": "2.9.1+cpu", "sha256": "a" * 64}


@pytest.mark.parametrize("language", ["fr", "en"])
def test_csv_and_json_preserve_review_status(language):
    analysis, _ = make_analysis()
    frame = pd.read_csv(io.BytesIO(csv_bytes(analysis, language)))
    assert len(frame) == 1
    payload = json.loads(json_bytes(analysis, MODEL, "chantier.png", language))
    assert payload["people"][0]["status"] == "check_equipment"
    assert payload["summary"]["detected_compliance_rate"] == 0
    assert payload["model"]["sha256"] == MODEL["sha256"]


def test_no_person_json_has_null_rate_and_csv_has_headers():
    analysis, _ = make_analysis(0)
    payload = json.loads(json_bytes(analysis, MODEL, "empty.png"))
    assert payload["summary"]["detected_compliance_rate"] is None
    frame = pd.read_csv(io.BytesIO(csv_bytes(analysis)))
    assert frame.empty and len(frame.columns) == 10


@pytest.mark.parametrize("language,count", [("fr", 1), ("en", 0), ("fr", 80)])
def test_pdf_with_images_and_paginated_table(language, count):
    analysis, original = make_analysis(count)
    report = pdf_bytes(analysis, original, MODEL, "source <test> & chantier.png", language)
    assert report.startswith(b"%PDF-")
    assert len(report) > 2500
    assert b"/Subtype /Image" in report
