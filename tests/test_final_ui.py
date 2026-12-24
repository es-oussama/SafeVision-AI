"""Three-model UI wiring and immutable provenance of earlier inspections.

Real checkpoints are loaded here; synthetic scene detections isolate the UI
regression from the learned model's accuracy on a particular photograph.
"""
import base64
from copy import deepcopy
import json
from pathlib import Path
import re
import zlib

import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import src.detector as detector_module
import src.ui.components as components
from src.compliance import assess_compliance
from src.i18n import tr
from src.pipeline import Analysis
from src.schemas import Detection, InferenceResult
from src.ui.state import record_analysis
from src.utils import sha256_file
from src.visualization import annotate


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "fast": ("best_v1.pt", 416, "YOLOv8n"),
    "balanced": ("best_v2.pt", 640, "YOLOv8n"),
    "detailed": ("best_v3.pt", 640, "YOLOv8s"),
}


@pytest.fixture
def instrumented_engine(monkeypatch):
    """Observe real constructor/cache use and the metadata shown in the UI."""
    st.cache_resource.clear()
    real_constructor = detector_module.PPEDetector
    original_status = components.engine_status
    loaded, displayed = [], []

    def construct(*args, **kwargs):
        instance = real_constructor(*args, **kwargs)
        loaded.append(instance)
        return instance

    def status(metadata, language):
        displayed.append((deepcopy(metadata), language))
        return original_status(metadata, language)

    monkeypatch.setattr(detector_module, "PPEDetector", construct)
    monkeypatch.setattr(components, "engine_status", status)
    yield loaded, displayed
    st.cache_resource.clear()


def assert_active_metadata(metadata, mode):
    checkpoint, size, architecture = EXPECTED[mode]
    path = ROOT / "models" / checkpoint
    assert metadata["checkpoint"] == checkpoint
    assert metadata["input_size"] == size
    assert metadata["architecture"] == architecture
    assert metadata["sha256"] == sha256_file(path)
    assert metadata["size_bytes"] == path.stat().st_size
    assert metadata["device"] == "cpu"


def seeded_analysis(metadata):
    pixels = np.full((240, 240, 3), 110, np.uint8)
    detections = (Detection("P1", 1, .9, (50, 20, 150, 220)),
                  Detection("H1", 0, .95, (75, 20, 125, 55)),
                  Detection("V1", 2, .9, (65, 75, 135, 145)))
    compliance = assess_compliance(detections, (240, 240))
    analysis = Analysis(InferenceResult(detections, 240, 240, 10, 12), compliance,
                        annotate(pixels, compliance), 15,
                        "2026-12-03T12:00:00+01:00", .25, .45,
                        model_info=deepcopy(metadata))
    return pixels, analysis


def pdf_content(pdf):
    """Read the lossless text streams in a ReportLab PDF without an extra dep."""
    contents = [pdf]
    for match in re.finditer(rb"stream\r?\n(.*?)endstream", pdf, re.S):
        value = match.group(1).strip()
        try:
            if value.endswith(b"~>"):
                value = base64.a85decode(value, adobe=True)
            value = zlib.decompress(value)
        except (ValueError, zlib.error):
            continue
        contents.append(value)
    return b"\n".join(contents)


@pytest.mark.integration
def test_default_mode_actual_checkpoints_and_cached_language_round_trip(instrumented_engine):
    from src.model_registry import DEFAULT_MODE
    loaded, displayed = instrumented_engine
    app = AppTest.from_file(ROOT / "app.py", default_timeout=120).run()
    assert not app.exception
    assert DEFAULT_MODE == "balanced"
    assert app.selectbox(key="detection_mode").value == "balanced"
    assert_active_metadata(displayed[-1][0], "balanced")
    assert len(loaded) == 1
    assert app.slider(key="confidence").value == .25
    assert app.slider(key="iou").value == .45
    for mode in ("fast", "detailed", "balanced"):
        app.selectbox(key="detection_mode").set_value(mode).run()
        assert not app.exception
        assert_active_metadata(displayed[-1][0], mode)
    assert len(loaded) == 3
    # All modes are cached already. UI-only reruns must neither load nor infer.
    def unexpected_inference(*args, **kwargs):
        raise AssertionError("A presentation change must not run inference.")
    original_predictors = [(model, model.predict) for model in loaded]
    try:
        for model in loaded:
            model.predict = unexpected_inference
        for selected, language in (("English", "en"), ("Français", "fr")):
            app.selectbox(key="ui_language").select(selected).run()
            assert not app.exception
            assert app.selectbox(key="detection_mode").value == "balanced"
            assert displayed[-1][1] == language
            assert app.radio(key="section").options == [tr("nav_" + name, language) for name in
                                                        ("dashboard", "image", "video", "live", "performance", "about")]
            for mode in ("detailed", "fast", "balanced"):
                app.selectbox(key="detection_mode").set_value(mode).run()
                assert not app.exception
                assert_active_metadata(displayed[-1][0], mode)
        assert len(loaded) == 3
        assert "session_history" not in app.session_state
    finally:
        for model, predict in original_predictors:
            model.predict = predict


@pytest.mark.integration
def test_mode_change_keeps_producing_model_warning_history_and_exports(instrumented_engine):
    _, displayed = instrumented_engine
    app = AppTest.from_file(ROOT / "app.py", default_timeout=120).run()
    assert not app.exception
    producing = deepcopy(displayed[-1][0])
    pixels, analysis = seeded_analysis(producing)
    state = {"image_language": "fr"}
    record_analysis(state, analysis, "model-provenance.png", pixels)
    state.update({"section": "image", "image_rgb": pixels, "image_analysis": analysis,
                  "image_name": "model-provenance.png"})
    for key, value in state.items():
        app.session_state[key] = value
    app.run()
    assert not app.exception
    before_history = deepcopy(app.session_state["session_history"])
    app.selectbox(key="detection_mode").set_value("fast").run()
    assert not app.exception
    assert_active_metadata(displayed[-1][0], "fast")
    for selected, language in (("English", "en"), ("Français", "fr")):
        app.selectbox(key="ui_language").select(selected).run()
        app.selectbox(key="ui_theme").select("dark").run()
        assert not app.exception
        assert app.selectbox(key="detection_mode").value == "fast"
        assert any(tr("model_changed_message", language) in warning.value for warning in app.warning)
        assert any("best_v2.pt" in caption.value and "640" in caption.value for caption in app.caption)
        saved = app.session_state["image_analysis"]
        assert saved.analyzed_at == analysis.analyzed_at
        assert saved.model_info == producing
        assert app.session_state["session_history"] == before_history
    app.button(key="toggle_scores").click().run()
    app.button(key="prepare_exports").click().run()
    assert not app.exception
    assert len(app.get("download_button")) == 4
    exported = app.session_state["image_exports"][1]
    payload = json.loads(exported["json"])
    assert payload["model"]["checkpoint"] == "best_v2.pt"
    assert payload["model"]["input_size"] == 640
    assert payload["model"]["sha256"] == producing["sha256"]
    assert payload["analyzed_at"] == analysis.analyzed_at
    assert payload["summary"]["detected_compliant"] == 1
    assert exported["png"].startswith(b"\x89PNG\r\n\x1a\n")
    assert exported["pdf"].startswith(b"%PDF-")
    text = pdf_content(exported["pdf"])
    assert b"best_v2.pt" in text and b"640" in text
    assert b"best_v1.pt" not in text and b"best_v3.pt" not in text
    assert app.session_state["session_history"] == before_history
