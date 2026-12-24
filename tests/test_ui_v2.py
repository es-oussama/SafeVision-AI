"""Behavioral checks for presentation controls; the 47 original tests stay intact."""
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.compliance import assess_compliance
from src.pipeline import Analysis
from src.reporting import summary
from src.schemas import Detection, InferenceResult
from src.ui.design import THEMES
from src.ui.state import record_analysis, reset_image
from src.visualization import RenderOptions, annotate


def scene():
    pixels = np.full((240, 240, 3), 110, np.uint8)
    detections = (Detection("P1", 1, .9, (50, 20, 150, 220)),
                  Detection("H1", 0, .95, (75, 20, 125, 55)),
                  Detection("V1", 2, .9, (65, 75, 135, 145)))
    comp = assess_compliance(detections, (240, 240))
    analysis = Analysis(InferenceResult(detections, 240, 240, 10, 12), comp,
                        annotate(pixels, comp), 15, "2026-11-26T22:00:00+00:00", .25, .45)
    return pixels, analysis


def test_hidden_overlays_leave_pixels_and_decisions_unchanged():
    pixels, analysis = scene()
    original_pixels = pixels.copy()
    before = summary(analysis)
    displayed = annotate(pixels, analysis.compliance, "en", RenderOptions(boxes=False, labels=False))
    assert np.array_equal(displayed, original_pixels)
    assert np.array_equal(pixels, original_pixels)
    assert summary(analysis) == before
    assert analysis.compliance.people[0].status == "detected_compliant"


def test_session_history_only_records_explicit_analyses_and_is_bounded():
    _, analysis = scene()
    state = {}
    assert not state.get("session_history")
    for i in range(55):
        record_analysis(state, analysis, f"source-{i}.png")
    assert len(state["session_history"]) == 50
    assert state["session_history"][0]["source"] == "source-5.png"
    assert state["session_history"][-1]["inference_ms"] == 10
    state["image_analysis"] = analysis
    reset_image(state)
    assert "image_analysis" not in state
    assert len(state["session_history"]) == 50


def luminance(color):
    rgb = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [value / 12.92 if value <= .04045 else ((value + .055) / 1.055) ** 2.4 for value in rgb]
    return sum(weight * value for weight, value in zip((.2126, .7152, .0722), linear))


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_theme_text_and_status_colors_meet_aa(mode):
    theme = THEMES[mode]
    for text in (theme.text, theme.muted, theme.blue, theme.success_text, theme.warning_text):
        values = sorted((luminance(text), luminance(theme.surface)))
        assert (values[1] + .05) / (values[0] + .05) >= 4.5, (mode, text)


@pytest.mark.integration
def test_theme_and_display_changes_preserve_analysis_without_new_history():
    pixels, analysis = scene()
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=120)
    for key, value in {"section": "image", "image_rgb": pixels, "image_analysis": analysis,
                       "image_name": "synthetic-overlay-test.png", "image_language": "fr"}.items():
        app.session_state[key] = value
    app.run()
    assert not app.exception
    app.selectbox(key="ui_theme").select("dark").run()
    app.checkbox(key="display_boxes").uncheck().run()
    app.checkbox(key="display_labels").uncheck().run()
    assert not app.exception
    assert app.session_state["image_analysis"].analyzed_at == analysis.analyzed_at
    assert summary(app.session_state["image_analysis"]) == summary(analysis)
    assert np.array_equal(app.session_state["image_view"][1], pixels)
    assert "session_history" not in app.session_state
    app.selectbox(key="ui_language").select("English").run()
    assert not app.exception
    assert app.session_state["section"] == "image"
    assert app.session_state["ui_theme"] == "dark"
    assert not app.session_state["display_boxes"]
    assert not app.session_state["display_labels"]
    app.button(key="prepare_exports").click().run()
    assert not app.exception
    assert len(app.get("download_button")) == 4
    app.button(key="new_analysis").click().run()
    assert not app.exception
    assert "image_analysis" not in app.session_state
