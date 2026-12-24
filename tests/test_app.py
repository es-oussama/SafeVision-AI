import pytest
from pathlib import Path
from streamlit.testing.v1 import AppTest
import numpy as np

from src.pipeline import analyze_frame


@pytest.mark.integration
def test_bilingual_navigation_and_empty_dashboard():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=120).run()
    assert not app.exception
    assert any("Votre première analyse" in item.value for item in app.markdown)
    app.selectbox(key="ui_language").select("English").run()
    assert not app.exception
    assert any("Your first analysis" in item.value for item in app.markdown)
    # WebRTC needs a real session manager that AppTest does not implement.
    # Its idle UI is exercised in the browser; media callbacks have separate tests.
    for page in ("image", "video", "performance", "about"):
        app.radio(key="section").set_value(page).run()
        assert not app.exception, (page, [e.value for e in app.exception])


@pytest.mark.integration
def test_dashboard_with_real_analysis_renders_metrics_and_charts(detector):
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=120)
    pixels = np.zeros((120, 160, 3), np.uint8)
    app.session_state["image_analysis"] = analyze_frame(detector, pixels)
    app.session_state["image_name"] = "synthetic-ui-test.png"
    app.session_state["image_rgb"] = pixels
    app.session_state["image_language"] = "fr"
    app.run()
    assert not app.exception
    assert len(app.metric) == 10
    assert any("Aucune personne détectée" in item.value for item in app.info)
    assert app.get("plotly_chart")
    app.radio(key="section").set_value("image").run()
    assert not app.exception
    assert any("Dernière image de la session" in item.value for item in app.caption)
    app.button(key="prepare_exports").click().run()
    assert not app.exception
    assert len(app.get("download_button")) == 4
