"""Live controls preserve explicit model choice and expose scoped telemetry."""
from pathlib import Path
from types import SimpleNamespace
import json

import pytest
from streamlit.testing.v1 import AppTest


@pytest.mark.integration
def test_fast_recommendation_and_optional_tracking_bilingual(monkeypatch):
    # AppTest has no browser peer/session manager. Exercise the real UI and
    # models with idle transport; real transport is checked separately in Chrome.
    calls = []
    def idle_transport(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(state=SimpleNamespace(playing=False), video_processor=None)
    monkeypatch.setattr('streamlit_webrtc.webrtc_streamer', idle_transport)
    metadata = json.loads((Path(__file__).resolve().parents[1] / 'docs/final_benchmark.json').read_text())['models']
    class IdleDetector:
        def __init__(self, *, mode):
            self.metadata = metadata[mode]['model']
        def warmup(self):
            pass
        def predict(self, *args, **kwargs):
            raise AssertionError('Changing live controls must not run image inference')
    import streamlit as st
    st.cache_resource.clear()
    monkeypatch.setattr('src.detector.PPEDetector', IdleDetector)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'app.py', default_timeout=120).run()
    app.radio(key='section').set_value('live').run()
    assert not app.exception
    assert app.checkbox(key='live_tracking').value is True
    app.button(key='recommend_fast_webcam').click().run()
    assert not app.exception
    assert app.selectbox(key='detection_mode').value == 'fast'
    assert app.session_state['active_model_info']['checkpoint'] == 'best_v1.pt'
    app.checkbox(key='live_tracking').uncheck().run()
    app.selectbox(key='ui_language').set_value('English').run()
    assert not app.exception
    assert app.checkbox(key='live_tracking').value is False
    assert calls[-1]['async_processing'] is False
    assert 'False' in calls[-1]['key']
    app.selectbox(key='detection_mode').set_value('detailed').run()
    assert app.selectbox(key='detection_mode').value == 'detailed'
    assert app.session_state['active_model_info']['checkpoint'] == 'best_v3.pt'
    assert not app.exception
