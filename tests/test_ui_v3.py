"""Behavioral protection for locale consistency and bounded inspection history."""
import ast
from dataclasses import replace
import json
from pathlib import Path
from string import Formatter

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.compliance import assess_compliance
from src.i18n import TEXT, tr, number
from src.pipeline import Analysis
from src.schemas import Detection, InferenceResult
from src.ui.state import record_analysis, record_video, open_inspection
from src.visualization import annotate

ROOT = Path(__file__).resolve().parents[1]


def scene(width=240, height=240):
    pixels = np.full((height, width, 3), 110, np.uint8)
    detections = (Detection("P1", 1, .9, (50, 20, 150, 220)),)
    compliance = assess_compliance(detections, (width, height))
    analysis = Analysis(InferenceResult(detections, width, height, 10, 12), compliance,
                        annotate(pixels, compliance), 15, "2026-11-27T00:00:00+00:00", .25, .45)
    return pixels, analysis


def test_locale_catalogues_cover_ui_and_preserve_template_fields():
    fr, en = [json.loads((ROOT / 'src/locales' / (lang + '.json')).read_text(encoding='utf-8')) for lang in ('fr', 'en')]
    assert set(fr) == set(en)
    for key in fr:
        fields = lambda value: {name for _, name, _, _ in Formatter().parse(value) if name is not None}
        assert fields(fr[key]) == fields(en[key]), key
        for value in (fr[key], en[key]):
            assert not any(marker in value for marker in ('\u00c2\u00b7', '\u00c3\u00a9', '\ufffd')), key
    known = set(TEXT) | set(fr)
    for path in [ROOT / 'app.py', *(ROOT / 'src/ui').glob('*.py')]:
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'tr' and node.args and isinstance(node.args[0], ast.Constant):
                assert node.args[0].value in known, (path.name, node.args[0].value)
    assert number(88.13, 'fr', 2) == '88,13'
    assert number(88.13, 'en', 2) == '88.13'


def test_real_result_cache_is_bounded_and_can_restore_without_new_history():
    pixels, analysis = scene()
    state = {'image_language': 'fr'}
    for index in range(12):
        record_analysis(state, replace(analysis, analyzed_at=f'2026-11-27T00:00:{index:02d}+00:00'), f'scene-{index}.png', pixels)
    assert len(state['inspection_results']) == 8
    assert len(state['session_history']) == 12
    key = state['session_history'][-3]['result_key']
    saved = state['inspection_results'][key]
    before = len(state['session_history'])
    open_inspection(state, key)
    assert state['section'] == 'image'
    assert state['image_analysis'] is saved['analysis']
    assert np.array_equal(state['image_rgb'], pixels)
    assert state['upload_generation'] == 1
    assert len(state['session_history']) == before
    large, large_analysis = scene(1600, 1200)
    state = {}
    for index in range(9):
        record_analysis(state, replace(large_analysis, analyzed_at=str(index)), str(index), large)
    assert len(state['inspection_results']) < 8
    assert sum(item['bytes'] for item in state['inspection_results'].values()) <= 64 * 1024**2


def test_video_history_records_frames_without_inventing_unique_workers():
    state = {'video_result': {'video': b'test'}}
    record_video(state, {'frames_analyzed': 2, 'frames_written': 6, 'elapsed_seconds_including_encoding': .8}, 'clip.mp4')
    row = state['session_history'][0]
    assert row['kind'] == 'video' and row['frames_analyzed'] == 2
    assert 'people' not in row and row['inference_ms'] is None
    open_inspection(state, row['result_key'], 'video')
    assert state['section'] == 'video'
    assert len(state['session_history']) == 1


@pytest.mark.integration
def test_locale_round_trip_updates_navigation_and_preserves_inspection():
    pixels, analysis = scene()
    app = AppTest.from_file(ROOT / 'app.py', default_timeout=120).run()
    assert not app.exception
    assert len(app.metric) == 0
    for key, value in {'section': 'image', 'image_rgb': pixels, 'image_analysis': analysis,
                       'image_name': 'locale-test.png', 'image_language': 'fr'}.items():
        app.session_state[key] = value
    app.run()
    app.selectbox(key='ui_theme').select('dark').run()
    for selected, language in [('English', 'en'), ('Français', 'fr'), ('English', 'en')]:
        app.selectbox(key='ui_language').select(selected).run()
        assert not app.exception
        assert app.radio(key='section').options == [tr('nav_' + name, language) for name in ('dashboard', 'image', 'video', 'live', 'performance', 'about')]
        assert app.session_state['section'] == 'image'
        assert app.session_state['ui_theme'] == 'dark'
        assert app.session_state['image_analysis'].analyzed_at == analysis.analyzed_at
    app.button(key='toggle_annotations').click().run()
    assert not app.exception
    assert not app.session_state['display_boxes'] and not app.session_state['display_labels']
    assert app.session_state['image_analysis'].analyzed_at == analysis.analyzed_at
