"""Opt-in V4 integration, with the historical default and exports preserved."""
import asyncio
import json
from dataclasses import replace

import av
import cv2
import numpy as np
import pytest

from src.model_registry import DEFAULT_MODE, EXPERIMENTAL_PROFILES, PROFILES, get_profile, selectable_profiles


def test_experimental_checkpoint_is_optional_and_does_not_replace_default(monkeypatch, tmp_path):
    import src.model_registry as registry

    profile = replace(get_profile('experimental_v4'), path=tmp_path / 'best_v4.pt')
    monkeypatch.setattr(registry, 'EXPERIMENTAL_PROFILES', {'experimental_v4': profile})
    assert list(selectable_profiles()) == ['fast', 'balanced', 'detailed']
    profile.path.write_bytes(b'present; validation belongs to detector')
    assert list(selectable_profiles()) == ['fast', 'balanced', 'detailed', 'experimental_v4']
    assert DEFAULT_MODE == 'balanced' and get_profile().filename == 'best_v2.pt'
    assert list(PROFILES) == ['fast', 'balanced', 'detailed']


@pytest.mark.integration
def test_v4_image_video_and_webrtc_use_the_same_experimental_checkpoint(tmp_path):
    from src.detector import PPEDetector
    from src.pipeline import analyze_frame
    from src.reporting import json_bytes
    from src.utils import ROOT, load_image, sha256_file
    from src.video_processor import process_video
    from src.webcam import WebcamProcessor

    if not get_profile('experimental_v4').path.is_file():
        pytest.skip('Complete experimental checkpoint is not installed')
    detector = PPEDetector(mode='experimental_v4', threads=4)
    assert detector.metadata['stem_channels'] == 32
    assert detector.metadata['input_size'] == 640
    assert detector.metadata['sha256'] == sha256_file(get_profile('experimental_v4').path)
    shapes = []
    hook = detector.model.model.register_forward_pre_hook(
        lambda module, arguments: shapes.append(tuple(arguments[0].shape)))
    try:
        rgb = load_image((ROOT / 'outputs/v4-preparation-20261213/annotation-pack/images/video3-frame-000576.png').read_bytes())
        result = analyze_frame(detector, rgb, .25, .45)
    finally:
        hook.remove()
    assert result.inference.detections and all(s[-2:] == (640, 640) for s in shapes)
    assert result.model_info['mode'] == 'experimental_v4'
    # Export an earlier V4 analysis after a different model is selected.
    payload = json.loads(json_bytes(result, {'checkpoint': 'best_v2.pt'}, 'diagnostic.png'))
    assert payload['model']['checkpoint'] == 'best_v4.pt'

    source, target = tmp_path / 'source.mp4', tmp_path / 'annotated.mp4'
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'mp4v'), 10, (160, 120))
    assert writer.isOpened()
    try:
        for value in (0, 20, 40, 60):
            writer.write(np.full((120, 160, 3), value, np.uint8))
    finally:
        writer.release()
    video = process_video(detector, source, target, confidence=.25, iou=.45, every_n=2)
    assert video.frames_written == 4 and video.frames_analyzed == 2
    assert json.loads(video.json_bytes())['model']['mode'] == 'experimental_v4'
    capture = cv2.VideoCapture(str(target))
    try:
        assert capture.isOpened() and capture.get(cv2.CAP_PROP_FRAME_COUNT) == 4
        assert abs(capture.get(cv2.CAP_PROP_FPS) - 10) < .01
    finally:
        capture.release()

    processor = WebcamProcessor(detector)
    frame = av.VideoFrame.from_ndarray(np.zeros((120, 160, 3), np.uint8), format='rgb24')
    try:
        processor.recv(frame)
        analysis, _, error = processor.snapshot()
        assert error is None and analysis.model_info['mode'] == 'experimental_v4'
        assert len(asyncio.run(processor.recv_queued([frame, frame, frame]))) == 1
    finally:
        processor.on_ended()
    assert processor.snapshot() == (None, 0.0, None)


@pytest.mark.integration
def test_sidebar_offers_v4_keeps_default_and_renders_all_offline_pages():
    from streamlit.testing.v1 import AppTest
    from src.utils import ROOT

    if not get_profile('experimental_v4').path.is_file():
        pytest.skip('Complete experimental checkpoint is not installed')
    app = AppTest.from_file(ROOT / 'app.py', default_timeout=120).run()
    assert not app.exception
    assert app.selectbox(key='detection_mode').value == 'balanced'
    assert len(app.selectbox(key='detection_mode').options) == 4
    app.selectbox(key='detection_mode').set_value('experimental_v4').run()
    assert not app.exception
    assert app.session_state['active_model_info']['checkpoint'] == 'best_v4.pt'
    assert any('provisoir' in item.value for item in app.caption)
    for page in ['image', 'video', 'performance', 'about', 'dashboard']:
        app.radio(key='section').set_value(page).run()
        assert not app.exception, (page, [e.value for e in app.exception])
    app.selectbox(key='ui_language').select('English').run()
    assert not app.exception
    assert app.selectbox(key='detection_mode').value == 'experimental_v4'
    assert any('provisional' in item.value for item in app.caption)
    app.selectbox(key='detection_mode').set_value('balanced').run()
    assert not app.exception
    assert app.session_state['active_model_info']['checkpoint'] == 'best_v2.pt'
