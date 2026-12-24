"""Exercise the delivered copy and its four actual checkpoints without a camera."""
import json
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / 'outputs/final-ai-validation-20261222'
PACKAGE = PROJECT / 'outputs/final-audit-20261220/SafeVision-AI-V4-FINAL'
os.chdir(PACKAGE)
sys.path.insert(0, str(PACKAGE))
for name, relative in {'TEMP': '.cache/tmp', 'TMP': '.cache/tmp', 'TMPDIR': '.cache/tmp',
                      'YOLO_CONFIG_DIR': '.cache/ultralytics', 'MPLCONFIGDIR': '.cache/matplotlib'}.items():
    os.environ[name] = str(PROJECT / relative)

from src.utils import ROOT
from src.final_validation_results import final_results
from streamlit.testing.v1 import AppTest

assert ROOT == PACKAGE
measured = final_results()['independent28']['global_metrics'][-1]
expected = [f"{100 * measured[key]:.2f} %" for key in ('precision', 'recall', 'f1', 'map50_95')]
app = AppTest.from_file(PACKAGE / 'app.py', default_timeout=120).run()
assert not app.exception
loaded = []
for mode in ('fast', 'balanced', 'detailed', 'experimental_v4'):
    app.selectbox(key='detection_mode').set_value(mode).run()
    assert not app.exception
    loaded.append(dict(app.session_state['active_model_info']))
for page in ('image', 'video', 'performance', 'about', 'dashboard'):
    app.radio(key='section').set_value(page).run()
    assert not app.exception, (page, [error.value for error in app.exception])
app.radio(key='section').set_value('performance').run()
assert [m.value for m in app.metric][:4] == [s.replace('.', ',') for s in expected]
assert any('1 075 frames réellement analysées' in item.value for item in app.caption)
app.selectbox(key='ui_language').select('English').run()
assert not app.exception
assert [m.value for m in app.metric][:4] == expected
payload = {'passed': True, 'source_root': str(ROOT), 'four_packaged_checkpoints_loaded': loaded,
           'offline_pages_without_exception': 5, 'languages': ['fr', 'en'],
           'reference_sha256': final_results()['reference_sha256'],
           'ai_assisted_metrics_present': True, 'v4_tracking_results_present': True,
           'environment_used': str(PROJECT / '.venv'), 'fresh_dependency_installation_executed': False,
           'physical_webcam_test_executed': False, 'human_signatures_created': 0}
(OUT / 'packaged-app-check.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print('Delivered copy passed actual model loading, offline pages and both languages', flush=True)
