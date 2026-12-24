"""Run the final software regression suite with caches and test output on D:."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
for name, relative in {'TEMP': '.cache/tmp', 'TMP': '.cache/tmp', 'TMPDIR': '.cache/tmp',
                       'MPLCONFIGDIR': '.cache/matplotlib', 'YOLO_CONFIG_DIR': '.cache/ultralytics'}.items():
    folder = ROOT / relative
    folder.mkdir(parents=True, exist_ok=True)
    os.environ[name] = str(folder)
import pytest

raise SystemExit(pytest.main(['-q', '-o', 'faulthandler_timeout=90',
    '--basetemp', str(ROOT / '.cache/pytest-closure-20261222'),
    '--junitxml', str(ROOT / 'outputs/final-ai-validation-20261222/qa-complete.xml')]))
