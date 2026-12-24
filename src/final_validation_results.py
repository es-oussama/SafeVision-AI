"""Load published final validation measurements with checkpoint provenance checks."""
from functools import lru_cache
import json
import math
from pathlib import Path

from src.model_registry import get_profile
from src.utils import ROOT, sha256_file

RESULTS_PATH = ROOT / 'docs/final_model_validation.json'
MODES = ('fast', 'balanced', 'detailed', 'experimental_v4')
MODEL_LABELS = dict(zip(MODES, ('V1', 'V2', 'V3', 'V4')))
CPU_RESULTS_PATH = ROOT / 'outputs/v4-comparison-20261215/cpu-four-models.json'


@lru_cache(maxsize=8)
def _read(path, modified, size):
    return json.loads(Path(path).read_text(encoding='utf-8'))


@lru_cache(maxsize=8)
def _fingerprint(path, modified, size):
    return sha256_file(Path(path))


def final_results(path=RESULTS_PATH):
    path = Path(path)
    if not path.is_file():
        return None
    stat = path.stat()
    payload = _read(str(path), stat.st_mtime_ns, stat.st_size)
    evaluation = payload['independent28']
    if evaluation['status'] != 'completed' or evaluation['images'] != 28:
        raise ValueError('Incomplete independent-image evaluation')
    if evaluation['evaluation_status'] != 'ai_visually_reviewed_provisional':
        raise ValueError('Unexpected reference qualification')
    parameters = evaluation['parameters']
    if parameters['input_size'] != 640 or parameters['fixed_confidence'] != .25 or parameters['nms_iou'] != .45:
        raise ValueError('Published measurement protocol differs')
    rows = evaluation['global_metrics']
    if [row['mode'] for row in rows] != list(MODES):
        raise ValueError('Four ordered model results are required')
    for mode in MODES:
        profile = get_profile(mode)
        recorded = evaluation['models'][mode]
        model_stat = profile.path.stat()
        actual = _fingerprint(str(profile.path), model_stat.st_mtime_ns, model_stat.st_size)
        if recorded['sha256'] != actual or recorded['architecture'] != profile.architecture or recorded['input_size'] != 640:
            raise ValueError('Published scores differ from the installed ' + mode + ' checkpoint')
    for row in [*rows, *evaluation['class_metrics']]:
        for key in ('precision', 'recall', 'f1', 'map50', 'map50_95', 'ap50', 'ap50_95'):
            if key in row and row[key] is not None:
                if not math.isfinite(row[key]) or not 0 <= row[key] <= 1:
                    raise ValueError('Invalid published metric')
        if row['support'] != row['tp'] + row['fn']:
            raise ValueError('Published object counts are inconsistent')
    return payload
