"""Regression checks for final AP calculations, reference status and UI provenance."""
from copy import deepcopy
import json

import pytest

from scripts import evaluate_final_models as evaluation
from src.final_validation_results import final_results
from src.utils import ROOT


def object_box(identifier='person', ignore=False):
    return {'id': identifier, 'class_id': 1, 'bbox': [0, 0, 10, 10], 'ignore': ignore}


def prediction(identifier, confidence, bbox):
    return {'id': identifier, 'class_id': 1, 'confidence': confidence, 'bbox': bbox}


def test_ap_perfect_partial_localization_and_confidence_ranking():
    from ultralytics.utils.metrics import compute_ap
    objects = {1: [object_box()]}
    rows = [{'image_id': 1, 'detections': [prediction('correct', .8, [0, 0, 10, 10])]}]
    assert evaluation.average_precision(objects, rows, 1, .50, compute_ap) == pytest.approx(1)
    rows[0]['detections'].insert(0, prediction('false', .9, [20, 20, 30, 30]))
    assert evaluation.average_precision(objects, rows, 1, .50, compute_ap) == pytest.approx(.5)
    rows[0]['detections'] = [prediction('partial', .8, [0, 0, 8, 10])]
    aps = [evaluation.average_precision(objects, rows, 1, threshold, compute_ap) for threshold in evaluation.IOU_THRESHOLDS]
    assert sum(aps) / len(aps) == pytest.approx(.7)


def test_ap_ignored_region_empty_predictions_and_duplicates():
    from ultralytics.utils.metrics import compute_ap
    ignored = {**object_box('ambiguous', True), 'bbox': [20, 20, 30, 30]}
    objects = {1: [object_box(), ignored]}
    rows = [{'image_id': 1, 'detections': [prediction('ignored', .95, [20, 20, 30, 30]),
                                         prediction('correct', .8, [0, 0, 10, 10]),
                                         prediction('duplicate', .7, [0, 0, 10, 10])]}]
    counts, _ = evaluation.core.match_image(objects[1], rows[0]['detections'])
    assert (counts[1]['tp'], counts[1]['fp'], counts[1]['ignored_predictions']) == (1, 1, 1)
    assert evaluation.average_precision(objects, rows, 1, .5, compute_ap) == pytest.approx(1)
    assert evaluation.average_precision(objects, [], 1, .5, compute_ap) == 0
    assert evaluation.average_precision({1: []}, rows, 1, .5, compute_ap) is None


def test_ai_review_stays_provisional_and_default_human_gate_refuses_it():
    path = evaluation.OUTPUT / 'reference-28-ai-reviewed-PRELIMINARY.json'
    before = path.read_bytes()
    document, items = evaluation.validate_reference(path, True)
    assert len(items) == 28
    assert sum(not obj['ignore'] for item in items for obj in item['objects']) == 128
    assert all(item['annotation_status'] == 'draft' for item in document['items'])
    assert all(item.get(field) is None for item in items for field in ['annotator', 'annotated_at', 'reviewer', 'reviewed_at'])
    with pytest.raises(evaluation.core.AnnotationValidationError):
        evaluation.validate_reference(path, False)
    assert path.read_bytes() == before


def test_published_metrics_reject_changed_checkpoint_hash_and_invalid_counts(tmp_path):
    payload = final_results()
    assert len(payload['independent28']['global_metrics']) == 4
    bad = deepcopy(payload)
    bad['independent28']['models']['experimental_v4']['sha256'] = '0' * 64
    target = tmp_path / 'changed-weight.json'
    target.write_text(json.dumps(bad), encoding='utf-8')
    with pytest.raises(ValueError, match='checkpoint'):
        final_results(target)
    bad = deepcopy(payload)
    bad['independent28']['global_metrics'][0]['support'] += 1
    target = tmp_path / 'changed-support.json'
    target.write_text(json.dumps(bad), encoding='utf-8')
    with pytest.raises(ValueError, match='counts'):
        final_results(target)


def test_new_human_review_file_uses_human_gate_while_ai_copy_stays_sealed(tmp_path):
    document = json.loads((evaluation.OUTPUT / 'reference-28-ai-reviewed-PRELIMINARY.json').read_text(encoding='utf-8'))
    document['annotation_policy'] += ' Human review work in progress.'
    path = tmp_path / 'human-review-work-in-progress.json'
    path.write_text(json.dumps(document), encoding='utf-8')
    with pytest.raises(evaluation.core.AnnotationValidationError, match='completed independent human review'):
        evaluation.validate_reference(path, False)
    with pytest.raises(evaluation.core.AnnotationValidationError, match='sealed reference changed'):
        evaluation.validate_reference(path, True)


def test_separate_ai_revision_requires_its_seal_and_keeps_strict_human_gate(tmp_path):
    folder = ROOT / 'outputs/final-ai-validation-20261222'
    path, seal = folder / 'annotations-ai-corrected.json', folder / 'reference-seal.json'
    document, items = evaluation.validate_reference(path, True, seal)
    assert sum(not obj['ignore'] for item in items for obj in item['objects']) == 130
    assert sum(obj['ignore'] for item in items for obj in item['objects']) == 9
    assert document['ai_review_summary']['pass_count'] == 2
    assert all(item['annotation_status'] == 'draft' for item in items)
    with pytest.raises(evaluation.core.AnnotationValidationError, match='sealed reference changed'):
        evaluation.validate_reference(path, True)
    with pytest.raises(evaluation.core.AnnotationValidationError, match='completed independent human review'):
        evaluation.validate_reference(path, False, seal)
    changed = json.loads(seal.read_text(encoding='utf-8'))
    changed['original_images'][items[0]['image_file']] = '0' * 64
    bad_seal = tmp_path / 'wrong-original-seal.json'
    bad_seal.write_text(json.dumps(changed), encoding='utf-8')
    with pytest.raises(evaluation.core.AnnotationValidationError, match='different original pixels'):
        evaluation.validate_reference(path, True, bad_seal)


@pytest.mark.integration
def test_final_performance_page_exposes_measured_v4_results_in_both_languages():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(ROOT / 'app.py', default_timeout=120).run()
    app.radio(key='section').set_value('performance').run()
    assert not app.exception
    measured = final_results()['independent28']['global_metrics'][-1]
    expected = [f"{100 * measured[key]:.2f} %" for key in ('precision', 'recall', 'f1', 'map50_95')]
    assert [m.value for m in app.metric][:4] == [s.replace('.', ',') for s in expected]
    assert app.selectbox(key='performance_learning_version').options == ['V1', 'V2', 'V3', 'V4']
    assert any('28 images' in item.value for item in app.caption)
    app.selectbox(key='detection_mode').set_value('experimental_v4').run()
    app.selectbox(key='performance_final_class_model').set_value('experimental_v4').run()
    assert not app.exception
    app.selectbox(key='ui_language').select('English').run()
    assert not app.exception
    assert [m.value for m in app.metric][:4] == expected
    assert any('provisional' in item.value for item in app.caption)
    app.radio(key='section').set_value('dashboard').run()
    assert not app.exception
    assert app.session_state['active_model_info']['checkpoint'] == 'best_v4.pt'
