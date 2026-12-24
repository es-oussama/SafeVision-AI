"""Evaluate the four frozen PPE checkpoints against the sealed 28-image reference."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import evaluate_human_annotations as core
from scripts.prepare_final_reference import OUTPUT, SOURCE

MODES = ('fast', 'balanced', 'detailed', 'experimental_v4')
IOU_THRESHOLDS = tuple(round(.50 + index * .05, 2) for index in range(10))
PARAMETERS = {'input_size': 640, 'fixed_confidence': .25, 'ap_confidence_floor': .001,
              'nms_iou': .45, 'matching_iou': .50, 'ap_matching_ious': IOU_THRESHOLDS,
              'threads': 4, 'device': 'cpu', 'tracking': False, 'rect': False,
              'half': False, 'augment': False, 'max_det': 300}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    core.atomic_json(path, value)


def validate_reference(reference_path, allow_ai_review, seal_path=None):
    original = read(SOURCE / 'annotations-ai-draft.json')
    reference = read(reference_path)
    if allow_ai_review:
        seal = read(seal_path or OUTPUT / 'reference-seal.json')
        core.require(core.sha256(reference_path) == seal['reference_sha256'], 'The sealed reference changed')
        core.require(seal.get('original_reference_sha256') == core.sha256(SOURCE / 'annotations-ai-draft.json'),
                     'The seal refers to a different original reference')
    core.require(reference.get('format') == 'safevision_human_ground_truth_v1'
                 and reference.get('schema_version') == 1, 'Invalid annotation document format')
    core.require(reference.get('classes') == core.CLASSES, 'Changed class mapping')
    core.require(len(reference['items']) == 28, 'Expected the frozen 28 images')
    original_by_id = {item['image_id']: item for item in original['items']}
    core.require(len({item['image_id'] for item in reference['items']}) == 28, 'Duplicate image identity')
    normalized = []
    for item in reference['items']:
        expected = original_by_id[item['image_id']]
        for field in ('image_id', *core.SOURCE_FIELDS):
            core.require(item.get(field) == expected.get(field), 'Changed source identity ' + field)
        image_path = SOURCE / 'images' / item['image_file']
        core.require(core.sha256(image_path) == item['file_sha256'], 'Changed original pixels')
        if allow_ai_review:
            core.require(seal.get('original_images', {}).get(item['image_file']) == item['file_sha256'],
                         'The seal refers to different original pixels')
            core.require(reference.get('reference_status') == 'ai_visually_reviewed_provisional'
                         and item.get('ai_visual_review_complete') is True
                         and item.get('ai_review', {}).get('observations'), 'Incomplete AI review')
            core.require(item['annotation_status'] == 'draft' and all(item.get(field) is None
                         for field in ('annotator', 'annotated_at', 'reviewer', 'reviewed_at')),
                         'AI references cannot create human attestations')
        else:
            core.require(core.text(item.get('annotator')) and core.text(item.get('reviewer')),
                         'The reference has no completed independent human review')
            annotator = ' '.join(item['annotator'].split()).casefold()
            reviewer = ' '.join(item['reviewer'].split()).casefold()
            core.require(item['annotation_status'] == 'verified' and annotator and reviewer
                         and annotator != reviewer
                         and item.get('all_visible_target_objects_reviewed') is True,
                         'The reference has no completed independent human review')
            core.require(core.parse_date(item['reviewed_at']) >= core.parse_date(item['annotated_at']),
                         'Invalid human review chronology')
            core.require(core.text(reference.get('annotation_policy')), 'Missing class convention')
            core.require(type(item.get('confirmed_empty')) is bool
                         and item['confirmed_empty'] == (len(item['objects']) == 0),
                         'Human empty-scene confirmation is missing or inconsistent')
        core.require(isinstance(item['objects'], list), 'Unknown annotation list')
        core.require(item['objects'] or item.get('ai_review', {}).get('ai_confirmed_empty') is True
                     or item.get('confirmed_empty') is True, 'Unconfirmed empty image')
        identifiers, boxes = set(), set()
        for obj in item['objects']:
            core.require(type(obj['class_id']) is int and obj['class_id'] in (0, 1, 2), 'Invalid class')
            core.require(obj['id'] not in identifiers and isinstance(obj['id'], str), 'Duplicate object identity')
            identifiers.add(obj['id'])
            core.validate_bbox(obj['bbox'], item['width'], item['height'])
            core.normalized_attributes(obj, item)
            core.require(type(obj.get('ignore')) is bool, 'Missing explicit ignore flag')
            box_key = (obj['class_id'], tuple(obj['bbox']))
            core.require(box_key not in boxes, 'Duplicate same-class reference box')
            boxes.add(box_key)
            if obj['ignore']:
                core.require(core.text(obj.get('attributes', {}).get('notes')) or core.text(item.get('notes')),
                             'Ignored human reference region needs a written justification')
        objects = {obj['id']: obj for obj in item['objects']}
        assigned = set()
        for relation in item.get('person_equipment_relations') or []:
            core.require(objects[relation['person_id']]['class_id'] == 1
                         and objects[relation['equipment_id']]['class_id'] in (0, 2)
                         and relation['equipment_id'] not in assigned, 'Invalid equipment ownership')
            assigned.add(relation['equipment_id'])
        normalized.append({**item, 'image_path': image_path})
    return reference, normalized


def infer(items, output, reference_sha):
    import numpy as np
    from PIL import Image
    from src.detector import PPEDetector, _CPU_RUNTIME_LOCK
    from src.model_registry import freeze_metadata
    from scripts.benchmark_v3_resolution import ForwardVerifier
    import torch

    class EvaluationDetector(PPEDetector):
        def __init__(self, mode):
            super().__init__(mode=mode, threads=4)
            native = self.input_size
            with _CPU_RUNTIME_LOCK, self._lock:
                self._profile = replace(self.profile, input_size=640)
                self._input_size = 640
                self._metadata = freeze_metadata({**self.metadata, 'input_size': 640,
                    'profile_default_input_size': native, 'resolution_scope': 'external_controlled640_evaluation'})

    archive = {'reference_sha256': reference_sha, 'parameters': PARAMETERS, 'models': {}, 'items': []}
    with (output / 'predictions.incremental.jsonl').open('x', encoding='utf-8') as incremental:
        for mode in MODES:
            print('Loading ' + mode + ' at 640 on CPU4', flush=True)
            detector = EvaluationDetector(mode)
            archive['models'][mode] = dict(detector.metadata)
            verifier = ForwardVerifier(torch, detector, 4)
            try:
                detector.warmup()
                for index, item in enumerate(items, 1):
                    with Image.open(item['image_path']) as image:
                        rgb = np.array(image.convert('RGB'))
                    core.require(rgb.shape[:2] == (item['height'], item['width']) and
                                 hashlib.sha256(rgb.tobytes()).hexdigest() == item['rgb_sha256'],
                                 'Decoded original differs from the frozen reference')
                    for confidence in (.25, .001):
                        verifier.begin()
                        result = detector.predict(rgb, confidence, .45, tracking=False)
                        forward = verifier.finish(confidence)
                        record = {'image_id': item['image_id'], 'image_file': item['image_file'],
                                  'source_id': item['source_id'], 'mode': mode, 'confidence': confidence,
                                  'actual_forward': forward, 'network_ms': result.inference_ms,
                                  'detector_ms': result.detector_ms,
                                  'detections': [asdict(detection) for detection in result.detections]}
                        archive['items'].append(record)
                        incremental.write(json.dumps(record, allow_nan=False) + '\n')
                        incremental.flush()
                    del rgb
                    if index % 7 == 0:
                        print(mode + ' ' + str(index) + '/28 originals', flush=True)
            finally:
                verifier.close()
            del detector, verifier
            gc.collect()
    save(output / 'predictions.json', archive)
    return archive


def average_precision(objects_by_image, prediction_rows, class_id, threshold, compute_ap):
    """Stable confidence-ranked, class-aware 101-recall-point AP at one IoU."""
    import numpy as np
    support = sum(obj['class_id'] == class_id and not obj['ignore']
                  for objects in objects_by_image.values() for obj in objects)
    if not support:
        return None
    decisions = []
    for row in prediction_rows:
        _, matches = core.match_image(objects_by_image[row['image_id']], row['detections'], threshold)
        for match in matches:
            if match['class_id'] == class_id and match['outcome'] in ('tp', 'fp'):
                decisions.append((match['prediction']['confidence'], match['outcome'] == 'tp'))
    decisions.sort(key=lambda pair: -pair[0])
    if not decisions:
        return 0.0
    correct = np.array([pair[1] for pair in decisions], dtype=float).cumsum()
    precision = correct / np.arange(1, len(correct) + 1)
    recall = correct / support
    return float(compute_ap(recall, precision)[0])


def score(items, archive, output, evaluation_status='ai_visually_reviewed_provisional'):
    from ultralytics.utils.metrics import compute_ap
    from src.compliance import assess_compliance
    from src.schemas import Detection
    objects_by_image = {item['image_id']: item['objects'] for item in items}
    by_id = {item['image_id']: item for item in items}
    class_rows, global_rows, records, per_image, relation_rows = [], [], [], [], []
    strata = defaultdict(Counter)
    for mode in MODES:
        fixed = [row for row in archive['items'] if row['mode'] == mode and row['confidence'] == .25]
        low = [row for row in archive['items'] if row['mode'] == mode and row['confidence'] == .001]
        totals = {class_id: Counter() for class_id in (0, 1, 2)}
        relations = Counter()
        for row in fixed:
            item = by_id[row['image_id']]
            counts, matches = core.match_image(item['objects'], row['detections'], .50)
            for class_id, count in counts.items():
                totals[class_id].update({key: count[key] for key in ('tp', 'fp', 'fn', 'ignored_predictions', 'ignored_gt')})
                per_image.append({'mode': mode, 'image_id': item['image_id'], 'image_file': item['image_file'],
                                  'source_id': item['source_id'], 'class_id': class_id, **count})
            for match in matches:
                records.append({'mode': mode, 'image_id': item['image_id'], 'image_file': item['image_file'], **match})
                if match['outcome'] in ('tp', 'fn'):
                    for tag, value in core.gt_strata(match['gt'], item['width'], item['height']).items():
                        strata[mode, match['class_id'], tag, value][match['outcome']] += 1
            decisions = assess_compliance([Detection(**{**d, 'bbox': tuple(d['bbox'])}) for d in row['detections']],
                                          (item['width'], item['height']))
            matched = {m['prediction']['id']: m['gt']['id'] for m in matches if m['outcome'] == 'tp'}
            ignored = {m['prediction']['id'] for m in matches if m['outcome'] == 'ignored_prediction'}
            objects = {obj['id']: obj for obj in item['objects']}
            expected = {(r['person_id'], r['equipment_id']) for r in (item.get('person_equipment_relations') or [])
                        if not objects[r['person_id']]['ignore'] and not objects[r['equipment_id']]['ignore']}
            correct = 0
            for person in decisions.people:
                for equipment in (person.hardhat, person.vest):
                    if equipment is None:
                        continue
                    if person.person.id in ignored or equipment.id in ignored:
                        relations['ignored_links'] += 1
                    elif (matched.get(person.person.id), matched.get(equipment.id)) in expected:
                        correct += 1
                        relations['tp_links'] += 1
                    else:
                        relations['fp_links'] += 1
            relations['fn_links'] += len(expected) - correct
            relations['reference_links'] += len(expected)
            relations['detected_compliant_person_occurrences'] += decisions.compliant_count
            relations['review_person_occurrences'] += decisions.review_count
            relations['unassigned_equipment_detections'] += len(decisions.unassigned)
            if not item['objects']:
                relations['empty_scene_false_positive_detections'] += len(row['detections'])
        model_classes = []
        for class_id in (0, 1, 2):
            aps = [average_precision(objects_by_image, low, class_id, threshold, compute_ap) for threshold in IOU_THRESHOLDS]
            count = core.metric_counts(**totals[class_id])
            result = {'mode': mode, 'class_id': class_id, 'class_name': core.CLASSES[str(class_id)], **count,
                      'ap50': aps[0], 'ap50_95': sum(aps) / len(aps),
                      'ap_by_iou': dict(zip(map(str, IOU_THRESHOLDS), aps))}
            class_rows.append(result)
            model_classes.append(result)
        summed = {key: sum(totals[c][key] for c in (0, 1, 2)) for key in ('tp', 'fp', 'fn', 'ignored_predictions', 'ignored_gt')}
        global_rows.append({'mode': mode, **core.metric_counts(**summed),
            'macro_precision': sum(r['precision'] for r in model_classes) / 3,
            'macro_recall': sum(r['recall'] for r in model_classes) / 3,
            'macro_f1': sum(r['f1'] for r in model_classes) / 3,
            'map50': sum(r['ap50'] for r in model_classes) / 3,
            'map50_95': sum(r['ap50_95'] for r in model_classes) / 3})
        for key in ('tp_links', 'fp_links', 'fn_links', 'reference_links', 'ignored_links',
                    'detected_compliant_person_occurrences', 'review_person_occurrences',
                    'unassigned_equipment_detections', 'empty_scene_false_positive_detections'):
            relations.setdefault(key, 0)
        relation_rows.append({'mode': mode, **dict(relations)})
    stratum_rows = []
    for (mode, class_id, tag, value), counts in strata.items():
        support = counts['tp'] + counts['fn']
        stratum_rows.append({'mode': mode, 'class_id': class_id, 'tag': tag, 'value': value,
                             'tp': counts['tp'], 'fn': counts['fn'], 'support': support,
                             'recall': counts['tp'] / support})
    summary = {'status': 'completed', 'evaluation_status': evaluation_status,
        'reference_sha256': archive['reference_sha256'], 'images': 28, 'parameters': PARAMETERS,
        'models': archive['models'], 'global_metrics': global_rows, 'class_metrics': class_rows,
        'association_metrics': relation_rows, 'strata': stratum_rows,
        'matching_rule': core.MATCHING_RULE, 'ap_implementation': 'installed Ultralytics compute_ap, 101 recall points',
        'ap_implementation_sha256': core.sha256(ROOT / '.venv/Lib/site-packages/ultralytics/utils/metrics.py'),
        'ignore_policy': 'same-class ignore regions absorb unmatched detections at each evaluation IoU, after real GT matching',
        'completed_at': datetime.now(timezone.utc).isoformat(), 'human_signatures_created': 0,
        'training_performed': False}
    save(output / 'summary.json', summary)
    save(output / 'per-object-records.json', {'records': records})
    core.write_csv(output / 'global-metrics.csv', global_rows)
    core.write_csv(output / 'class-metrics.csv', [{k: v for k, v in row.items() if k != 'ap_by_iou'} for row in class_rows])
    core.write_csv(output / 'per-image-class.csv', per_image)
    core.write_csv(output / 'association-metrics.csv', relation_rows)
    core.write_csv(output / 'condition-recall.csv', stratum_rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ai-reviewed-provisional', action='store_true')
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--reference', type=Path, default=OUTPUT / 'reference-28-ai-reviewed-PRELIMINARY.json')
    parser.add_argument('--reference-seal', type=Path, help='Explicit seal for a separately preserved AI reference revision')
    parser.add_argument('--output', type=Path, default=OUTPUT / 'independent28-controlled640')
    args = parser.parse_args()
    core.configure_local_inference_cache()
    reference, items = validate_reference(args.reference, args.ai_reviewed_provisional, args.reference_seal)
    if args.validate_only:
        print(json.dumps({'valid': True, 'images': len(items), 'provisional': args.ai_reviewed_provisional}))
        return 0
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'summary.json').exists():
        raise ValueError('Completed evaluation exists; preserve it and choose a new output')
    start = perf_counter()
    archive = infer(items, args.output, core.sha256(args.reference))
    qualification = 'ai_visually_reviewed_provisional' if args.ai_reviewed_provisional else 'human_verified_reference'
    summary = score(items, archive, args.output, qualification)
    summary['reference_review'] = reference.get('ai_review_summary', {})
    save(args.output / 'summary.json', summary)
    print(json.dumps({'completed': True, 'seconds': perf_counter() - start,
                      'global_metrics': summary['global_metrics']}, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
