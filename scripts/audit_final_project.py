"""Read-only project audit and assembly of the final university deliverables."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'outputs/final-audit-20261220'
FINAL = ROOT / 'outputs/final-validation-20261217'
DATA = ROOT / 'datasets/v4_experimental_20261215/dataset'
TEST = ROOT / 'datasets/v4_final_review_20261214/test'
PREVIOUS = ROOT / 'outputs/v4-comparison-20261215'
MODES = ('fast', 'balanced', 'detailed', 'experimental_v4')
NAMES = ('Hardhat', 'Person', 'Safety Vest')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def csv_file(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def inventory():
    from packaging.requirements import Requirement
    protected = read(FINAL / 'preservation-before.json')
    weights = [{
        'file': name, 'sha256': digest(ROOT / name), 'bytes': (ROOT / name).stat().st_size,
        'matches_preserved_original': digest(ROOT / name) == expected,
    } for name, expected in protected['models'].items()]
    assert all(row['matches_preserved_original'] for row in weights)
    assert digest(TEST / 'annotations-ai-draft.json') == protected['annotations_sha256']
    assert digest(TEST / 'intake.json') == protected['intake_sha256']
    assert all(digest(TEST / 'images' / name) == expected for name, expected in protected['images'].items())
    requirements = []
    for line in (ROOT / 'requirements.txt').read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        requirement = Requirement(line)
        version = metadata.version(requirement.name)
        requirements.append({'package': requirement.name, 'installed': version,
                             'requirement': str(requirement), 'compatible': version in requirement.specifier})
    assert all(row['compatible'] for row in requirements)
    source_files = [ROOT / 'app.py']
    for folder in ('src', 'scripts', 'tests'):
        source_files.extend(sorted((ROOT / folder).rglob('*.py')))
    for path in source_files:
        ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    files = [{'path': str(path.relative_to(ROOT)), 'bytes': path.stat().st_size, 'sha256': digest(path)}
             for path in source_files]
    csv_file(OUT / 'source-inventory.csv', files)
    check = subprocess.run([sys.executable, '-m', 'pip', 'check'], capture_output=True, text=True, check=False)
    result = {'completed_at': datetime.now(timezone.utc).isoformat(), 'weights': weights,
              'original_28_images_unchanged': True, 'original_annotations_unchanged': True,
              'python': sys.version, 'python_source_files_parsed': len(source_files),
              'requirements': requirements, 'pip_check_exit_code': check.returncode,
              'pip_check_stdout': check.stdout.strip(), 'pip_check_stderr': check.stderr.strip(),
              'training_performed': False, 'human_signatures_created': 0}
    save(OUT / 'project-integrity.json', result)
    print('Project inventory and weight preservation verified', flush=True)


def dataset_audit():
    manifest = read(DATA / 'EXPERIMENTAL_MANIFEST.json')
    splits, groups, dimensions = Counter(), defaultdict(set), Counter()
    boxes, empty = defaultdict(Counter), Counter()
    files, pixels = defaultdict(list), defaultdict(list)
    for item in manifest['images']:
        image, label = DATA / item['image'], DATA / item['label']
        assert digest(image) == item['image_sha256'] and digest(label) == item['label_sha256']
        split = item['split']
        splits[split] += 1
        groups[item['source_group']].add(split)
        dimensions[item['width'], item['height']] += 1
        files[item['image_sha256']].append(item['image'])
        pixels[item['rgb_sha256']].append(item['image'])
        lines = label.read_text().splitlines()
        empty[split] += not lines
        for line in lines:
            values = list(map(float, line.split()))
            assert len(values) == 5 and values[0].is_integer() and int(values[0]) in (0, 1, 2)
            class_id, x, y, width, height = values
            assert width > 0 and height > 0
            assert -1e-6 <= x-width/2 and x+width/2 <= 1+1e-6
            assert -1e-6 <= y-height/2 and y+height/2 <= 1+1e-6
            boxes[split][int(class_id)] += 1
    reference = read(FINAL / 'reference-28-ai-reviewed-PRELIMINARY.json')
    reserved_files = {row['file_sha256'] for row in reference['items']}
    reserved_pixels = {row['rgb_sha256'] for row in reference['items']}
    old = ROOT / 'outputs/v4-preparation-20261213/dataset-audit'
    with (old / 'images.csv').open(encoding='utf-8-sig', newline='') as handle:
        legacy = list(csv.DictReader(handle))
    overlaps = {
        'v4_independent_file': sum(key in reserved_files for key in files),
        'v4_independent_pixel': sum(key in reserved_pixels for key in pixels),
        'legacy_independent_file': sum(row['sha256'] in reserved_files for row in legacy),
        'legacy_independent_pixel': sum(row['pixel_sha256'] in reserved_pixels for row in legacy),
    }
    assert not any(overlaps.values())
    statistics = [{'dataset': 'V4', 'split': split, 'images': splits[split], 'empty_labels': empty[split],
                   **{name: boxes[split][index] for index, name in enumerate(NAMES)}} for split in ('train', 'val')]
    original_report = read(old / 'report.json')
    assert digest(original_report['source']['path']) == original_report['source']['archive_sha256']
    for split in ('train', 'val', 'test'):
        rows = [r for r in legacy if r['split'] == split]
        counts = Counter()
        for row in rows:
            counts.update({int(key): value for key, value in json.loads(row['classes']).items()})
        statistics.append({'dataset': 'V1-V3 archive compatible', 'split': split, 'images': len(rows),
                           'empty_labels': sum(row['label_rows'] == '0' for row in rows),
                           **{name: counts[index] for index, name in enumerate(NAMES)}})
    csv_file(OUT / 'dataset-statistics.csv', statistics)
    result = {'actual_v4_images': sum(splits.values()), 'statistics': statistics,
              'source_groups_and_splits': {key: sorted(value) for key, value in groups.items()},
              'cross_split_source_groups': [key for key, value in groups.items() if len(value) > 1],
              'duplicate_image_files': [value for value in files.values() if len(value) > 1],
              'duplicate_decoded_pixels_as_manifested': [value for value in pixels.values() if len(value) > 1],
              'original_image_label_sha256_checks': 2 * sum(splits.values()),
              'overlap_with_28_reference': overlaps,
              'original_dataset_archive': original_report['source'],
              'legacy_source_family_audit': str((old / 'source-family-review.json').relative_to(ROOT)),
              'scope_limit': 'Exact hashes and collection groups cannot prove capture-level or pretraining independence.',
              'human_verified_dataset': False, 'training_performed': False}
    save(OUT / 'dataset-audit.json', result)
    dataset_figures(statistics, manifest, original_report)
    print('988 image/label pairs and dataset statistics verified', flush=True)


def dataset_figures(statistics, manifest, original_report):
    from PIL import Image, ImageDraw, ImageFont
    os.environ['MPLCONFIGDIR'] = str(ROOT / '.cache/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, dataset in zip(axes, ('V1-V3 archive compatible', 'V4')):
        selected = [row for row in statistics if row['dataset'] == dataset]
        x = np.arange(len(selected))
        for index, name in enumerate(NAMES):
            ax.bar(x+(index-1)*.24, [row[name] for row in selected], .24, label=name)
        ax.set_xticks(x, [row['split'] for row in selected])
        ax.set_ylabel('Boîtes existantes')
        ax.set_title(dataset)
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / 'dataset-class-distribution.png', dpi=170)
    plt.close(fig)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 17)
    for kind in ('historical', 'v4'):
        board = Image.new('RGB', (1140, 900), '#f4f6fa')
        draw = ImageDraw.Draw(board)
        if kind == 'v4':
            selected = [manifest['images'][round(index*(len(manifest['images'])-1)/8)] for index in range(9)]
            samples = [(row['split']+' / '+Path(row['image']).name, (DATA / row['image']).read_bytes()) for row in selected]
        else:
            with zipfile.ZipFile(original_report['source']['path']) as archive:
                names = sorted(n for n in archive.namelist() if n.lower().endswith('.jpg'))
                selected = [names[round(index*(len(names)-1)/8)] for index in range(9)]
                samples = [(name, archive.read(name)) for name in selected]
        for index, (name, data) in enumerate(samples):
            with Image.open(io.BytesIO(data)) as source:
                image = source.convert('RGB')
                image.thumbnail((360, 252))
            x, y = (index % 3)*380+10, (index // 3)*300+10
            board.paste(image, (x+(360-image.width)//2, y))
            draw.text((x, y+257), name[:42], font=font, fill='#15223a')
        board.save(OUT / ('dataset-examples-'+kind+'.jpg'), quality=90)


def association_audit(reference_path=None, evaluation_root=None, output_root=None):
    from src.compliance import assess_compliance
    from src.schemas import Detection
    folder = evaluation_root or FINAL / 'independent28-controlled640'
    destination = output_root or OUT
    reference_file = reference_path or FINAL / 'reference-28-ai-reviewed-PRELIMINARY.json'
    reference = read(reference_file)
    prediction = read(folder / 'predictions.json')
    records = read(folder / 'per-object-records.json')['records']
    by_id = {item['image_id']: item for item in reference['items']}
    grouped = defaultdict(list)
    for record in records:
        grouped[record['image_id'], record['mode']].append(record)
    rows, totals = [], defaultdict(Counter)
    for case in prediction['items']:
        if case['confidence'] != .25:
            continue
        item = by_id[case['image_id']]
        matches = grouped[item['image_id'], case['mode']]
        matched = {r['prediction']['id']: r['gt']['id'] for r in matches if r['outcome'] == 'tp'}
        ignored = {r['prediction']['id'] for r in matches if r['outcome'] == 'ignored_prediction'}
        objects = {obj['id']: obj for obj in item['objects']}
        expected = {(r['person_id'], r['equipment_id']) for r in item.get('person_equipment_relations') or []
                    if not objects[r['person_id']]['ignore'] and not objects[r['equipment_id']]['ignore']}
        result = assess_compliance([Detection(**{**obj, 'bbox': tuple(obj['bbox'])}) for obj in case['detections']],
                                   (item['width'], item['height']))
        for person in result.people:
            if person.status == 'detected_compliant':
                ids = (person.person.id, person.hardhat.id, person.vest.id)
                if any(identifier in ignored for identifier in ids):
                    totals[case['mode']]['compliant_with_ignored_endpoint'] += 1
                elif all((matched.get(person.person.id), matched.get(equipment.id)) in expected
                         for equipment in (person.hardhat, person.vest)):
                    totals[case['mode']]['compliant_supported_by_reference_matches'] += 1
                else:
                    totals[case['mode']]['compliant_not_fully_supported_at_iou50'] += 1
            for equipment in (person.hardhat, person.vest):
                if equipment is None:
                    continue
                if person.person.id in ignored or equipment.id in ignored:
                    reason = 'ignored_endpoint'
                elif (matched.get(person.person.id), matched.get(equipment.id)) in expected:
                    reason = 'correct_reference_link'
                elif person.person.id not in matched or equipment.id not in matched:
                    reason = 'unmatched_detection_endpoint'
                else:
                    reason = 'different_or_unrecorded_reference_owner'
                totals[case['mode']][reason] += 1
                rows.append({'mode': case['mode'], 'image_id': item['image_id'], 'person_detection': person.person.id,
                             'equipment_detection': equipment.id, 'reference_person': matched.get(person.person.id),
                             'reference_equipment': matched.get(equipment.id), 'classification': reason})
    csv_file(destination / 'association-diagnostics.csv', rows)
    save(destination / 'association-diagnostics.json', {
        'reference_sha256': digest(reference_file),
        'reference_status': 'AI-reviewed provisional', 'model_totals': dict(totals),
        'interpretation': 'FP link endpoints can be wrong detections or boxes below IoU .50. Different/unrecorded owner still requires visual review.',
        'raw_rows': len(rows), 'neural_inference_repeated': False})
    print('Equipment association error causes reconstructed from frozen predictions', flush=True)


def notebooks_and_review():
    folder = OUT / 'notebooks'
    folder.mkdir(exist_ok=True)
    original_path = Path(read(ROOT / 'outputs/v4-preparation-20261213/dataset-audit/notebook-code-evidence.json')['notebook_path'])
    notebook = read(original_path)
    redactions = 0
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            source = ''.join(cell.get('source', []))
            source, count = re.subn(r'''(?i)(api_key\s*=\s*)["'][^"']+["']''',
                                    r'\1__import__("getpass").getpass("Roboflow API key")', source)
            redactions += count
            cell['source'] = source.splitlines(keepends=True)
            cell['outputs'] = []
            cell['execution_count'] = None
        cell['metadata'] = {}
    notebook['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}}
    save(folder / 'SafeVision_V1_V2_V3_HISTORICAL_SANITIZED.ipynb', notebook)
    shutil.copy2(ROOT / 'datasets/v4_experimental_20261215/SafeVision_V4_EXPERIMENTAL_YOLOv8s_640.ipynb',
                 folder / 'SafeVision_V4_EXPERIMENTAL_YOLOv8s_640.ipynb')
    save(folder / 'provenance.json', {'historical_source': str(original_path), 'historical_source_sha256': digest(original_path),
                                     'credentials_replaced_with_interactive_prompt': redactions,
                                     'outputs_and_execution_counters_removed': True, 'notebooks_executed': False})
    review = OUT / 'human-review-28'
    review.mkdir(exist_ok=True)
    source = ROOT / 'scripts/v4_annotation_tool'
    for name in ('annotation.js', 'annotation.css', 'GUIDE_FR.md'):
        shutil.copy2(source / name, review / name)
    shutil.copy2(ROOT / 'docs/V4_ANNOTATION_SCHEMA.md', review / 'V4_ANNOTATION_SCHEMA.md')
    reference = read(FINAL / 'reference-28-ai-reviewed-PRELIMINARY.json')
    # The original UI initializes with these provisional boxes. All human fields stay null.
    template_html = (source / 'annotation.html').read_text(encoding='utf-8')
    template_html = template_html.replace('30 images sans prédictions.', '28 photographies avec propositions visuelles IA provisoires.')
    template_html = re.sub(r'(<script id="annotationTemplate" type="application/json">).*?(</script>)',
                           lambda match: match[1] + json.dumps(reference, ensure_ascii=False).replace('</', '<\\/') + match[2],
                           template_html, flags=re.S)
    assert 'reference-28' not in template_html or len(template_html) > 100000
    assert 'ai_visually_reviewed_provisional' in template_html, 'Template insertion failed'
    (review / 'annotation.html').write_text(template_html, encoding='utf-8')
    save(review / 'annotation-template.json', reference)
    images = review / 'images'
    images.mkdir(exist_ok=True)
    for item in reference['items']:
        shutil.copy2(TEST / 'images' / item['image_file'], images / item['image_file'])
    ambiguous = [{'image_id': item['image_id'], 'image_file': item['image_file'], 'object_id': obj['id'],
                  'class_name': NAMES[obj['class_id']], 'notes': obj.get('attributes', {}).get('notes', '')}
                 for item in reference['items'] for obj in item['objects'] if obj['ignore']]
    csv_file(review / 'ambiguous-objects.csv', ambiguous)
    print('Historical notebooks sanitized and 28-image human review interface prepared', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('inventory', 'datasets', 'associations', 'review', 'all'))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, path in {'TEMP': '.cache/tmp', 'TMP': '.cache/tmp', 'TMPDIR': '.cache/tmp', 'MPLCONFIGDIR': '.cache/matplotlib'}.items():
        os.environ[name] = str(ROOT / path)
    for phase, function in (('inventory', inventory), ('datasets', dataset_audit),
                            ('associations', association_audit), ('review', notebooks_and_review)):
        if args.phase in (phase, 'all'):
            function()


if __name__ == '__main__':
    main()
