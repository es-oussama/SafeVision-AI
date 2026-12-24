"""Prepare original-pixel review crops and seal an explicitly provisional AI reference."""
from copy import deepcopy
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'datasets/v4_final_review_20261214/test'
OUTPUT = ROOT / 'outputs/final-validation-20261217'


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1048576), b''):
            result.update(chunk)
    return result.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def prepare():
    from PIL import Image
    OUTPUT.mkdir(exist_ok=True)
    source = SOURCE / 'annotations-ai-draft.json'
    document = json.loads(source.read_text(encoding='utf-8'))
    snapshot = OUTPUT / 'preservation-before.json'
    if not snapshot.exists():
        save(snapshot, {'annotations_sha256': digest(source), 'intake_sha256': digest(SOURCE / 'intake.json'),
                        'models': {str(p.relative_to(ROOT)): digest(p) for p in (ROOT / 'models').rglob('*.pt')},
                        'images': {i['image_file']: digest(SOURCE / 'images' / i['image_file']) for i in document['items']}})
    crops = OUTPUT / 'review/crops'
    crops.mkdir(parents=True, exist_ok=True)
    manifest = []
    for item in document['items']:
        if item['image_id'] not in (26, 27):
            continue
        with Image.open(SOURCE / 'images' / item['image_file']) as image:
            overview = image.copy()
            overview.thumbnail((1800, 1800))
            overview.save(crops / (Path(item['image_file']).stem + '-overview.jpg'), quality=90)
            for y in range(0, image.height, 1300):
                for x in range(0, image.width, 1400):
                    bbox = [x, y, min(x + 1400, image.width), min(y + 1300, image.height)]
                    name = f"{item['image_id']}-x{x}-y{y}.jpg"
                    image.crop(bbox).save(crops / name, quality=94)
                    manifest.append({'image_id': item['image_id'], 'file': name, 'bbox': bbox, 'resized': False})
    specific = {
        '01-basket': (1, [380, 775, 450, 860]),
        '03-operator': (3, [655, 290, 730, 395]),
        '05-horizon': (5, [465, 435, 515, 490]),
        '06-far-workers': (6, [520, 245, 567, 306]),
        '13-blurred-background': (13, [0, 0, 230, 330]),
        '14-background-worker': (14, [580, 275, 630, 333]),
        '16-orange-top': (16, [630, 125, 810, 280]),
        '17-background-worker': (17, [580, 320, 625, 380]),
        '19-far-workers': (19, [75, 540, 200, 610]),
        '23-extended-hand': (23, [570, 235, 690, 340]),
        '25-orange-garment': (25, [280, 230, 415, 495]),
        '28-yellow-garment': (28, [1430, 850, 1600, 1100]),
    }
    for name, (image_id, bbox) in specific.items():
        item = document['items'][image_id - 1]
        with Image.open(SOURCE / 'images' / item['image_file']) as image:
            crop = image.crop(bbox)
            factor = min(6, max(1, 650 // max(crop.size)))
            crop = crop.resize((crop.width * factor, crop.height * factor), Image.Resampling.NEAREST)
            crop.save(crops / (name + '.png'))
        manifest.append({'image_id': image_id, 'file': name + '.png', 'bbox': bbox,
                         'display_scale': factor, 'source_pixels_unchanged_before_display_scaling': True})
    save(OUTPUT / 'review/crop-manifest.json', manifest)
    print(json.dumps({'output': str(OUTPUT), 'native_large_image_tiles': sum('resized' in r for r in manifest),
                      'small_detail_crops': len(specific)}))


def seal():
    from PIL import Image
    original = json.loads((SOURCE / 'annotations-ai-draft.json').read_text(encoding='utf-8'))
    journal = json.loads((OUTPUT / 'review/visual-review-journal.json').read_text(encoding='utf-8'))
    if {r['image_id'] for r in journal['images']} != set(range(1, 29)):
        raise ValueError('The visual journal must describe each of the 28 actual reviews')
    document = deepcopy(original)
    changes = []
    for record in journal['images']:
        item = document['items'][record['image_id'] - 1]
        if not record.get('observations') or not record.get('examined_views'):
            raise ValueError('Missing real review evidence')
        objects = {o['id']: o for o in item['objects']}
        for edit in record.get('object_edits', []):
            old = deepcopy(objects[edit['id']])
            objects[edit['id']].update(edit['changes'])
            changes.append({'image_id': item['image_id'], 'object_id': edit['id'], 'before': old,
                            'after': deepcopy(objects[edit['id']]), 'reason': edit['reason']})
        item['ai_visual_review_complete'] = True
        item['ai_review'] = {'kind': 'ai_visual_originals_and_documented_crops',
                             'observations': record['observations'], 'examined_views': record['examined_views'],
                             'ai_confirmed_empty': len(item['objects']) == 0}
        item['annotation_status'] = 'draft'
        for name in ('annotator', 'annotated_at', 'reviewer', 'reviewed_at'):
            if item.get(name) is not None:
                raise ValueError('Original human fields must remain verbatim')
    document['reference_status'] = 'ai_visually_reviewed_provisional'
    document['ai_review_completed_at'] = datetime.now(timezone.utc).isoformat()
    document['review_authority'] = 'User explicitly requested AI review of all 28 images; no human attestation'
    destination = OUTPUT / 'reference-28-ai-reviewed-PRELIMINARY.json'
    if destination.exists():
        raise ValueError('The frozen reference already exists; use a separate reviewed version')
    save(destination, document)
    save(OUTPUT / 'review/annotation-changes.json', changes)
    save(OUTPUT / 'reference-seal.json', {'reference_sha256': digest(destination),
        'original_reference_sha256': digest(SOURCE / 'annotations-ai-draft.json'), 'images': 28,
        'provisional': True, 'human_signatures_created': 0, 'sealed_before_model_inference': True,
        'objects': len([o for i in document['items'] for o in i['objects']]),
        'ignored_objects': sum(o['ignore'] for i in document['items'] for o in i['objects']),
        'changes': len(changes), 'original_images': {i['image_file']: digest(SOURCE / 'images' / i['image_file']) for i in document['items']}})
    print(json.dumps({'reference': str(destination), 'sha256': digest(destination), 'changes': len(changes)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['prepare', 'seal'])
    arguments = parser.parse_args()
    prepare() if arguments.phase == 'prepare' else seal()
