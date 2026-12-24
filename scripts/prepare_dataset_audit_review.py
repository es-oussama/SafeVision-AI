"""Prepare a small, explicitly unreviewed JPEG + SVG gallery from an audit.

Only selected original bytes are copied. No model, automatic truth, label fix,
or destructive operation is involved. Full datasets are never extracted.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path

from audit_detection_dataset import Source, file_sha256


def prepare(report_path, output, count=12):
    report_path, output = Path(report_path).resolve(), Path(output).resolve()
    report = json.loads(report_path.read_text(encoding='utf-8'))
    source = Source(report['source']['path'], yaml_member=report['source']['yaml'] if report['source']['kind'].startswith('zip') else None)
    try:
        if source.archive:
            assert file_sha256(source.path) == report['source']['archive_sha256'], 'Archive changed since audit.'
        records = {row['image']: row for row in report['records']}
        boxes, candidates, sizes = {}, [], defaultdict(list)
        for row in report['records']:
            parsed = []
            if row['label_sha256']:
                for line in source.read(row['label']).decode('utf-8-sig').splitlines():
                    if not line.strip():
                        continue
                    cls, x, y, width, height = map(float, line.split())
                    parsed.append((int(cls), x, y, width, height))
                    if row['width'] and row['height']:
                        area = width * row['width'] * height * row['height']
                        sizes[int(cls)].append((area, width * row['width'], height * row['height'], row['image']))
            boxes[row['image']] = parsed
        # One empty-label example per split, four large exact-box class conflicts,
        # one perceptual pair, then tiny objects from each class. All are unreviewed.
        for split in ('train', 'val', 'test'):
            empty = next((row for row in report['records'] if row['split'] == split and row['label_state'] == 'empty_unreviewed'), None)
            if empty:
                candidates.append((empty['image'], 'empty_label_unreviewed_' + split))
        conflicts = []
        for row in report['records']:
            seen, max_area = {}, 0
            for cls, x, y, width, height in boxes[row['image']]:
                key = (x, y, width, height)
                if key in seen and seen[key] != cls:
                    max_area = max(max_area, width * height)
                seen[key] = cls
            if max_area:
                conflicts.append((max_area, row['image']))
        for _, image in sorted(conflicts, reverse=True)[:4]:
            candidates.append((image, 'same_numeric_box_multiple_classes_review_only'))
        if report['near_pairs']:
            pair = report['near_pairs'][0]
            candidates.extend([(pair['image_a'], 'perceptual_pair_review_only_A'), (pair['image_b'], 'perceptual_pair_review_only_B')])
        for cls in sorted(sizes):
            candidates.extend((item[3], f'small_box_class_{cls}_review_only') for item in sorted(sizes[cls])[:3])
        selected, chosen = [], set()
        for image, reason in candidates:
            if image in chosen:
                continue
            selected.append((image, reason))
            chosen.add(image)
            if len(selected) >= count:
                break
        output.mkdir(parents=True, exist_ok=False)
        for folder in ('images', 'labels', 'boxes'):
            (output / folder).mkdir()
        entries, cards = [], []
        colors = {0: '#1d4ed8', 1: '#dc2626', 2: '#047857'}
        names = {int(key): name for key, name in report['class_names'].items()}
        for index, (image, reason) in enumerate(selected, 1):
            row = records[image]
            target = f'{index:02d}'
            image_name = target + Path(image).suffix.lower()
            data = source.read(image)
            import hashlib
            assert hashlib.sha256(data).hexdigest() == row['sha256']
            (output / 'images' / image_name).write_bytes(data)
            labels = source.read(row['label']) if row['label_sha256'] else b''
            (output / 'labels' / (target + '.txt')).write_bytes(labels)
            width, height = row['width'], row['height']
            if not width or not height:
                raise ValueError('Run audit with --pixel-hash first to record native dimensions.')
            rectangles = []
            for box_index, (cls, x, y, bw, bh) in enumerate(boxes[image], 1):
                left, top, box_width, box_height = (x - bw / 2) * width, (y - bh / 2) * height, bw * width, bh * height
                color = colors.get(cls, '#7c3aed')
                label = escape(f'{box_index}: {names.get(cls, str(cls))}')
                rectangles.append(f'<rect x="{left:.6f}" y="{top:.6f}" width="{box_width:.6f}" height="{box_height:.6f}" fill="none" stroke="{color}" stroke-width="2"/>')
                rectangles.append(f'<text x="{max(0,left):.6f}" y="{max(12,top-3):.6f}" fill="{color}" stroke="white" stroke-width=".4" paint-order="stroke" font-size="12">{label}</text>')
            svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><image href="../images/{image_name}" width="{width}" height="{height}"/>' + ''.join(rectangles) + '</svg>'
            (output / 'boxes' / (target + '.svg')).write_text(svg, encoding='utf-8')
            entry = {'id': target, 'source_image': image, 'source_label': row['label'], 'split': row['split'],
                     'selection_reason': reason, 'image_sha256': row['sha256'], 'label_sha256': row['label_sha256'],
                     'width': width, 'height': height, 'box_rows': len(boxes[image]),
                     'classes': dict(Counter(box[0] for box in boxes[image])), 'review_status': 'not_reviewed',
                     'original_copy': 'images/' + image_name, 'label_copy': f'labels/{target}.txt', 'overlay': f'boxes/{target}.svg'}
            entries.append(entry)
            cards.append(f'<section id="case-{target}"><h2>{target} · {escape(reason)} · {escape(row["split"])}</h2><p>{escape(image)}</p><p>État : non revu. {len(boxes[image])} boîtes du label existant ; aucune correction.</p><div class="pair"><figure><img src="images/{image_name}" alt="Original {target}"/><figcaption>JPEG original inchangé</figcaption></figure><figure><object data="boxes/{target}.svg" type="image/svg+xml"></object><figcaption>Boîtes du label existant, pas une vérité validée</figcaption></figure></div><p><a href="labels/{target}.txt">Label source copié</a> · <a href="boxes/{target}.svg">SVG</a></p><p>Revue humaine à consigner séparément : objets manquants, classes, étendue visible, ambiguïtés, fond confirmé ou non.</p></section>')
        page = '<!doctype html><html lang="fr"><meta charset="utf-8"><title>Audit dataset · revue humaine</title><style>body{font:16px system-ui;margin:24px;max-width:1500px}section{border-top:1px solid #cbd5e1;padding:18px 0}p{overflow-wrap:anywhere}.pair{display:flex;gap:18px}figure{margin:0;flex:1;min-width:0}img,object{width:100%;height:auto;aspect-ratio:1}figcaption{font-weight:bold}@media(max-width:800px){.pair{display:block}}</style><h1>Échantillon du dataset à examiner</h1><p>Originaux et labels préexistants copiés depuis le ZIP, sans inférence. Les motifs sont des candidats de revue, pas des erreurs confirmées. Un label vide ne prouve pas une scène négative. Aucun score de précision/rappel.</p><p>Dataset communiqué : Construction Site Safety v27, Roboflow Universe Projects, CC BY 4.0. Conserver les crédits du projet et vérifier les droits avant redistribution.</p>' + ''.join(cards) + '</html>'
        (output / 'index.html').write_text(page, encoding='utf-8')
        def percentile(values, q):
            values = sorted(values)
            at = (len(values) - 1) * q
            low = int(at)
            return values[low] + (values[min(low + 1, len(values) - 1)] - values[low]) * (at - low)
        distributions = {}
        for cls, values in sizes.items():
            sides = [item[0] ** .5 for item in values]
            distributions[cls] = {'class_name': names.get(cls), 'boxes': len(values),
                                  'sqrt_area_native_pixels': {'min': min(sides), 'p25': percentile(sides, .25), 'median': percentile(sides, .5), 'p75': percentile(sides, .75)},
                                  'sqrt_area_below_16px': sum(value < 16 for value in sides),
                                  'sqrt_area_below_32px': sum(value < 32 for value in sides),
                                  'small_boxes_are_not_automatically_incorrect': True}
        manifest = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'audit_report': str(report_path),
                    'audit_report_sha256': file_sha256(report_path), 'archive': report['source']['path'],
                    'archive_sha256': report['source']['archive_sha256'], 'source_script_sha256': file_sha256(__file__),
                    'items': entries, 'native_box_size_summary': distributions, 'new_annotations_created': False,
                    'existing_labels_modified': False, 'models_loaded': False, 'selection_is_not_random': True}
        (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(json.dumps({'review_cases': len(entries), 'html': str(output / 'index.html')}, indent=2))
    finally:
        source.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=12)
    args = parser.parse_args()
    if args.count <= 0 or args.output.exists():
        parser.error('Positive count and fresh output directory required.')
    prepare(args.audit, args.output, args.count)
