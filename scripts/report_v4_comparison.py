"""Render audited four-model results; never infer, train, tune or access reserved pixels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from html import escape
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.evaluate_human_annotations import configure_local_inference_cache, sha256, atomic_json

OUT = ROOT / 'outputs/v4-comparison-20261215'
DIAG = OUT / 'diagnostic-four-models'
PACK = ROOT / 'outputs/v4-preparation-20261213/annotation-pack'
MODES = ['fast', 'balanced', 'detailed', 'experimental_v4']
NAMES = dict(zip(MODES, ['V1 · Fast', 'V2 · Balanced', 'V3 · Detailed', 'V4 · Expérimental']))
CLASSES = {0: 'Hardhat', 1: 'Person', 2: 'Safety Vest'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(stream)]


def write_csv(path, rows):
    """Rebuild derived report tables, keeping original evaluation exports immutable."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.report-tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |',
                     *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]]) + '\n'


def pct(v):
    return f'{float(v)*100:.2f} %'


def associations(reference, predictions, records):
    """Separate detection failures from actual ownership errors using fixed matches."""
    from src.compliance import assess_compliance, ASSOCIATION_POLICY
    from src.schemas import Detection
    refs = {i['image_id']: i for i in reference['items']}
    grouped = defaultdict(list)
    for r in records:
        grouped[r['mode'], r['image_id']].append(r)
    details = []
    summaries = []
    for mode in MODES:
        counter = Counter()
        for p in [p for p in predictions['items'] if p['mode'] == mode]:
            ref = refs[p['image_id']]
            valid_links = {(r['person_id'], r['equipment_id']) for r in ref['person_equipment_relations']}
            match = {r['prediction']['id']: r['gt']['id'] for r in grouped[mode, p['image_id']] if r['outcome'] == 'tp'}
            reverse = {gt: pred for pred, gt in match.items()}
            detections = [Detection(d['id'], d['class_id'], d['confidence'], tuple(d['bbox'])) for d in p['detections']]
            result = assess_compliance(detections, (p['width'], p['height']))
            links = {(person.person.id, eq.id) for person in result.people for eq in (person.hardhat, person.vest) if eq}
            counter['unassigned_detections'] += len(result.unassigned)
            counter['ambiguous_detections'] += len(result.ambiguous_equipment)
            counter['predicted_links'] += len(links)
            for person, equipment in links:
                correct = (match.get(person), match.get(equipment)) in valid_links
                counter['tp_links' if correct else 'fp_links'] += 1
                details.append({'mode': mode, 'image_id': p['image_id'], 'image_file': p['image_file'],
                                'kind': 'predicted_link', 'person_prediction': person, 'equipment_prediction': equipment,
                                'person_gt': match.get(person), 'equipment_gt': match.get(equipment),
                                'outcome': 'tp' if correct else 'fp'})
            for person, equipment in sorted(valid_links):
                pp, ep = reverse.get(person), reverse.get(equipment)
                counter['reference_links'] += 1
                if pp and ep:
                    counter['both_endpoints_matched'] += 1
                    correct = (pp, ep) in links
                    counter['conditional_correct_links'] += int(correct)
                    reason = 'correct_link' if correct else ('wrong_owner' if any(e == ep for _, e in links) else 'geometry_unassigned')
                else:
                    correct = False
                    reason = 'both_endpoints_missed' if not pp and not ep else ('person_missed' if not pp else 'equipment_missed')
                counter[reason] += 1
                if not correct:
                    details.append({'mode': mode, 'image_id': p['image_id'], 'image_file': p['image_file'],
                                    'kind': 'missing_reference_link', 'person_gt': person, 'equipment_gt': equipment,
                                    'person_prediction': pp, 'equipment_prediction': ep, 'outcome': 'fn', 'reason': reason})
        row = {'mode': mode, 'evaluation_status': 'preliminary_provisional_reference',
               'association_policy': ASSOCIATION_POLICY, **dict(counter)}
        for key in ['tp_links', 'fp_links', 'reference_links', 'both_endpoints_matched', 'conditional_correct_links',
                    'person_missed', 'equipment_missed', 'both_endpoints_missed', 'geometry_unassigned', 'wrong_owner']:
            row.setdefault(key, 0)
        row['fn_links'] = row['reference_links'] - row['tp_links']
        row['conditional_correct_rate'] = row['conditional_correct_links'] / row['both_endpoints_matched'] if row['both_endpoints_matched'] else None
        summaries.append(row)
    atomic_json(OUT / 'association-details-PRELIMINARY.json', {'matching': 'original diagnostic one-to-one matches',
                'reference_kind': 'provisional', 'summary': summaries, 'records': details})
    # The CSV writer expects equal columns for every record.
    keys = list(dict.fromkeys(k for r in summaries for k in r))
    write_csv(OUT / 'association-summary-PRELIMINARY.csv', [{k: r.get(k, 0) for k in keys} for r in summaries])
    return summaries


def gallery(reference, predictions, records):
    from PIL import Image, ImageDraw, ImageFont
    folder = OUT / 'gallery'
    folder.mkdir(exist_ok=True)
    by_mode = {(i['image_id'], i['mode']): i for i in predictions['items']}
    by_records = defaultdict(list)
    for record in records:
        by_records[record['image_id'], record['mode']].append(record)
    font_path = Path('C:/Windows/Fonts/arial.ttf')  # read only; no cache or write on C:

    def annotate(original, rows, ground=False):
        image = original.copy()
        draw = ImageDraw.Draw(image)
        scale = max(1, image.width / 1000)
        width, size = max(2, round(2.5 * scale)), round(15 * scale)
        font = ImageFont.truetype(str(font_path), size) if font_path.exists() else ImageFont.load_default()
        captions = []
        for record in rows:
            obj = record if ground else (record['gt'] if record['outcome'] == 'fn' else record['prediction'])
            if obj is None:
                continue
            outcome = 'GT provisoire' if ground else record['outcome'].upper()
            color = '#2563EB' if ground else {'tp': '#00834A', 'fp': '#C000CC', 'fn': '#E0282D'}.get(record['outcome'], '#E59A00')
            box = obj['bbox']
            draw.rectangle(box, outline=color, width=width)
            label = f"{outcome} {CLASSES[obj['class_id']]}"
            if 'confidence' in obj:
                label += f" {obj['confidence']:.2f}"
            if not ground and record['outcome'] == 'fn':
                label += ' [reference manquee]'
            text_box = draw.textbbox((0, 0), label, font=font)
            tw, th = text_box[2] + 8, text_box[3] - text_box[1] + 8
            x, y = max(0, min(image.width - tw, box[0])), max(0, box[1] - th)
            # Keep person captions away from helmet captions at the image top.
            if obj['class_id'] == 1:
                y = max(0, min(image.height - th, box[3]))
            captions.append((x, y, tw, th, color, label, text_box))
        for x, y, tw, th, color, label, text_box in captions:
            draw.rectangle((x, y, x + tw, y + th), fill=color)
            draw.text((x + 4, y + 2 - text_box[1]), label, fill='white', font=font)
        return image

    cases = []
    manifest = []
    for ref in reference['items']:
        image_id, stem = ref['image_id'], Path(ref['image_file']).stem
        source = PACK / 'images' / ref['image_file']
        if sha256(source) != ref['file_sha256']:
            raise ValueError('Original diagnostic image changed')
        with Image.open(source) as opened:
            original = opened.convert('RGB')
        native = [annotate(original, ref['objects'], ground=True)]
        gt_name = f'{stem}-reference.jpg'
        native[0].save(folder / gt_name, quality=92)
        cards = [f'<figure><a href="{gt_name}"><img loading="lazy" src="{gt_name}"></a><figcaption>Référence provisoire · {len(ref["objects"])} objets</figcaption></figure>']
        for mode in MODES:
            rows = by_records[image_id, mode]
            picture = annotate(original, rows)
            native.append(picture)
            name = f'{stem}-{mode}.jpg'
            picture.save(folder / name, quality=92)
            counts = Counter(r['outcome'] for r in rows)
            cards.append(f'<figure><a href="{name}"><img loading="lazy" src="{name}"></a><figcaption>{escape(NAMES[mode])} · TP {counts["tp"]} / FP {counts["fp"]} / FN {counts["fn"]}</figcaption></figure>')
            manifest.append({'image_id': image_id, 'mode': mode, 'file': name, 'sha256': sha256(folder / name), **dict(counts)})
        # A five-panel sheet is convenient for sharing and inspecting a single case.
        panel_w, panel_h = 640, round(640 * original.height / original.width)
        sheet = Image.new('RGB', (panel_w * 5, panel_h + 40), '#101827')
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.truetype(str(font_path), 18) if font_path.exists() else ImageFont.load_default()
        for index, (picture, title) in enumerate(zip(native, ['Référence provisoire', *NAMES.values()])):
            sheet.paste(picture.resize((panel_w, panel_h)), (index * panel_w, 40))
            draw.text((index * panel_w + 10, 10), title, fill='white', font=font)
        sheet_name = f'{stem}-comparison.jpg'
        sheet.save(folder / sheet_name, quality=92)
        original_url = Path(os.path.relpath(source, folder)).as_posix()
        cases.append(f'<section data-source="{ref["source_id"]}" id="image-{image_id}"><h2>{image_id:02d} · {escape(ref["image_file"])}</h2><p><a href="{escape(original_url)}">Original sans annotations</a> · <a href="{sheet_name}">Comparaison des cinq panneaux</a></p><div class="grid">{"".join(cards)}</div></section>')
    html = '''<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SafeVision · V1–V4 · Diagnostic provisoire</title>
<style>body{margin:0;background:#f4f6fa;color:#142136;font:15px system-ui}header,main{padding:24px}header{background:#111d33;color:white}h1{margin:0 0 12px}a{color:#2264d8}header a{color:#b9d4ff}section{background:white;padding:16px;border-radius:12px;margin-bottom:20px}h2{font-size:19px}.grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px}figure{margin:0}img{width:100%;border-radius:6px}figcaption{font-size:13px;padding-top:8px}label,select{font:inherit}select{padding:8px}.notice{max-width:1000px;line-height:1.6}@media(max-width:1100px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:600px){.grid{grid-template-columns:1fr}}</style>
<header><h1>Comparaison V1–V4 · 30 images</h1><p class="notice">RÉSULTATS PRÉLIMINAIRES : référence assistée par IA et vérifiée visuellement selon la déclaration de l’utilisateur ; aucune signature ou seconde revue inventée. Vert : prédiction TP. Violet : FP. Rouge : boîte de référence manquée (FN), ajoutée pour expliquer l’erreur ; elle ne représente pas une détection du modèle. Bleu : référence provisoire.</p><p>Confiance 0,25 · IoU NMS 0,45 · correspondance 0,50 · V1 416 px, V2/V3/V4 640 px · CPU · suivi désactivé. Cliquer une image ouvre sa taille originale.</p><label>Source <select id="source"><option value="all">Toutes (30)</option><option>istock</option><option>video2</option><option>video3</option></select></label></header><main>''' + ''.join(cases) + '''</main><script>document.getElementById('source').onchange=e=>document.querySelectorAll('section').forEach(s=>s.hidden=e.target.value!=='all'&&s.dataset.source!==e.target.value)</script></html>'''
    (folder / 'index.html').write_text(html, encoding='utf-8')
    atomic_json(folder / 'manifest.json', {'status': 'preliminary', 'reference_sha256': sha256(DIAG / 'reference-provisional-snapshot.json'),
                'models': predictions['models'], 'images': 30, 'annotated_model_images': len(manifest), 'files': manifest,
                'inference_performed_by_renderer': False, 'red_boxes_are_reference_FN_not_predictions': True})


def plots(summary, cpu, training, videos):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    folder = OUT / 'figures'
    folder.mkdir(exist_ok=True)
    colors = ['#52647a', '#2563eb', '#bd7416', '#00846f']
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 160})
    global_rows = summary['global_metrics']
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(10, 5))
    for index, key in enumerate(['precision', 'recall', 'f1']):
        bars = ax.bar(x + (index - 1) * .25, [r[key] * 100 for r in global_rows], .25, label=key.title())
        ax.bar_label(bars, fmt='%.1f', fontsize=9)
    ax.set(xticks=x, xticklabels=list(NAMES.values()), ylim=(0, 108), ylabel='Pourcentage', title='30 images · référence provisoire · scores micro')
    ax.legend(loc='lower right'); fig.tight_layout(); fig.savefig(folder / 'diagnostic-global.png'); plt.close(fig)
    class_rows = csv_rows(DIAG / 'class_metrics_preliminary.csv')
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for cid, ax in enumerate(axes):
        values = [float(next(r['f1'] for r in class_rows if r['mode'] == mode and int(r['class_id']) == cid)) * 100 for mode in MODES]
        bars = ax.bar(['V1', 'V2', 'V3', 'V4'], values, color=colors)
        ax.bar_label(bars, fmt='%.1f'); ax.set(title=CLASSES[cid], ylim=(0, 110))
    axes[0].set_ylabel('F1 (%) · référence provisoire'); fig.tight_layout(); fig.savefig(folder / 'diagnostic-class-f1.png'); plt.close(fig)
    strata = csv_rows(DIAG / 'gt_tag_strata_preliminary.csv')
    conditions = [('Casques sombres (10)', '0', 'helmet_color', 'dark'),
                  ('Personnes petite aire (4)', '1', 'relative_area', '0.01_to_lt_0.10'),
                  ('Gilets masqués (22)', '2', 'occlusion', 'partial')]
    fig, ax = plt.subplots(figsize=(11, 5)); xx = np.arange(len(conditions))
    for index, mode in enumerate(MODES):
        values = []
        for _, cid, tag, value in conditions:
            row = next(r for r in strata if r['mode'] == mode and r['class_id'] == cid and r['tag'] == tag and r['value'] == value)
            values.append(float(row['recall']) * 100)
        bars = ax.bar(xx + (index - 1.5) * .2, values, .2, label=NAMES[mode], color=colors[index]); ax.bar_label(bars, fmt='%.0f', fontsize=9)
    ax.set(xticks=xx, xticklabels=[c[0] for c in conditions], ylabel='Recall (%) · occurrences corrélées', ylim=(0, 110), title='Cas difficiles · sous-groupes provisoires, sans attribution des FP')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.12), ncol=4); fig.tight_layout(); fig.savefig(folder / 'difficult-conditions.png'); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, field, title in [(axes[0], 'network_inference', 'Réseau seul'), (axes[1], 'analysis_including_association_and_annotation', 'Analyse et annotations')]:
        values = [cpu['models'][m][field]['mean_ms'] for m in MODES]
        p95 = [cpu['models'][m][field]['p95_ms'] for m in MODES]
        ax.bar(['V1', 'V2', 'V3', 'V4'], values, color=colors, label='Moyenne')
        ax.scatter(['V1', 'V2', 'V3', 'V4'], p95, marker='_', s=150, color='black', label='P95')
        ax.set(title=title, ylabel='ms par image'); ax.legend()
    fig.suptitle('CPU local · 4 threads · 72 mesures / modèle · chargement exclu'); fig.tight_layout(); fig.savefig(folder / 'cpu-latency.png'); plt.close(fig)
    epochs = [int(float(r['epoch'])) for r in training]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, name in zip(axes[0], ['box_loss', 'cls_loss', 'dfl_loss']):
        for split in ['train', 'val']:
            ax.plot(epochs, [float(r[split + '/' + name]) for r in training], label=split)
        ax.set(title=name, xlabel='Epoch'); ax.legend()
    for ax, metric in zip(axes[1], ['metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP50-95(B)']):
        ax.plot(epochs, [float(r[metric]) for r in training], color=colors[3]); ax.set(title=metric, xlabel='Epoch', ylim=(0, 1))
    fig.suptitle('V4 · validation Colab distincte du diagnostic · annotations provisoires'); fig.tight_layout(); fig.savefig(folder / 'training-curves.png'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 5)); sources = ['istock', 'video2', 'video3']; xx = np.arange(3)
    for index, mode in enumerate(MODES):
        rows = [next(r for r in videos['jobs'] if r['mode'] == mode and r['source_id'] == s) for s in sources]
        bars = ax.bar(xx + (index - 1.5) * .2, [r['processing_fps'] for r in rows], .2, label=NAMES[mode], color=colors[index])
        if mode == 'balanced':
            bars[2].set_hatch('///')
            ax.annotate('mesure perturbée', (bars[2].get_x(), bars[2].get_height()), xytext=(0, 22),
                        textcoords='offset points', fontsize=8, rotation=40)
    ax.set(xticks=xx, xticklabels=sources, ylabel='Frames / temps mural (FPS)', title='Trois vidéos intégrales · export inclus · aucune métrique de précision vidéo')
    ax.legend(); fig.tight_layout(); fig.savefig(folder / 'video-wall-fps.png'); plt.close(fig)


def preservation():
    old = read(OUT / 'intake/old-models-before-import.json')
    checks = {path: sha256(ROOT / path) == value for path, value in old.items()}
    original = read(ROOT / 'datasets/v4_experimental_20261215/preservation-before.json')
    immutable = {path: sha256(ROOT / path) == value for path, value in original.items()
                 if path.startswith('datasets/') or path in ['scripts/validate_v4_quality_release.py', 'scripts/build_v4_verified_archive.py']}
    intake = read(ROOT / 'datasets/v4_final_review_20261214/test/intake.json')
    # Check reserved-file hashes only. No reserved image is decoded or inferred.
    test_root = ROOT / 'datasets/v4_final_review_20261214/test'
    images = sorted((test_root / 'images').glob('*'))
    reserved = {p.name: sha256(p) for p in images if p.is_file()}
    if len(reserved) != 28:
        raise ValueError('Expected the protected 28-image independent reserve')
    if any(reserved.get(item['file']) != item['sha256'] or sha256(Path(item['image_path'])) != item['sha256'] for item in intake):
        raise ValueError('Reserved image differs from its original intake fingerprint')
    receipt = {'old_models': checks, 'data_and_strict_gates': immutable, 'reserved_28_file_hashes': reserved,
               'reserved_intake_sha256': sha256(test_root / 'intake.json'), 'reserved_images_decoded': False,
               'reserved_images_used_for_inference_training_or_tuning': False,
               'diagnostic_reference_unchanged': sha256(PACK / 'assisted-review-20261213/annotations-ai-draft.json') == read(OUT / 'comparison-protocol.json')['reference_sha256']}
    if not all(checks.values()) or not all(immutable.values()) or not receipt['diagnostic_reference_unchanged']:
        raise ValueError('Preservation check failed')
    atomic_json(OUT / 'preservation-final.json', receipt)
    return receipt


def report(summary, predictions, reference, records):
    receipt = read(OUT / 'intake-complete/intake-receipt.json')
    if receipt['status'] != 'validated_and_installed_experimental':
        raise ValueError('A complete matching original archive is required')
    training = csv_rows(receipt['results_csv'])
    run_root = Path(receipt['results_csv']).parent
    environment = read(run_root / 'experiment-metadata/environment.json')
    fixed_validation = read(run_root / 'evaluation-PRELIMINARY/validation-fixed-threshold-PRELIMINARY.json')
    native_validation = read(run_root / 'evaluation-PRELIMINARY/ultralytics-metrics-PRELIMINARY.json')
    data_check = read(run_root / 'experiment-metadata/data-check.json')
    if len(training) != 50 or data_check['images'] != {'train': 861, 'val': 127}:
        raise ValueError('Unexpected training run or dataset partition')
    cpu = read(OUT / 'cpu-four-models.json')
    videos = read(OUT / 'videos-four-models/summary.json')
    if videos['status'] != 'completed' or len(videos['jobs']) != 12:
        raise ValueError('All 12 complete video jobs are required')
    if [(r['tp'], r['fp'], r['fn']) for r in summary['global_metrics']] != [(113, 9, 27), (106, 13, 34), (114, 7, 26), (121, 1, 19)]:
        raise ValueError('The narrative is bound to this frozen diagnostic run; changed results require review')
    association = associations(reference, predictions, records)
    preserved = preservation()
    plots(summary, cpu, training, videos)
    global_rows = summary['global_metrics']
    cls_rows = csv_rows(DIAG / 'class_metrics_preliminary.csv')
    best = max(training, key=lambda r: float(r['metrics/mAP50-95(B)']))
    final = training[-1]
    cpu_rows = []
    for mode in MODES:
        model = cpu['models'][mode]
        cpu_rows.append({'mode': mode, 'model': NAMES[mode], 'input_size': model['model']['input_size'],
                        'measured_runs': model['measured_runs'], 'network_mean_ms': model['network_inference']['mean_ms'],
                        'network_p95_ms': model['network_inference']['p95_ms'],
                        'analysis_mean_ms': model['analysis_including_association_and_annotation']['mean_ms'],
                        'analysis_p95_ms': model['analysis_including_association_and_annotation']['p95_ms'],
                        'analysis_fps': model['analysis_throughput_fps']})
    write_csv(OUT / 'cpu-summary.csv', cpu_rows)
    video_rows = []
    for job in videos['jobs']:
        video_rows.append({'source': job['source_id'], 'mode': job['mode'], 'frames': job['frames_analyzed'],
                           'wall_seconds': job['wall_seconds'], 'wall_fps': job['processing_fps'],
                           'network_mean_ms': job['timing_metrics']['network_inference_mean_ms'],
                           'person_detections_cumulative': job['detection_totals']['person'],
                           'hardhat_detections_cumulative': job['detection_totals']['hardhat'],
                           'vest_detections_cumulative': job['detection_totals']['safety_vest'],
                           'durations': json.dumps(job['durations'], ensure_ascii=False)})
    write_csv(OUT / 'video-summary.csv', video_rows)
    timing_anomalies = []
    for job in videos['jobs']:
        frames = read(OUT / 'videos-four-models' / job['id'] / 'analysis.json')['frames']
        for frame in frames:
            if frame['inference_ms'] > 10000:
                timing_anomalies.append({'job': job['id'], 'frame_index': frame['frame_index'],
                                         'timestamp_seconds': frame['timestamp_seconds'],
                                         'measured_network_ms': frame['inference_ms']})
    atomic_json(OUT / 'video-timing-anomalies.json', {'threshold_for_flag_ms': 10000, 'observations': timing_anomalies,
                'cause': 'undetermined; no confirmed sleep or model-compute explanation',
                'raw_results_preserved': True, 'corrected_or_imputed_FPS_generated': False})
    duration_rows = []
    for source in ['istock', 'video2', 'video3']:
        jobs = [r for r in videos['jobs'] if r['source_id'] == source]
        first = jobs[0]
        duration_rows.append([source, first['frames_written'], f"{first['media_info']['source_fps_measured_from_pts']:.6f}",
                              f"{first['durations']['source_video_seconds']:.6f}",
                              f"{min(j['durations']['output_video_seconds'] for j in jobs):.6f} – {max(j['durations']['output_video_seconds'] for j in jobs):.6f}",
                              f"{max(abs(j['durations']['duration_error_seconds']) for j in jobs)*1000:.3f}"])
    text = [
        'SafeVision AI — comparaison V1, V2, V3 et V4 expérimentale — campagne du 15 au 16 décembre 2026\n',
        '**Conclusion : V4 améliore le score global sur les 30 images diagnostiques provisoires, mais ne résout pas le problème des casques noirs et régresse sur les gilets partiellement masqués. Elle reste expérimentale ; le modèle par défaut reste V2.**\n',
        'Les résultats décrivent ce petit diagnostic corrélé, pas une précision garantie en production. Les 30 images proviennent de trois clips : 18 échantillons espacés et 12 images choisies pour examiner des difficultés. La référence contient 140 objets (50 casques, 50 personnes, 40 gilets), issus du brouillon visuel assisté par IA que l’utilisateur déclare avoir vérifié. Aucune signature ni seconde revue n’a été ajoutée. Les 28 images réservées restent hors de toutes les inférences, des réglages et de l’entraînement.\n',
        '**Fichiers récupérés et intégrité**\n',
        f"Le checkpoint complet fait {receipt['model_bytes']:,} octets. SHA-256 : `{receipt['model_sha256']}`. L’archive originale complète fait {Path(receipt['results_source']).stat().st_size:,} octets ; SHA-256 : `{receipt['results_sha256']}`. Tous les CRC ZIP et les SHA des membres extraits sont valides. Le checkpoint téléchargé est identique octet pour octet au best.pt de l’archive. Architecture chargée : YOLOv8s, trois classes exactement Hardhat (0), Person (1), Safety Vest (2). Les anciens modèles et sauvegardes conservent leurs SHA.\n",
        'Les téléchargements, fichiers temporaires, profil/cache Edge, extraction et calculs ont été placés sur D:. Le gestionnaire de téléchargement Edge refusait le gros fichier avec « disque plein » sur C:. Une navigation Google authentifiée puis une lecture séquentielle de sa réponse ont permis l’écriture par blocs directement sur D:, sans exporter de cookies ou utiliser le gestionnaire de téléchargement.\n',
        '**Protocole comparable**\n',
        'Même évaluateur historique `scripts/evaluate_human_annotations.py`, inchangé ; l’adaptateur ajoute uniquement V4 à sa boucle. Même référence gelée, confiance 0,25, IoU NMS 0,45, correspondance IoU 0,50, CPU FP32, 4 threads, rect=False, aucune augmentation, ByteTrack désactivé. Appariement par classe, ordre décroissant de confiance puis identifiant, meilleure boîte de référence encore libre. Une boîte ne compte qu’une fois. V1 conserve sa résolution de référence 416 ; V2, V3 et V4 utilisent 640. Il s’agit d’une comparaison des profils existants, pas d’une comparaison à résolution identique entre V1 et les autres. Les TP/FP/FN historiques de V1–V3 sont reproduits exactement.\n',
        table(['Modèle', 'Résolution', 'TP', 'FP', 'FN', 'Precision', 'Recall', 'F1 micro'],
              [[NAMES[r['mode']], r['input_size'], r['tp'], r['fp'], r['fn'], pct(r['precision']), pct(r['recall']), pct(r['f1'])] for r in global_rows]),
        '\nV4 gagne 5,01 points de F1 par rapport à V3 sur cet échantillon : +7 TP, −6 FP et −7 FN. Ces écarts ne constituent pas une amélioration statistiquement démontrée sur des scènes indépendantes.\n',
        'Le F1 macro, moyenne non pondérée des trois F1 de classes, vaut ' + ' ; '.join(NAMES[r['mode']] + ' : ' + pct(r['macro_f1']) for r in global_rows) + '. Le score micro agrège les comptages de tous les objets.\n',
        '**Résultats par classe**\n',
        table(['Modèle', 'Classe', 'TP', 'FP', 'FN', 'Precision', 'Recall', 'F1'],
              [[NAMES[r['mode']], r['class_name'], r['tp'], r['fp'], r['fn'], pct(r['precision']), pct(r['recall']), pct(r['f1'])] for r in cls_rows]),
        '\n**Difficultés identifiées**\n',
        'Casques sombres : sur 10 occurrences corrélées du même type de scène, V1 retrouve 5/10, V2 1/10, V3 2/10 et V4 0/10. Les 10 casques sombres sont les 10 FN casques de V4 ; les 40 autres casques sont retrouvés. Il ne s’agit pas de dix travailleurs indépendants. Le casque noir de video3-frame-000576.png reste manqué.\n',
        'Gilets partiellement masqués : Recall V1 22/22, V2 21/22, V3 19/22, V4 15/22. V4 manque donc sept occurrences de ce sous-groupe. Son Recall global gilets est 31/40 ; V2 reste supérieur pour cette classe (34/40). Les FN liés à la localisation restent comptés comme tels : davantage de boîtes ou une confiance élevée ne suffisent pas à valider un objet.\n',
        'Personnes occupant entre 1 % et 10 % de l’image : quatre occurrences seulement, toutes retrouvées par V4, contre aucune par V1–V3. Cette aire sert d’indice de petite taille apparente ; la distance réelle n’est pas mesurée. Aucune personne annotée n’occupe moins de 1 % de l’image : les travailleurs très éloignés ne sont donc pas évalués. V4 retrouve les 50/50 personnes, dont les 30 occurrences filmées de dos, sous réserve de la référence provisoire.\n',
        'L’amélioration est très dépendante de la source : F1 sur istock passe de 66,67 % (V3) à 96,55 % (V4), video2 reste à 100 % pour les quatre modèles sur ses dix images, mais video3 passe de 84,96 % (V3) à 82,69 % (V4), contre 90,76 % pour V1. L’agrégat global masque cette régression sur video3. Les faux positifs et les causes de FN sont consultables par objet dans les CSV/JSON et dans la galerie.\n',
        'Observation visuelle ciblée : dans video3-frame-000261.png, l’unique FP de V4 encadre seulement une petite zone réfléchissante du gilet droit. Son IoU avec le gilet de référence est 0,1129 : le protocole compte un FP et un FN pour ce gilet. Le matériau réfléchissant est réellement présent ; ce cas illustre une localisation incomplète, plutôt qu’une preuve d’objet entièrement inventé. Le casque sombre est partiellement caché par le matériel porté. Sur istock-frame-000194.png et istock-frame-000233.png, V4 retrouve la personne de dos et ses équipements. Ces observations ne remplacent pas une annotation exhaustive des vidéos.\n',
        '**Association personne-équipement**\n',
        'La politique géométrique de l’application est réutilisée sans modification sur les prédictions archivées. Une relation est correcte si ses deux extrémités correspondent, selon l’évaluateur historique, à une relation de la référence provisoire. Un équipement manqué et une association rejetée sont distingués. Ces scores de relations ne sont pas des mesures de conformité physique.\n',
        table(['Modèle', 'Liens TP', 'Liens FP', 'Liens FN', 'Liens attendus', 'Extrémités TP', 'Liens corrects / extrémités TP'],
              [[NAMES[r['mode']], r['tp_links'], r['fp_links'], r['fn_links'], r['reference_links'], r['both_endpoints_matched'], pct(r['conditional_correct_rate']) if r['conditional_correct_rate'] is not None else 'non défini'] for r in association]),
        '\nV4 : les 71 relations dont les deux extrémités sont des TP sont correctement associées. Les 19 liens FN viennent des équipements non retrouvés selon le critère de boîte ; aucune personne de référence n’est manquée et aucune relation dont les deux extrémités sont TP n’est attribuée au mauvais propriétaire. Son lien FP utilise le petit fragment de gilet qui est déjà un FP de détection. Cela distingue une difficulté de détection/localisation d’un rejet géométrique d’association, sans affirmer que tous les équipements physiques sont retrouvés.\n',
        '\n**Apprentissage Colab et validation du run**\n',
        f"Les métadonnées originales confirment {environment['gpu']}, Ultralytics {environment['ultralytics']}, Torch {environment['torch']}, CUDA {environment['cuda']}. Le run utilise YOLOv8s standard préentraîné COCO (80 classes avant adaptation), 640 px, 50 epochs, batch 16, AdamW, lr0=0,001 et seed 42. La séparation expérimentale est 861 images train / 127 validation, avec 4 586 boîtes. Le manifeste indique annotations provisoires, aucune signature, et mode strict non prêt ; ces statuts ne sont pas changés.\n",
        f"Le CSV original contient 50 epochs consécutives. À l’epoch 50 : Precision {pct(final['metrics/precision(B)'])}, Recall {pct(final['metrics/recall(B)'])}, mAP50 {pct(final['metrics/mAP50(B)'])}, mAP50–95 {pct(final['metrics/mAP50-95(B)'])}. Le meilleur mAP50–95 consigné vaut {pct(best['metrics/mAP50-95(B)'])} à l’epoch {best['epoch']}. Le temps cumulé consigné est {float(final['time']):.2f} s. Ces métriques de validation Colab sont calculées sur un autre ensemble, avec le protocole Ultralytics ; elles ne sont pas directement interchangeables avec le F1 du diagnostic à confiance fixe.\n",
        'Les pertes train/validation baissent entre le début et la fin du run ; le minimum d’entraînement ne coïncide pas nécessairement avec la meilleure généralisation. Le mAP50–95 de fin est légèrement inférieur à son meilleur niveau consigné. L’écart entre pertes train et validation et la validation issue d’une autre collection justifient de conserver la sélection best.pt et une évaluation indépendante ; ces courbes seules ne prouvent ni l’absence ni la présence certaine de surapprentissage. Les fichiers args.yaml, métadonnées, courbes originales et évaluations Colab sont conservés dans intake-complete/results.\n',
        f"L’évaluation Colab exportée séparément du best.pt, sur les 127 images de validation provisoires, donne mAP50 {pct(native_validation['results']['metrics/mAP50(B)'])} et mAP50–95 {pct(native_validation['results']['metrics/mAP50-95(B)'])}, avec confiance minimale AP 0,001 et NMS 0,45. Ses Precision/Recall natifs correspondent au point de la courbe de meilleur F1, pas au seuil fixe de 0,25. Le forward GPU consigné à {native_validation['speed_ms']['inference']:.2f} ms ne représente pas le temps CPU local. Le tableau suivant est l’évaluation Colab à seuil fixe 0,25 ; elle utilise un appariement de cardinalité maximale, distinct de l’évaluateur historique des 30 diagnostics. Elle est présentée séparément et n’entre pas dans le classement des quatre modèles.\n",
        table(['Classe · validation Colab provisoire', 'TP', 'FP', 'FN', 'Precision', 'Recall', 'F1'],
              [[r['class'], r['TP'], r['FP'], r['FN'], pct(r['Precision']), pct(r['Recall']), pct(r['F1'])] for r in fixed_validation['metrics']]),
        '\nLe checkpoint optimisé ne conserve pas son numéro d’epoch (epoch=-1) ; ses métriques embarquées concordent avec le meilleur mAP consigné à l’epoch 35. L’instantané effective-epoch-settings affiche 51 après la fin du callback, mais le journal vérifié et la configuration contiennent bien 50 epochs ; il n’est pas interprété comme une epoch entraînée supplémentaire.\n',
        '**Mesures CPU locales**\n',
        f"Machine : {cpu['cpu']}, {cpu['physical_cores']} cœurs physiques / {cpu['logical_cores']} logiques, budget de 4 threads. Six images fixées (première/dernière de chaque source), quatre rotations de l’ordre des modèles, trois mesures par image et rotation : 72 mesures par modèle. Chargement, premier passage et échauffements exclus. Décodage des images hors chronométrage.\n",
        table(['Modèle', 'Réseau moyen (ms)', 'Réseau P95 (ms)', 'Analyse moyenne (ms)', 'Analyse P95 (ms)', 'FPS analyse'],
              [[r['model'], f"{r['network_mean_ms']:.2f}", f"{r['network_p95_ms']:.2f}", f"{r['analysis_mean_ms']:.2f}", f"{r['analysis_p95_ms']:.2f}", f"{r['analysis_fps']:.2f}"] for r in cpu_rows]),
        '\nLe temps réseau est le forward seul ; l’analyse comprend pré/post-traitement, association et annotation à la taille originale, donc dépend aussi de la taille 4K des images. Ces FPS ne sont pas des FPS webcam affichés. Les mesures proviennent d’un ordinateur utilisé pendant la session ; le transfert réseau et l’activité du navigateur peuvent contribuer à leur variabilité. Les petites différences entre V3 et V4 ne démontrent pas une accélération universelle.\n',
        '**Trois vidéos intégrales**\n',
        '1 075 frames par modèle, soit 4 300 frames réellement analysées : istock 292, video2 206, video3 577. Une frame sur N = 1, mêmes seuils, CPU 4 threads, ByteTrack désactivé. Les fichiers MP4 annotés, journaux image par image et reçus d’intégrité sont conservés pour chacun des 12 passages. Le débit mural inclut décodage, inférence, association, rendu, encodage et validation du fichier ; chargement et trois échauffements sont exclus. Les nombres ci-dessous additionnent les détections successives : ils ne comptent pas des travailleurs distincts et ne sont pas des TP.\n',
        table(['Vidéo', 'Modèle', 'Frames', 'Temps (s)', 'FPS mural', 'Personnes cumulées', 'Casques cumulés', 'Gilets cumulés'],
              [[r['source'], NAMES[r['mode']], r['frames'], f"{r['wall_seconds']:.2f}", f"{r['wall_fps']:.2f}", r['person_detections_cumulative'], r['hardhat_detections_cumulative'], r['vest_detections_cumulative']] for r in video_rows]),
        '\n**Anomalie chronométrique à ne pas interpréter comme une faiblesse intrinsèque de V2 :** video3/Balanced dure 2 982,12 s. Deux appels réseau chronométrés aux frames 268 et 270 durent respectivement 222,33 s et 2 350,81 s. Leur cause n’est pas établie ; aucune mise en veille n’est affirmée. Les temps restent bruts, sans soustraction ni FPS corrigé inventé. Ce passage ne permet pas de classer la vitesse des modèles. Utiliser la campagne CPU à échauffement et ordre alterné pour le compromis de performance, avec les limites de variabilité indiquées.\n',
        '\nLes durées et cadences exportées sont validées dans les reçus de chaque passage. Le traitement peut durer plus longtemps que le clip ; l’export conserve sa vitesse de lecture. Aucune Precision, aucun Recall et aucun mAP ne sont attribués aux vidéos complètes, car elles ne sont pas annotées exhaustivement. Seules leurs 30 frames de diagnostic disposent d’une référence provisoire.\n',
        'Sur video3, les comptes de V4 sont : une personne sur 146 frames, deux sur 426 et trois sur 5. Ce sont des sorties du modèle, pas une vérité terrain. L’examen visuel ciblé des frames 123, 268 et 472 (première, médiane et dernière où V4 annonce moins de deux personnes) montre pourtant deux travailleurs identifiables. À la frame 123 une seule grande boîte englobe une partie des deux silhouettes ; aux frames 268 et 472, le travailleur de droite n’a pas de boîte Person. Son gilet apparaît alors non associé. Cette observation explique pourquoi les 50/50 personnes retrouvées sur le petit diagnostic ne valident pas la détection continue sur tout le clip. Aucun nouveau TP/FP/FN vidéo n’est fabriqué à partir de ces trois exemples sélectionnés après lecture des prédictions. [Ouvrir les exemples comparés aux quatre modèles](video-examples/index.html).\n',
        table(['Source', 'Frames exportées / modèle', 'Cadence source (FPS)', 'Durée source (s)', 'Durées exportées des 4 modèles (s)', 'Écart maximal (ms)'], duration_rows),
        '**Choix conseillé et intégration**\n',
        'Pour une image de cette série, V4 est le meilleur choix expérimental au F1 global, avec revue visuelle des résultats. Pour les vidéos complètes, aucun vainqueur de qualité générale n’est confirmé : V4 manque encore des personnes entre les frames de diagnostic. Pour video3, les casques sombres ou les gilets masqués, V1 a de meilleurs résultats ciblés sur le diagnostic limité. V2 garde le meilleur F1 gilets parmi les quatre profils sur ces images. Pour une webcam CPU, Fast/V1 reste recommandé pour la latence. V4 et V3 ne permettent pas une inférence à la cadence caméra de 24–25 FPS sur cette machine. Le réglage de référence reste confiance 0,25, NMS 0,45, et une frame sur N=1 pour une analyse vidéo exhaustive.\n',
        'La barre latérale propose « Expérimental · V4 » uniquement si le checkpoint local existe. Le chargement valide architecture et classes ; les chemins ne déclenchent aucun téléchargement de modèle ni fallback. Les résultats et exports conservent le nom, la résolution et le SHA du modèle qui les a produits. Fast, Balanced et Detailed restent disponibles ; Balanced/V2 reste le choix par défaut. Le traitement vidéo et la politique d’alertes/association n’ont pas été changés.\n',
        '**Suite nécessaire avant de considérer V4 comme validée**\n',
        'Compléter la validation humaine de la réserve indépendante des 28 images sans utiliser ses résultats pour régler les paramètres. Enrichir et vérifier les exemples de casques sombres réellement visibles, de gilets partiellement masqués et de petites personnes sur d’autres sources ; auditer les conventions « gilet visible » et les limites de boîtes, puis évaluer par source et par condition. Ne pas fusionner automatiquement les prédictions à la référence. Aucun nouvel entraînement n’a été lancé ici.\n',
        'Tests manuels encore nécessaires : autorisation de la webcam et négociation WebRTC dans un vrai navigateur ; mouvements, occultations, entrées/sorties, suivi et latence d’affichage sur la caméra physique ; contrôle humain de la galerie et lecture des exports avec audio lorsqu’il existe. Les callbacks vidéo/WebRTC testés automatiquement ne remplacent pas ces essais physiques. La validation indépendante de la qualité ne peut pas être conclue à partir des 30 frames corrélées.\n',
        '**Fichiers pour vérifier**\n',
        'Vérification logicielle : 25 tests d’intégration des modèles et de l’interface, 27 tests des évaluateurs avec 19 sous-tests, et 42 tests de suivi/WebRTC réussis : 94 tests et 19 sous-tests, zéro échec. Les trois fichiers qa-*.xml conservent les 113 vérifications JUnit. Le service local répond à son endpoint de santé. Les tests WebRTC utilisent des frames injectées ; aucune validation de webcam physique n’est déclarée.\n',
        '[Galerie 30 images × 4 modèles](gallery/index.html) · [Exemples vidéo](video-examples/index.html) · [Scores globaux](diagnostic-four-models/global_metrics_preliminary.csv) · [Scores par classe](diagnostic-four-models/class_metrics_preliminary.csv) · [Conditions difficiles](diagnostic-four-models/gt_tag_strata_preliminary.csv) · [Associations](association-summary-PRELIMINARY.csv) · [CPU](cpu-summary.csv) · [Vidéos](video-summary.csv) · [Intégrité de la récupération](intake-complete/intake-receipt.json) · [Préservation](preservation-final.json)\n',
        '![Scores globaux](figures/diagnostic-global.png)\n\n![Conditions difficiles](figures/difficult-conditions.png)\n\n![Courbes d’apprentissage](figures/training-curves.png)\n\n![CPU](figures/cpu-latency.png)\n\n![Vidéos](figures/video-wall-fps.png)\n',
    ]
    (OUT / 'REPORT_V1_V2_V3_V4_PRELIMINARY_FR.md').write_text('\n'.join(text), encoding='utf-8')
    atomic_json(OUT / 'FINAL_SUMMARY_PRELIMINARY.json', {'status': 'completed', 'completed_at': datetime.now(timezone.utc).isoformat(),
                'evaluation_status': 'preliminary_provisional_reference', 'global_metrics': global_rows,
                'best_global_diagnostic_f1': 'experimental_v4', 'universal_improvement_confirmed': False,
                'dark_helmet_v4_recall': 0, 'dark_helmet_support': 10, 'partially_occluded_vest_v4_tp': 15,
                'partially_occluded_vest_support': 22, 'cpu': cpu_rows, 'videos': video_rows,
                'archive_sha256': receipt['results_sha256'], 'checkpoint_sha256': receipt['model_sha256'],
                'gallery_model_images': 120, 'default_mode': 'balanced', 'training_performed': False,
                'reserved_28_used': False, 'old_models_unchanged': all(preserved['old_models'].values())})
    protocol = read(OUT / 'comparison-protocol.json')
    protocol.update(status='completed_preliminary_four_models', final_summary='FINAL_SUMMARY_PRELIMINARY.json')
    atomic_json(OUT / 'comparison-protocol.json', protocol)


def main():
    configure_local_inference_cache()
    if os.name == 'nt':
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['gallery', 'report', 'all'])
    args = parser.parse_args()
    summary = read(DIAG / 'summary.json')
    predictions = read(DIAG / 'predictions.json')
    reference = read(DIAG / 'reference-provisional-snapshot.json')
    records = read(DIAG / 'per_object_errors_preliminary.json')['records']
    if args.stage in ['gallery', 'all']:
        gallery(reference, predictions, records)
    if args.stage in ['report', 'all']:
        report(summary, predictions, reference, records)
    print(json.dumps({'completed': args.stage, 'output': str(OUT)}, ensure_ascii=False))


if __name__ == '__main__':
    raise SystemExit(main())
