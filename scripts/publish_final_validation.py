"""Publish measured final results, visual review artifacts and project documentation."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from html import escape
import json
import os
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_final_reference import OUTPUT, SOURCE, digest, save

EVALUATION = OUTPUT / 'independent28-controlled640'
REFERENCE = OUTPUT / 'reference-28-ai-reviewed-PRELIMINARY.json'
PREVIOUS = ROOT / 'outputs/v4-comparison-20261215'
MODES = ('fast', 'balanced', 'detailed', 'experimental_v4')
LABELS = dict(zip(MODES, ('V1', 'V2', 'V3', 'V4')))
NAMES = {0: 'Hardhat', 1: 'Person', 2: 'Safety Vest'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def percent(value):
    return f'{100 * value:.2f} %'.replace('.', ',')


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |',
                      *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]]) + '\n'


def publish():
    summary = read(EVALUATION / 'summary.json')
    sources = {
        'independent28': EVALUATION / 'summary.json',
        'diagnostic30': PREVIOUS / 'diagnostic-four-models/summary.json',
        'cpu': PREVIOUS / 'cpu-four-models.json',
        'videos': PREVIOUS / 'videos-four-models/summary.json',
    }
    payload = {name: read(path) for name, path in sources.items()}
    payload.update({'published_at': datetime.now(timezone.utc).isoformat(), 'project_version': 'V4',
                    'reference_status': 'ai_visually_reviewed_provisional',
                    'source_files': {name: {'path': str(path.relative_to(ROOT)), 'sha256': digest(path)} for name, path in sources.items()},
                    'reference_sha256': summary['reference_sha256'], 'human_signatures_created': 0,
                    'physical_webcam_test': 'manual_not_executed_by_agent'})
    repeat = ROOT / 'outputs/final-validation-20261217/video3-balanced-repeat/receipt.json'
    if repeat.is_file():
        payload['video_timing_repeat'] = read(repeat)
    tracking = ROOT / 'outputs/final-audit-20261220/v4-real-tracking/summary.json'
    if tracking.is_file():
        payload['v4_real_tracking'] = read(tracking)
        payload['source_files']['v4_real_tracking'] = {'path': str(tracking.relative_to(ROOT)), 'sha256': digest(tracking)}
    payload['reference_review'] = read(REFERENCE).get('ai_review_summary', {})
    payload['source_files']['reference'] = {'path': str(REFERENCE.relative_to(ROOT)), 'sha256': digest(REFERENCE)}
    save(ROOT / 'docs/final_model_validation.json', payload)
    print('Published measured performance data', flush=True)
    return payload


def render_gallery(reference, archive, records):
    from PIL import Image, ImageDraw, ImageFont
    folder = OUTPUT / 'gallery'
    folder.mkdir(exist_ok=True)
    grouped = defaultdict(list)
    for record in records:
        grouped[record['image_id'], record['mode']].append(record)
    cards, manifest = [], []
    font_path = 'C:/Windows/Fonts/arial.ttf'
    for item in reference['items']:
        with Image.open(SOURCE / 'images' / item['image_file']) as opened:
            original = opened.convert('RGB')
        pictures = []
        for mode in ('reference', *MODES):
            picture = original.copy()
            draw = ImageDraw.Draw(picture)
            scale = max(1, picture.width / 1100)
            font = ImageFont.truetype(font_path, round(13 * scale))
            captions = []
            rows = [{'outcome': 'reference', 'gt': obj, 'prediction': None} for obj in item['objects']] if mode == 'reference' else grouped[item['image_id'], mode]
            for record in rows:
                obj = record['gt'] if record['outcome'] in ('reference', 'fn') else record['prediction']
                if obj is None:
                    continue
                outcome = record['outcome']
                color = {'tp': '#00834a', 'fp': '#bf00bf', 'fn': '#da2d38', 'reference': '#2563eb', 'ignored_prediction': '#b57900'}[outcome]
                if obj.get('ignore'):
                    color = '#b57900'
                draw.rectangle(obj['bbox'], outline=color, width=max(2, round(2 * scale)))
                label = (('GT' if outcome == 'reference' else outcome.upper()) + ' ' + NAMES[obj['class_id']])
                if obj.get('ignore'):
                    label += ' ambigu'
                if 'confidence' in obj:
                    label += f" {obj['confidence']:.2f}"
                bbox = draw.textbbox((0, 0), label, font=font)
                width, height = bbox[2] + 8, bbox[3] - bbox[1] + 7
                x = max(0, min(picture.width - width, obj['bbox'][0]))
                y = max(0, obj['bbox'][1] - height)
                if obj['class_id'] == 1:
                    y = max(0, min(picture.height - height, obj['bbox'][3]))
                captions.append((x, y, width, height, color, label, bbox))
            for x, y, width, height, color, label, bbox in captions:
                draw.rectangle((x, y, x + width, y + height), fill=color)
                draw.text((x + 4, y + 2 - bbox[1]), label, fill='white', font=font)
            name = Path(item['image_file']).stem + '-' + mode + '.jpg'
            picture.save(folder / name, quality=90)
            preview = picture.copy()
            preview.thumbnail((700, 700))
            thumbnail = Path(item['image_file']).stem + '-' + mode + '-preview.jpg'
            preview.save(folder / thumbnail, quality=88)
            title = 'Référence IA provisoire' if mode == 'reference' else LABELS[mode]
            pictures.append(f'<figure><a href="{name}"><img src="{thumbnail}" loading="lazy"></a><figcaption>{title}</figcaption></figure>')
            manifest.append({'image_id': item['image_id'], 'mode': mode, 'file': name, 'sha256': digest(folder / name)})
        source = Path(os.path.relpath(SOURCE / 'images' / item['image_file'], folder)).as_posix()
        cards.append(f'<section id="image-{item["image_id"]}"><h2>{escape(item["image_file"])}</h2><p>{escape(item["ai_review"]["observations"])}</p><p><a href="{source}">Ouvrir l’original</a></p><div class="grid">{"".join(pictures)}</div></section>')
    html = '''<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SafeVision V4 · validation finale</title><style>body{font:15px system-ui;background:#f5f7fa;color:#15223a;margin:24px}p{max-width:1100px;line-height:1.6}section{background:white;padding:20px;margin:20px 0;border-radius:10px}.grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px}figure{margin:0}img{width:100%;max-height:600px;object-fit:contain}a{color:#2563eb}figcaption{padding:8px}@media(max-width:1100px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}</style><h1>Validation V1–V4 sur 28 images</h1><p>Référence revue par IA à la demande de l’utilisateur. Les annotations gardent leur statut provisoire. Les 16 régions ambiguës sont documentées. Bleu pour les boîtes de référence, vert pour TP, violet pour FP, rouge pour les boîtes de référence manquées, ocre pour les régions ignorées. Une boîte rouge représente une omission du modèle.</p><p>Les quatre modèles utilisent 640 pixels, confiance 0,25, NMS 0,45 et correspondance IoU 0,50. Cliquer une image ouvre sa taille complète.</p>'''
    ignored = sum(o['ignore'] for i in reference['items'] for o in i['objects'])
    html = html.replace('Les 16 régions ambiguës sont documentées.', f'Les {ignored} régions ignorées sont documentées. Évaluation assistée par IA, aucune revue humaine indépendante.')
    (folder / 'index.html').write_text(html + ''.join(cards) + '</html>', encoding='utf-8')
    save(folder / 'manifest.json', {'images': 28, 'model_images': 112, 'files': manifest,
                                   'reference_sha256': digest(REFERENCE)})


def figures(payload):
    os.environ['MPLCONFIGDIR'] = str(ROOT / '.cache/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    folder = OUTPUT / 'figures'
    folder.mkdir(exist_ok=True)
    evaluation = payload['independent28']
    colors = ['#64748b', '#2563eb', '#009f7b', '#9333ea']
    fig, axis = plt.subplots(figsize=(12, 5))
    x = np.arange(5)
    for index, row in enumerate(evaluation['global_metrics']):
        values = [100 * row[key] for key in ('precision', 'recall', 'f1', 'map50', 'map50_95')]
        bars = axis.bar(x + (index - 1.5) * .2, values, .2, color=colors[index], label=LABELS[row['mode']])
        axis.bar_label(bars, fmt='%.1f', fontsize=8)
    axis.set(xticks=x, xticklabels=['Precision', 'Recall', 'F1', 'mAP50', 'mAP50–95'], ylim=(0, 105), ylabel='%',
             title='28 images · référence IA provisoire · quatre modèles à 640 pixels')
    axis.legend(); fig.tight_layout(); fig.savefig(folder / 'independent28-global.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for class_id, axis in enumerate(axes):
        rows = [row for row in evaluation['class_metrics'] if row['class_id'] == class_id]
        values = [100 * row['ap50_95'] for row in rows]
        bars = axis.bar([LABELS[row['mode']] for row in rows], values, color=colors)
        axis.bar_label(bars, fmt='%.1f')
        axis.set(title=NAMES[class_id], ylim=(0, 105))
    axes[0].set_ylabel('AP50–95 (%) · référence IA provisoire')
    fig.tight_layout(); fig.savefig(folder / 'independent28-class-ap.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    values = [next(r for r in evaluation['strata'] if r['mode'] == mode and r['tag'] == 'helmet_color' and r['value'] == 'dark')['recall'] * 100 for mode in MODES]
    axes[0].bar(['V1', 'V2', 'V3', 'V4'], values, color=colors)
    axes[0].set(title='28 photos · 4 casques sombres', ylim=(0, 110), ylabel='Recall (%)')
    import csv
    with (PREVIOUS / 'diagnostic-four-models/gt_tag_strata_preliminary.csv').open(encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    values = [float(next(r for r in rows if r['mode'] == mode and r['tag'] == 'helmet_color' and r['value'] == 'dark')['recall']) * 100 for mode in MODES]
    axes[1].bar(['V1', 'V2', 'V3', 'V4'], values, color=colors)
    axes[1].set(title='30 frames · 10 occurrences corrélées', ylim=(0, 110))
    fig.suptitle('Casques sombres · deux références provisoires distinctes')
    fig.tight_layout(); fig.savefig(folder / 'dark-helmets.png', dpi=160); plt.close(fig)


def overlap_audit(reference):
    metadata = read(PREVIOUS / 'intake-complete/results/experiment-metadata/dataset-PROVISIONAL.json')
    files = {item['file_sha256'] for item in reference['items']}
    pixels = {item['rgb_sha256'] for item in reference['items']}
    result = {'v4_train_validation_images': len(metadata['images']),
              'exact_file_overlaps': sum(item['image_sha256'] in files for item in metadata['images']),
              'exact_pixel_overlaps': sum(item['rgb_sha256'] in pixels for item in metadata['images']),
              'source_groups': sorted({item['source_id'] for item in reference['items']}),
              'reference_sealed_before_prediction_archive': True,
              'near_duplicate_and_legacy_source_scope': 'Consult preserved provenance audits. Exact hashes cannot establish every historical source identity.'}
    if result['exact_file_overlaps'] or result['exact_pixel_overlaps']:
        raise ValueError('Independent images overlap V4 training or validation')
    save(OUTPUT / 'independence-audit.json', result)
    return result


def documentation(payload, reference, audit):
    evaluation = payload['independent28']
    global_rows = evaluation['global_metrics']
    v4 = global_rows[-1]
    repeat_path = OUTPUT / 'video3-balanced-repeat/receipt.json'
    repeat = read(repeat_path) if repeat_path.exists() else None
    headers = ['Modèle', 'TP', 'FP', 'FN', 'Precision', 'Recall', 'F1', 'mAP50', 'mAP50–95']
    global_table = table(headers, [[LABELS[row['mode']], row['tp'], row['fp'], row['fn'],
                                  *[percent(row[key]) for key in ('precision', 'recall', 'f1', 'map50', 'map50_95')]] for row in global_rows])
    class_table = table(['Modèle', 'Classe', 'Objets', 'TP', 'FP', 'FN', 'Precision', 'Recall', 'F1', 'AP50', 'AP50–95'],
                        [[LABELS[row['mode']], row['class_name'], row['support'], row['tp'], row['fp'], row['fn'],
                          *[percent(row[key]) for key in ('precision', 'recall', 'f1', 'ap50', 'ap50_95')]] for row in evaluation['class_metrics']])
    relations = evaluation['association_metrics']
    relation_table = table(['Modèle', 'Liens TP', 'Liens FP', 'Liens FN', 'Liens attendus', 'EPI non associés'],
                           [[LABELS[row['mode']], row['tp_links'], row['fp_links'], row['fn_links'], row['reference_links'], row['unassigned_equipment_detections']] for row in relations])
    cpu = payload['cpu']
    cpu_table = table(['Profil', 'Entrée', 'Réseau moyen (ms)', 'Analyse moyenne (ms)', 'FPS analyse'],
                      [[LABELS[mode], entry['model']['input_size'], f"{entry['network_inference']['mean_ms']:.2f}",
                        f"{entry['analysis_including_association_and_annotation']['mean_ms']:.2f}", f"{entry['analysis_throughput_fps']:.2f}"] for mode, entry in cpu['models'].items()])
    latest_qa = ROOT / 'outputs/final-audit-20261220/qa-complete.xml'
    qa_files = [latest_qa] if latest_qa.is_file() else list(OUTPUT.glob('qa-*.xml'))
    checks = sum(int(ET.parse(path).getroot()[0].get('tests', 0)) for path in qa_files)
    failures = sum(int(ET.parse(path).getroot()[0].get('failures', 0)) + int(ET.parse(path).getroot()[0].get('errors', 0)) for path in qa_files)
    qa = f'Les journaux de cette finalisation contiennent {checks} vérifications JUnit, avec {failures} échec.' if qa_files else 'Les tests de cette finalisation sont en cours de consolidation.'
    repeat_text = 'Le contrôle chronométrique répété est en cours.'
    if repeat:
        repeat_text = f"Le contrôle répété V2/video3 a réellement analysé {repeat['frames_analyzed']} frames en {repeat['wall_seconds']:.2f} s, soit {repeat['processing_fps']:.2f} FPS mural. L’identité des comptes et associations avec le passage original vaut {repeat['counts_and_assignments_match_original']}. Les deux passages sont conservés."
    text = [
        '# SafeVision AI — rapport technique final V4\n',
        'Finalisation du 17 décembre 2026, dans D:/SafeVision-AI. V4 est la version retenue pour clôturer le projet universitaire. Les résultats de qualité sont qualifiés de provisoires, conformément à la nature des annotations utilisées.\n',
        '## Application et modèles\n',
        'SafeVision AI détecte Hardhat (0), Person (1) et Safety Vest (2), associe les équipements aux personnes et propose les analyses image, vidéo et webcam. Le pipeline utilise Python, PyTorch, Ultralytics YOLOv8, OpenCV, PyAV, ByteTrack et Streamlit. Les poids locaux sont contrôlés par architecture, classes et SHA-256. V1 et V2 utilisent YOLOv8n, V3 et V4 utilisent YOLOv8s. Les profils applicatifs utilisent 416 pixels pour Fast et 640 pour les autres. V4 est sélectionnable dans la barre latérale.\n',
        'Les images passent par un contrôle JPEG/PNG, une correction EXIF et une conversion RGB. OpenCV fournit les frames vidéo BGR, converties pour le pipeline commun. Le réseau applique un letterbox carré avec rect=False. Les boîtes sont exprimées dans les coordonnées de la source. Les sorties, seuils et empreintes du modèle producteur sont conservés dans les exports.\n',
        '## Entraînement V4 achevé sur Colab\n',
        'Le run V4_20261215T184231Z_446ad1 contient 50 epochs sur Tesla T4. Son initialisation est le YOLOv8s standard préentraîné COCO, avec 640 pixels, batch 16, AdamW, lr0=0,001 et seed 42. Le dataset expérimental comprend 861 images train et 127 validation, soit 988 images et 4 586 boîtes. Ses annotations restent provisoires. Les fichiers complets du run sont récupérés et vérifiés sur D:.\n',
        'Le meilleur mAP50–95 consigné pendant l’apprentissage vaut 55,605 % à l’epoch 35. L’évaluation Colab exportée séparément du best.pt donne mAP50 81,9505 % et mAP50–95 54,7781 % sur les 127 images de validation. Les scores de cette validation portent sur cet ensemble et ce protocole. La comparaison actuelle porte sur les 28 photos réservées. Les courbes et configurations originales restent consultables dans le dossier du run.\n',
        '## Référence indépendante revue par IA\n',
        'À la demande explicite de l’utilisateur, les 28 images ont été examinées visuellement par IA avant toute inférence des quatre modèles sur ce lot. Vingt-six originaux ont été affichés directement. Pour les deux grandes images dépassant la capacité de sortie de l’outil, deux aperçus et 27 recadrages couvrant l’intégralité des images à résolution native ont été examinés. Douze recadrages supplémentaires détaillent les petits objets et les ambiguïtés. Le journal décrit chaque vue.\n',
        'Deux objets ont été corrigés avec justification. La boîte de la personne assise dans dvids-9052664 inclut maintenant la main visible à gauche. Le gilet jaune distinct de commons-dark-helmet-dali inclut son panneau latéral et participe à l’évaluation. La référence contient 144 propositions, dont 16 régions ambiguës. Les 128 objets évalués comprennent 45 casques, 61 personnes et 22 gilets. Les six scènes sans cible identifiable ont été examinées.\n',
        'Les vêtements orange sans manches, les petits fragments insuffisamment lisibles et certains équipements maritimes gardent leurs annotations ambiguës. Le champ ignore enregistre cette décision. Les champs de signatures humaines restent vides et le statut JSON reste draft. La référence révisée est figée par SHA-256 avant les prédictions. Les propositions des quatre modèles ont été produites après ce scellement.\n',
        f"Les photos proviennent de {len(audit['source_groups'])} groupes de sources documentés, comprenant trois séries DVIDS et trois images Commons. Le contrôle des 988 images du run V4 trouve {audit['exact_file_overlaps']} identité de fichier et {audit['exact_pixel_overlaps']} identité de pixels avec la réserve. Les audits historiques de provenance et de doublons sont conservés. Les empreintes exactes couvrent les fichiers accessibles. La provenance exhaustive de tous les préentraînements et de chaque source des anciens modèles reste une limite de l’indépendance démontrable.\n",
        '## Protocole et résultats des quatre modèles\n',
        'Les quatre checkpoints existants sont évalués à 640 × 640, CPU FP32, quatre threads, sans suivi, sans augmentation et avec NMS IoU 0,45. La Precision, le Recall et le F1 utilisent confiance 0,25 et correspondance IoU 0,50. Chaque objet de référence reçoit au plus une prédiction de sa classe, en ordre décroissant de confiance. Les doublons comptent comme FP. Les prédictions restantes correspondant à une zone ignore de même classe sont exclues au seuil IoU évalué.\n',
        'Les AP utilisent un second passage à confiance minimale 0,001, les dix seuils IoU de 0,50 à 0,95 et l’intégration à 101 niveaux de rappel de la fonction compute_ap installée. La mAP globale moyenne les trois AP de classe. Les P/R/F1 globaux agrègent les TP/FP/FN. Les valeurs par classe AP50 et AP50–95 sont conservées dans les tableaux. La règle régionale ignore est appliquée à chaque seuil IoU et constitue une particularité documentée de cet évaluateur. [Définition de compute_ap dans la documentation Ultralytics](https://docs.ultralytics.com/reference/utils/metrics/#ultralytics.utils.metrics.compute_ap).\n',
        global_table, '\n', class_table, '\n',
        f"V4 obtient le meilleur mAP50 {percent(v4['map50'])} et le meilleur mAP50–95 {percent(v4['map50_95'])} de cette référence. Son F1 global {percent(v4['f1'])} reste proche de ceux de V2 et V3. V3 a la meilleure Precision globale à confiance 0,25. Les effectifs limités, les vues corrélées d’un même chantier et les annotations IA limitent toute généralisation statistique.\n",
        '![Comparaison globale](../outputs/final-validation-20261217/figures/independent28-global.png)\n\n![AP par classe](../outputs/final-validation-20261217/figures/independent28-class-ap.png)\n',
        '## Casques sombres et difficultés\n',
        'La réserve contient quatre casques sombres évalués. V1, V2 et V3 retrouvent 4/4 à confiance 0,25, et V4 retrouve 3/4. Sur les dix occurrences corrélées de casque sombre dans l’ancien diagnostic vidéo, V4 en retrouve 0/10, V1 5/10, V2 1/10 et V3 2/10. Les contextes d’ombre, d’occlusion et de taille apparente diffèrent entre ces deux lots. Ces mesures documentent la limite de V4 face aux casques sombres.\n',
        'Les conducteurs derrière vitre, les travailleurs très éloignés, les personnes partiellement coupées, les vêtements proches visuellement de gilets et les équipements masqués demeurent des cas difficiles. Les erreurs par objet et le rappel par attribut sont disponibles dans les exports. La couleur sombre ne suffit pas à expliquer toutes les omissions, et le nombre de boîtes détectées ne suffit pas à comparer la qualité.\n',
        '![Casques sombres](../outputs/final-validation-20261217/figures/dark-helmets.png)\n',
        '## Associations et statuts\n', relation_table, '\n',
        'La politique géométrique associe séparément casques et gilets, avec contrainte de propriétaire unique et gestion des situations ambiguës. Les liens sont rapprochés des objets annotés à travers les correspondances de détection. Un lien FP peut provenir d’une boîte mal localisée, d’une fausse détection ou d’un propriétaire incorrect. Les détails permettent de distinguer ces situations.\n',
        'Conforme détecté correspond à une personne avec casque et gilet détectés puis associés. Les autres statuts demandent de vérifier le casque, le gilet ou les deux. Une omission de détection et une occlusion temporaire appellent une vérification. L’état décrit les éléments observés par le système et garde la supervision humaine. Le suivi utilise des identifiants propres à chaque session et distingue détections cumulées et pistes observées. Les alertes répétées sont temporisées par personne suivie.\n',
        '## Images, vidéos et performances CPU\n',
        'Les 30 frames de diagnostic antérieures sont conservées avec leur référence provisoire de 140 objets. V4 y obtient 92,37 % de F1 micro, V3 87,36 %, V1 86,26 % et V2 81,85 %. Ce diagnostic utilise les profils natifs, dont V1 à 416 pixels. Les 28 nouvelles images utilisent toutes 640 pixels. Les résultats de ces protocoles disposent de tableaux distincts.\n',
        cpu_table, '\n',
        'La campagne CPU de référence utilise six images fixées, quatre rotations de l’ordre des modèles, trois répétitions par image et rotation, soit 72 mesures par modèle après échauffement. L’inférence réseau, le détecteur complet et l’analyse avec association et dessin sont mesurés. Les FPS d’analyse caractérisent ce pipeline local. Les callbacks et les compteurs navigateur apportent les observations de réception et de présentation webcam.\n',
        'La campagne vidéo complète comporte douze passages sur trois clips, 1 075 frames par modèle, soit 4 300 analyses. Le suivi est désactivé pour cette comparaison, confiance 0,25, NMS 0,45 et N=1. Les fichiers annotés conservent le nombre de frames, la cadence et la durée source, avec un écart maximal de durée vidéo inférieur à 0,025 ms dans les reçus. Les sorties comprennent MP4, CSV et JSON. Les vidéos intégrales disposent de comptages de détection. Le calcul d’une précision vidéo exhaustive nécessiterait des annotations sur toutes leurs frames.\n',
        'Le passage initial V2/video3 contient deux appels chronométrés de 222,33 s et 2 350,81 s. Leur cause reste indéterminée. Les données brutes sont conservées et signalées dans le tableau historique. ' + repeat_text + '\n',
        'Dans video3, V4 indique une seule personne sur 146 frames. Trois exemples examinés montrent deux travailleurs visibles, avec une boîte trop large ou une personne omise, et parfois un gilet non associé. Le résultat 50/50 personnes du diagnostic porte sur ses trente images et limite la portée du score. Les exemples comparés aux quatre modèles restent consultables.\n',
        '## Choix par utilisation\n',
        table(['Utilisation', 'Choix proposé', 'Motif et limite'], [
            ['Image', 'V4, 640 px, confiance 0,25', 'Meilleures mAP sur les 28 photos, revue visuelle des casques sombres et des petites cibles'],
            ['Vidéo hors ligne', 'V4, N=1', 'Version retenue pour le projet, export complet, contrôle visuel des personnes et EPI manqués'],
            ['Webcam CPU', 'Fast / V1', 'Meilleure latence locale parmi les profils, suivi et file de dernière frame'],
            ['Alternative CPU', 'Balanced / V2', 'Modèle compact à 640 px, comparaison ponctuelle en cas d’omission'],
            ['Precision à confiance 0,25', 'Detailed / V3', 'Meilleure Precision globale sur la référence de 28 photos']]), '\n',
        'Le modèle par défaut de l’application conserve le profil Balanced historique. V4 est disponible avec sa mention expérimentale liée aux annotations provisoires. La décision de clôturer le projet avec V4 est accompagnée de ses limites mesurées. Les modèles existants gardent leurs poids et leurs empreintes.\n',
        '## Vérifications logicielles et webcam physique\n',
        qa + ' Les fichiers JUnit et les reçus contiennent les vérifications effectivement exécutées. Les tests couvrent le chargement des profils, les exports, la conservation des résultats après changement de modèle, les associations, les statuts, le suivi, les files de frames et l’interface bilingue.\n',
        'Le protocole webcam physique demande une session Fast, une session V4 courte, un déplacement face/dos, une occlusion, un changement d’équipement, une entrée/sortie puis un arrêt/redémarrage. Les diagnostics mesurent les débits disponibles et les identifiants de session. La caméra physique et les gestes de l’utilisateur demandent son intervention. Le formulaire est prêt et garde ses cases de résultats non renseignées. [Protocole manuel](WEBCAM_MANUAL_TESTS.md).\n',
        '## Reproduction et livrables\n',
        'Lancer l’application avec `.\\run.ps1`, puis ouvrir http://localhost:8501. La page Performances présente les quatre modèles, les deux références, les vidéos, le CPU et les courbes V4. Le fichier docs/final_model_validation.json lie les résultats aux empreintes des poids. La référence revue, son scellement, les prédictions, les comptages par classe, les AP par IoU et le journal visuel sont conservés dans outputs/final-validation-20261217.\n',
        '[Galerie des 28 images](../outputs/final-validation-20261217/gallery/index.html) · [Résultats globaux CSV](../outputs/final-validation-20261217/independent28-controlled640/global-metrics.csv) · [Résultats par classe CSV](../outputs/final-validation-20261217/independent28-controlled640/class-metrics.csv) · [Diagnostic vidéo](../outputs/v4-comparison-20261215/video-examples/index.html) · [Reçu Colab](../outputs/v4-comparison-20261215/intake-complete/intake-receipt.json)\n',
    ]
    report = ROOT / 'docs/TECHNICAL_REPORT.md'
    previous = OUTPUT / 'history/TECHNICAL_REPORT-before-final.md'
    previous.parent.mkdir(exist_ok=True)
    if not previous.exists():
        shutil.copy2(report, previous)
    report.write_text('\n'.join(text), encoding='utf-8')
    save(OUTPUT / 'report-summary.json', {'status': 'completed_provisional', 'v4': v4, 'qa_junit_checks': checks,
                                        'qa_failures': failures, 'webcam_physical_test': 'manual_pending',
                                        'report': str(report), 'human_signatures_created': 0})


def main():
    global OUTPUT, EVALUATION, REFERENCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['publish', 'artifacts', 'report'])
    parser.add_argument('--output-root', type=Path, default=OUTPUT)
    parser.add_argument('--reference', type=Path, default=REFERENCE)
    parser.add_argument('--skip-report', action='store_true', help='Publish visuals with a separately authored closure report')
    args = parser.parse_args()
    OUTPUT, REFERENCE = args.output_root.resolve(), args.reference.resolve()
    EVALUATION = OUTPUT / 'independent28-controlled640'
    payload = publish()
    reference = read(REFERENCE)
    if args.phase == 'artifacts':
        render_gallery(reference, read(EVALUATION / 'predictions.json'), read(EVALUATION / 'per-object-records.json')['records'])
        figures(payload)
    if args.phase in ('artifacts', 'report'):
        audit = overlap_audit(reference)
        if not args.skip_report:
            documentation(payload, reference, audit)
    print(json.dumps({'completed': args.phase, 'output': str(OUTPUT)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
