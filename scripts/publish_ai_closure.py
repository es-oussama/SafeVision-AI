"""Publish the final AI-assisted V4 report from measured, sealed local evidence."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.close_final_ai_validation import OUT, SOURCE, BASE, PREVIOUS, read, digest, save
from scripts.publish_final_validation import table, percent, LABELS, MODES
from scripts.audit_final_project import association_audit


def preserve(path):
    backup = OUT / 'history' / path.relative_to(ROOT)
    backup.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not backup.exists():
        shutil.copy2(path, backup)


def review_tool(reference):
    folder = OUT / 'annotation-tool'
    folder.mkdir(exist_ok=True)
    source = ROOT / 'scripts/v4_annotation_tool'
    for name in ('annotation.js', 'annotation.css', 'GUIDE_FR.md'):
        shutil.copy2(source / name, folder / name)
    html = (source / 'annotation.html').read_text(encoding='utf-8')
    html = html.replace('30 images sans prédictions.', '28 photographies, référence corrigée assistée par IA, brouillon.')
    html = re.sub(r'(<script id="annotationTemplate" type="application/json">).*?(</script>)',
                  lambda m: m[1] + json.dumps(reference, ensure_ascii=False).replace('</', '<\\/') + m[2], html, flags=re.S)
    (folder / 'annotation.html').write_text(html, encoding='utf-8')
    save(folder / 'annotation-template.json', reference)
    images = folder / 'images'
    images.mkdir(exist_ok=True)
    for item in reference['items']:
        shutil.copy2(SOURCE / 'images' / item['image_file'], images / item['image_file'])


def main():
    reference_path = OUT / 'annotations-ai-corrected.json'
    reference = read(reference_path)
    evaluation = read(OUT / 'independent28-controlled640/summary.json')
    payload = read(ROOT / 'docs/final_model_validation.json')
    assert evaluation['reference_sha256'] == payload['reference_sha256'] == digest(reference_path)
    assert reference['ai_review_summary']['pass_count'] == 2
    review_tool(reference)
    association_audit(reference_path, OUT / 'independent28-controlled640', OUT)
    association_details = read(OUT / 'association-diagnostics.json')
    rows, classes = evaluation['global_metrics'], evaluation['class_metrics']
    review = reference['ai_review_summary']
    v4 = rows[-1]
    results = table(['Modèle', 'TP', 'FP', 'FN', 'Precision', 'Recall', 'F1', 'mAP50', 'mAP50–95'],
        [[LABELS[r['mode']], r['tp'], r['fp'], r['fn'],
          *[percent(r[k]) for k in ('precision', 'recall', 'f1', 'map50', 'map50_95')]] for r in rows])
    per_class = table(['Modèle', 'Classe', 'Objets', 'TP', 'FP', 'FN', 'Precision', 'Recall', 'F1', 'AP50', 'AP50–95'],
        [[LABELS[r['mode']], r['class_name'], r['support'], r['tp'], r['fp'], r['fn'],
          *[percent(r[k]) for k in ('precision', 'recall', 'f1', 'ap50', 'ap50_95')]] for r in classes])
    relations = table(['Modèle', 'Liens TP', 'Liens FP', 'Liens FN', 'Liens attendus', 'EPI non associés'],
        [[LABELS[r['mode']], *[r[k] for k in ('tp_links', 'fp_links', 'fn_links', 'reference_links', 'unassigned_equipment_detections')]]
         for r in evaluation['association_metrics']])
    status_counts = table(['Modèle', 'Conforme corroboré à IoU 0,50', 'Conforme non entièrement corroboré', 'Conforme avec région ignorée'],
        [[LABELS[mode], *[association_details['model_totals'][mode].get(k, 0) for k in (
            'compliant_supported_by_reference_matches', 'compliant_not_fully_supported_at_iou50', 'compliant_with_ignored_endpoint')]] for mode in MODES])
    condition_rows = [r for r in evaluation['strata'] if r['mode'] == 'experimental_v4' and
        (r['class_id'], r['tag'], r['value']) in {(0, 'helmet_color', 'dark'), (1, 'relative_area', 'lt_0.01'),
            (1, 'occlusion', 'heavy'), (1, 'orientation', 'back'), (2, 'occlusion', 'partial')}]
    conditions = table(['Classe', 'Attribut', 'Valeur', 'TP', 'FN', 'Support', 'Recall'],
        [[('Hardhat', 'Person', 'Safety Vest')[r['class_id']], r['tag'], r['value'], r['tp'], r['fn'], r['support'], percent(r['recall'])] for r in condition_rows])
    decisions = read(OUT / 'review/ambiguous-decisions.json')
    decision_table = table(['Image', 'Objet', 'Décision IA ou décision utilisateur conservée', 'Justification'],
        [[r['image_id'], r['object_id'], r['decision'], r['reason']] for r in decisions])
    cpu = payload['cpu']
    cpu_table = table(['Modèle', 'Résolution native', 'Réseau moyen (ms)', 'Analyse moyenne (ms)', 'FPS analyse'],
        [[LABELS[mode], v['model']['input_size'], round(v['network_inference']['mean_ms'], 2),
          round(v['analysis_including_association_and_annotation']['mean_ms'], 2), round(v['analysis_throughput_fps'], 2)]
         for mode, v in cpu['models'].items()])
    tracking = payload['v4_real_tracking']
    track_table = table(['Vidéo', 'Frames', 'Pistes observées', 'Personnes cumulées', 'Événements', 'Temps mural (s)', 'Écart durée (ms)'],
        [[r['clip'], r['frames_analyzed'], r['tracking']['observed_person_track_count'],
          r['tracking']['cumulative_person_detections'], r['tracking']['review_event_count'],
          round(r['wall_seconds'], 2), round(r['durations']['duration_error_seconds'] * 1000, 6)] for r in tracking['jobs']])
    old = read(PREVIOUS / 'independent28-controlled640/summary.json')
    revision_table = table(['Modèle', 'F1 ancienne référence 128 objets', 'F1 référence révisée 130 objets', 'FP avant', 'FP après'],
        [[LABELS[r['mode']], percent(prior['f1']), percent(r['f1']), prior['fp'], r['fp']]
         for r, prior in zip(rows, old['global_metrics'])])
    qa_path = OUT / 'qa-complete.xml'
    checks = None
    if qa_path.exists():
        suites = list(ET.parse(qa_path).getroot().iter('testsuite'))
        checks = {k: sum(int(s.get(k, 0)) for s in suites) for k in ('tests', 'failures', 'errors', 'skipped')}
        assert checks['failures'] == checks['errors'] == checks['skipped'] == 0
    browser_path = OUT / 'browser/browser-report.json'
    browser = read(browser_path) if browser_path.exists() else None
    browser_count = len([r for r in browser['observations'] if r['kind'] == 'page_render']) if browser and browser.get('passed') else None
    qa_text = (f"La dernière exécution complète contient {checks['tests']} enregistrements JUnit, zéro échec, zéro erreur et zéro test ignoré."
               if checks else 'La nouvelle exécution complète est en cours. Les preuves historiques du 20 décembre sont conservées.')
    browser_text = (f'Le navigateur réel a vérifié {browser_count} combinaisons de pages, langues et thèmes, les quatre modèles et quatre exports image téléchargés.'
                    if browser_count else 'Les 24 combinaisons du contrôle navigateur du 20 décembre sont archivées. Le nouveau contrôle est en cours.')
    packaged_check = OUT / 'packaged-app-check.json'
    package_text = ('La copie livrée a chargé réellement les quatre checkpoints copiés et affiché cinq pages hors webcam sans exception, avec les métriques révisées en français et en anglais. Le contrôle utilise l’environnement existant du projet. Une installation neuve sur une autre machine reste une procédure documentée.'
                    if packaged_check.is_file() and read(packaged_check).get('passed') else 'Le contrôle de la copie livrée reste en cours.')
    links = '[Comparaison annotée](../outputs/final-ai-validation-20261222/gallery/index.html) · [Revue des 16 régions sans boîtes](../outputs/final-ai-validation-20261222/review/index.html) · [JSON corrigé](../outputs/final-ai-validation-20261222/annotations-ai-corrected.json)'
    technical = '\n\n'.join([
        '# SafeVision AI V4 — rapport technique de clôture',
        'Revue et mesures du 22 décembre 2026, livraison finalisée le 23 décembre 2026 sur D:. Le développement se termine avec V4 et les quatre modèles conservés. Aucun nouvel entraînement ni changement des poids n’a été effectué. Les annotations et métriques sont explicitement qualifiées d’assistées par IA et provisoires. Aucune signature humaine ni seconde revue humaine n’est créée.',
        '## Application et pipeline',
        'L’application Streamlit bilingue traite images, vidéos et webcam sur CPU avec PyTorch, Ultralytics YOLOv8, OpenCV, PyAV et ByteTrack. Les classes sont Hardhat (0), Person (1), Safety Vest (2). Un gilet doit être identifiable comme vêtement de sécurité distinct. La fluorescence, les bandes réfléchissantes ou un harnais seuls ne suffisent pas. Le modèle ne certifie aucune homologation matérielle.',
        'V1 et V2 utilisent YOLOv8n, V3 et V4 YOLOv8s. Fast utilise 416 pixels dans l’application. Balanced, Detailed et V4 utilisent 640. Balanced/V2 reste le défaut historique. V4 se sélectionne explicitement comme expérimental. Les classes, l’architecture et les empreintes des poids sont contrôlées au chargement.',
        'Les fichiers image sont vérifiés, orientés selon EXIF puis convertis en RGB. Les frames OpenCV BGR rejoignent le même pipeline avec conversion contrôlée. Le réseau reçoit un letterbox carré avec rect=False. Les coordonnées exportées restent celles de la source. Une frame originale n’est pas préredimensionnée pour fabriquer une référence.',
        '## Données et entraînement déjà réalisé',
        'Le corpus historique contient 2 799 images carrées de 640 pixels et 16 840 boîtes. Les 146 labels vides, les dix coïncidences de boîtes multiclasses et les familles de sources communes aux splits sont documentés. Les mosaïques préencodées et les variantes d’une même scène limitent la séparation historique. Les originaux et sauvegardes restent intacts.',
        'Le corpus V4 expérimental contient 988 images, réparties en 861 train et 127 validation, avec 4 586 boîtes, dont 1 343 Hardhat, 1 958 Person et 1 285 Safety Vest. Deux collections principales alimentent ces splits, avec un changement de domaine entre train et validation. Les annotations restent provisoires. Aucune image négative entièrement vide n’appartient à ce corpus V4. Les données retenues, exclusions, crédits et licences figurent dans les rapports dataset et sources.',
        'Le run V4_20261215T184231Z_446ad1 a achevé 50 epochs sur Tesla T4. Il part du YOLOv8s standard COCO, avec 640 pixels, batch 16, AdamW, lr0 0,001, seed 42, patience 0 et mosaic 0,5. Le best est sélectionné sur la validation du run. Le meilleur mAP50–95 consigné pendant l’apprentissage vaut 55,605 % à l’epoch 35. L’évaluation Colab séparée du best donne mAP50 81,9505 % et mAP50–95 54,7781 % sur 127 images. Ces nombres proviennent du run archivé et de son protocole. Les historiques V1–V3 et les notebooks assainis restent consultables.',
        '## Revue des 28 originaux en deux passes IA',
        f"Les 28 originaux ont été examinés à nouveau. Vingt-six ont été affichés directement. Les deux grands originaux ont été parcourus par aperçu et 27 tuiles natives couvrant toute leur surface. Les 16 détails ambigus ont été vus sans boîtes ni libellés. Une seconde passe du même assistant a comparé les annotations aux pixels, puis contrôlé automatiquement classes, dimensions, coordonnées, attributs, doublons, relations et empreintes. Aucune prédiction YOLO n’a servi à décider des annotations. Le fichier corrigé est distinct des originaux et du fichier de travail humain.",
        'Cinq régions orange représentent le même tee-shirt sans manches à encolure fermée, observé sous plusieurs angles. Elles sont retirées de Safety Vest, avec leurs anciennes boîtes et leurs motifs conservés dans le journal des changements. Les relations correspondantes sont retirées. Deux casques blancs auparavant ignorés deviennent évaluables. Six boîtes Person incluent maintenant le pixel supérieur de leur casque attribué. Les deux corrections visuelles antérieures, main de l’opérateur et panneau latéral du gilet jaune, sont conservées. Aucun nouvel objet supplémentaire clairement identifiable n’a été trouvé.',
        f"La référence révisée contient 139 régions, dont {review['evaluated_objects']} objets évaluables, répartis en 47 Hardhat, 61 Person et 22 Safety Vest. Les {review['ignored_regions']} zones ignorées comprennent quatre casques et cinq gilets indéterminables. Les six scènes sans cible identifiable ont été revues. V01 de la première image conserve mot pour mot la justification donnée par l’utilisateur. Les autres décisions sont celles de l’IA. Les statuts JSON restent draft et les champs humains restent nuls. Deux passes du même assistant ne constituent pas une revue indépendante.",
        f"Le SHA-256 de la référence utilisée est `{digest(reference_path)}`. Elle a été scellée avant les 224 nouveaux forwards réels. Les 28 images et leurs annotations originales, le fichier humain de travail et les quatre poids conservent leurs empreintes. Le contrat JavaScript de l’outil accepte le JSON comme brouillon et le refuse en validation humaine stricte.",
        decision_table,
        links,
        '## Conditions communes et métriques',
        'V1–V4 sont tous évalués à 640 × 640, CPU FP32, quatre threads, sans suivi, sans augmentation, NMS class-aware IoU 0,45 et max_det 300. La Precision, le Recall et le F1 utilisent confiance 0,25 et correspondance IoU 0,50, avec un appariement par classe, en ordre décroissant de confiance et une seule prédiction par objet. Les doubles détections comptent comme FP. Les prédictions non appariées recouvrant une zone ignorée de même classe sont exclues au seuil évalué.',
        'Les AP utilisent un second passage réel à confiance minimale 0,001 et les dix seuils IoU de 0,50 à 0,95 par pas de 0,05. L’intégration à 101 niveaux de rappel utilise compute_ap de la version installée d’Ultralytics. La mAP est la moyenne des trois AP de classe. P/R/F1 globaux utilisent les comptages micro. Les AP, P/R/F1 de classe et comptages sont conservés séparément. La convention d’appariement et les zones ignorées sont propres à cet évaluateur documenté, ce qui limite les comparaisons directes avec d’autres évaluateurs.',
        results, per_class,
        f"V4 obtient les meilleures mAP50 ({percent(v4['map50'])}) et mAP50–95 ({percent(v4['map50_95'])}), ainsi que le Recall micro le plus élevé de ce lot. V3 a la meilleure Precision micro. V2 a le F1 micro le plus élevé, avec une différence très faible face à V3 et V4. Les résultats par classe nuancent le choix. V4 a le meilleur F1 Person et Recall Safety Vest, mais huit FP Hardhat et quinze FP Safety Vest. V2 a le meilleur F1 Hardhat et V3 le meilleur F1 Safety Vest. Ces effectifs ne permettent pas de conclure à une supériorité statistique générale de V4.",
        '![Métriques globales](../outputs/final-ai-validation-20261222/figures/independent28-global.png)\n\n![AP par classe](../outputs/final-ai-validation-20261222/figures/independent28-class-ap.png)',
        '## Différences entre les évaluations',
        'La validation Colab appartient au dataset d’apprentissage et sert à sélectionner le best. Le diagnostic de 30 frames compte 140 objets provisoires provenant de trois vidéos, avec des vues corrélées et des sélections ciblées sur les difficultés. Il utilise les profils natifs, dont V1 à 416 pixels. V4 y obtient 121 TP, 1 FP, 19 FN et F1 92,37 %. Les 28 photographies ont d’autres sources, plus de petites cibles et d’occultations, et utilisent toutes 640 pixels. Les trois protocoles ne s’agrègent pas.',
        'La référence précédente des 28 photos comptait 128 objets évaluables et 16 zones ignorées. La révision évalue deux casques de plus et cesse de neutraliser cinq hauts orange classés hors cible. Elle augmente donc les FN possibles et révèle des FP gilet auparavant ignorés. Le changement de scores résulte de la référence corrigée. Les poids, seuils et conditions sont identiques. Les anciennes références, prédictions et métriques sont conservées.',
        revision_table,
        'Les empreintes fichier et pixels ne trouvent aucun doublon exact des 28 photos dans les 988 images du corpus V4. Les audits historiques des anciennes données sont conservés. La réserve représente six groupes de sources avec des séries corrélées. Les sources cachées, transformations et préentraînements ne peuvent pas être exclus par des SHA seuls. Ce lot a été inspecté et évalué à plusieurs reprises. Il constitue une réserve hors entraînement accessible, avec référence IA, et ne constitue plus un test aveugle inédit ni une validation humaine indépendante.',
        '## Cas difficiles et incertitudes restantes',
        conditions,
        'V4 retrouve trois des quatre casques sombres du lot photographique et manque H02 de commons-dark-helmet-dali. V1–V3 en retrouvent quatre sur quatre. Dans les dix occurrences corrélées de casque sombre du diagnostic vidéo antérieur, V4 donne 0/10, V1 5/10, V2 1/10 et V3 2/10. Un export vidéo suivi montre toutefois un casque sombre détecté à la frame 384 et manqué aux frames 0 et 576. La performance varie donc avec la vue et l’instant. Ces supports sont petits et leurs taux ne généralisent pas à tous les casques noirs.',
        'Les personnes éloignées, les conducteurs derrière vitres, les occultations fortes et les équipements partiellement visibles restent difficiles. Les deux petits casques rendus évaluables sont manqués à confiance 0,25. Les limites de quelques pixels ont un effet sensible à IoU 0,50–0,95. Les neuf régions ignorées et les décisions de coupe vestimentaire restent documentées comme incertitudes de référence IA. Aucun taux de précision vidéo exhaustif, IDF1 ou MOTA n’est annoncé sans annotations correspondantes.',
        '![Deux lots de casques sombres](../outputs/final-ai-validation-20261222/figures/dark-helmets.png)',
        '## Associations et conformité', relations, status_counts,
        'Les relations attendues portent sur 69 liens personne–équipement évaluables. Une mauvaise détection, une boîte sous IoU 0,50 ou une attribution différente peuvent rendre un lien FP. Le détail par lien indique la cause mesurable. L’absence d’un objet dans la référence ignorée ne prouve pas son absence physique.',
        'Conforme détecté signifie qu’une personne reçoit un casque et un gilet détectés puis associés. Ce statut dépend donc des FP, FN et des limites de localisation. Les autres statuts demandent une vérification et ne certifient pas l’absence d’équipement. Une disparition brève ne devient pas automatiquement une non-conformité certaine. Les événements temporels sont temporisés et dédupliqués par piste, avec réarmement possible après récupération confirmée. Les ID sont propres à une session. Les pistes observées comptent des fragments et peuvent excéder le nombre réel de travailleurs.',
        '## Mesures CPU et vidéos réelles', cpu_table,
        'Le benchmark CPU archivé a réellement mesuré 72 analyses par modèle après échauffement, sur six images, avec rotations de l’ordre de passage. Les profils gardent leurs résolutions natives. Les temps d’analyse incluent association et dessin, avec chargement, décodage, interface et exports exclus. Ces FPS ne sont pas les FPS physiques de webcam et ne constituent pas une comparaison de latence contrôlée à résolution identique.',
        'Les douze passages comparatifs antérieurs couvrent les trois clips, soit 1 075 frames par modèle et 4 300 analyses, avec suivi désactivé. Les sorties MP4, JSON et CSV sont archivées. Toutes les frames, la cadence, la durée vidéo et la piste audio source disponible sont conservées. L’écart maximal de durée mesuré est inférieur à 0,025 ms. Les vidéos intégrales ne disposent pas d’une référence exhaustive permettant de calculer leurs Precision et Recall.',
        'Le premier passage V2/video3 contient des pauses de 222,33 et 2 350,81 secondes, de cause indéterminée. Le nouveau passage ciblé de 577 frames a donné 203,75 secondes et 2,83 FPS mural, avec les mêmes comptages et associations. Les deux mesures restent conservées. Un premier encodage 4K a échoué, puis la reprise aux mêmes paramètres a produit un export complet vérifié. La cause précise reste inconnue.',
        'La campagne réelle V4 avec ByteTrack a ensuite analysé 1 075 frames, avec trois sessions distinctes. Les mesures archivées sont les suivantes.', track_table,
        'Les exemples exportés ont été examinés. Dans video3, une piste droite T0002 devient T0003 après une rupture. Les deux événements de T0003 correspondent à des observations d’équipement différentes après récupération. Le suivi ne garantit donc pas une identité permanente. Les scènes vides, objets manqués, gilets non associés et retours d’équipement sont décrits dans les reçus et le rapport vidéo.',
        '## Configuration recommandée',
        table(['Utilisation', 'Configuration', 'Justification et limite'], [
            ['Image', 'V4, 640, confiance 0,25, NMS 0,45', 'Meilleures AP de ce lot, inspecter casques sombres et FP gilet'],
            ['Vidéo hors ligne', 'V4, 640, N=1, mêmes seuils', 'Version V4 retenue, sorties complètes, suivi disponible avec fragmentation possible'],
            ['Webcam CPU', 'Fast/V1, 416, ByteTrack actif', 'Meilleure latence native mesurée, test physique personnel nécessaire'],
            ['Alternative compacte', 'Balanced/V2, 640', 'Meilleur F1 micro de ce lot à 0,25, défaut historique conservé'],
            ['Priorité Precision', 'Detailed/V3, 640', 'Meilleure Precision micro à 0,25, latence CPU supérieure à Fast']]),
        'Ces choix n’utilisent aucun nouveau réglage optimisé sur la réserve. Les seuils restent fixés. Aucun modèle V5 ni entraînement supplémentaire n’est prévu.',
        '## Vérifications logicielles et test physique personnel', qa_text, browser_text,
        'Les tests existants couvrent associations, statuts, classes, chargement des quatre modèles, sessions distinctes, files vidéo/webcam bornées, exports et interface bilingue. La nouvelle révision IA doit accepter son propre sceau, refuser l’ancien sceau et rester refusée par le mode humain strict. Les fichiers JUnit, téléchargements et reçus précisent le périmètre réellement exécuté.',
        'La caméra physique n’a pas été ouverte par l’assistant. Les FPS de capture et d’affichage physiques restent inconnus. Le protocole personnel demande une scène vide, face/dos, EPI disponibles, occultation brève, sortie/retour, arrêt/reprise et une courte comparaison V4. Marquer non réalisables les essais sans casque sombre, sans gilet ou sans seconde personne. Exporter les deux diagnostics après une session réelle et vérifier leurs identifiants. [Protocole de sept minutes](WEBCAM_QUICK_TEST_FR.md). Les cases de résultats physiques restent non renseignées.',
        '## Reproduction et livraison',
        'Lancer `run.ps1` depuis le dossier du projet sur D:, puis ouvrir http://localhost:8501. L’installation neuve utilise Python 3.11 x64, scripts/setup.ps1 et requirements-lock.txt, avec caches et temporaires sur le volume du projet. L’environnement .venv n’est pas inclus. Un démarrage dans la copie livrée est contrôlé avec l’environnement existant. Une installation sur une machine vierge n’a pas été exécutée.',
        'Les nouveaux résultats, références, décisions, vues et graphiques sont dans outputs/final-ai-validation-20261222. Les grandes archives originales restent sur D: et leurs registres sont livrés. L’archive finale contient code, quatre modèles et poids historiques, notebooks assainis sans exécution, documentation des datasets, statistiques et visualisations, preuves, rapports et scénario de soutenance. La suite historique complète peut demander les fixtures du workspace original.',
        '```powershell\n.\\.venv\\Scripts\\python.exe scripts/evaluate_final_models.py --ai-reviewed-provisional --reference outputs/final-ai-validation-20261222/annotations-ai-corrected.json --reference-seal outputs/final-ai-validation-20261222/reference-seal.json --validate-only\n# Pour répéter les 224 forwards, choisir un NOUVEAU dossier de résultats\n.\\.venv\\Scripts\\python.exe scripts/evaluate_final_models.py --ai-reviewed-provisional --reference outputs/final-ai-validation-20261222/annotations-ai-corrected.json --reference-seal outputs/final-ai-validation-20261222/reference-seal.json --output outputs/independent28-reproduction\n```',
        '[Résultats globaux CSV](../outputs/final-ai-validation-20261222/independent28-controlled640/global-metrics.csv) · [Par classe CSV](../outputs/final-ai-validation-20261222/independent28-controlled640/class-metrics.csv) · [Rapport dataset](FINAL_DATASET_REPORT.md) · [Sources et licences](FINAL_SOURCES_AND_LICENSES.md) · [Guide](USER_GUIDE_FR.md) · [Soutenance](DEFENSE_DEMO_FR.md)',
    ]) + '\n'
    targets = ['docs/TECHNICAL_REPORT.md', 'docs/FINAL_AUDIT_CONCLUSION.md', 'docs/FINAL_TEST_REPORT.md',
               'docs/HUMAN_REVIEW_28_FR.md', 'README.md', 'docs/DEFENSE_DEMO_FR.md', 'docs/V4_EVALUATION_METHOD.md']
    for name in targets:
        preserve(ROOT / name)
    (ROOT / 'docs/TECHNICAL_REPORT.md').write_text(technical, encoding='utf-8')
    conclusion = '\n\n'.join(['# Bilan définitif SafeVision AI V4',
        'Clôture du développement et livraison finalisée le 23 décembre 2026, après la revue du 22 décembre. La livraison comprend V1–V4, les résultats réels et la revue corrigée assistée par IA. Aucun nouvel entraînement, aucune V5 et aucun changement de poids.',
        table(['Élément', 'État vérifié', 'Limite'], [
            ['28 originaux', 'Deux passes IA, 16 ambiguïtés examinées, JSON corrigé distinct', 'Aucune revue humaine indépendante créée'],
            ['Annotations', '130 objets évaluables, 9 régions ignorées, 6 arrondis corrigés', 'Statut draft, décisions IA provisoires'],
            ['Évaluation', '224 forwards réels, paramètres identiques, métriques globales et par classe', 'Petit lot, séries corrélées, référence IA'],
            ['Vidéos', '12 comparaisons complètes et 1 075 frames V4 suivies archivées', 'Trajectoires fragmentables, annotations vidéo exhaustives absentes'],
            ['Application', 'Quatre modèles sélectionnables, données Performances actualisées, exports conservés', 'Balanced reste le défaut, V4 expérimental'],
            ['Webcam', 'Interface et protocole préparés', 'Gestes, matériel et FPS physiques à vérifier personnellement'],
        ]), results,
        'V4 est retenu pour images et vidéo hors ligne grâce à ses meilleures mAP sur la référence assistée par IA. V3 maximise la Precision micro à 0,25. V2 garde une légère avance en F1 micro. Fast/V1 est recommandé pour la webcam CPU sur la base des latences natives mesurées. Aucun de ces résultats ne prouve une supériorité universelle.',
        'Les casques sombres, les petits objets et les occultations restent difficiles. Le casque noir de la photo Dali est manqué par V4. Ses quinze FP Safety Vest indiquent notamment des confusions vestimentaires. Ne pas présenter les statuts comme une certification de sécurité.',
        'Le dossier est livré pour une soutenance qui annonce clairement la nature assistée par IA et provisoire des annotations. Aucune manipulation d’import/export supplémentaire n’est exigée pour cette clôture. Le mode strict reste disponible et exige de vraies revues humaines si une validation scientifique humaine est souhaitée ultérieurement.',
        'La seule validation fonctionnelle personnelle encore prévue concerne la caméra physique. Exécuter le protocole rapide, enregistrer les observations et marquer les scénarios impossibles. Elle ne figure pas parmi les résultats déjà obtenus. Les conditions de diffusion de chaque média restent décrites dans le registre des sources.',
        '[Rapport technique](TECHNICAL_REPORT.md) · [Rapport des tests](FINAL_TEST_REPORT.md) · [Webcam](WEBCAM_QUICK_TEST_FR.md) · [Revue IA](HUMAN_REVIEW_28_FR.md) · [Guide](USER_GUIDE_FR.md) · [Soutenance](DEFENSE_DEMO_FR.md)',
    ]) + '\n'
    (ROOT / 'docs/FINAL_AUDIT_CONCLUSION.md').write_text(conclusion, encoding='utf-8')
    human_doc = '\n\n'.join(['# Revue des 28 images — qualification finale',
        'La demande finale autorise une revue autonome assistée par IA. Les deux passes sont terminées, les 16 régions ambiguës ont été examinées sans prédictions YOLO et les décisions sont appliquées dans un fichier distinct. La référence corrigée compte 130 objets évaluables et 9 régions ignorées. V01 garde la décision utilisateur indéterminable.', links,
        'Aucune signature, date de signature ou seconde revue humaine n’a été fabriquée. Les statuts JSON restent draft. L’outil existant accepte le JSON en brouillon. La copie préchargée de l’outil présente directement la référence corrigée et les 28 originaux.',
        '[Ouvrir la copie de l’outil avec la référence corrigée](../outputs/final-ai-validation-20261222/annotation-tool/annotation.html)',
        'La clôture assistée par IA ne demande aucune nouvelle manipulation manuelle d’annotations. Une qualification humaine indépendante exige ultérieurement les deux personnes, leurs décisions et leurs attestations réelles selon le contrat historique. Les contrôles stricts demeurent inchangés et refusent les brouillons IA, même après deux passes du même assistant.',
        'Les fichiers originaux, le fichier humain de travail du 20 décembre, l’ancienne référence et ses résultats restent conservés. Les changements, décisions, incertitudes, sources des vues et sceaux SHA sont disponibles dans le dossier de revue final.',
    ]) + '\n'
    (ROOT / 'docs/HUMAN_REVIEW_28_FR.md').write_text(human_doc, encoding='utf-8')
    test_report = '\n\n'.join(['# Rapport des tests de clôture V4',
        'État du 22 décembre 2026. Les preuves du 20 décembre sont conservées et les nouveaux journaux appartiennent au dossier final-ai-validation-20261222.',
        qa_text, browser_text, package_text,
        'Le nouveau calcul comprend 224 forwards réels sur les originaux, soit 28 × 4 × 2 seuils de confiance. Les hooks contrôlent la forme 1×3×640×640, CPU, FP32 et quatre threads. Les métriques globales, par classe, par objet et par condition sont recalculées sur la référence corrigée scellée avant inférence.',
        'Le contrat de l’outil accepte le JSON corrigé comme brouillon et le refuse en mode humain strict. Les tests de régression vérifient le sceau distinct, les empreintes des images, l’intégrité des poids publiés, les appariements, doublons et régions ignorées. Les champs humains restent nuls.',
        'Les 12 passages vidéo comparatifs antérieurs, le passage ciblé V2/video3 et les trois vidéos V4 avec ByteTrack constituent les preuves vidéo existantes, sans nouvelle prétention de précision sur des frames non annotées. Les exports conservent les durées, cadences, frames et l’audio disponible. La rupture de piste et l’échec initial d’encodage 4K restent documentés.',
        'Les scénarios logiciels de webcam incluent callbacks, session, file bornée et interface au repos. Aucun de ces contrôles ne mesure la capture et l’affichage d’une caméra physique. Les essais personnels sont non exécutés par l’assistant. Les cas sans matériel, sans casque sombre ou sans seconde personne doivent être marqués non réalisables par l’utilisateur.',
        '[JUnit](../outputs/final-ai-validation-20261222/qa-complete.xml) · [Contrôle du contrat JSON](../outputs/final-ai-validation-20261222/annotation-contract-check.json) · [Rapport navigateur](../outputs/final-ai-validation-20261222/browser/browser-report.json) · [Copie livrée](../outputs/final-ai-validation-20261222/packaged-app-check.json) · [Protocole webcam](WEBCAM_QUICK_TEST_FR.md)',
    ]) + '\n'
    (ROOT / 'docs/FINAL_TEST_REPORT.md').write_text(test_report, encoding='utf-8')
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    old_intro = 'La revue humaine des 28 photos et les gestes devant la webcam restent à effectuer.'
    readme = readme.replace(old_intro, 'La revue finale des 28 photos en deux passes IA est terminée. Les gestes devant la webcam restent à réaliser personnellement. Les nouveaux résultats se trouvent dans outputs/final-ai-validation-20261222.')
    new_metrics = '\n\n'.join(['## Résultats mesurés sur les 28 images',
        'Évaluation finale assistée par IA, référence corrigée en deux passes du même assistant, aucune signature humaine ou revue humaine indépendante. Les quatre modèles utilisent 640 pixels, CPU quatre threads, confiance 0,25, NMS 0,45 et correspondance IoU 0,50. AP avec confiance minimale 0,001 et IoU 0,50 à 0,95, intégration à 101 niveaux de rappel. P/R/F1 globaux micro, mAP moyenne sur les classes.',
        results, 'La référence comprend 130 objets évaluables et 9 régions ignorées. Les six groupes de sources contiennent des vues corrélées. V4 conserve les meilleures mAP. V3 a la meilleure Precision micro et V2 le meilleur F1 micro, avec des écarts limités. Les annotations restent provisoires.',
        '[Rapport technique](docs/TECHNICAL_REPORT.md) · [Galerie comparative](outputs/final-ai-validation-20261222/gallery/index.html) · [JSON corrigé](outputs/final-ai-validation-20261222/annotations-ai-corrected.json) · [Revue des 16 régions](outputs/final-ai-validation-20261222/review/index.html) · [CSV par classe](outputs/final-ai-validation-20261222/independent28-controlled640/class-metrics.csv)',
    ]) + '\n\n'
    readme = re.sub(r'## Résultats mesurés sur les 28 images\n.*?(?=## Utiliser les trois espaces)', lambda _: new_metrics, readme, flags=re.S)
    readme = readme.replace('se trouvent dans outputs/final-validation-20261217.', 'se trouvent dans outputs/final-ai-validation-20261222. Les références précédentes restent archivées.')
    readme = readme.replace('scripts/evaluate_final_models.py --ai-reviewed-provisional --validate-only',
        'scripts/evaluate_final_models.py --ai-reviewed-provisional --reference outputs/final-ai-validation-20261222/annotations-ai-corrected.json --reference-seal outputs/final-ai-validation-20261222/reference-seal.json --validate-only')
    readme = readme.replace('[Validation humaine du test réservé]', '[Revue assistée par IA et qualification]')
    readme = readme.replace('outputs/final-audit-20261220/human-review-28/annotation.html', 'outputs/final-ai-validation-20261222/annotation-tool/annotation.html')
    (ROOT / 'README.md').write_text(readme, encoding='utf-8')
    demo = (ROOT / 'docs/DEFENSE_DEMO_FR.md').read_text(encoding='utf-8')
    demo = demo.replace('outputs/final-validation-20261217/gallery/index.html', 'outputs/final-ai-validation-20261222/gallery/index.html')
    demo = demo.replace('128 objets évalués et 16 régions ambiguës', '130 objets évaluables et 9 régions ignorées')
    (ROOT / 'docs/DEFENSE_DEMO_FR.md').write_text(demo, encoding='utf-8')
    method = ROOT / 'docs/V4_EVALUATION_METHOD.md'
    marker = '## Clôture assistée par IA du 22 décembre 2026'
    if marker not in method.read_text(encoding='utf-8'):
        method.write_text(marker + '\n\nLa livraison actuelle emploie le mode explicite AI-reviewed-provisional de evaluate_final_models.py sur les 28 photographies, avec un sceau de référence distinct. Les deux passes IA ne remplissent aucun champ humain. Les résultats restent assistés par IA et provisoires. Le mode humain strict décrit ci-dessous pour les 30 frames historiques est conservé. [Méthode et résultats actuels](TECHNICAL_REPORT.md).\n\n---\n\n' + method.read_text(encoding='utf-8'), encoding='utf-8')
    save(OUT / 'completion-status.json', {'status': 'development_closed_AI_assisted',
        'reference': str(reference_path.relative_to(ROOT)), 'reference_sha256': digest(reference_path),
        'evaluation': evaluation['evaluation_status'], 'ai_review': review, 'qa': checks,
        'real_browser_page_combinations': browser_count, 'human_signatures_created': 0,
        'independent_human_review_created': False, 'physical_webcam': 'personal_execution_pending',
        'local_training_performed': False, 'new_training_requested': False, 'model_weights_changed': False,
        'updated_at': datetime.now(timezone.utc).isoformat()})
    print(json.dumps({'published': True, 'qa': checks, 'browser_page_combinations': browser_count}, ensure_ascii=False))


if __name__ == '__main__':
    main()
