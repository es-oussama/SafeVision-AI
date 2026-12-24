"""Compile final evidence and assemble a local V4 university delivery."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_final_project import OUT, FINAL, PREVIOUS, DATA, TEST, MODES, read, save, digest, csv_file
from scripts.publish_final_validation import table, percent

PACKAGE = OUT / 'SafeVision-AI-V4-FINAL'
MARKER = '\n## Audit de clôture du 20 décembre 2026\n'


def arguments(path):
    return {line.split(':', 1)[0]: line.split(':', 1)[1].strip().strip('"')
            for line in path.read_text(encoding='utf-8').splitlines()
            if line and not line.startswith((' ', '#')) and ':' in line}


def training_artifacts():
    import os
    os.environ['MPLCONFIGDIR'] = str(ROOT / '.cache/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd

    rows, histories = [], []
    for index in range(1, 5):
        folder = (ROOT / f'models/experiments/final/results/V{index}' if index<4
                  else PREVIOUS / 'intake-complete/results')
        args = arguments(folder / 'args.yaml')
        history = pd.read_csv(folder / 'results.csv')
        history.columns = history.columns.str.strip()
        assert len(history) == 50
        best = history.loc[history['metrics/mAP50-95(B)'].idxmax()]
        row = {'model': 'V'+str(index), 'base_model': args['model'], 'input': args['imgsz'],
               'epochs_completed': len(history), 'batch': args['batch'], 'optimizer': args['optimizer'],
               'lr0': args['lr0'], 'seed': args['seed'], 'patience': args['patience'],
               'mosaic': args['mosaic'], 'pretrained': args['pretrained'], 'freeze': args['freeze'],
               'best_logged_epoch_by_map50_95': int(best['epoch']),
               'best_logged_map50_95': float(best['metrics/mAP50-95(B)']),
               'final_epoch_map50_95': float(history.iloc[-1]['metrics/mAP50-95(B)']),
               'history_path': str((folder / 'results.csv').relative_to(ROOT)),
               'history_sha256': digest(folder / 'results.csv')}
        rows.append(row)
        histories.append(history)
    csv_file(OUT / 'training-hyperparameters-and-history.csv', rows)
    for metric, destination, title in [
        ('metrics/mAP50-95(B)', 'training-map-history.png', 'mAP50–95 de validation'),
        ('box_loss', 'training-box-loss.png', 'Pertes de localisation'),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7))
        for index, (ax, history) in enumerate(zip(axes.flat, histories), 1):
            if metric=='box_loss':
                ax.plot(history['epoch'], history['train/box_loss'], label='Train')
                ax.plot(history['epoch'], history['val/box_loss'], label='Validation')
                ax.legend()
            else:
                ax.plot(history['epoch'], history[metric]*100)
                ax.set_ylabel('%')
            ax.set_title('V'+str(index)+' · '+('corpus historique' if index<4 else 'corpus expérimental V4'))
            ax.set_xlabel('Epoch')
            ax.grid(alpha=.2)
        fig.suptitle(title+' · historiques originaux, corpus distincts')
        fig.tight_layout()
        fig.savefig(OUT / destination, dpi=160)
        plt.close(fig)
    return rows


def qa_results():
    tree = ET.parse(OUT / 'qa-complete.xml')
    suites = list(tree.getroot().iter('testsuite'))
    counts = {key: sum(int(suite.get(key, 0)) for suite in suites)
              for key in ('tests', 'failures', 'errors', 'skipped')}
    assert counts['tests'] >= 350 and counts['failures']==counts['errors']==counts['skipped']==0
    cases = [{'class': case.get('classname'), 'name': case.get('name'), 'seconds': case.get('time'),
              'result': 'passed' if not any(case.find(tag) is not None for tag in ('failure', 'error', 'skipped')) else 'other'}
             for case in tree.getroot().iter('testcase')]
    csv_file(OUT / 'qa-testcases.csv', cases)
    return counts, Counter(case['class'] for case in cases)


def documents():
    counts, groups = qa_results()
    browser = read(OUT / 'browser/browser-report.json')
    assert browser['passed'] and len([row for row in browser['observations'] if row['kind']=='page_render'])==24
    integrity = read(OUT / 'project-integrity.json')
    datasets = read(OUT / 'dataset-audit.json')
    associations = read(OUT / 'association-diagnostics.json')
    tracking = read(OUT / 'v4-real-tracking/summary.json')
    assert tracking['status']=='completed' and tracking['session_track_ids_disjoint']
    training = training_artifacts()
    with (FINAL / 'independent28-controlled640/condition-recall.csv').open(encoding='utf-8-sig', newline='') as handle:
        conditions = list(csv.DictReader(handle))
    condition_rows = [row for row in conditions if row['mode']=='experimental_v4' and
        (row['class_id'],row['tag'],row['value']) in {
            ('0','helmet_color','dark'),('1','relative_area','lt_0.01'),
            ('1','occlusion','heavy'),('1','orientation','back'),('2','occlusion','partial')}]
    condition_table = table(['Classe','Condition annotée','Valeur','TP','FN','Objets','Recall conditionnel'],
        [[('Hardhat','Person','Safety Vest')[int(row['class_id'])],row['tag'],row['value'],row['tp'],row['fn'],row['support'],
          percent(float(row['recall']))] for row in condition_rows])
    settings_table = table(['Modèle', 'Base COCO', 'Pixels', 'Epochs', 'Batch', 'Optimiseur', 'lr0', 'Seed', 'Patience', 'Mosaic'],
        [[r[key] for key in ('model','base_model','input','epochs_completed','batch','optimizer','lr0','seed','patience','mosaic')] for r in training])
    dataset_table = table(['Corpus', 'Split', 'Images', 'Labels vides', *('Hardhat','Person','Safety Vest')],
        [[r[key] for key in ('dataset','split','images','empty_labels','Hardhat','Person','Safety Vest')] for r in datasets['statistics']])
    link_table = table(['Modèle','Liens corrects','Liens avec détection non appariée','Conforme corroboré à IoU 0,50','Conforme à vérifier à IoU 0,50','Conforme avec région ignorée'],
        [[label, *[associations['model_totals'][mode].get(key,0) for key in ('correct_reference_link','unmatched_detection_endpoint',
             'compliant_supported_by_reference_matches','compliant_not_fully_supported_at_iou50','compliant_with_ignored_endpoint')]]
         for mode, label in zip(MODES, ('V1','V2','V3','V4'))])
    track_table = table(['Vidéo','Frames analysées','Trajectoires observées','Détections personne cumulées','Événements','Temps mural (s)','Écart durée (ms)'],
        [[j['clip'], j['frames_analyzed'], j['tracking']['observed_person_track_count'],
          j['tracking']['cumulative_person_detections'], j['tracking']['review_event_count'],
          round(j['wall_seconds'],2), round(j['durations']['duration_error_seconds']*1000,6)] for j in tracking['jobs']])

    (ROOT / 'docs/FINAL_DATASET_REPORT.md').write_text('\n\n'.join([
        '# Datasets et prétraitement — clôture V4',
        'Audit documentaire et structurel du 20 décembre 2026. Les données et annotations originales restent intactes.',
        dataset_table,
        'V1, V2 et V3 désignent dans leurs configurations /content/PPE-Dataset/data.yaml, issu du filtrage de Construction Site Safety V27. Le ZIP retrouvé est compatible avec les comptages et le notebook historique. Une filiation complète entre chaque octet de ce ZIP retrouvé et les trois entraînements demeure partiellement documentée.',
        'Le corpus initial possède 2 799 JPEG de 640 × 640 et 16 840 boîtes. Les 146 labels vides et dix coïncidences multiclasses ont été signalés pour revue. Les audits historiques décrivent huit groupes de noms et vingt familles vidéo présents dans plusieurs splits, ainsi que des mosaïques préencodées. La séparation ancienne possède donc des risques de sous-images communes malgré l’absence de doublons exacts.',
        'V4 a été entraînée expérimentalement sur 988 images et 4 586 boîtes provisoires. Le train contient 861 images Construction-PPE, la validation 127 images de la collection Roboflow commune V1/V27/V30. Les 590 images encore en attente restent hors du lot. Les treize conflits de droits explicitement répertoriés parmi ces attentes ont été exclus de cette sélection. Les contrôles de clôture vérifient 1 976 SHA image/label, les classes et les coordonnées. Ils trouvent zéro doublon exact et zéro groupe de collection traversant train/validation. Cette séparation en deux collections expose un décalage de domaine et une diversité de sources limitée.',
        'Les 988 labels V4 contiennent tous au moins une boîte cible provisoire. Le lot entraîné comporte donc zéro label de négatif vide. La réserve propose six scènes considérées vides lors de la revue IA. La couverture du train en casques sombres, occultations, distances et éclairages reste partiellement documentée, avec des statistiques de difficulté plus précises pour le test annoté provisoirement.',
        'Les bruts V4 gardent leurs dimensions natives. Le chargement corrige l’orientation EXIF pour les images, utilise RGB uint8 dans le pipeline puis le format BGR attendu par le prédicteur Ultralytics. Le letterbox carré conserve les proportions, ajoute du padding et normalise vers un tenseur BCHW FP32 /255. Les boîtes reviennent dans les coordonnées originales. Le redimensionnement des aperçus concerne l’affichage.',
        'L’original commons-warehouse.jpg de la réserve dépasse la limite de 24 mégapixels de l’import applicatif. L’évaluateur hors ligne utilise son original scellé. Pour un essai d’interface, un aperçu redimensionné est disponible dans outputs/final-validation-20261217/review, avec les vues de revue conservées.',
        'Les corrections assistées de gilets, boîtes manquantes et classes harmonisées sont conservées en brouillon avec leurs notes et provenance dans les audits de préparation. La convention inclut les personnes identifiables, les vrais casques de toute couleur et les véritables gilets de sécurité. Les vêtements ordinaires, harnais seuls et bandes isolées demandent une distinction visuelle. Les annotations fournisseur et les propositions IA restent sujettes à omission ou mauvaise classe.',
        'Les 30 frames de diagnostic et leurs vidéos restent hors du corpus V4. Les 28 photos réservées sont comparées aux corpus historique et V4 par SHA des fichiers et pixels, avec zéro recouvrement exact. Elles proviennent de six groupes, dont des séries corrélées. Les sources de capture cachées, sous-images transformées et corpus du préentraînement COCO demandent une documentation supplémentaire pour certifier une indépendance complète.',
        '![Distribution des classes](../outputs/final-audit-20261220/dataset-class-distribution.png)',
        '![Exemples historiques, sélection déterministe](../outputs/final-audit-20261220/dataset-examples-historical.jpg)',
        '![Exemples V4, sélection déterministe](../outputs/final-audit-20261220/dataset-examples-v4.jpg)',
        'Ces planches montrent des types d’images. Les neuf exemples par corpus constituent une sélection illustrative. La galerie historique d’audit et les galeries d’annotation conservent les boîtes existantes et les observations de revue.',
        '[Audit historique](V4_DATASET_AUDIT.md) · [Manifeste V4 expérimental](../datasets/v4_experimental_20261215/dataset/EXPERIMENTAL_MANIFEST.json) · [Audit de clôture](../outputs/final-audit-20261220/dataset-audit.json) · [Sources et licences](FINAL_SOURCES_AND_LICENSES.md)',
    ])+'\n', encoding='utf-8')

    manual = '''# Validation humaine des 28 photos réservées

Les 28 originaux ont été examinés visuellement par IA, y compris les deux grandes images parcourues par tuiles natives. Les annotations restent en brouillon. Le journal conserve deux corrections justifiées, 128 objets évaluables et 16 régions ambiguës. Les champs humains restent vierges.

1. Ouvrir l’interface dédiée dans outputs/final-audit-20261220/human-review-28/annotation.html. Les propositions IA sont préchargées, avec les images originales.
2. Vérifier les 28 images, leurs boîtes, classes, objets manquants, relations, orientations, occultations et troncatures. Le fichier ambiguous-objects.csv réunit les 16 cas difficiles. Pour une scène vide, confirmer explicitement la revue complète.
3. Utiliser les étapes de soumission et de revue de l’outil existant. Son contrat demande un annotateur et un second relecteur distinct, avec dates effectives et revue complète. Chacun renseigne ses propres actions. Toute région conservée ignorée doit avoir une justification.
4. Exporter le fichier effectivement corrigé vers D:. Garder le brouillon IA et son scellement intacts.
5. Valider le fichier puis lancer l’évaluation stricte avec les commandes ci-dessous. Les seuils, résolutions et poids sont fixés. Le dossier de sortie choisi doit être neuf.

```powershell
.\\.venv\\Scripts\\python.exe scripts/evaluate_final_models.py --reference D:\\SafeVision-AI\\outputs\\annotations-28-human-verified.json --validate-only
.\\.venv\\Scripts\\python.exe scripts/evaluate_final_models.py --reference D:\\SafeVision-AI\\outputs\\annotations-28-human-verified.json --output outputs/independent28-human-final
```

Les résultats publiés actuellement gardent leur statut provisoire. La future évaluation stricte pourra utiliser le fichier réellement vérifié. Elle produira les comptages, P/R/F1 et AP avec le même appariement. Le test réservé garde sa fonction d’évaluation, avec les paramètres fixés avant son examen.
'''
    (ROOT / 'docs/HUMAN_REVIEW_28_FR.md').write_text(manual, encoding='utf-8')
    tests_text = [
        '# Rapport de tests — clôture V4',
        f'La campagne complète du 20 décembre 2026 réussit 350 tests et 19 sous-tests, soit {counts["tests"]} enregistrements JUnit, avec zéro échec, erreur ou test ignoré. Le journal complet et la liste des cas sont conservés.',
        'Le navigateur Edge headless a réellement rendu les six pages dans les deux langues et les deux thèmes, soit 24 combinaisons, avec V4 sélectionnée. Les quatre checkpoints ont été sélectionnés et contrôlés. Une image de diagnostic a réellement été analysée par V4 dans l’application. Les quatre exports PNG, CSV, JSON et PDF ont été générés et téléchargés sur D:. Les captures sont conservées. Le composant WebRTC a été contrôlé dans son état en attente.',
        'Les tests automatisés couvrent les associations exclusives, les personnes partielles, les EPI au sol, les états À vérifier, les exports avec provenance, les changements de modèle, les erreurs de chargement, le suivi ByteTrack, les confirmations et récupérations temporelles, la déduplication, les sessions, les arrêts concurrents et les files de frames. Les flux webcam de ces tests utilisent des frames et transports contrôlés.',
        track_table,
        'Les trois passages V4/ByteTrack ci-dessus utilisent les vidéos réelles entières, CPU quatre threads, confiance 0,25, NMS 0,45 et N=1. Les IDs qualifiés par session sont disjoints entre les trois traitements. Les événements sont des demandes de vérification temporelle. Une trajectoire fragmentée peut représenter la même personne après une occultation. Les vidéos disposent de vérifications techniques de timestamps, frames et audio. La précision des identités et des associations sur chaque frame demanderait une annotation vidéo exhaustive.',
        'Les douze vues extraites des exports ont été examinées par IA. Sur video3, le travailleur de droite affiche T0002 au début et T0003 à la frame 192. À la frame 384, une boîte Hardhat recouvre le casque sombre. Les frames 0 et 576 montrent son omission. Les deux événements de T0003 surviennent à 8,5085 s et 22,8562 s, pour des raisons différentes après variation des détections. La déduplication porte sur une situation continue par trajectoire et un nouvel événement peut suivre une récupération confirmée ou un changement de piste.',
        '![Exemples des trois exports V4 avec suivi](../outputs/final-audit-20261220/v4-tracking-video-examples.jpg)',
        'Les douze passages comparatifs précédents restent disponibles avec 4 300 frames, suivi désactivé. Le contrôle V2/video3 a reproduit les comptes et associations de son passage initial en 203,75 s. Les temps bruts de l’anomalie initiale restent conservés.',
        'Un premier encodage 4K du nouveau passage V4/ByteTrack a échoué avec un code de sortie FFmpeg. Après fermeture des anciens processus de tests incomplets, la reprise avec les mêmes paramètres a produit et vérifié l’export complet. La cause précise de cet échec isolé reste indéterminée. Les sorties sont publiées après validation et les fichiers temporaires du traitement échoué ont été nettoyés.',
        'Les quatre poids ont conservé leurs SHA-256. Les 28 photos et leurs annotations sources gardent leurs empreintes. pip check réussit et les exigences installées correspondent aux dépendances déclarées. Les configurations PowerShell ont été analysées syntaxiquement. L’installation complète sur un ordinateur vierge demeure une procédure documentée.',
        '## Corrections de clôture',
        '- La vérification CLI inclut désormais V4 et le choix all charge les quatre modèles installés.\n- Le validateur strict accepte un futur fichier humain distinct du brouillon scellé, tout en exigeant les signatures distinctes, les dates, la revue exhaustive, les coordonnées et les identités des sources.\n- L’outil d’annotation gère les photographies dont le timestamp vidéo est absent. Ses 28 vues ont été contrôlées dans Edge.\n- Le libellé de provenance CPU V4 désigne le bon fichier.\n- Les pages Performances et À propos présentent V4, les sources et les références provisoires.\n- La consigne webcam française et anglaise recommande Fast conformément aux mesures locales.\n- Le script d’installation place aussi ses caches et temporaires sur le volume du projet.',
        '## Interventions personnelles restantes',
        'La validation humaine des 28 images suit la fiche dédiée. La caméra physique demande les gestes du protocole rapide, notamment permission, mouvement, occultation, sortie/retour et arrêt/redémarrage. Ces résultats restent à renseigner. Le test headless en attente et les callbacks simulés décrivent le périmètre logiciel.',
        table(['Module de tests', 'Enregistrements JUnit'], sorted(groups.items())),
        '[JUnit](../outputs/final-audit-20261220/qa-complete.xml) · [Cas détaillés](../outputs/final-audit-20261220/qa-testcases.csv) · [Rapport navigateur](../outputs/final-audit-20261220/browser/browser-report.json) · [Protocole physique](WEBCAM_QUICK_TEST_FR.md) · [Revue humaine](HUMAN_REVIEW_28_FR.md)',
    ]
    (ROOT / 'docs/FINAL_TEST_REPORT.md').write_text('\n\n'.join(tests_text)+'\n', encoding='utf-8')

    report = ROOT / 'docs/TECHNICAL_REPORT.md'
    base = report.read_text(encoding='utf-8').split(MARKER)[0]
    supplement = [
        'La clôture vérifie le code, les dépendances, les quatre checkpoints, les datasets documentés, les exports et les six pages. La portée du projet est celle d’un prototype universitaire d’assistance à la vérification humaine.',
        '### Historiques et hyperparamètres des quatre entraînements', settings_table,
        'Chaque historique original comporte 50 epochs. V1/V2 partent de YOLOv8n préentraîné COCO et V3/V4 de YOLOv8s préentraîné COCO. Le transfer learning réutilise les représentations du backbone, puis le fine-tuning adapte les poids et la tête aux trois classes. Les architectures utilisent des blocs C2f, un module SPPF, une fusion multi-échelle et une tête de détection. Les configurations conservent pretrained=true et freeze=null. La forme d’entrée réelle et l’architecture ont été vérifiées au chargement et pendant les forwards.',
        '![Historique de mAP](../outputs/final-audit-20261220/training-map-history.png)',
        '![Pertes train/validation](../outputs/final-audit-20261220/training-box-loss.png)',
        'Les matrices de confusion originales disponibles sont celles du test historique V2 et des évaluations V4. Les archives locales de V1 et V3 contiennent leurs courbes et CSV. Les matrices manquantes restent signalées dans l’inventaire.',
        '![Matrice du test historique V2](../models/experiments/final/results/Final_Test_V2/confusion_matrix.png)',
        '![Matrice de validation originale V4](../outputs/v4-comparison-20261215/intake-complete/results/confusion_matrix.png)',
        '### Données et qualité', dataset_table,
        'La différence de corpus, les deux collections de V4, les labels vides historiques, les mosaïques, les corrections assistées et les limites de provenance sont détaillés dans le rapport dataset. Les annotations V4 gardent leur statut expérimental. Les scores de validation des quatre entraînements proviennent de leurs évaluations d’origine et les scores des 28 photos utilisent un protocole commun fixé.',
        '### Vérification des statuts et associations', link_table,
        'Les liens FP du lot de 28 photos ont tous au moins une extrémité de détection non appariée à IoU 0,50. Parmi les liens dont les deux extrémités sont correctement appariées, aucune attribution différente de la relation de référence n’apparaît dans ce lot. Cette observation dépend de la référence provisoire et de son support. Un échec de localisation à IoU 0,50 peut expliquer une conformité non corroborée par ce comptage. La vérification visuelle de chaque exemple reste nécessaire pour interpréter cette catégorie.',
        '### Situations difficiles observées pour V4', condition_table,
        'La surface relative inférieure à 0,01 désigne une boîte occupant moins de 1 % de l’image. Le Recall conditionnel agrège les TP/FN des objets de référence correspondants. Les sous-groupes peuvent se recouvrir et leurs petits effectifs limitent la généralisation. Le casque sombre manqué du lot indépendant est H02 dans commons-dark-helmet-dali.jpg. Les quatre modèles restent visibles côte à côte dans la galerie. Les dix omissions de casque sombre du diagnostic antérieur sont des occurrences corrélées d’un autre lot.',
        '### Vidéos et suivi V4', track_table,
        'Ces essais réels complètent les passages comparatifs sans suivi. Les identifiants sont distincts par session. Les tests de régression vérifient l’absence de réutilisation d’un EPI ancien dans le statut courant, la temporisation des alertes et la fermeture des sessions. Le score de stabilité d’identité reste à établir sur des trajectoires annotées.',
        'La revue IA des douze vues exportées observe une fragmentation du travailleur de droite de T0002 à T0003 sur video3. Le casque sombre est détecté à la frame 384 et omis dans d’autres vues. Ces variations expliquent des demandes de vérification temporelle. Deux événements de T0003 sont consignés à 8,5085 s et 22,8562 s pour des raisons différentes après variation des détections. Un nouvel événement reste possible après récupération confirmée ou fragmentation. Ces observations complètent le diagnostic de 30 frames.',
        '![Vues des exports V4/ByteTrack](../outputs/final-audit-20261220/v4-tracking-video-examples.jpg)',
        f'### Bilan logiciel\n\nLes {counts["tests"]} enregistrements JUnit passent. Les six pages, deux langues et deux thèmes passent le contrôle navigateur réel. Les exports sont générés et téléchargés. La validation de la caméra physique et la revue humaine du test réservé restent des interventions personnelles documentées.',
        '[Données](FINAL_DATASET_REPORT.md) · [Tests](FINAL_TEST_REPORT.md) · [Guide](USER_GUIDE_FR.md) · [Soutenance](DEFENSE_DEMO_FR.md) · [Sources et licences](FINAL_SOURCES_AND_LICENSES.md)',
    ]
    report.write_text(base+MARKER+'\n'+'\n\n'.join(supplement)+'\n', encoding='utf-8')
    save(OUT / 'completion-status.json', {'date': datetime.now(timezone.utc).isoformat(),
         'software_audit': 'passed', 'qa': counts, 'real_browser_page_combinations': 24,
         'real_v4_tracking_frames': tracking['frames_analyzed'], 'dataset_annotations': 'provisional',
         'independent28_reference': 'AI reviewed provisional, human review pending',
         'physical_webcam': 'manual_pending', 'training_performed': False, 'human_signatures_created': 0,
         'models_unchanged': all(row['matches_preserved_original'] for row in integrity['weights'])})
    print('Final reports compiled from executed checks', flush=True)


def package(stage_only=False):
    PACKAGE.mkdir(exist_ok=True)
    files = set()
    for name in ('app.py','README.md','requirements.txt','requirements-lock.txt','run.ps1','pytest.ini','LICENSE','NOTICE.md'):
        files.add(ROOT / name)
    for folder in ('src','scripts','tests','assets','static','.streamlit','docs','models/experiments/final','models/backups','medias_test','notebooks'):
        files.update(p for p in (ROOT / folder).rglob('*') if p.is_file()
                     and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.crdownload'))
    files.update(ROOT / 'models' / name for name in ('best.pt','best_v1.pt','best_v2.pt','best_v3.pt','best_v4.pt'))
    paths = [
        FINAL / 'independent28-controlled640', FINAL / 'gallery', FINAL / 'figures', FINAL / 'review',
        PREVIOUS / 'diagnostic-four-models', ROOT / 'outputs/v4-preparation-20261213/annotation-pack/images',
        PREVIOUS / 'video-examples', ROOT / 'outputs/v4-preparation-20261213/dataset-audit',
        OUT / 'notebooks', OUT / 'human-review-28', TEST / 'images',
    ]
    for folder in paths:
        files.update(p for p in folder.rglob('*') if p.is_file())
    for name in ('reference-28-ai-reviewed-PRELIMINARY.json','reference-seal.json','independence-audit.json'):
        files.add(FINAL / name)
    files.add(PREVIOUS / 'cpu-four-models.json')
    files.add(PREVIOUS / 'intake-complete/intake-receipt.json')
    files.add(ROOT / 'outputs/streaming/sources/provenance.json')
    files.update(TEST / name for name in ('annotation-template.json', 'annotations-ai-draft.json', 'intake.json'))
    files.update((DATA / 'metadata').glob('*.json'))
    files.update(DATA / name for name in ('ATTRIBUTION.md', 'EXPERIMENTAL_MANIFEST.json', 'data.yaml'))
    files.update((OUT / 'browser/downloads').glob('*'))
    files.update((OUT / 'v4-real-tracking').glob('*/annotated.mp4'))
    files.update((PREVIOUS / 'videos-four-models').glob('**/*.mp4'))
    files.update(p for p in (FINAL / 'video3-balanced-repeat').rglob('*') if p.is_file()
                 and p.suffix in ('.mp4', '.json', '.csv'))
    for folder in ('intake-complete/results','videos-four-models'):
        files.update(p for p in (PREVIOUS / folder).rglob('*')
                     if p.is_file() and p.suffix in ('.json','.csv','.yaml','.png') and 'weights' not in p.parts)
    files.update(p for p in OUT.rglob('*') if p.is_file() and PACKAGE not in p.parents
                 and 'notebooks' not in p.parts and 'human-review-28' not in p.parts and p.suffix in ('.md','.json','.csv','.png','.jpg','.xml')
                 and 'browser' not in p.parts)
    files.update(p for p in (OUT / 'browser').glob('*.png'))
    files.add(OUT / 'browser/browser-report.json')
    closure = ROOT / 'outputs/final-ai-validation-20261222'
    if closure.is_dir():
        files.update(p for p in closure.rglob('*') if p.is_file()
                     and p.suffix in ('.md', '.json', '.csv', '.png', '.jpg', '.xml', '.html', '.css', '.js')
                     and not {'rejected-before-inference', 'history'}.intersection(p.parts)
                     and p.name not in ('FINAL_VERIFICATION.json', 'delivery-receipt.json'))
    for source in sorted(files):
        relative = source.relative_to(ROOT)
        target = PACKAGE / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    notebook_folder = PACKAGE / 'notebooks'
    notebook_folder.mkdir(exist_ok=True)
    for source in (OUT / 'notebooks').glob('*.ipynb'):
        shutil.copy2(source, notebook_folder / source.name)
    shutil.copy2(ROOT / 'notebooks/README.md', notebook_folder / 'README.md')
    packaged_readme = PACKAGE / 'README.md'
    text = packaged_readme.read_text(encoding='utf-8')
    text = text.replace('[Dossier final local](outputs/final-audit-20261220/SafeVision-AI-V4-FINAL/) et [archive de livraison](outputs/final-audit-20261220/SafeVision-AI-V4-FINAL.zip)',
                        '[Dossier final local](.)')
    packaged_readme.write_text(text, encoding='utf-8')
    (PACKAGE / 'LIRE_MOI_FINAL.md').write_text(
        '# Livraison locale SafeVision AI V4\n\n'
        'Consulter README.md, puis docs/FINAL_AUDIT_CONCLUSION.md pour le bilan. '
        'Le dossier contient le code et les quatre modèles, avec best.pt historique conservé. '
        'Les résultats des 28 photos reposent sur une référence IA provisoire. '
        'La clôture comporte deux passes assistées par IA, sans revue humaine indépendante. '
        'Le test physique personnel de la webcam reste à effectuer. '
        'Les résultats révisés sont dans outputs/final-ai-validation-20261222.\n\n'
        'Sur un ordinateur neuf, installer Python 3.11, puis lancer scripts/setup.ps1 et run.ps1. '
        'L’environnement .venv et les grandes archives brutes restent dans le workspace original sur D:. '
        'Les audits et tests historiques peuvent utiliser des fixtures supplémentaires du workspace original. '
        'Les notebooks sont des archives de travaux réalisés. '
        'Les sources et conditions de licence sont décrites dans docs/FINAL_SOURCES_AND_LICENSES.md.\n',
        encoding='utf-8')
    if (closure / 'delivery-content-check.json').is_file():
        shutil.copy2(closure / 'delivery-content-check.json', PACKAGE / 'VERIFICATION_LIVRAISON.json')
    records = [{'file': path.relative_to(PACKAGE).as_posix(), 'bytes': path.stat().st_size, 'sha256': digest(path)}
               for path in sorted(PACKAGE.rglob('*')) if path.is_file() and path.name!='MANIFEST_SHA256.json']
    save(PACKAGE / 'MANIFEST_SHA256.json', {'files': records, 'delivery': 'local university V4 final',
          'scope': 'runtime source, four checkpoints plus legacy best.pt, sanitized notebooks, documented evidence',
          'dataset_and_camera_validation': 'two-pass AI-assisted provisional reference, no independent human review, personal physical webcam pending',
          'historical_regression_fixtures': 'Full original workspace contains additional historical test fixtures.',
          'large_training_dataset_and_raw_video_archives': 'preserved at original D: paths, indexed in reports'})
    if stage_only:
        print('Final folder staged for actual packaged application checks', flush=True)
        return
    archive_path = OUT / 'SafeVision-AI-V4-FINAL.zip'
    with zipfile.ZipFile(archive_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for path in sorted(PACKAGE.rglob('*')):
            if path.is_file():
                archive.write(path, path.relative_to(OUT))
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        for item in records:
            content = archive.read(PACKAGE.name+'/'+item['file'])
            import hashlib
            assert hashlib.sha256(content).hexdigest()==item['sha256']
    save(OUT / 'delivery-receipt.json', {'folder': str(PACKAGE), 'archive': str(archive_path),
         'files': len(records), 'archive_bytes': archive_path.stat().st_size,
         'archive_sha256': digest(archive_path), 'crc_and_every_payload_sha256_verified': True,
         'weights_copied_byte_identically': True, 'training_performed': False})
    print('Final local folder and archive verified', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('docs','package'))
    parser.add_argument('--stage-only', action='store_true', help='Prepare the final folder before its real application checks')
    args = parser.parse_args()
    if args.phase=='docs':
        documents()
    else:
        package(args.stage_only)
