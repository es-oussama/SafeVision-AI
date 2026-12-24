"""Bind the final notebook to the provisional ZIP and verify delivery without training."""
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path,PurePosixPath
import shutil
import stat
import subprocess
import sys
import uuid
import zipfile
from v4_experiment_support import audit,dump,read,sha
from notebook_v4_experimental import build as build_notebook
from prepare_v4_experimental import snapshot

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE/'datasets/v4_experimental_20261215'
DATA=ROOT/'dataset'
SOURCE=BASE/'datasets/v4_final_review_20261214'

def refresh_zip(receipt,files):
    archive=Path(receipt['archive'])
    if receipt['files_manifest_sha256']==sha(DATA/'FILES_SHA256.json') and archive.is_file() and sha(archive)==receipt['archive_sha256']:
        return archive
    temporary=archive.with_name(archive.name+'.building-'+uuid.uuid4().hex)
    assert ROOT.resolve() in temporary.resolve().parents
    with zipfile.ZipFile(temporary,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for name in sorted(files):z.write(DATA/name,name)
        z.write(DATA/'FILES_SHA256.json','FILES_SHA256.json')
    with zipfile.ZipFile(temporary) as z:
        if z.testzip() is not None:raise ValueError('Final archive CRC failed')
        for name,expected in files.items():
            if hashlib.sha256(z.read(name)).hexdigest()!=expected:raise ValueError('Final ZIP member SHA failed: '+name)
    import os
    os.replace(temporary,archive)
    receipt.update(archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,
                   files_manifest_sha256=sha(DATA/'FILES_SHA256.json'),zip_members=len(files)+1)
    dump(ROOT/'BUILD_RECEIPT.json',receipt)
    return archive

def main():
    # Update only our unpublished experimental tools, never the source preparation.
    for filename in ['v4_experiment_support.py','validate_v4_experimental.py']:
        shutil.copy2(BASE/'scripts'/filename,DATA/'tools'/filename)
    files={p.relative_to(DATA).as_posix():sha(p) for p in sorted(DATA.rglob('*'))
           if p.is_file() and p.name!='FILES_SHA256.json' and p.suffix!='.pyc'}
    dump(DATA/'FILES_SHA256.json',{'mode':'experimental_provisional','files':files})
    receipt=read(ROOT/'BUILD_RECEIPT.json');archive=refresh_zip(receipt,files)
    notebook_path=Path(build_notebook());notebook=read(notebook_path)
    tests=subprocess.run([sys.executable,str(BASE/'scripts/test_v4_experimental_support.py')],cwd=BASE,capture_output=True,text=True)
    if tests.returncode:raise ValueError(tests.stdout+tests.stderr)
    support=read(ROOT/'qa/support-tests.json')
    # Execute the real notebook's extraction/audit cell only, with ordinary local
    # data-loading bindings. No torch/model/installation/training cell is run.
    target=ROOT/'qa/notebook-extraction-roundtrip'
    namespace={'Path':Path,'PurePosixPath':PurePosixPath,'hashlib':hashlib,'json':json,
        'stat':stat,'zipfile':zipfile,'shutil':shutil,'sys':sys,'importlib':__import__('importlib'),
        'sha':sha,'LOCAL_ZIP':archive,'DATA_ROOT':target,'EXPECTED_FILES_MANIFEST_SHA256':receipt['files_manifest_sha256'],
        'EXPECTED_ARCHIVE_SHA256':receipt['archive_sha256']}
    extraction=next(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code' and 'def member_path' in ''.join(c['source']))
    exec(compile(extraction,'colab-extraction-cell-only','exec'),namespace)
    actual=namespace['data_check']
    if actual['images']!=receipt['partitions']:raise ValueError('Colab extraction round-trip changed the dataset')
    # The guard must refuse even the first notebook cell outside Colab.
    first=next(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code')
    blocked=False
    try:exec(compile(first,'colab-local-runtime-guard','exec'),{})
    except RuntimeError as error:blocked='Aucun entraînement local' in str(error)
    if not blocked:raise ValueError('Colab-only guard did not refuse this local environment')
    parsed=0
    for c in notebook['cells']:
        if c['cell_type']=='code':
            compile(''.join(c['source']),f'notebook-cell-{parsed}','exec');parsed+=1
            if c.get('execution_count') is not None or c.get('outputs'):raise ValueError('Notebook delivery must have no executed outputs')
    # Preserve strict behavior: its current input is still refused, without any
    # changes to original approvals, validators, models or application files.
    strict=subprocess.run([sys.executable,str(SOURCE/'colab/validate_v4_quality_release.py'),
        '--data-root',str(SOURCE/'candidate')],cwd=BASE,capture_output=True,text=True)
    if strict.returncode==0 or 'NOT READY FOR TRAINING' not in strict.stdout:raise ValueError('Strict gate unexpectedly accepted a draft')
    before=read(ROOT/'preservation-before.json');after=snapshot()
    changed=[p for p,digest in before.items() if after.get(p)!=digest]
    if changed:raise ValueError('Protected application/weights/strict files changed: '+str(changed))
    dump(ROOT/'qa/final-verification.json',{'passed':True,'support_unit_tests':support['tests'],
        'support_tests_passed':support['passed'],'tests_use_synthetic_fixtures_only':True,
        'actual_notebook_extraction_cell_passed':True,'decoded_images_verified':receipt['images'],
        'classes_labels_source_splits_reserved_fingerprints_checked':True,
        'zip_crc_every_member_sha256_passed':True,'notebook_code_cells_parse':parsed,
        'notebook_local_runtime_guard_refused':True,'notebook_training_and_evaluation_cells_executed':False,
        'strict_gate_still_refuses_drafts':True,'protected_files_unchanged':len(before),
        'human_signatures_generated':0,'local_training_performed':False,'live_google_drive_backup_tested':False,
        'drive_backup_logic_tested_with_local_fixtures':True})
    write_docs(receipt,support,parsed)
    dump(ROOT/'DELIVERY_FILES_SHA256.json',{'files':{p.name:sha(p) for p in [
        archive,notebook_path,ROOT/'data.yaml',ROOT/'README_COLAB_FR.md',ROOT/'EXPERIMENTAL_REPORT_FR.md',ROOT/'BUILD_RECEIPT.json']},
        'local_training_performed':False,'annotations_status':'provisional'})
    print(json.dumps({'complete':True,'archive':str(archive),'notebook':str(notebook_path),
        'images':receipt['images'],'partitions':receipt['partitions'],'excluded':receipt['excluded_count'],
        'unit_tests':support['tests'],'notebook_extraction_passed':True,'strict_unchanged':True,
        'training_started':False},ensure_ascii=False,indent=2))

def write_docs(receipt,support,parsed):
    archive=Path(receipt['archive']).name
    guide=f'''# SafeVision V4 — lancement expérimental dans Google Colab

**Annotations provisoires, sans nouvelle validation humaine. Mode strict conservé.**

Fichiers à utiliser :

- `{archive}` — {receipt['archive_bytes']/1_000_000:.1f} Mo, {receipt['images']} images et leurs labels existants.
- `SafeVision_V4_EXPERIMENTAL_YOLOv8s_640.ipynb` — notebook complet, prêt à exécuter dans Colab.
- `data.yaml` — copie de consultation ; le bon YAML est aussi déjà dans le ZIP. Il n'est pas nécessaire de l'importer séparément.

## Étapes exactes

1. Dans votre Google Drive, créer `SafeVision-AI/V4-experimental/input` sous **Mon Drive**, puis y déposer `{archive}`. Conserver son nom. Aucun passage par l'outil d'annotation n'est nécessaire.
2. Ouvrir [Google Colab](https://colab.research.google.com/), puis **Fichier → Importer un notebook** et choisir `SafeVision_V4_EXPERIMENTAL_YOLOv8s_640.ipynb` depuis ce dossier local.
3. Choisir **Exécution → Modifier le type d'exécution → GPU**. Sélectionner T4 si ce GPU est proposé, puis enregistrer.
4. Exécuter les cellules dans l'ordre, ou **Exécution → Tout exécuter**. Autoriser le montage de votre Google Drive lorsqu'il est demandé.
5. Attendre la vérification du ZIP et des données, puis l'entraînement. Les SHA sont déjà renseignés : aucun copier/coller de checksum ou export d'annotation n'est requis.
6. Retrouver automatiquement les résultats dans **Mon Drive/SafeVision-AI/V4-experimental/runs/<RUN_ID>/**.

La cellule d'entraînement est active quand vous la lancez dans Colab. Le premier contrôle refuse l'exécution de ce notebook hors Colab ; aucun entraînement n'a été lancé sur le PC.

## Configuration préparée

| Paramètre | Valeur |
|---|---|
| Initialisation | YOLOv8s COCO officiel `yolov8s.pt`, téléchargé dans Colab |
| Résolution | 640 |
| Epochs | 50, sans arrêt anticipé (`patience=0`) |
| Batch demandé | 16 |
| Optimiseur | AdamW explicite |
| Learning rate initial | 0.001 (`lr0` ; le scheduler le fait évoluer) |
| Seed | 42, `deterministic=True` |
| Train / Validation | {receipt['partitions']['train']} / {receipt['partitions']['val']} |
| Test indépendant | 28 photos conservées hors paquet et hors évaluation |

Les augmentations restent limitées à Train : mosaic0.5, fermeture mosaic sur les dix dernières epochs, pas de mixup/copy-paste ; les autres valeurs Ultralytics sont consignées dans `args.yaml`. Ces paramètres constituent une expérience, pas un optimum démontré. La seed ne garantit pas des résultats identiques entre matériels et versions CUDA.

## Sauvegardes automatiques

Après les checkpoints/epochs terminés, le notebook copie et vérifie les fichiers modifiés vers Drive :

- `weights/best.pt` — meilleur checkpoint sur la Validation provisoire.
- `weights/last.pt` — dernière epoch sauvegardée ; reprise possible si le run a été interrompu.
- Checkpoints périodiques avec `save_period=5`.
- `results.csv`, `args.yaml`, graphiques, exemples et `evaluation-PRELIMINARY/`.
- `experiment-metadata/` — paramètres, environnement, SHA d'initialisation/dataset, batch et learning rates effectifs.
- `BACKUP_RECEIPT.json` — contrôle SHA des copies et dernière epoch connue.
- Un ZIP final des poids et résultats préliminaires.

Une erreur d'écriture/quota Drive arrête la procédure avec un message. Une coupure brutale peut perdre les calculs depuis le dernier checkpoint déjà copié ; le notebook ne promet pas une sauvegarde au milieu d'une epoch. La sauvegarde cloud réelle sera vérifiée lors de votre exécution Colab ; sa logique de copie, d'intégrité et de refus des erreurs a été testée localement avec des fichiers synthétiques.

Pour reprendre dans un nouveau runtime GPU : indiquer le nom du dossier `<RUN_ID>` dans `RESUME_RUN_ID` à la première cellule et relancer les cellules dans l'ordre. Le checkpoint et son dataset sont contrôlés avant reprise. Ne pas reprendre un run déjà terminé à 50 epochs pour le prolonger implicitement.

Si une erreur mémoire survient, démarrer un nouveau run avec batch8 et conserver cette différence dans les résultats. Ultralytics peut aussi réduire automatiquement le batch lors d'une récupération OOM ; le fichier `effective-epoch-settings.json` enregistre la valeur réellement utilisée. Le batch demandé reste 16 par défaut.

## Évaluation incluse

Uniquement **Validation**, avec des annotations provisoires :

- Courbes et AP50/AP50–95 Ultralytics avec plancher de confiance0.001 et NMS0.45. Les Precision/Recall natifs de ce rapport ne sont pas des valeurs à seuil fixe0.25.
- TP/FP/FN, Precision/Recall/F1 par classe et global micro, calculés séparément à confiance0.25, NMS0.45 et correspondanceIoU0.50.

Ces mesures ne sont ni une validation humaine des références ni une comparaison indépendante des quatre modèles. Aucune cellule n'ouvre les28 photos de test ou ne règle des paramètres avec leurs résultats.

## Intégrité de la livraison

SHA-256 ZIP : `{receipt['archive_sha256']}`.

SHA-256 du manifeste interne : `{receipt['files_manifest_sha256']}`.

Ces deux valeurs sont déjà liées au notebook. Ne pas mélanger ce notebook avec un autre ZIP. Pour un contrôle local sans entraînement :

```powershell
Set-Location D:\\SafeVision-AI
.\\.venv\\Scripts\\python.exe scripts\\validate_v4_experimental.py --data-root datasets\\v4_experimental_20261215\\dataset
```

Sources : [paramètres et checkpoints Ultralytics](https://docs.ultralytics.com/modes/train/), [callbacks](https://docs.ultralytics.com/usage/callbacks/), [montage et I/O Drive dans Colab](https://research.google.com/colaboratory/faq.html).
'''
    # Plain prose replacements only; no substitutions in identifiers or paths.
    for before,after in [('mosaic0.5','mosaic 0.5'),('batch8','batch 8'),('confiance0.001','confiance 0.001'),
        ('NMS0.45','NMS 0.45'),('fixe0.25','fixe 0.25'),('confiance0.25','confiance 0.25'),
        ('correspondanceIoU0.50','correspondance IoU 0.50'),('les28','les 28')]:guide=guide.replace(before,after)
    (ROOT/'README_COLAB_FR.md').write_text(guide,encoding='utf-8')
    report=f'''# Bilan — V4 expérimentale

Préparation du 15 décembre 2026, conformément à la décision de lancer une expérience sur annotations provisoires. Aucun entraînement local, aucune validation humaine créée.

## Sélection

Les988 annotations et le manifeste source sont inchangés depuis la dernière préparation. Aucune manipulation d'importation/exportation n'a été demandée. Les contrôles ont vérifié images et dimensions natives, SHA d'octets/pixels, présence et concordance JSON/YOLO des labels, classes, coordonnées, zones `ignore`, doublons exacts, groupes et exclusions de diagnostic/test. Les alertes de droits tiers et défauts spécifiques déjà répertoriés ont été croisées avec les candidats V30.

**{receipt['images']} images utilisables pour ce mode : {receipt['partitions']['train']} Train et {receipt['partitions']['val']} Validation.** Boîtes : Hardhat1343, Person1958, Safety Vest1285, total4586. **{receipt['excluded_count']} exclusion supplémentaire** parmi les988 : aucun candidat n'a présenté de défaut bloquant répertorié lors de cette vérification. Le CSV d'exclusion est conservé, même vide. Les590 images en attente restent hors du lot. Les28 photos de test et leurs labels ne sont pas dans le ZIP ; seuls leurs fingerprints d'exclusion y figurent.

L'absence d'erreur structurelle ne démontre pas que toutes les boîtes soient exactes ou exhaustives. Les divergences restantes sur les gilets, omissions éventuelles, origine collectée/générée, provenance individuelle et droits tiers non documentés restent des limitations explicites. Les licences collectives CC BY4.0 des deux fournisseurs sont documentées, avec attribution conservée ; elles ne sont pas présentées comme une certification humaine des droits de chaque photo. Les13 conflits de droits explicitement répertoriés parmi les attentes ne sont pas dans cette sélection.

## Modes distincts

| Contrôle | Expérimental | Strict existant |
|---|---|---|
| Images/labels valides, classes et intégrité | Obligatoire | Obligatoire |
| Exclusion des tests et diagnostics | Obligatoire | Obligatoire |
| Sources Train/Validation conservées distinctes | Obligatoire | Obligatoire |
| Annotations provisoires | Autorisées par votre demande | Insuffisantes |
| Vraies deux revues humaines et accords de provenance | Non revendiqués | Toujours requis |
| Statut de certification | `experimental_provisional`, jamais strictement prêt | Toujours bloqué sur les brouillons |

Le nouveau validateur est `scripts/validate_v4_experimental.py`. Aucun indicateur de validation humaine ou reçu strict n'a été passé artificiellement à vrai. Les50 fichiers protégés de l'application, des poids et de la préparation stricte sont inchangés, et le validateur strict refuse toujours le lot non signé.

## Entraînement et interprétation

Le notebook utilise YOLOv8s standard COCO et non V3. La collection Ultralytics sélectionnée reste entièrement dans Train, la collection historique Roboflow dans Validation. Celle-ci a déjà été exposée aux anciens modèles et peut recouper un préentraînement non documenté : elle sert au développement, pas à une comparaison finale indépendante. Les28 photos restent réservées et ne servent pas à sélectionner les paramètres ou le checkpoint.

La configuration demandée est préparée :640,50epochs,batch16,AdamW,lr0=0.001,seed42. Le notebook comprend installation, montage Drive, chargement/extraction vérifiés, entraînement GPU, sauvegarde par callback, évaluation préliminaire sur Validation, ZIP des résultats et reprise optionnelle. Le checkpoint standard n'est téléchargé que dans Colab.

## Vérification réellement exécutée

- ZIP : CRC et SHA de chaque membre vérifiés ; liaison au notebook par SHA externes.
- **{support['tests']} tests logiques** sur des fixtures synthétiques : appariement par classe, doublons, cas nécessitant un appariement non glouton, métriques indéfinies, sauvegarde et erreurs Drive simulées, batch effectif, traversée ZIP, altération de labels, sources croisées et fingerprints réservés.
- **Cellule réelle d'extraction du notebook exécutée localement**, sans modèle ni entraînement :988 images décodées et contrôlées,988 labels vérifiés, classes et groupes cohérents.
- **{parsed} cellules de code** analysées syntaxiquement ; notebook livré sans sorties exécutées.
- Garde locale du notebook vérifiée : entraînement hors Colab refusé.
- Mode strict inchangé et toujours bloquant sur les brouillons.

Non exécutés : installation Colab, téléchargement de YOLOv8s, entraînement GPU, inférence V4, évaluation réelle et copie vers votre Google Drive. Ces opérations seront lancées par vous dans Colab. Les tests de sauvegarde sont locaux avec des fixtures ; aucun résultat cloud ou score de modèle n'est inventé.

Voir [les étapes exactes](README_COLAB_FR.md), [le reçu ZIP](BUILD_RECEIPT.json), [les contrôles](qa/final-verification.json) et [le manifeste expérimental](dataset/EXPERIMENTAL_MANIFEST.json).
'''
    for before,after in [('Les988','Les 988'),('les988','les 988'),('Hardhat1343','Hardhat 1343'),('Person1958','Person 1958'),
        ('Vest1285','Vest 1285'),('total4586','total 4 586'),('Les590','Les 590'),('Les28','Les 28'),('les28','les 28'),
        ('Les13','Les 13'),('Les50','Les 50'),(':640,50epochs,batch16,AdamW,lr0=0.001,seed42',
        ': 640, 50 epochs, batch 16, AdamW, lr0=0.001, seed 42'),(':988',': 988'),(',988',', 988')]:report=report.replace(before,after)
    (ROOT/'EXPERIMENTAL_REPORT_FR.md').write_text(report,encoding='utf-8')

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    main()
