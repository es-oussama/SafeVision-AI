"""Package the DRAFT dataset and an inert, integrity-bound Colab notebook.

No installation, extraction in Colab, GPU access, inference, training or upload.
The manifest excludes itself/the notebook to avoid a circular self-hash; all
other delivered files are bound by the manifest SHA embedded in the notebook.
"""
from __future__ import annotations
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path,PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import zipfile

from prepare_v30_intake import BASE,ROOT,dump
from review_v30_sources import read
from stage_v4_dataset import file_sha256

NB_REL='colab/SafeVision_V4_YOLOv8s_640_DRAFT.ipynb'
MANIFEST='DELIVERY_FILES_SHA256.json'

def notebook(manifest_sha):
    seed_sha=read(BASE/'preflight.json')['weights_sha256']['models\\best_v3.pt']
    cells=[]
    def md(text):cells.append({'cell_type':'markdown','metadata':{},'source':text.splitlines(keepends=True)})
    def code(text):cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':text.splitlines(keepends=True)})
    md('''# SafeVision V4 — préparation YOLOv8s à 640 px

**Brouillon du 14 décembre 2026. Aucun entraînement n’a été exécuté.**

983 candidats (791 Train, 192 Validation) et 25 photos réelles réservées au test, encore sans annotations complètes. Les sources et signatures humaines restent à vérifier. Lancer « Tout exécuter » avec les paramètres ci-dessous ne lance aucune installation, extraction, inférence ou formation. Les états de validation ne sont jamais modifiés par ce notebook.

Après les vraies revues, compiler un nouveau lot avec `colab/compile_verified_labels.py`, recalculer le paquet et son manifeste, puis utiliser le notebook associé à cette version revue. Ne pas contourner le reçu strict du brouillon. La réserve de test ne doit pas servir au réglage des hyperparamètres.
''')
    code('''from pathlib import Path
import hashlib, json, subprocess, sys, zipfile, stat
from pathlib import PurePosixPath

RUN_INSTALL = False
RUN_EXTRACT = False
RUN_VERIFY = False
RUN_TRAIN = False
RUN_BENCHMARK = False

ARCHIVE = Path('/content/v4-colab-preparation-983-DRAFT-20261214.zip')
DATA_ROOT = Path('/content/safevision_v4_20261214')
ULTRALYTICS_VERSION = '8.4.219'
EXPECTED_MANIFEST_SHA256 = '''+repr(manifest_sha)+'''
EXPECTED_SEED_SHA256 = '''+repr(seed_sha)+'''

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024*1024), b''):
            digest.update(part)
    return digest.hexdigest()

print('Actions désactivées par défaut ; jeu de données non validé pour entraînement.')
''')
    code('''if RUN_INSTALL:
    # Exécution uniquement dans le runtime Colab GPU, après décision explicite.
    subprocess.run([sys.executable, '-m', 'pip', 'install',
                    f'ultralytics=={ULTRALYTICS_VERSION}', 'PyYAML'], check=True)
else:
    print('Installation ignorée.')
''')
    md('''## Intégrité et extraction

L’archive et son SHA global sont fournis séparément dans `bundles/archive-verification.json`. Le manifeste ci-dessous lie les octets des données, labels et outils au notebook. Les chemins absolus, remontées de dossier, symlinks, collisions de noms et fichiers supplémentaires ne sont pas acceptés. Les poids de départ sont une copie de V3, jamais le fichier original du projet.
''')
    code('''if RUN_EXTRACT:
    if DATA_ROOT.exists():
        raise RuntimeError('Utiliser un dossier neuf ; aucune extraction sur un original existant.')
    with zipfile.ZipFile(ARCHIVE) as bundle:
        manifest_bytes = bundle.read('DELIVERY_FILES_SHA256.json')
        if hashlib.sha256(manifest_bytes).hexdigest() != EXPECTED_MANIFEST_SHA256:
            raise RuntimeError('Manifeste différent de la version liée à ce notebook.')
        manifest = json.loads(manifest_bytes)
        allowed = set(manifest['files']) | {'DELIVERY_FILES_SHA256.json',
                    'colab/SafeVision_V4_YOLOv8s_640_DRAFT.ipynb'}
        members = bundle.infolist()
        seen = set()
        for entry in members:
            path = PurePosixPath(entry.filename)
            key = entry.filename.casefold()
            if (path.is_absolute() or '..' in path.parts or ':' in entry.filename
                or '\\\\' in entry.filename or key in seen
                or stat.S_ISLNK(entry.external_attr >> 16)
                or entry.filename not in allowed):
                raise RuntimeError('Membre ZIP non autorisé : '+entry.filename)
            seen.add(key)
        if {entry.filename for entry in members} != allowed:
            raise RuntimeError('Liste de fichiers ZIP incomplète ou supplémentaire.')
        for name, expected in manifest['files'].items():
            digest = hashlib.sha256()
            with bundle.open(name) as stream:
                for part in iter(lambda: stream.read(1024*1024), b''):
                    digest.update(part)
            if digest.hexdigest() != expected:
                raise RuntimeError('Fichier corrompu : '+name)
        DATA_ROOT.mkdir(parents=True, exist_ok=False)
        bundle.extractall(DATA_ROOT)
    print('Extraction et tous les hash contrôlés.')
else:
    print('Extraction ignorée.')
''')
    code('''def verify_extracted(root):
    manifest_path = root/'DELIVERY_FILES_SHA256.json'
    if sha(manifest_path) != EXPECTED_MANIFEST_SHA256:
        raise RuntimeError('Manifeste non conforme.')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    for name, expected in manifest['files'].items():
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or ':' in name:
            raise RuntimeError('Chemin non autorisé.')
        if sha(root/name) != expected:
            raise RuntimeError('Contenu changé après préparation : '+name)
    return manifest

def require_reviewed_release(root):
    # Ce contrôle s’exécute AVANT tout import Ultralytics/Torch.
    subprocess.run([sys.executable, str(root/'colab/validate_v4_quality_release.py'),
                    '--data-root', str(root/'candidate')], check=True)

if RUN_VERIFY:
    verify_extracted(DATA_ROOT)
    subprocess.run([sys.executable, str(DATA_ROOT/'colab/validate_v4_quality_release.py'),
                    '--data-root', str(DATA_ROOT/'candidate'), '--structural'], check=True)
else:
    print('Vérification du runtime ignorée. Le reçu fourni reste NOT_READY_FOR_TRAINING.')
''')
    md('''## Fine-tuning futur — point de départ, pas réglages optimaux prouvés

YOLOv8s, 640 px, initialisation best_v3.pt contrôlée par SHA, 80 epochs au maximum, arrêt anticipé sur Validation, seed 42. Augmentation modérée de Train uniquement. Ne pas faire passer les images de test dans le cache d’apprentissage ou dans un réglage de seuil. Les images natives sont conservées ; le redimensionnement de l’inférence est réalisé par Ultralytics.

Le brouillon livré est bloqué par le reçu strict. Le notebook ne fabrique ni annotations, ni signatures, ni approbation de sources. Une version revue doit disposer de vrais labels Test et d’un nouveau manifeste avant toute formation.
''')
    code('''if RUN_TRAIN:
    require_reviewed_release(DATA_ROOT)
    verify_extracted(DATA_ROOT)
    import yaml
    from ultralytics import YOLO

    candidate_root = (DATA_ROOT/'candidate').resolve()
    seed = DATA_ROOT/'colab-seed/best_v3.pt'
    if sha(seed) != EXPECTED_SEED_SHA256:
        raise RuntimeError('Les poids de départ ne sont plus la copie V3 attendue.')
    config = yaml.safe_load((candidate_root/'data.yaml').read_text(encoding='utf-8'))
    if 'test' not in config:
        raise RuntimeError('Référence Test humaine complète absente.')
    config['path'] = str(candidate_root)
    runtime_yaml = DATA_ROOT/'runtime-v4-reviewed.yaml'
    runtime_yaml.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    model = YOLO(str(seed))
    if list(model.names.values()) != ['Hardhat','Person','Safety Vest']:
        raise RuntimeError('Noms des trois classes incompatibles.')
    if model.model.yaml.get('scale') not in [None, 's']:
        raise RuntimeError('Architecture YOLOv8s attendue ; ne pas remplacer silencieusement par n/m/l.')
    run_dir = Path('/content/safevision_v4_runs')
    name = 'V4_yolov8s_640_reviewed'
    if (run_dir/name).exists():
        raise RuntimeError('Dossier de résultat existant ; choisir un nouveau nom sans écrasement.')
    model.train(data=str(runtime_yaml), imgsz=640, epochs=80, batch=16, device=0,
                workers=2, seed=42, deterministic=True, patience=20, resume=False,
                project=str(run_dir), name=name, exist_ok=False, cache=False,
                lr0=0.001, mosaic=0.3, close_mosaic=10, mixup=0.0, copy_paste=0.0,
                degrees=0.0, shear=0.0, perspective=0.0,
                fliplr=0.5, hsv_h=0.015, hsv_s=0.5, hsv_v=0.3, plots=True)
else:
    print('Entraînement ignoré. Aucun modèle V4 créé.')
''')
    md('''## Évaluation future des quatre modèles

Une fois les références Test réellement vérifiées et figées, utiliser le même test pour V1 (416), V2 (640), V3 (640), V4 (640). Le rapport doit préciser résolution, confidence, NMS, IoU de correspondance et appareil utilisé. Les métriques de validation Ultralytics ne sont pas une preuve de conformité par travailleur ni une mesure d’association d’équipements.

Les poids V1/V2 et le futur V4 doivent être fournis dans le runtime pour cette étape. Il n’existe encore aucun poids V4 dans le projet. Aucune précision, aucun Recall, aucun F1 ou mAP V4 n’est annoncé par ce notebook.
''')
    code('''if RUN_BENCHMARK:
    require_reviewed_release(DATA_ROOT)
    verify_extracted(DATA_ROOT)
    from ultralytics import YOLO
    import yaml
    candidate_root = (DATA_ROOT/'candidate').resolve()
    config = yaml.safe_load((candidate_root/'data.yaml').read_text(encoding='utf-8'))
    if 'test' not in config:
        raise RuntimeError('Test humain non publié.')
    config['path'] = str(candidate_root)
    evaluation_yaml = DATA_ROOT/'runtime-test-reviewed.yaml'
    evaluation_yaml.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    versions = [('V1',416,Path('/content/evaluation-weights/best_v1.pt')),
                ('V2',640,Path('/content/evaluation-weights/best_v2.pt')),
                ('V3',640,DATA_ROOT/'colab-seed/best_v3.pt'),
                ('V4',640,Path('/content/safevision_v4_runs/V4_yolov8s_640_reviewed/weights/best.pt'))]
    if not all(weights.is_file() for _,_,weights in versions):
        raise RuntimeError('Les quatre poids doivent exister avant toute comparaison.')
    for version,resolution,weights in versions:
        metrics = YOLO(str(weights)).val(data=str(evaluation_yaml), split='test',
                    imgsz=resolution, conf=0.25, iou=0.45, device=0, plots=True,
                    project='/content/safevision_test_comparison',name=version)
        print(version, metrics.results_dict)
else:
    print('Évaluation ignorée ; aucune métrique inventée.')
''')
    for i,c in enumerate(cells,1):c['id']=f'safevision-v4-{i:02d}'
    return {'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3'},
             'language_info':{'name':'python'},'colab':{'name':'SafeVision_V4_YOLOv8s_640_DRAFT.ipynb'}},'cells':cells}

def files():
    names=[]
    folders=['candidate','candidate-annotation-pack','v30-annotation-pack','v30-review','test-annotation-pack',
        'independent-test','review','comparison','leakage','statistics','plots','verification','audit/v30-rebased','colab','colab-seed']
    for folder in folders:
        for p in (BASE/folder).rglob('*'):
            if not p.is_file() or '__pycache__' in p.parts or p.suffix=='.pyc' or '.partial.' in p.name:continue
            rel=p.relative_to(BASE).as_posix()
            if rel==NB_REL:continue
            names.append(rel)
    for name in ['index.html','QUALITY_REPORT_FR.md','REVIEW_GUIDE_FR.md','ATTRIBUTION_AND_PROVENANCE.md',
                 'source-summary.json','preflight.json','candidate-summary.json','quality-summary.json']:
        assert (BASE/name).is_file();names.append(name)
    return sorted(set(names))

def verify_notebook(nb):
    codes=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
    for i,source in enumerate(codes):compile(source,f'notebook-cell-{i}','exec')
    namespace={'__name__':'__notebook_guard_check__'}
    for source in codes:exec(compile(source,'draft-notebook','exec'),namespace)
    assert all(namespace[k] is False for k in ['RUN_INSTALL','RUN_EXTRACT','RUN_VERIFY','RUN_TRAIN','RUN_BENCHMARK'])
    assert 'torch' not in sys.modules and 'ultralytics' not in sys.modules
    blocked={}
    for flag,needle in [('RUN_TRAIN','if RUN_TRAIN:'),('RUN_BENCHMARK','if RUN_BENCHMARK:')]:
        env=dict(namespace);env['DATA_ROOT']=BASE;env[flag]=True
        source=next(c for c in codes if c.startswith(needle))
        try:exec(compile(source,'forced-guard-check','exec'),env)
        except subprocess.CalledProcessError as error:
            assert error.returncode==2;blocked[flag]=True
        else:raise AssertionError('Unreviewed draft reached a model action: '+flag)
    assert 'torch' not in sys.modules and 'ultralytics' not in sys.modules
    return {'code_cells_compiled':len(codes),'all_actions_default_false':True,
            'run_all_draft_performed_no_install_extract_inference_or_training':True,
            'forced_training_refused_before_ml_import':blocked['RUN_TRAIN'],
            'forced_benchmark_refused_before_ml_import':blocked['RUN_BENCHMARK']}

def main():
    seed=BASE/'colab-seed/best_v3.pt';seed.parent.mkdir(exist_ok=True)
    if not seed.exists():shutil.copy2(ROOT/'models/best_v3.pt',seed)
    assert file_sha256(seed)==read(BASE/'preflight.json')['weights_sha256']['models\\best_v3.pt']
    compiler=BASE/'colab/compile_verified_labels.py'
    target=ROOT/'datasets/v4_reviewed_guard_test_must_not_exist'
    assert not target.exists()
    test=subprocess.run([sys.executable,'-X','utf8',str(compiler),'--candidate-json',str(BASE/'candidate-annotation-pack/annotations-ai-draft.json'),
       '--test-json',str(BASE/'test-annotation-pack/annotations-ai-draft.json'),'--source-review-json',str(BASE/'review/source-review-template.json'),
       '--output',str(target)],text=True,encoding='utf-8',capture_output=True)
    assert test.returncode==2 and not target.exists(),test.stdout+test.stderr
    dump(BASE/'verification/review-compiler-refusal.json',{'draft_exports_rejected':True,'new_directory_created':False,
        'human_signatures_generated':0,'training_performed':False,'response':json.loads(test.stdout)})
    # Notebook tests are outside the data manifest: force-guard output changes
    # no dataset bytes, signatures, flags, weights, or model artifacts.
    names=files();file_hashes={n:file_sha256(BASE/n) for n in names}
    dump(BASE/MANIFEST,{'status':'DRAFT_NOT_READY_FOR_TRAINING','files':file_hashes,
        'excluded_from_manifest':['DELIVERY_FILES_SHA256.json',NB_REL,'bundles/'],
        'original_archives_preserved_on_D_not_duplicated_in_colab_bundle':True,
        'human_signatures_created':0,'training_performed':False})
    nb=notebook(file_sha256(BASE/MANIFEST));dump(BASE/NB_REL,nb)
    guard=verify_notebook(nb)
    folder=BASE/'bundles';folder.mkdir(exist_ok=True)
    bundle=folder/'v4-colab-preparation-983-DRAFT-20261214.zip'
    if bundle.exists():raise FileExistsError('Refuse replacing an existing published bundle: '+str(bundle))
    included=names+[MANIFEST,NB_REL]
    assert len({n.casefold() for n in included})==len(included)
    with zipfile.ZipFile(bundle,'x',allowZip64=True) as z:
        for n in included:
            p=BASE/n;compression=zipfile.ZIP_STORED if p.suffix.lower() in ['.jpg','.jpeg','.png','.pt'] else zipfile.ZIP_DEFLATED
            z.write(p,n,compress_type=compression,compresslevel=5)
    print('Bundle written; checking CRC and every member hash...',flush=True)
    with zipfile.ZipFile(bundle) as z:
        assert z.testzip() is None
        assert set(z.namelist())==set(included)
        for member in z.infolist():
            p=PurePosixPath(member.filename)
            assert not p.is_absolute() and '..' not in p.parts and ':' not in member.filename and '\\' not in member.filename
            assert not stat.S_ISLNK(member.external_attr>>16)
            expected=file_sha256(BASE/member.filename)
            h=hashlib.sha256()
            with z.open(member) as f:
                for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
            assert h.hexdigest()==expected,member.filename
    # Repeat only the small freeze after packaging; no broad ML test is needed.
    before=read(BASE/'preflight.json')
    assert all(file_sha256(ROOT/p)==h for key in ['application_sha256','weights_sha256'] for p,h in before[key].items())
    result={'file':str(bundle),'bytes':bundle.stat().st_size,'sha256':file_sha256(bundle),'crc_ok':True,
        'members':len(included),'every_member_matches_local_sha256':True,'unsafe_or_duplicate_members':0,
        'candidate_images':983,'train_images':791,'val_images':192,'independent_test_reserved_images':25,
        'test_annotations_complete':False,'extra_v30_review_images_not_active_training':717,
        'notebook':NB_REL,'notebook_guards':guard,'review_compiler_rejects_draft_without_writes':True,
        'frozen_application_and_existing_weights_unchanged':True,'training_ready':False,
        'training_performed':False,'model_inference_performed':False,'human_signatures_created':0,
        'completed_at_utc':datetime.now(timezone.utc).isoformat()}
    dump(folder/'archive-verification.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
