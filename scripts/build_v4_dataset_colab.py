"""Bind the existing guarded Colab workflow to the prepared candidate.

Generates and checks code with all switches off. No installation, network call,
Drive mount, Torch import, model initialization or training occurs here.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
import types

from stage_v4_dataset import BASE,ROOT,parse_data_yaml,dump


def cell(kind,source,ident):
 d={'cell_type':kind,'metadata':{},'id':ident,'source':source.splitlines(True)}
 if kind=='code':d.update(execution_count=None,outputs=[])
 return d


def main():
 bundle=json.loads((BASE/'bundle-manifest.json').read_text())
 source=ROOT/'notebooks/SafeVision_V4_Preparation_Colab.ipynb'
 nb=json.loads(source.read_text(encoding='utf-8'))
 cells=copy.deepcopy(nb['cells'])
 introduction='''# SafeVision V4 — dataset préparé, YOLOv8s à 640 pixels

**Candidat non approuvé. Notebook non exécuté sur Colab. Aucun entraînement lancé.**
999 images candidates : train 707, validation 146, réserve test 146 ; 5 816 boîtes.
2 799 images historiques conservées hors des partitions ; quatre photos ciblées
restent dans l'intake à annoter. Le test indépendant n'est pas encore certifié.

Les classes sont Hardhat 0, Person 1, Safety Vest 2. Les labels du fournisseur ont
été remappés, mais sa classe vest inclut aussi des tee-shirts et vestes : revue
humaine requise. Les 30 diagnostics et leurs trois vidéos sources sont interdits
dans toute partition, y compris après découpe ou augmentation.

Tous les interrupteurs de calcul sont faux. « Tout exécuter » ne lance pas
d'installation, d'extraction, de chargement de poids ou d'entraînement. Le reçu
not_ready empêche l'entraînement même si ALLOW_TRAINING est activé seul. Ne pas
inventer de signatures ou cocher les contrôles sans réaliser les vérifications.

Le rapport et le catalogue des sources sont livrés dans datasets/v4_20261213.
L'archive liée ci-dessous contient un brouillon de dataset, pas une validation.
'''
 cells[0]=cell('markdown',introduction,'v4-dataset-intro')
 for c in cells:
  text=''.join(c['source'])
  if c['cell_type']=='code' and 'PREPARE_RUNTIME = False' in text:
   text=text.replace('PREPARE_RUNTIME = False','PREPARE_RUNTIME = False\nEXTRACT_DATA = False')
   text=text.replace("Path('/content/safevision-v4-dataset')","Path('/content/safevision-v4-candidate')")
   text=text.replace("Path('/content/release-checklist.json')","RELEASE / 'release-checklist.json'")
   text=text.replace("Path('/content/split-manifest.csv')","RELEASE / 'split-manifest.csv'")
   text=text.replace("Path('/content/dataset-audit.json')","RELEASE / 'dataset-audit.json'")
   text += "\nBUNDLE = Path('/content/drive/MyDrive/SafeVision/V4-data/v4-candidate-20261213.zip')\n"
   text += f"EXPECTED_BUNDLE_SHA256 = {bundle['sha256']!r}\n"
  if c['cell_type']=='code' and 'if CHECK_RELEASE:' in text:
   text=text.replace("'diagnostic_30_excluded_from_training', 'audit_has_no_unresolved_blocking_issues']",
     "'diagnostic_30_excluded_from_training', 'audit_has_no_unresolved_blocking_issues',\n            'diagnostic_source_provenance_exclusion_verified', 'vest_semantics_review_complete', 'test_real_only_verified']")
   text=text.replace("assert Path(config['path']).resolve() == RELEASE.resolve()",
      "assert not config.get('path') or Path(config['path']).resolve() == RELEASE.resolve()")
   text=text.replace("assert file_sha(AUDIT) == receipt['audit_report_sha256']",
      "assert file_sha(AUDIT) == receipt['audit_report_sha256']\n    EXCLUSIONS = RELEASE / 'diagnostic-exclusions.json'\n    assert file_sha(EXCLUSIONS) == receipt['diagnostic_exclusion_registry_sha256']\n    excluded = json.loads(EXCLUSIONS.read_text(encoding='utf-8'))\n    forbidden_file_sha = {x['file_sha256'] for x in excluded['images']}\n    forbidden_pixel_sha = {x['pixel_sha256_audit'] for x in excluded['images']}\n    forbidden_clip_sha = set(excluded['source_clips'])")
   text=text.replace('for p in [CHECKLIST,SPLITS,AUDIT,data_yaml]',
                     'for p in [CHECKLIST,SPLITS,AUDIT,data_yaml,EXCLUSIONS]')
   text=text.replace("assert r['reviewer'].strip() and r['label_version'].strip()",
      "assert r['reviewer'].strip() and r['label_version'].strip()\n        assert r.get('human_verified', '').strip().lower() == 'true'\n        assert r.get('source_group_verified', '').strip().lower() == 'true'\n        assert r.get('source_video_sha256', '') not in forbidden_clip_sha\n        if split == 'test':\n            assert r.get('image_origin', '').strip().lower() == 'real', 'No generated/unknown images in the final real-world test'")
   text=text.replace("assert image_sha == r['image_sha256']",
                     "assert image_sha == r['image_sha256']\n        assert image_sha not in forbidden_file_sha")
   text=text.replace("assert pixel_sha == r['rgb_sha256']",
                     "assert pixel_sha == r['rgb_sha256']\n        assert pixel_sha not in forbidden_pixel_sha")
  if c['cell_type']=='code' and 'result = model.train(**params)' in text:
   text=text.replace('result = model.train(**params)',
      "architecture = model.model.yaml\n    assert architecture.get('scale') == 's' or 'yolov8s' in str(architecture.get('yaml_file', '')).lower(), 'Verify YOLOv8s architecture before training'\n    result = model.train(**params)")
  c['source']=text.splitlines(True)
  if c['cell_type']=='code':c['execution_count']=None;c['outputs']=[]
 extraction='''# Après montage Drive explicite uniquement ; aucune extraction par défaut.
if EXTRACT_DATA:
    assert MOUNT_DRIVE and BUNDLE.is_file()
    import hashlib, shutil, stat, zipfile
    from pathlib import PurePosixPath
    with BUNDLE.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == EXPECTED_BUNDLE_SHA256
    assert not RELEASE.exists(), 'Ne pas écraser une release existante.'
    with zipfile.ZipFile(BUNDLE) as archive:
        entries=[]
        seen=set()
        for item in archive.infolist():
            relative=PurePosixPath(item.filename)
            assert not relative.is_absolute() and '..' not in relative.parts
            assert ':' not in item.filename and chr(92) not in item.filename
            assert not stat.S_ISLNK(item.external_attr >> 16)
            assert item.filename.casefold() not in seen
            seen.add(item.filename.casefold())
            target=(RELEASE / relative).resolve()
            assert target.is_relative_to(RELEASE.resolve())
            entries.append((item,target))
        assert archive.testzip() is None
        RELEASE.mkdir(parents=True)
        for item,target in entries:
            if item.is_dir():
                target.mkdir(parents=True,exist_ok=True)
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                with archive.open(item) as src, target.open('xb') as dest:
                    shutil.copyfileobj(src,dest)
    print('Candidat extrait. Le contrôle strict refuse encore son statut not_ready.')
else:
    print('Extraction désactivée.')
'''
 # The setup code mounts Drive; place extraction immediately afterwards.
 setup_index=next(i for i,c in enumerate(cells) if c['cell_type']=='code' and 'if MOUNT_DRIVE:' in ''.join(c['source']))
 cells.insert(setup_index+1,cell('code',extraction,'v4-dataset-safe-extraction'))
 cells.insert(setup_index+1,cell('markdown','''## Archive locale pour Colab

Copier v4-candidate-20261213.zip dans Drive/SafeVision/V4-data, puis monter
Drive explicitement et activer EXTRACT_DATA si nécessaire. La cellule vérifie le
SHA de cette version et refuse l'écrasement d'un répertoire existant. Après une
revue entraînant une nouvelle release, reconstruire l'archive et son SHA ; ne pas
réutiliser les empreintes du brouillon pour une autre version.
''','v4-dataset-archive-guide'))
 nb['cells']=cells
 nb['metadata']['colab']['name']='SafeVision_V4_Dataset_20261213_Colab.ipynb'
 nb['metadata']['safevision_preparation']={'candidate_version':'public999_r3','status':'not_ready',
       'bundle_sha256':bundle['sha256'],'training_performed':False,'executed_on_colab':False}
 out=ROOT/'notebooks/SafeVision_V4_Dataset_20261213_Colab.ipynb'
 for i,c in enumerate(cells):
  c['id']=f'v4-prepared-{i:02d}'
  if c['cell_type']=='code':ast.parse(''.join(c['source']))
 out.write_text(json.dumps(nb,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 # Execute only branches with all switches disabled, locally, without Torch.
 checks=[];namespace={'__name__':'__v4_notebook_guard_check__'}
 for c in cells:
  if c['cell_type']=='code':exec(compile(''.join(c['source']),str(out),'exec'),namespace)
 assert namespace['DATA_READY'] is False and namespace['VALIDATED_RELEASE'] is None
 checks.append('all_code_cells_compile_and_disabled_branches_execute_without_model_or_network')
 assert 'torch' not in sys.modules and 'ultralytics' not in sys.modules
 checks.append('no_torch_ultralytics_model_load_or_training')
 training_cell=next(''.join(c['source']) for c in cells if c['cell_type']=='code' and 'result = model.train' in ''.join(c['source']))
 namespace['ALLOW_TRAINING']=True
 try:exec(compile(training_cell,str(out),'exec'),namespace)
 except AssertionError:checks.append('allow_training_alone_is_blocked_before_model_import')
 else:raise AssertionError('Training guard did not fail')
 assert 'torch' not in sys.modules
 # Runtime-only test dependency: the project uses a stdlib YAML subset parser.
 # Colab itself uses real PyYAML installed with Ultralytics, never this shim.
 namespace.update(RELEASE=BASE/'candidate',CHECKLIST=BASE/'candidate/release-checklist.json',
     SPLITS=BASE/'candidate/split-manifest.csv',AUDIT=BASE/'candidate/dataset-audit.json',
     CHECK_RELEASE=True,PREPARE_RUNTIME=True,DATA_READY=True,VALIDATED_RELEASE={'stale':True})
 sys.modules['yaml']=types.SimpleNamespace(safe_load=parse_data_yaml)
 gate=next(''.join(c['source']) for c in cells if c['cell_type']=='code' and 'if CHECK_RELEASE:' in ''.join(c['source']))
 try:exec(compile(gate,str(out),'exec'),namespace)
 except AssertionError:checks.append('actual_not_ready_candidate_refused_and_stale_state_cleared')
 else:raise AssertionError('Unreviewed candidate was approved')
 finally:sys.modules.pop('yaml',None)
 assert namespace['DATA_READY'] is False and namespace['VALIDATED_RELEASE'] is None
 assert all(c.get('execution_count') is None and not c.get('outputs') for c in cells if c['cell_type']=='code')
 checks.append('saved_notebook_is_unexecuted_no_outputs')
 dump(BASE/'analysis/colab-notebook-validation.json',{'checks_passed':checks,
    'code_cells_syntax_checked':sum(c['cell_type']=='code' for c in cells),
    'colab_gpu_executed':False,'local_disabled_branch_checks_only':True,
    'yaml_shim_used_only_in_local_gate_failure_test':True,'training_performed':False,
    'notebook_sha256':hashlib.sha256(out.read_bytes()).hexdigest()})
 print(json.dumps({'notebook':str(out),'checks':len(checks),'training_performed':False},ensure_ascii=False))


if __name__=='__main__':main()
