"""Generate a Colab-only experiment notebook, without executing its cells."""
from pathlib import Path
import json
from v4_experiment_support import read

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE/'datasets/v4_experimental_20261215'
def md(source):return {'cell_type':'markdown','metadata':{},'source':source.splitlines(True)}
def code(source):return {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':source.splitlines(True)}

def build():
    receipt=read(ROOT/'BUILD_RECEIPT.json');archive=Path(receipt['archive']).name
    config=f'''from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
import hashlib, importlib.util, json, os, re, shutil, stat, subprocess, sys, traceback, uuid, zipfile

# Cette garde interdit l'entraînement avec ce notebook hors du runtime Colab.
if not os.environ.get('COLAB_RELEASE_TAG') or importlib.util.find_spec('google.colab') is None:
    raise RuntimeError('Utiliser un runtime Google Colab hébergé, avec GPU. Aucun entraînement local.')

ARCHIVE_NAME = {archive!r}
EXPECTED_ARCHIVE_SHA256 = {receipt['archive_sha256']!r}
EXPECTED_FILES_MANIFEST_SHA256 = {receipt['files_manifest_sha256']!r}
ULTRALYTICS_VERSION = '8.4.219'
DRIVE_BASE = Path('/content/drive/MyDrive/SafeVision-AI/V4-experimental')
ZIP_ON_DRIVE = DRIVE_BASE/'input'/ARCHIVE_NAME

# Facultatif, après une interruption : nom exact d'un ancien dossier runs/.
# Laisser None pour démarrer l'expérience initiale demandée.
RESUME_RUN_ID = None
RUN_ID = RESUME_RUN_ID or ('V4_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:6])
if not re.fullmatch(r'[A-Za-z0-9_-]+',RUN_ID):raise ValueError('Identifiant de run non autorisé.')
LOCAL_RUN = Path('/content/SafeVision_V4_experiments')/RUN_ID
DRIVE_RUN = DRIVE_BASE/'runs'/RUN_ID
DATA_ROOT = Path('/content')/('safevision-v4-experimental-'+EXPECTED_ARCHIVE_SHA256[:12])
print('Mode expérimental — annotations provisoires, sans certification humaine.')
print('Run :',RUN_ID)
print('ZIP attendu :',ZIP_ON_DRIVE)
print('Sauvegardes :',DRIVE_RUN)
'''
    cells=[md(f'''# SafeVision AI — V4 expérimentale, YOLOv8s 640

**Annotations provisoires. Aucun résultat V4 n'est prérempli. Aucun entraînement local n'a été lancé.**

Ce notebook entraîne seulement les {receipt['partitions']['train']} images Train et valide sur
les {receipt['partitions']['val']} images Validation du paquet. Les 28 photos du test indépendant
et leurs annotations sont absentes du ZIP. Aucun réglage, sélection de checkpoint
ou évaluation n'utilise ce test.

Configuration : **YOLOv8s COCO standard, 640 px, 50 epochs, batch 16, AdamW,
lr0=0.001, seed 42**. Le mode strict et ses exigences humaines restent inchangés.
La Validation Roboflow est un indicateur de développement sur références provisoires,
familier aux anciens modèles, pas un test final indépendant.

## Avant « Tout exécuter »

1. Choisir **Exécution → Modifier le type d'exécution → GPU** (par exemple T4 si disponible).
2. Déposer `{archive}` dans **Mon Drive/SafeVision-AI/V4-experimental/input/**.
3. Exécuter les cellules dans l'ordre et autoriser le montage de votre Drive.

Les cellules d'entraînement s'exécutent réellement lorsque vous les lancez dans Colab.
Aucun import/export de l'outil d'annotation n'est nécessaire. Les deux SHA de votre
livraison sont déjà renseignés et contrôlés avant extraction.
'''),code(config),md('''## 1. Installation

La version Ultralytics est fixée pour utiliser la même interface que les outils
préparés. Le PyTorch CUDA du runtime Colab est conservé. Le GPU est obligatoire :
le notebook s'arrête si CUDA n'est pas disponible.
'''),code('''subprocess.run([sys.executable,'-m','pip','install','--quiet',
                f'ultralytics=={ULTRALYTICS_VERSION}','PyYAML>=6,<7'],check=True)
import torch
if not torch.cuda.is_available():
    raise RuntimeError('Aucun GPU CUDA disponible. Activer un runtime GPU dans Colab, puis reconnecter.')
print('PyTorch :',torch.__version__,'CUDA :',torch.version.cuda)
print('GPU :',torch.cuda.get_device_name(0))
'''),md('''## 2. Monter Drive et charger le ZIP

Les images sont extraites sur le disque temporaire Colab pour l'entraînement.
Drive contient le ZIP d'entrée et les sauvegardes ; le dataset n'est pas parcouru
directement dans le montage Drive.
'''),code('''from google.colab import drive
drive.mount('/content/drive')
(DRIVE_BASE/'input').mkdir(parents=True,exist_ok=True)
(DRIVE_BASE/'runs').mkdir(parents=True,exist_ok=True)
if not ZIP_ON_DRIVE.is_file():
    raise FileNotFoundError(f'Déposer le ZIP ici dans Google Drive : {ZIP_ON_DRIVE}')

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()

LOCAL_ZIP=Path('/content')/ARCHIVE_NAME
if not LOCAL_ZIP.exists() or sha(LOCAL_ZIP)!=EXPECTED_ARCHIVE_SHA256:
    temporary=LOCAL_ZIP.with_name(LOCAL_ZIP.name+'.copying-'+uuid.uuid4().hex)
    shutil.copyfile(ZIP_ON_DRIVE,temporary)
    if sha(temporary)!=EXPECTED_ARCHIVE_SHA256:raise RuntimeError('ZIP corrompu ou différent du notebook.')
    os.replace(temporary,LOCAL_ZIP)
print('ZIP local vérifié :',LOCAL_ZIP)
'''),md('''## 3. Extraction et contrôle du mode expérimental

Les classes, boîtes, identités d'images, groupes Train/Validation et exclusions du
test restent contrôlés. Les signatures humaines ne sont pas exigées dans ce mode
expérimental explicitement choisi ; aucun statut strict n'est modifié.
'''),code(r'''def member_path(root,name):
    p=PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or ':' in name or chr(92) in name:
        raise RuntimeError('Chemin ZIP non autorisé : '+name)
    out=root.joinpath(*p.parts).resolve()
    if root.resolve() not in out.parents:raise RuntimeError('Chemin sortant du dataset.')
    return out

with zipfile.ZipFile(LOCAL_ZIP) as z:
    raw=z.read('FILES_SHA256.json')
    if hashlib.sha256(raw).hexdigest()!=EXPECTED_FILES_MANIFEST_SHA256:
        raise RuntimeError('Manifeste ZIP non conforme au reçu du notebook.')
    expected=json.loads(raw)['files'];allowed=set(expected)|{'FILES_SHA256.json'};seen=set()
    for info in z.infolist():
        member_path(DATA_ROOT,info.filename)
        if info.is_dir() or info.filename.casefold() in seen or stat.S_ISLNK(info.external_attr>>16):
            raise RuntimeError('Collision, répertoire ou lien non autorisé.')
        if info.filename not in allowed:raise RuntimeError('Fichier ZIP non répertorié.')
        seen.add(info.filename.casefold())
    if {i.filename for i in z.infolist()}!=allowed:raise RuntimeError('Archive incomplète.')
    if not DATA_ROOT.exists():
        DATA_ROOT.mkdir()
        for info in z.infolist():
            target=member_path(DATA_ROOT,info.filename);target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(info) as source,target.open('xb') as destination:
                shutil.copyfileobj(source,destination,1024*1024)
    # Verify code and all data BEFORE importing the helper from the ZIP.
    for name,digest in expected.items():
        path=member_path(DATA_ROOT,name)
        if path.is_symlink() or sha(path)!=digest:raise RuntimeError('Membre modifié : '+name)
    if sha(DATA_ROOT/'FILES_SHA256.json')!=EXPECTED_FILES_MANIFEST_SHA256:
        raise RuntimeError('Manifeste local modifié.')

module_name='safevision_v4_experiment_'+EXPECTED_ARCHIVE_SHA256[:12]
import types
module_path=DATA_ROOT/'tools/v4_experiment_support.py'
v4=types.ModuleType(module_name);v4.__file__=str(module_path);sys.modules[module_name]=v4
# Compile the SHA-verified source directly: do not create or trust mutable pyc
# files inside the immutable input dataset.
exec(compile(module_path.read_text('utf-8'),str(module_path),'exec'),v4.__dict__)
data_check=v4.audit(DATA_ROOT,EXPECTED_FILES_MANIFEST_SHA256,verify_pixels=True)
print(json.dumps(data_check,indent=2,ensure_ascii=False))
assert data_check['experimental_data_usable'] and not data_check['strict_training_ready']
'''),md('''## 4. Configurer l'expérience et la sauvegarde automatique

Un dossier unique est créé pour chaque run. Les copies Drive sont vérifiées par
SHA-256 et mises à jour après les checkpoints et les epochs terminées. Une erreur
de copie est signalée et arrête l'expérience ; elle n'est pas masquée.
'''),code('''import yaml
from ultralytics import YOLO, settings
# Pas d'envoi automatique vers d'autres services de journalisation.
off={key:False for key in ['sync','hub','wandb','comet','mlflow','clearml','neptune','dvc','tensorboard'] if key in settings}
settings.update(off)

if RESUME_RUN_ID is not None:
    if not (DRIVE_RUN/'BACKUP_RECEIPT.json').is_file():raise RuntimeError('Sauvegarde Drive absente pour la reprise.')
    backup_receipt=v4.read(DRIVE_RUN/'BACKUP_RECEIPT.json')
    saved_config=v4.read(DRIVE_RUN/'experiment-metadata/requested-config.json')
    if saved_config['dataset_archive_sha256']!=EXPECTED_ARCHIVE_SHA256:
        raise RuntimeError('Reprise sur un autre dataset refusée.')
    for relative,digest in backup_receipt['files_sha256'].items():
        source=v4.inside(DRIVE_RUN,relative);target=v4.inside(LOCAL_RUN,relative)
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copyfile(source,target)
        if sha(target)!=digest:raise RuntimeError('Sauvegarde de reprise corrompue ou fichier local différent : '+relative)
    if not (LOCAL_RUN/'weights/last.pt').is_file():raise RuntimeError('Checkpoint last.pt absent.')
else:
    if (LOCAL_RUN/'weights').exists() or (LOCAL_RUN/'results.csv').exists():
        raise RuntimeError('Run déjà commencé. Reconnecter avec RESUME_RUN_ID, ou relancer la configuration pour créer un nouveau run.')
    LOCAL_RUN.mkdir(parents=True,exist_ok=True)

runtime_data=yaml.safe_load((DATA_ROOT/'data.yaml').read_text('utf-8'))
assert 'test' not in runtime_data and 'download' not in runtime_data
runtime_data['path']=str(DATA_ROOT.resolve())
RUNTIME_YAML=LOCAL_RUN/'runtime-data.yaml'
RUNTIME_YAML.write_text(yaml.safe_dump(runtime_data,sort_keys=False),encoding='utf-8')

TRAIN_ARGS=dict(data=str(RUNTIME_YAML),imgsz=640,epochs=50,batch=16,
    optimizer='AdamW',lr0=0.001,seed=42,deterministic=True,device=0,
    workers=2,cache=False,patience=0,save=True,save_period=5,val=True,plots=True,
    mosaic=0.5,close_mosaic=10,mixup=0.0,copy_paste=0.0,
    project=str(LOCAL_RUN.parent),name=RUN_ID,exist_ok=True)

metadata=LOCAL_RUN/'experiment-metadata';metadata.mkdir(exist_ok=True)
if RESUME_RUN_ID is None:
    v4.dump(metadata/'requested-config.json',{
        'mode':'experimental_provisional','annotations_status':'provisional',
        'dataset_archive_sha256':EXPECTED_ARCHIVE_SHA256,
        'dataset_manifest_sha256':EXPECTED_FILES_MANIFEST_SHA256,
        'initialization':'standard_yolov8s_coco','train_args':TRAIN_ARGS,
        'independent_test_used':False,'human_validation_claimed':False})
v4.dump(metadata/'environment.json',{
    'python':sys.version,'ultralytics':ULTRALYTICS_VERSION,'torch':torch.__version__,
    'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'run_id':RUN_ID})
(metadata/'pip-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
v4.dump(metadata/'data-check.json',data_check)
shutil.copyfile(DATA_ROOT/'EXPERIMENTAL_MANIFEST.json',metadata/'dataset-PROVISIONAL.json')
shutil.copyfile(DATA_ROOT/'ATTRIBUTION.md',metadata/'ATTRIBUTION.md')
backup=v4.DriveBackup(LOCAL_RUN,DRIVE_RUN)
backup.sync('configuration_ready')
print(json.dumps(TRAIN_ARGS,indent=2))
'''),md('''## 5. Entraîner V4 sur le GPU Colab

`AdamW` est explicite : `lr0=0.001` ne sera pas remplacé par le choix automatique
d'optimiseur. C'est le taux initial, ensuite piloté par le scheduler Ultralytics.
`patience=0` conserve les 50 epochs demandées. Les réglages complets effectivement
utilisés sont enregistrés dans `args.yaml`.

Des checkpoints supplémentaires sont conservés toutes les cinq epochs suivant
le compteur Ultralytics. `last.pt` et `best.pt` sont copiés à chaque sauvegarde,
ainsi que les métriques, graphiques et métadonnées. `best.pt` est choisi seulement
sur Validation, dont les annotations sont provisoires.
'''),code('''if RESUME_RUN_ID is None and (LOCAL_RUN/'weights/last.pt').exists():
    raise RuntimeError('Cette cellule a déjà produit un checkpoint. Utiliser la reprise ou un nouveau RUN_ID pour éviter un écrasement.')
if RESUME_RUN_ID is None:
    initialization=LOCAL_RUN/'initialization';initialization.mkdir(exist_ok=True)
    previous_directory=Path.cwd()
    try:
        os.chdir(initialization)
        model=YOLO('yolov8s.pt')  # téléchargement officiel dans Colab seulement
    finally:
        os.chdir(previous_directory)
    if len(model.names)!=80 or model.names.get(0)!='person' or model.model.yaml.get('scale','s')!='s':
        raise RuntimeError('Initialisation YOLOv8s COCO standard attendue ; V1/V2/V3 refusés.')
    initial_path=Path(model.ckpt_path)
    if not initial_path.is_absolute():initial_path=initialization/initial_path
    v4.dump(metadata/'initialization.json',{'model':'yolov8s.pt','sha256':sha(initial_path),'classes':80})
else:
    model=YOLO(str(LOCAL_RUN/'weights/last.pt'))

model.add_callback('on_model_save',backup.on_saved_epoch)
model.add_callback('on_fit_epoch_end',backup.on_epoch_end)
model.add_callback('on_train_end',backup.on_end)
backup.sync('before_training')
try:
    if RESUME_RUN_ID is None:
        train_results=model.train(**TRAIN_ARGS)
    else:
        train_results=model.train(resume=True,data=str(RUNTIME_YAML),device=0,workers=2)
except BaseException:
    (metadata/'interruption.txt').write_text(traceback.format_exc(),encoding='utf-8')
    raise
finally:
    backup.sync('training_cell_exit')

print('Run terminé :',LOCAL_RUN)
print('Sauvegarde Drive :',DRIVE_RUN)
'''),md('''## 6. Évaluer sur Validation uniquement — résultats préliminaires

La première mesure produit les AP50/AP50–95 et courbes Ultralytics sur les
références provisoires. Ses Precision/Recall natifs suivent le point F1 de la
librairie, pas un seuil fixe 0.25.

La seconde mesure calcule séparément **TP, FP, FN, Precision, Recall et F1** à
confiance 0.25, NMS 0.45 et correspondance IoU 0.50, par classe et global micro.
L'appariement est par classe avec cardinalité maximale, déterministe ; il est
documenté dans le JSON. Ces chiffres mesureront l'accord avec des annotations
provisoires, sans constituer une précision finale vérifiée humainement.
'''),code('''BEST=LOCAL_RUN/'weights/best.pt'
if not BEST.is_file():raise RuntimeError('Aucun best.pt réellement produit ; vérifier la cellule d’entraînement.')
trained=YOLO(str(BEST))
EVAL=LOCAL_RUN/'evaluation-PRELIMINARY';EVAL.mkdir(exist_ok=True)
try:
    ap=trained.val(data=str(RUNTIME_YAML),split='val',imgsz=640,batch=16,
        conf=0.001,iou=0.45,device=0,plots=True,
        project=str(EVAL),name='ultralytics-validation',exist_ok=True)
    v4.dump(EVAL/'ultralytics-metrics-PRELIMINARY.json',{
        'reference_status':'provisional_not_human_certified','split':'val','test_used':False,
        'confidence_floor_for_AP':0.001,'nms_iou':0.45,
        'native_precision_recall_definition':'Ultralytics best-F1 curve point; not fixed 0.25',
        'results':{key:float(value) for key,value in ap.results_dict.items()},
        'speed_ms':{key:float(value) for key,value in ap.speed.items()}})
    fixed=v4.fixed_validation(trained,DATA_ROOT,EVAL,device=0)
    print(json.dumps(fixed,indent=2,ensure_ascii=False))
finally:
    backup.sync('validation_evaluation_exit')
'''),md('''## 7. Sauvegarde finale et récupération

Les poids et tableaux sont déjà copiés automatiquement. Cette cellule vérifie
les copies attendues et crée aussi un ZIP des résultats dans le même dossier
Drive. Les 28 photos de test restent réservées pour une évaluation indépendante
ultérieure, après vérification et gel de leurs références.
'''),code('''backup.sync('final_results')
for relative in ['weights/best.pt','weights/last.pt','results.csv',
                 'evaluation-PRELIMINARY/validation-fixed-threshold-PRELIMINARY.csv']:
    if not (DRIVE_RUN/relative).is_file():raise RuntimeError('Résultat absent de Drive : '+relative)

result_zip=Path('/content')/(RUN_ID+'-results-PRELIMINARY.zip')
with zipfile.ZipFile(result_zip,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for path in LOCAL_RUN.rglob('*'):
        if path.is_file():z.write(path,path.relative_to(LOCAL_RUN).as_posix())
temporary=DRIVE_RUN/(result_zip.name+'.uploading-'+uuid.uuid4().hex)
shutil.copyfile(result_zip,temporary)
if sha(temporary)!=sha(result_zip):raise RuntimeError('Copie du ZIP résultats vers Drive corrompue.')
os.replace(temporary,DRIVE_RUN/result_zip.name)
print('Poids :',DRIVE_RUN/'weights/best.pt')
print('Reprise :',DRIVE_RUN/'weights/last.pt')
print('Métriques :',DRIVE_RUN/'evaluation-PRELIMINARY')
print('ZIP résultats :',DRIVE_RUN/result_zip.name)
print('Annotations et mesures restent provisoires. Aucun test indépendant utilisé.')
'''),md('''## Reprendre après une interruption

Dans un nouveau runtime GPU, renseigner `RESUME_RUN_ID` dans la première cellule
avec le nom exact du dossier déjà présent sous `V4-experimental/runs/`, puis
réexécuter les cellules dans l'ordre. Les copies et la liaison au dataset sont
contrôlées avant lecture de `last.pt`. Ne pas reprendre un run déjà terminé à 50
epochs : lancer simplement son évaluation ou démarrer une nouvelle expérience.

La sauvegarde couvre les checkpoints des epochs terminées, pas les calculs en
cours au moment d'une coupure. Une erreur de quota ou d'accès Drive est affichée ;
une déconnexion brutale avant la première sauvegarde ne permet pas de reprise.
Si le GPU manque de mémoire, utiliser batch 8 dans une nouvelle expérience et
consigner le changement ; la librairie peut aussi réduire un batch après OOM,
donc comparer les arguments effectifs sauvegardés, pas seulement ceux demandés.

Sources : [entraînement et paramètres](https://docs.ultralytics.com/modes/train/),
[callbacks de sauvegarde](https://docs.ultralytics.com/usage/callbacks/),
[limitations et stockage Colab](https://research.google.com/colaboratory/faq.html).
''')]
    notebook={'nbformat':4,'nbformat_minor':5,'metadata':{'accelerator':'GPU',
        'colab':{'name':'SafeVision_V4_EXPERIMENTAL_YOLOv8s_640.ipynb','provenance':[]},
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'cells':cells}
    for number,cell in enumerate(cells):
        if cell['cell_type']=='code':compile(''.join(cell['source']),f'colab-cell-{number}','exec')
    out=ROOT/'SafeVision_V4_EXPERIMENTAL_YOLOv8s_640.ipynb'
    out.write_text(json.dumps(notebook,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return str(out)

if __name__=='__main__':print(build())
