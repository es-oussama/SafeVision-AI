"""Write an unexecuted, explicitly gated COCO-initialized YOLOv8s notebook."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]/'datasets/v4_final_review_20261214'
def md(s):return {'cell_type':'markdown','metadata':{},'source':s.splitlines(True)}
def code(s):return {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':s.splitlines(True)}

def build():
    cells=[md('''# SafeVision V4 — YOLOv8s, 640 px — préparation finale

**Brouillon du 15 décembre 2026. Aucun entraînement ni résultat V4.**

Utiliser exclusivement l'archive créée après les vraies revues humaines par
`scripts/build_v4_verified_archive.py`. L'archive de préparation et les brouillons sont refusés.
Toutes les actions sont désactivées. Une exécution « Tout exécuter » ne lance rien.

La collection Ultralytics reste dans Train et la collection historique Roboflow
dans Validation. Initialisation **yolov8s.pt standard COCO**, jamais les poids V3,
car V3 a déjà vu des images Roboflow. Validation reste un outil de développement
et ne permet pas une comparaison indépendante des anciens modèles. Le seul test
comparatif est le lot réel de nouvelles sources, annoté, vérifié et figé avant
toute inférence. Les 28 photos de six groupes restent un petit test exploratoire.
'''),code('''from pathlib import Path, PurePosixPath
import hashlib, json, stat, subprocess, sys, zipfile

RUN_INSTALL = False
RUN_EXTRACT = False
RUN_VERIFY = False
RUN_TRAIN = False
RUN_TEST = False
ULTRALYTICS_VERSION = '8.4.219'  # version locale utilisée pour préparer les outils
ARCHIVE = Path('/content/safevision-v4-VERIFIED.zip')
DATA_ROOT = Path('/content/safevision-v4-reviewed')
EXPECTED_ARCHIVE_SHA256 = None  # reçu externe du constructeur d'archive
EXPECTED_MANIFEST_SHA256 = None  # reçu externe, pas une valeur lue de l'archive
INITIALIZATION = 'yolov8s.pt'  # poids officiels COCO ; aucun fichier V1/V2/V3

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def verified_files(root):
    manifest_path=root/'DELIVERY_FILES_SHA256.json'
    if not EXPECTED_MANIFEST_SHA256 or sha(manifest_path)!=EXPECTED_MANIFEST_SHA256:
        raise RuntimeError('Manifeste non lié au reçu externe approuvé.')
    manifest=json.loads(manifest_path.read_text('utf-8'))
    for name,expected in manifest['files'].items():
        p=PurePosixPath(name)
        if p.is_absolute() or '..' in p.parts or ':' in name or '\\\\' in name:
            raise RuntimeError('Chemin non autorisé.')
        if sha(root/name)!=expected:raise RuntimeError('Fichier modifié : '+name)
    return manifest

def strict_gate(root):
    verified_files(root)
    subprocess.run([sys.executable,str(root/'colab/validate_v4_quality_release.py'),
                    '--data-root',str(root/'candidate')],check=True)
'''),code('''if RUN_INSTALL:
    subprocess.run([sys.executable,'-m','pip','install',
                    f'ultralytics=={ULTRALYTICS_VERSION}','PyYAML'],check=True)
else:
    print('Installation désactivée.')
'''),md('''## Extraction d'une publication réellement vérifiée

Copier les deux SHA du reçu externe produit par `scripts/build_v4_verified_archive.py`.
Les chemins dangereux, liens symboliques, collisions et fichiers supplémentaires
sont refusés. Les signatures et contrôles restent nécessaires ; le notebook ne
les crée pas. Le dossier de sortie doit être neuf.
'''),code('''if RUN_EXTRACT:
    if not EXPECTED_ARCHIVE_SHA256 or sha(ARCHIVE)!=EXPECTED_ARCHIVE_SHA256:
        raise RuntimeError('SHA externe de l’archive absent ou différent.')
    if DATA_ROOT.exists():raise RuntimeError('Choisir un dossier neuf.')
    with zipfile.ZipFile(ARCHIVE) as z:
        raw=z.read('DELIVERY_FILES_SHA256.json')
        if not EXPECTED_MANIFEST_SHA256 or hashlib.sha256(raw).hexdigest()!=EXPECTED_MANIFEST_SHA256:
            raise RuntimeError('Manifeste non approuvé.')
        manifest=json.loads(raw);allowed=set(manifest['files'])|{'DELIVERY_FILES_SHA256.json'}
        members=z.infolist();seen=set()
        for info in members:
            name=info.filename;p=PurePosixPath(name);fold=name.casefold()
            if info.is_dir() or p.is_absolute() or '..' in p.parts or ':' in name or '\\\\' in name or fold in seen:
                raise RuntimeError('Chemin/collision non autorisé.')
            if stat.S_ISLNK(info.external_attr>>16) or name not in allowed:
                raise RuntimeError('Membre non autorisé.')
            seen.add(fold)
        if {i.filename for i in members}!=allowed:raise RuntimeError('Contenu incomplet ou supplémentaire.')
        DATA_ROOT.mkdir()
        for info in members:
            target=DATA_ROOT/info.filename;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(z.read(info.filename))
    verified_files(DATA_ROOT)
else:
    print('Extraction désactivée.')

if RUN_VERIFY:
    strict_gate(DATA_ROOT)
else:
    print('Vérification désactivée ; aucune validation n’est déduite de ce message.')
'''),md('''## Fine-tuning futur — paramètres de départ, pas des optima mesurés

YOLOv8s COCO, 640 px, maximum 100 epochs, patience 20, seed 42. Augmentations
modérées dans Train seulement. Le batch doit être réduit si la mémoire GPU
Colab est insuffisante. Aucune augmentation de Validation/Test. Contrôler les
résultats sur Validation, puis figer le checkpoint et les seuils avant le test.

Le téléchargement des poids COCO et le chargement du modèle n'ont lieu que
dans la branche d'entraînement explicitement activée, après le contrôle strict.
'''),code('''if RUN_TRAIN:
    strict_gate(DATA_ROOT)
    if INITIALIZATION!='yolov8s.pt':raise RuntimeError('Initialisation COCO YOLOv8s obligatoire pour ce split.')
    import yaml
    from ultralytics import YOLO
    data=DATA_ROOT/'candidate'
    config=yaml.safe_load((data/'data.yaml').read_text('utf-8'))
    if 'test' not in config:raise RuntimeError('Test humain vérifié absent.')
    config['path']=str(data.resolve())
    runtime=DATA_ROOT/'runtime-reviewed.yaml'
    runtime.write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    model=YOLO(INITIALIZATION)
    model.train(data=str(runtime),imgsz=640,epochs=100,patience=20,batch=16,
                device=0,workers=2,seed=42,deterministic=True,cache=False,
                mosaic=0.5,close_mosaic=10,mixup=0.0,copy_paste=0.0,
                degrees=3,translate=0.05,scale=0.3,fliplr=0.5,
                project='/content/safevision-runs',name='V4_yolov8s_640',exist_ok=False)
else:
    print('Entraînement désactivé. Aucun poids V4 produit.')
'''),md('''## Test final après gel — ne pas régler V4 avec ses résultats

L'évaluation de V1/V2/V3/V4 doit utiliser exactement les mêmes références Test,
confiance 0.25, NMS 0.45, correspondance IoU 0.50, et leurs résolutions de référence
(V1 416, V2/V3/V4 640). Rapporter TP/FP/FN, Precision/Recall/F1 par classe et
global micro, temps/appareil, ainsi que les cas ambigus exclus selon la politique
figée. Le script d'évaluation local doit être adapté au contrat humain vérifié.
Les métriques AP d'Ultralytics ci-dessous sont complémentaires : elles ne
remplacent pas ce comptage à seuil fixe ni l'évaluation des associations.

Fournir le checkpoint V4 réellement créé ; aucun fichier existant n'est écrasé.
Une fois le test consulté, ce lot devient un benchmark public de diagnostic ;
prévoir un nouveau holdout scellé avant des optimisations ultérieures.
'''),code('''V4_CHECKPOINT=Path('/content/safevision-runs/V4_yolov8s_640/weights/best.pt')
if RUN_TEST:
    strict_gate(DATA_ROOT)
    if not V4_CHECKPOINT.is_file():raise RuntimeError('Checkpoint V4 réel absent.')
    import yaml
    from ultralytics import YOLO
    cfg=yaml.safe_load((DATA_ROOT/'candidate/data.yaml').read_text('utf-8'))
    cfg['path']=str((DATA_ROOT/'candidate').resolve())
    evaluation=DATA_ROOT/'runtime-final-test.yaml'
    evaluation.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
    results=YOLO(str(V4_CHECKPOINT)).val(data=str(evaluation),split='test',imgsz=640,
                                      conf=0.25,iou=0.45,device=0,plots=True)
else:
    print('Test désactivé. Aucune métrique inventée.')
''')]
    notebook={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'cells':cells}
    out=ROOT/'colab/SafeVision_V4_YOLOv8s_640_REVIEW_REQUIRED.ipynb';out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(notebook,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    # Parse every code cell without executing any notebook cell.
    for idx,cell in enumerate(cells):
        if cell['cell_type']=='code':compile(''.join(cell['source']),f'cell-{idx}','exec')
    return str(out)
if __name__=='__main__':print(build())
