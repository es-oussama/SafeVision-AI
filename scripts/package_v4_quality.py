"""Write quality receipts, an inert Colab notebook and preparation archives."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

from finalize_v4_quality import BASE, OLD, ROOT, read, read_csv, dump, file_sha256


def write_receipt():
    c=BASE/'candidate'
    s=read(BASE/'quality-summary.json');parts=s['partition_images']
    active=sum(parts[k] for k in ['train','val','development_reserve'])
    shutil.copy2(ROOT/'scripts/validate_v4_quality_release.py',c/'validate_release.py')
    receipt={'status':'not_ready','dataset_version':'v4_quality_preparation_20261214',
        'class_names':{'0':'Hardhat','1':'Person','2':'Safety Vest'},
        'approved_by':None,'approved_at':None,'source_groups_reviewed':False,
        'annotation_review_complete':False,'vest_ai_review_complete':True,
        'vest_semantics_review_complete':False,'missing_labels_resolved_or_confirmed_negative':False,
        'independent_test_sealed':False,'test_real_only_verified':False,
        'individual_source_rights_reviewed':False,
        'diagnostic_source_provenance_exclusion_verified':False,
        'diagnostic_30_exact_and_pixel_hashes_excluded':True,
        'audit_has_no_unresolved_blocking_issues':False,
        'dataset_yaml_sha256':file_sha256(c/'data.yaml'),
        'split_manifest_sha256':file_sha256(c/'split-manifest.csv'),
        'blocking_issues':['full_human_review_of_all_target_classes_missing',
            'anonymous_source_capture_sessions_and_real_vs_generated_origin_unverified',
            'underlying_image_rights_need_review','independent_final_test_not_annotated_or_sealed',
            'all_derivatives_of_diagnostic_source_clips_cannot_be_ruled_out_from_anonymous_ids'],
        'historical_and_raw_v1_images_in_active_training':0,'training_performed':False}
    dump(c/'release-checklist.json',receipt)
    (c/'README_STATUS.md').write_text(f'''# Brouillon de préparation V4 — entraînement bloqué

Ce dossier contient des copies dérivées, jamais une vérité terrain validée.
{parts['train']} images train, {parts['val']} validation et {parts['development_reserve']} réserve de développement. Ces dernières
ne sont pas un test final indépendant. Le YAML ne déclare aucun test final.

La revue IA propose de retirer {s['proposed_vest_row_removals']} lignes Vest hors convention dans les copies.
{parts['hold']} images restent en attente, dont les images aux gilets ambigus et les fichiers
vides non confirmés. Elles ne figurent pas dans les listes actives. Les originaux
et toutes les propositions sont conservés dans le paquet complet de revue.

Le ZIP candidat contient uniquement les {active} images des listes actives, leurs
labels en brouillon et leurs labels fournisseur préservés. Le dossier local de
revue contient aussi les images tenues en attente : ne pas entraîner directement
sur le répertoire images/all en contournant les listes et le contrôle qualité.

Les trois classes et tous les objets manquants doivent être relus, pas seulement
les gilets. Une ligne proposée comme conservée par l’IA ne signifie pas validée.
Les 398 bruts V1 récupérés exigent une réannotation complète ; leurs anciennes
annotations sont incomplètes et ne sont pas des négatifs certains.

Contrôle structurel : python validate_release.py --data-root . --structural
Contrôle strict avant entraînement : python validate_release.py --data-root .
Le second doit échouer sur ce paquet tant que la revue n’est pas terminée.
Ne pas remplacer les champs de validation par true sans revue effectivement faite.
Après une vraie revue, reconstruire les labels/listes/reçus et les sommes SHA-256
dans une nouvelle version ; le notebook actuel est lié au ZIP en brouillon.
''',encoding='utf-8')


def report():
    s=read(BASE/'quality-summary.json');leak=read(BASE/'leakage/summary.json')
    recovery=read(BASE/'recovery-parent-draft/recovery-statistics.json')
    rows=read_csv(BASE/'candidate/split-manifest.csv')
    groups=len({r['source_group'] for r in rows})
    counts=s['partition_draft_boxes']
    removed=s['proposed_vest_row_removals'];ambiguous=s['ambiguous_vest_regions']
    active=sum(s['partition_images'][k] for k in ['train','val','development_reserve'])
    active_classes=Counter()
    for k in ['train','val','development_reserve']:active_classes.update(counts[k])
    held=s['partition_images']['hold']
    ratios=' / '.join(f"{100*s['partition_images'][k]/active:.1f} %" for k in ['train','val','development_reserve'])
    lines=['| Partition proposée | Images | Hardhat | Person | Safety Vest |', '|---|---:|---:|---:|---:|']
    for k in ['train','val','development_reserve','hold']:
        d=counts[k];lines.append(f"| {k} | {s['partition_images'][k]} | {d.get('Hardhat',0)} | {d.get('Person',0)} | {d.get('Safety Vest',0)} |")
    report=f'''# SafeVision AI — qualité du dataset V4

État au **14 décembre 2026**. **Préparation terminée pour la revue ; dataset non prêt pour l’entraînement.** Aucun entraînement ni inférence de modèle n’a été exécuté. Aucune application ni aucun poids n’a été modifié. Les contrôles de conservation sont dans `verification/frozen-inputs.json`.

## Bilan chiffré, sans métrique de précision inventée

- 800 images contenant la classe fournisseur Vest examinées en planches de contexte de 224 pixels par vignette ; les 1 810 régions Vest ont aussi été examinées avec leur contexte de vêtement. Les petites régions, occultations et régions floues ne sont pas certifiées au pixel.
- 1 452 régions proposées comme véritables gilets ; **{removed} retraits de classe proposés** ; **{ambiguous} régions ambiguës ou dont les limites sont à revoir**. Toutes restent des décisions IA en brouillon. Les fichiers `review/ai-decisions/` documentent les pages réellement vues et les corrections de la première passe.
- {held} images tenues en attente au niveau de l’image entière, pour éviter que la suppression d’une zone ambiguë produise un faux négatif d’apprentissage. Les labels vides ne deviennent jamais des négatifs confirmés automatiquement.
- {active} images dans les partitions candidates, **{sum(active_classes.values())} boîtes en brouillon** : {active_classes['Hardhat']} Hardhat, {active_classes['Person']} Person et {active_classes['Safety Vest']} Safety Vest. Ces retraits ne représentent pas une mesure de Precision, Recall ou qualité du modèle.
- 2 799 images historiques conservées et vues en triage à 128 pixels par vignette ; les 196 fichiers hors ancien train ont également été vus à 280 pixels par vignette. Cela ne certifie pas leurs boîtes individuelles. La revue antérieure de 156 cas ciblés reste disponible et reste IA.
- 398 images brutes d’une version V1 récupérées sous licence déclarée CC BY 4.0, distinctes de la V30. Aucune n’est admise automatiquement au train ou au test final.
- **Zéro image validée humainement par ce travail, zéro signature ou seconde revue inventée.** Aucun score de détection ne peut être déduit de cette préparation.

## Corrections assistées de la classe Vest

Les {removed} propositions concernent 27 vestes à manches, 26 autres hauts réfléchissants à manches, 12 tee-shirts/chemises et 3 gilets utilitaires ordinaires. Le réexamen agrandi de V0850 a reclassé une proposition de harnais seul en cas ambigu pour éviter un retrait incertain. Les originaux sont intacts dans `candidate/publisher-labels-original/` et dans les archives sources. Le journal de correction contient chaque identifiant V, numéro de ligne, ligne d’origine et justification ; les retraits sont faits uniquement dans les copies dérivées.

Exemples : V0548/V0549 tee-shirts fluorescents ; V0850 gilet violet ou sangles, toujours ambigu ; V1283/V1333/V1339 vêtements de travail à manches. Les véritables gilets gris/sombres, roses ou rembourrés ne sont pas exclus pour leur couleur ou leur épaisseur : V0598–V0601, V0424/V0425, V0507/V0508. Un vrai gilet peut être porté au-dessus d’un vêtement lui-même réfléchissant (V0641–V0645). Un gilet posé sans porteur (V0694) ne reçoit pas un porteur inventé.

Les {ambiguous} régions à revoir se répartissent en {s['vest_decisions']['ambiguous_visibility']} problèmes de visibilité, {s['vest_decisions']['ambiguous_garment']} vêtements ambigus, 16 étendues de boîte douteuses et 2 identités ambiguës. Elles sont marquées `ignore=true` dans le JSON de travail ; **l’image entière est absente des listes actives** tant que ces zones ne sont pas résolues. Les autres classes de ces images restent à contrôler. Une boîte proposée comme conservée n’est pas une validation de ses limites ni de la complétude.

Les personnes et équipements non annotés n’ont pas été inventés par un modèle. Les relations personne-équipement restent `null` quand non établies. Orientation/couleur/occultation restent `unknown` et la troncature inconnue est omise, selon le contrat existant. Les limites XYXY du JSON sont finies et dans l’image ; les éventuels arrondis de bord inférieurs à 0,01 pixel sont bornés dans la copie de travail et notés.

## Récupération des anciennes données

La précédente qualification de licence inconnue pour tout l’ancien lot était trop large. `NOTICE.md`, l’appel Roboflow du notebook d’origine et la [page primaire V27](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/27) étayent une **licence déclarée CC BY 4.0**. Le fournisseur annonce 2 801 images, contre 2 799 locales : deux fichiers d’écart restent inexpliqués.

Le train V27 a été livré après augmentations, notamment mosaïque, cutout, crop, rotation, cisaillement et changements photométriques. Les fichiers locaux montrent de nombreuses mosaïques et des scènes réutilisées. Une image dérivée ne constitue pas une nouvelle scène indépendante. Les 2 799 images sont dans `legacy-recovery/originals/`, avec leurs labels d’origine, et **aucune exclusion définitive** n’a été prononcée. Le registre indique ce qui peut être récupéré après correction, filiation et contrôle des droits.

La déclaration de licence du lot n’est pas une preuve des droits sur chaque photo sous-jacente : filigranes de banques d’images visibles notamment en L1495, L2691, L2697, L2707, L2738/L2739 et L2759. Ces cas restent en attente, sans prétendre résoudre leurs droits par un simple retrait du filigrane.

Les 398 bruts proviennent d’un [miroir public V1](https://huggingface.co/datasets/keremberke/construction-safety-object-detection), révision et fichiers épinglés dans `legacy-parent-v1-public/provenance.json`. 261 noms bruts correspondent à des noms parents de 1 110 images historiques. **309 rapprochements sont étayés par ORB/homographie**, 801 restent insuffisants ou non étayés. Ce sont des indices de parent ou de scène commune, pas une validation humaine ni une reconstruction complète des mosaïques. **Zéro mosaïque intégralement reconstituée.**

Les annotations V1 récupérées sont particulièrement incomplètes : après harmonisation nominale, seulement 436 casques, 69 personnes et 53 gilets, soit 558 lignes cibles proposées par la source ; deux boîtes source sont géométriquement invalides et ne sont pas exportées dans les copies, laissant 556 lignes géométriquement valides. Les 242 fichiers filtrés vides ne sont pas des négatifs confirmés. Exemple R0030 : cinq casques source, mais personnes et gilets visibles sans annotation. R0008 montre aussi des travailleurs non annotés. **Réannotation complète obligatoire de ces images**, sans reprendre aveuglément leurs labels filtrés.

Les observations supplémentaires incluent un couvre-chef conique en L0004, un montage photo préexistant en L0024, une personne dans une image au label vide en L0034 et un travailleur partiel en L2787. Des hauts fluorescents à manches existent aussi dans l’ancien lot (L0081/L0082/L2779/L2780/L2792/L2799). Les 146 fichiers vides et dix coïncidences multiclasses de l’audit précédent restent conservés avec les propositions antérieures ; une boîte Person et une boîte Vest coïncidentes ne sont pas automatiquement une erreur.

## Enrichissement disponible et limites

Les 398 bruts constituent un réservoir d’images récupérables, pas 398 nouvelles scènes indépendantes. Un échantillonnage de 16 images à faible luminance de casque a été examiné : il contient surtout des casques colorés dans l’ombre. **Luminance faible ≠ casque noir.** R0030 montre deux casques brun foncé portant des autocollants ; R0031 est une fonderie avec casques jaunes et occultations, pas une preuve de casques noirs. Ces observations IA ne sont pas des tags humains vérifiés.

Quatre photos réelles déjà téléchargées sont préparées avec auteurs, URL, licence et SHA : une personne de dos portant un casque noir lors de l’intervention sur le Dali (USACE, déclaration domaine public), un atelier électrique vide (CC BY 4.0), un entrepôt sans personne apparente (CC BY 2.0), et un casque sombre isolé dans un musée (CC BY-SA 3.0). La dernière est un objet hors contexte de déploiement, séparé de la réserve de test chantier. Les trois autres sont des **candidats de réserve**, non annotés et non certifiés indépendants ; ils ne sont pas déclarés négatifs vérifiés. La réserve est trop petite et non représentative pour mesurer une performance finale.

La tentative d’élargissement Wikimedia Commons a rencontré HTTP 429 ; aucun nouveau fichier n’a été téléchargé par cette tentative, aucun résultat positif inventé, et le blocage n’a pas été contourné. Des pistes de photos de construction de la National Guard/DVIDS sont documentées dans `enrichment/additional-source-leads.json` ; elles n’ont pas été téléchargées ni admises au dataset. **L’objectif d’un corpus suffisant de vrais casques noirs portés n’est pas encore atteint.**

Priorité de collecte : photos réelles avec consentements/provenance documentés, plusieurs sites et sessions, casques noirs/bruns de face/dos/profil, petits objets, occultations réelles et changements d’éclairage ; puis fonds industriels sans travailleur confirmé. Ne pas simuler la couleur noire en recolorant un casque jaune. Prévoir des exemples négatifs difficiles : casquettes, bonnets, casques de moto, harnais seuls, vêtements réfléchissants à manches et matériel ressemblant à une silhouette. Les chiffres de collecte restent à fixer selon les sources effectivement obtenues, sans quotas artificiels imposés au test.

## Séparation et fuite de données

{chr(10).join(lines)}

Les {active} candidats sont répartis entre {groups} groupes conservateurs déclarés. Les proportions train/validation/réserve de développement sont environ {ratios}. Le ratio 70/15/15 n’est pas obtenu : le gros lot fournisseur doit rester groupé et les sessions réelles des noms anonymes ne sont pas fournies. Ne pas déplacer aléatoirement les images pour satisfaire un ratio.

**Les 95 images de développement ne sont pas le test final.** Le YAML omet volontairement `test`. Les anciennes données V27 et les bruts V1 restent tous hors du nouveau test final, car leurs sources sont liées aux anciens modèles. Les trois photos candidates de réserve restent à annoter et à sceller après vérification de leur indépendance. Le casque de musée n’est pas un exemple de travailleur.

Audit sur **{leak['images_compared']} images** : zéro groupe de doublons exacts par fichier ou pixels normalisés ; **58 paires candidates proches par dHash ≤ 2** : 50 entre ancien lot et parents V1, 6 entre bruts V1, 1 entre anciens fichiers et 1 entre images du fournisseur récent. Ces dernières montrent une scène similaire avec/sans gilet et sont déjà dans le même groupe ; elles sont conservées. Zéro conflit de groupe conservateur entre partitions actives. Ces contrôles ne certifient pas l’indépendance de scènes anonymisées.

Les 30 images diagnostiques et les SHA des **trois vidéos sources entières** sont exclus de toutes les nouvelles partitions. Aucun match exact fichier/pixels n’a été trouvé. Les hashes ne permettent pas d’exclure tous les dérivés recadrés ou recomposés d’une source vidéo inconnue : contrôle de provenance encore bloquant.

## V30 locale et téléchargement manuel

Recherche D: : 118 chemins d’archives repérés, 80 ZIP accessibles inspectés, aucun V30 identifié, trois erreurs d’accès. La recherche excluait `.venv`, `node_modules` et les caches ; elle ne prouve pas l’absence dans les chemins inaccessibles. Le ZIP de 2 799 images est le lot historique, pas la V30.

Lien exact : [Roboflow V30 — raw-images_latestversion](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/30). La page annonce 717 images, 521 train / 114 validation / 82 test, licence CC BY 4.0, orientation automatique et aucune augmentation. Ouvrir le lien, se connecter si demandé, choisir **Download → YOLOv8 → ZIP sur l’ordinateur**, puis enregistrer sur `D:\\SafeVision-AI\\datasets\\v30-raw\\construction-site-safety-v30-yolov8.zip`. Conserver YAML et README. Ne pas générer de nouvelle version ni augmenter les images. Le guide détaillé est dans `legacy-raw-parent/V30_MANUAL_DOWNLOAD_FR.md`.

L’API d’export anonyme a renvoyé 401. Aucune clé exploitable n’était disponible dans le notebook ; aucune clé n’a été envoyée. Le miroir de 398 images est explicitement V1, pas V30. La future V30 devra encore être auditée, harmonisée par noms de classe et regroupée avec ses anciennes sources ; elle ne sera pas un test final indépendant des modèles existants.

## Travail automatisé et vérifications humaines restantes

Automatisé : sauvegarde et contrôles SHA/CRC, inventaires des 800/1 810/2 799 objets et images, planches, consolidation des propositions IA, labels dérivés réversibles, harmonisation 0 Hardhat / 1 Person / 2 Safety Vest, détection des coordonnées invalides, hashes et rapprochements visuels ORB, contrôle de partitions, exclusion des diagnostics, tableaux, graphiques, galeries, outils d’annotation, archives et notebook.

À faire humainement avant entraînement :

1. Relire les **{removed} corrections proposées et les {ambiguous} zones ambiguës** dans la galerie ; redessiner les boîtes incorrectes. Résoudre ou laisser l’image entière en attente.
2. Relire **toutes les classes et tous les objets visibles des 999 images**, y compris les 199 sans région Vest. Ajouter les personnes, casques et gilets manquants ; confirmer réellement chaque image négative. Vérifier les relations si elles sont renseignées.
3. Réannoter les bruts récupérés sélectionnés ; ne jamais considérer leurs 242 fichiers vides comme fiables sans revue. Contrôler les deux boîtes invalides d’origine et les cas de couvre-chefs non industriels.
4. Établir les sessions/sites et les droits individuels des sources. Récupérer les parents bruts V30 si possible. Résoudre les filigranes/licences par une preuve ou une nouvelle source autorisée, sans effacer un filigrane pour prétendre résoudre le droit.
5. Constituer, annoter et sceller un **test réel indépendant**, avec plusieurs sources inédites, sans les trois vidéos diagnostiques ni les sources des modèles V1/V2/V3. Garder le test à l’écart des choix d’hyperparamètres.
6. Reconstruire une version finale après les décisions réelles : labels, listes, statistiques, reçu et SHA. Le contrôle strict ne doit devenir positif qu’après ces actions. Les outils conservent leur contrat de soumission/revue humaine ; aucun nom ou date n’est prérempli à votre place.

## Notebook Colab et validation

Le notebook `notebook/SafeVision_V4_Quality_640_Colab.ipynb` prépare un futur fine-tuning **YOLOv8s, 640 pixels**, initialisé avec une copie contrôlée de `best_v3.pt`. Tous les interrupteurs sont `False`, y compris installation, montage Drive, extraction, validation, entraînement et évaluation. Le ZIP candidat est lié par SHA-256. L’absence de validation bloque réellement la cellule d’entraînement ; changer seulement RUN_TRAIN ne suffit pas.

Configuration de départ proposée, jamais exécutée et non déclarée optimale : maximum 80 epochs, patience 15, batch 8, AdamW, lr0 0,0005, seed 42, augmentations modérées uniquement dans le train après séparation, pas de recoloration ciblée de casques. La validation sert aux choix du modèle ; le test final est exécuté une seule fois après gel du choix. Les poids existants ne sont pas écrasés ; les futurs résultats doivent être enregistrés dans un nouveau dossier.

Les contrôles locaux réellement exécutés sont consignés dans `verification/automated-checks.json`. La validation structurelle et le contrat JSON/JS sont vérifiés ; le refus strict du brouillon est testé. Aucun test GPU Colab ni résultat d’entraînement n’est rapporté. Les galeries et outils sont fournis pour l’ouverture locale ; le contrôle final des pixels et des annotations exige une intervention humaine. Aucun essai webcam n’est nécessaire pour ce travail de dataset.
'''
    (BASE/'QUALITY_REPORT_FR.md').write_text(report,encoding='utf-8')
    dump(BASE/'enrichment/additional-source-leads.json',[
        {'url':'https://www.dvidshub.net/image/7263002/okng-conducts-innovative-readiness-training',
         'source':'Oklahoma National Guard, Haden Tolbert, June 2022','declared_license':'PUBLIC DOMAIN with DVIDS use restrictions',
         'license_terms':'https://www.dvidshub.net/about/copyright','downloaded':False,
         'requires':'Actual visual inspection, pixel provenance, annotations and group-level duplicate audit before any use'},
        {'url':'https://www.nationalguard.mil/News/Article-View/Article/3053755/idaho-air-national-guard-engineers-to-build-homes-in-oklahoma/',
         'source':'Idaho Air National Guard construction, June 2022','downloaded':False,
         'requires':'Source per-photo copyright and image access were not established; do not treat article as a licensed downloaded dataset'}])


def candidate_zip():
    c=BASE/'candidate';rows=read_csv(c/'split-manifest.csv')
    files=[c/n for n in ['data.yaml','train.txt','val.txt','development_reserve.txt','split-manifest.csv',
        'release-checklist.json','diagnostic-exclusions.json','validate_release.py','README_STATUS.md',
        'LICENSE-source-CC-BY-4.0.txt','ATTRIBUTION.md']]
    for r in rows:
        files.extend([c/r['image_relpath'],c/r['label_relpath'],c/'publisher-labels-original'/Path(r['label_relpath']).name])
    archive=BASE/f'bundles/v4-quality-candidate-{len(rows)}-DRAFT-20261214.zip';archive.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in sorted(set(files)):z.write(p,'candidate/'+p.relative_to(c).as_posix())
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    return archive


def notebook(archive):
    expected=file_sha256(archive)
    s=read(BASE/'quality-summary.json')
    active=sum(s['partition_images'][k] for k in ['train','val','development_reserve'])
    cells=[]
    def md(text):cells.append({'cell_type':'markdown','metadata':{},'source':text.splitlines(True)})
    def code(text):cells.append({'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':text.splitlines(True)})
    md(f'''# SafeVision V4 — préparation qualité, YOLOv8s 640
**Brouillon bloqué : aucun entraînement ne doit commencer avec ce dataset.**
Les {active} images candidates ne sont pas vérifiées humainement. Les images de développement ne constituent pas un test indépendant.
Après la revue et le scellement d’un vrai test inédit, reconstruire le dataset, les reçus et ce notebook dans une nouvelle version.
Le ZIP est lié par SHA-256. Activer uniquement les étapes voulues ; tout est désactivé par défaut. La cellule de contrôle strict doit réussir avant tout entraînement.
''')
    code(f'''from pathlib import Path
import hashlib, json, shutil, subprocess, sys, zipfile, runpy
RUN_MOUNT = False
RUN_INSTALL = False
RUN_EXTRACT = False
RUN_VALIDATE = False
RUN_TRAIN = False
RUN_VALIDATION_EVALUATION = False
RUN_FINAL_TEST = False
MODEL_SELECTION_FROZEN = False
DATA_READY = False
ARCHIVE = Path('/content/drive/MyDrive/SafeVision-V4/{archive.name}')
EXPECTED_ARCHIVE_SHA256 = '{expected}'
EXTRACT_TO = Path('/content/safevision_v4_quality')
SOURCE_V3 = Path('/content/drive/MyDrive/SafeVision-V4/best_v3.pt')
EXPECTED_V3_SHA256 = 'cf6568100464b3ce7a212e6b3c1446805f65ed451b3083b2c920f82baa5146aa'
OUTPUT_DIR = Path('/content/drive/MyDrive/SafeVision-V4/results-v4')
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
print('Configuration chargée. DATA_READY = False. Toutes les actions sont désactivées.')
''')
    code('''if RUN_MOUNT:
    from google.colab import drive
    drive.mount('/content/drive')
if RUN_INSTALL:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'ultralytics==8.4.219'])
else:
    print('Installation désactivée ; aucun import de modèle.')
''')
    code('''if RUN_EXTRACT:
    DATA_READY = False
    assert sha(ARCHIVE) == EXPECTED_ARCHIVE_SHA256, 'Archive différente du reçu'
    assert not EXTRACT_TO.exists(), 'Dossier déjà présent : choisir un nouveau chemin, ne pas écraser'
    with zipfile.ZipFile(ARCHIVE) as z:
        members=z.infolist(); seen=set()
        assert sum(m.file_size for m in members) < 3*1024**3
        for m in members:
            name=m.filename.replace('\\\\','/')
            p=Path(name)
            assert not p.is_absolute() and '..' not in p.parts and ':' not in name
            assert name.casefold() not in seen
            assert (m.external_attr >> 16) & 0o170000 != 0o120000
            seen.add(name.casefold())
        assert z.testzip() is None
        z.extractall(EXTRACT_TO)
    DATA_ROOT = EXTRACT_TO/'candidate'
    print('Archive extraite ; aucune validation humaine implicite.')
''')
    code('''if RUN_VALIDATE:
    DATA_READY = False
    assert 'DATA_ROOT' in globals() and DATA_ROOT.is_dir(), 'Extraire le paquet vérifié d’abord'
    gate=runpy.run_path(str(DATA_ROOT/'validate_release.py'))
    # Refus attendu pour ce ZIP en brouillon. Ne pas remplacer le reçu par true.
    result=gate['inspect'](DATA_ROOT, structural=False)
    DATA_READY=bool(result['training_ready'])
    assert DATA_READY
    print(json.dumps(result,indent=2))
else:
    DATA_READY = False
    print('Validation non effectuée : entraînement bloqué.')
''')
    code('''if RUN_TRAIN:
    assert DATA_READY, 'Revue des données et test indépendant requis avant entraînement'
    assert gate['inspect'](DATA_ROOT, structural=False)['training_ready']
    assert sha(SOURCE_V3) == EXPECTED_V3_SHA256, 'Poids V3 inattendus'
    from ultralytics import YOLO
    import yaml
    import importlib.metadata as metadata
    work=Path('/content/safevision_v4_training');work.mkdir(exist_ok=False)
    initialization=work/'v3-initialization-copy.pt'
    shutil.copy2(SOURCE_V3,initialization)
    model=YOLO(str(initialization))
    assert model.task=='detect'
    assert model.model.yaml.get('scale')=='s', 'Ce checkpoint doit être YOLOv8s'
    config=yaml.safe_load((DATA_ROOT/'data.yaml').read_text())
    config['path']=str(DATA_ROOT)
    TRAINING_YAML=work/'colab-data.yaml'
    TRAINING_YAML.write_text(yaml.safe_dump(config,sort_keys=False))
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    environment={k:metadata.version(k) for k in ['ultralytics','torch','numpy']}
    (OUTPUT_DIR/'environment.json').write_text(json.dumps(environment,indent=2))
    model.train(data=str(TRAINING_YAML),imgsz=640,epochs=80,patience=15,batch=8,
        optimizer='AdamW',lr0=0.0005,seed=42,deterministic=True,workers=2,cache=False,
        mosaic=0.2,close_mosaic=10,mixup=0.0,copy_paste=0.0,degrees=3.0,
        translate=0.03,fliplr=0.5,hsv_h=0.01,hsv_s=0.2,hsv_v=0.15,
        project=str(OUTPUT_DIR),name='yolov8s-v4-640',exist_ok=False)
    assert sha(SOURCE_V3)==EXPECTED_V3_SHA256, 'La source V3 doit rester intacte'
else:
    print('Entraînement désactivé. Aucun modèle chargé.')
''')
    code('''if RUN_VALIDATION_EVALUATION:
    assert DATA_READY and RUN_TRAIN
    model.val(data=str(TRAINING_YAML),split='val',imgsz=640)
if RUN_FINAL_TEST:
    assert DATA_READY and MODEL_SELECTION_FROZEN, 'Geler le choix du modèle avant le test final'
    assert gate['inspect'](DATA_ROOT, structural=False)['training_ready']
    assert 'test' in config, 'Aucun test final scellé dans ce paquet'
    model.val(data=str(TRAINING_YAML),split='test',imgsz=640)
else:
    print('Aucune métrique de validation ou de test produite.')
''')
    md('''Avant une V4 : contrôler les annotations et droits, résoudre les sources, exclure les trois vidéos diagnostiques entières, sceller un test réel inédit, reconstruire une nouvelle version et son reçu. Les augmentations doivent se produire uniquement dans le train après séparation par source. Aucun résultat de ce notebook n’est revendiqué : toutes les cellules sont non exécutées dans le fichier livré.
''')
    value={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python'},'safevision':{'status':'draft_dataset_blocked','training_performed':False}},'nbformat':4,'nbformat_minor':5}
    dest=BASE/'notebook/SafeVision_V4_Quality_640_Colab.ipynb';dump(dest,value)
    shutil.copy2(dest,ROOT/'notebooks/SafeVision_V4_Quality_20261214_Colab.ipynb')


def frozen():
    before=read(BASE/'preflight.json');changed=[]
    for key in ['application_sha256','weights_sha256']:
        for name,expected in before[key].items():
            if file_sha256(ROOT/name)!=expected:changed.append(name)
    extra={OLD/'original-backup/PPE-Dataset.zip':before['original_archive_sha256'],
        OLD/'v4-candidate-20261213.zip':before['previous_candidate_bundle_sha256'],
        OLD/'candidate/split-manifest.csv':before['previous_candidate_manifest_sha256'],
        ROOT/'NOTICE.md':before['notice_sha256']}
    for path,expected in extra.items():
        if file_sha256(path)!=expected:changed.append(str(path))
    with zipfile.ZipFile(OLD/'original-backup/PPE-Dataset.zip') as z:
        bad=z.testzip();original_members=len(z.infolist())
    assert not changed and bad is None
    value={'application_files_unchanged':len(before['application_sha256']),
        'weight_files_unchanged':len(before['weights_sha256']),'original_archive_sha256_unchanged':True,
        'original_archive_crc_ok':True,'original_archive_members':original_members,
        'previous_candidate_archive_and_manifest_unchanged':True,'notice_unchanged':True,
        'changed_files':changed,'training_performed':False,'model_inference_performed':False}
    dump(BASE/'verification/frozen-inputs.json',value)
    return value


def preparation_zip():
    files=[p for p in BASE.rglob('*') if p.is_file() and not any(x in ['bundles','.matplotlib-cache','__pycache__'] for x in p.relative_to(BASE).parts)
        and p.name!='PREPARATION_MANIFEST.json']
    manifest={'status':'preparation_not_ready_for_training','human_reviews_created':0,'training_performed':False,
        'files':{p.relative_to(BASE).as_posix():file_sha256(p) for p in files}}
    dump(BASE/'PREPARATION_MANIFEST.json',manifest);files.append(BASE/'PREPARATION_MANIFEST.json')
    archive=BASE/'bundles/v4-quality-review-complete-DRAFT-20261214.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in sorted(files):z.write(p,'v4-quality-20261214/'+p.relative_to(BASE).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None;members=len(z.infolist())
    dump(BASE/'bundles/archive-verification.json',{'archives':[
        {'file':str(p.relative_to(BASE)),'bytes':p.stat().st_size,'sha256':file_sha256(p),'crc_ok':True}
        for p in sorted((BASE/'bundles').glob('*.zip'))],
        'full_review_members':members,'training_performed':False})
    return archive


def main():
    write_receipt();report();archive=candidate_zip();notebook(archive);frozen()
    print('Candidate archive and inert notebook prepared. Full review archive is built after automated checks.')


if __name__=='__main__':main()
