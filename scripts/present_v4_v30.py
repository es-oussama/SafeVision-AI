"""Generate auditable tables, figures, review instructions and the final report."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import re

from PIL import Image,ImageDraw

from prepare_v30_intake import BASE,PREVIOUS,ROOT,dump
from review_v30_sources import read,table
from finalize_v4_quality import read_csv
from stage_v4_dataset import parse_labels,relative_box
from present_v4_quality import STYLE

NAMES=['Hardhat','Person','Safety Vest']

def main():
    rows=read_csv(BASE/'candidate/split-manifest.csv');raw=read(BASE/'review/v30-proposed-images.json')
    decisions=read(BASE/'review/equipment-decisions.json');changes=read_csv(BASE/'review/proposed-corrections.csv')
    split=defaultdict(Counter);class_images=Counter();sizes=defaultdict(list);image_rows=[]
    for r in rows:
        image=BASE/'candidate'/r['image_relpath']
        with Image.open(image) as im:w,h=im.size
        boxes=parse_labels((BASE/'candidate'/r['label_relpath']).read_text(),3)
        c=Counter(b['class_id'] for b in boxes);split[r['split']].update(c);class_images.update(c.keys())
        for b in boxes:
            bw=b['xywh'][2]*w;bh=b['xywh'][3]*h
            sizes[b['class_id']].append(math.sqrt(bw*bh)*640/max(w,h))
        image_rows.append({'image':r['image_relpath'],'split':r['split'],'source':r['source_dataset'],
            'source_group':r['source_group'],'width':w,'height':h,'boxes':len(boxes),
            'hardhat':c[0],'person':c[1],'safety_vest':c[2],'human_verified':False})
    counts=Counter();[counts.update(c) for c in split.values()]
    class_rows=[]
    for cls in range(3):
        v=sorted(sizes[cls]);n=len(v)
        class_rows.append({'class_id':cls,'class_name':NAMES[cls],'draft_boxes':counts[cls],
            'images_with_class':class_images[cls],'train_boxes':split['train'][cls],'val_boxes':split['val'][cls],
            'median_equivalent_side_px_at_640_letterbox':round((v[n//2]+v[(n-1)//2])/2,2),
            'below_16px':sum(a<16 for a in v),'below_32px':sum(a<32 for a in v),
            'ground_truth_human_verified':False})
    table(BASE/'statistics/classes.csv',class_rows);table(BASE/'statistics/images.csv',image_rows)
    table(BASE/'statistics/partitions.csv',[
       {'split':'train','images':sum(r['split']=='train' for r in rows),'status':'draft labels, source verification pending'},
       {'split':'val','images':sum(r['split']=='val' for r in rows),'status':'draft labels, source verification pending'},
       {'split':'test_reserved','images':25,'status':'new documented sources, all annotations missing'}])
    source_rows=[]
    for group,values in itertools_groups(rows).items():
        source_rows.append({'source_group':group,'images':len(values),'split':values[0]['split'],
            'capture_session_human_verified':False,'rights_human_verified':False,'source_dataset':values[0]['source_dataset']})
    table(BASE/'statistics/source-groups.csv',source_rows)
    table(BASE/'review/source-review-template.csv',({**r,'reviewer':'','reviewed_at':'','evidence':'',
        'approved_for_training':False} for r in source_rows))
    stats=read(BASE/'candidate-summary.json')
    stats.update(status='NOT_READY_FOR_TRAINING',classes_draft={NAMES[k]:counts[k] for k in range(3)},
        draft_boxes=sum(counts.values()),v30_review_images=717,v30_retained_drafts=122,v30_recoverable_holds=595,
        original_label_rows=5570,target_source_boxes=2146,filtered_target_empty_images=200,
        source_empty_label_files=52,source_coordinate_errors=0,
        ai_equipment_decisions=dict(Counter(r['decision'] for r in decisions)),
        proposed_object_changes=len(changes),proposed_row_removals=31,proposed_reclassifications=2,
        proposed_missing_object_additions=2,training_performed=False,model_inference_performed=False,
        application_modified=False,existing_weights_modified=False,source_originals_modified=False,
        finalized_at_utc=datetime.now(timezone.utc).isoformat())
    dump(BASE/'quality-summary.json',stats)

    os.environ['MPLCONFIGDIR']=str(BASE/'.matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plots=BASE/'plots';plots.mkdir(exist_ok=True)
    plt.rcParams.update({'figure.dpi':150,'font.size':10})
    fig,axes=plt.subplots(1,2,figsize=(11,4));x=np.arange(3)
    axes[0].bar(x-.18,[split['train'][k] for k in range(3)],.36,label='Train, brouillon',color='#316dba')
    axes[0].bar(x+.18,[split['val'][k] for k in range(3)],.36,label='Validation, brouillon',color='#42a79e')
    axes[0].set_xticks(x,NAMES);axes[0].set_ylabel('Boîtes');axes[0].legend()
    vals=[791,192,25];labels=['Train','Validation','Test réservé\nà annoter']
    bars=axes[1].bar(labels,vals,color=['#316dba','#42a79e','#f3ca78']);bars[-1].set_hatch('//')
    for b,n in zip(bars,vals):axes[1].text(b.get_x()+b.get_width()/2,n+8,str(n),ha='center')
    axes[1].set_ylabel('Images');axes[1].set_ylim(0,900)
    fig.suptitle('983 candidats annotés en brouillon + 25 images de test sans référence complète')
    fig.tight_layout();fig.savefig(plots/'classes-and-partitions.png');plt.close(fig)

    fig,ax=plt.subplots(figsize=(10,4));cats=['Conservées en brouillon','Ambiguës / minuscules','Retrait de classe proposé','Reclassement Person proposé']
    values=[737,228,31,2];bars=ax.barh(cats,values,color=['#438a70','#d1a247','#b45949','#547fba']);ax.invert_yaxis()
    for b,n in zip(bars,values):ax.text(n+5,b.get_y()+b.get_height()/2,str(n),va='center')
    ax.set_xlim(0,820);ax.set_xlabel('Régions fournisseur H / V, examen assisté par IA')
    ax.set_title('998 régions de casque/gilet vues ; deux omissions ajoutées séparément à W0546')
    fig.tight_layout();fig.savefig(plots/'v30-review-decisions.png');plt.close(fig)

    fig,ax=plt.subplots(figsize=(10,4));data=[sizes[c] for c in range(3)]
    ax.hist(data,bins=[0,8,16,24,32,48,64,96,128,192,320,640],label=NAMES,alpha=.8)
    ax.set_xlabel('Côté équivalent de la boîte à 640 px, ratio natif préservé');ax.set_ylabel('Boîtes en brouillon')
    ax.set_title('Petits objets : ne pas confondre pixel valide et objet identifiable');ax.legend()
    fig.tight_layout();fig.savefig(plots/'object-size-distribution.png');plt.close(fig)

    density=read(BASE/'comparison/recovery-summary.json')
    fig,ax=plt.subplots(figsize=(9,4));x=np.arange(3)
    ax.bar(x-.18,[density['source_boxes_on_identical_images_v1'].get(str(c),0) for c in range(3)],.36,label='Labels bruts V1',color='#828b99')
    ax.bar(x+.18,[density['source_boxes_on_identical_images_v30'].get(str(c),0) for c in range(3)],.36,label='Labels fournisseur V30',color='#316dba')
    ax.set_xticks(x,NAMES);ax.set_ylabel('Boîtes fournisseur');ax.legend()
    ax.set_title('261 images identiques : densité de labels, aucun score de qualité / Recall')
    fig.tight_layout();fig.savefig(plots/'identical-image-label-density.png');plt.close(fig)

    examples=BASE/'review/examples';examples.mkdir(exist_ok=True)
    chosen=['W0004','W0055','W0113','W0193','W0546','W0548','W0703','W0711']
    for r in raw:
        if r['review_id'] not in chosen:continue
        with Image.open(r['image_path']) as im:im=im.convert('RGB')
        d=ImageDraw.Draw(im)
        for obj in r['proposed_objects']:
            col=['#e8b331','#23c2df','#ed6ec1'][obj['class_id']];d.rectangle(obj['bbox'],outline=col,width=max(2,im.width//500))
            d.text((obj['bbox'][0]+2,max(0,obj['bbox'][1]-12)),NAMES[obj['class_id']]+' '+obj['id'],fill=col,stroke_width=1,stroke_fill='#101723')
        im.save(examples/(r['review_id']+'-draft.jpg'),quality=95)
    report(stats,class_rows,len(source_rows))
    write_guide()
    write_attribution()
    (BASE/'index.html').write_text('<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SafeVision V4 — préparation V30</title><style>'+STYLE+'</style><main><h1>SafeVision V4 — préparation V30 du 14 décembre 2026</h1><p class="warn"><strong>983 images candidates : 791 Train, 192 Validation.</strong> Les 25 photos de test sont réservées à part et restent à annoter. Aucun entraînement exécuté. Aucune validation humaine créée. Ce lot est un brouillon de préparation, pas une version autorisée pour entraîner.</p><ul><li><a href="QUALITY_REPORT_FR.md">Bilan de qualité détaillé</a></li><li><a href="REVIEW_GUIDE_FR.md">Étapes humaines et passage vers Colab</a></li><li><a href="review/v30-gallery.html">Galerie des 717 images V30 : avant / propositions</a></li><li><a href="v30-annotation-pack/annotation.html">Outil de correction V30, 717 images</a></li><li><a href="candidate-annotation-pack/annotation.html">Outil de revue des 983 candidats Train / Validation</a></li><li><a href="review/independent-test-gallery.html">25 photos de test, 3 projets documentés</a></li><li><a href="test-annotation-pack/annotation.html">Annoter le test sans prédictions de modèles</a></li><li><a href="review/proposed-corrections.csv">35 modifications de brouillon</a></li><li><a href="review/holding-manifest.csv">595 images V30 en attente, motifs conservés</a></li><li><a href="statistics/classes.csv">Statistiques par classe</a></li><li><a href="comparison/legacy-reuse-v30.csv">Suivi de récupération des 2 799 anciennes images</a></li><li><a href="comparison/raw-v1-reuse-v30.csv">Suivi des 398 images brutes récupérées</a></li><li><a href="colab/SafeVision_V4_YOLOv8s_640_DRAFT.ipynb">Notebook Colab, actions désactivées</a></li><li><a href="verification/automated-checks.json">Résultats des contrôles locaux</a></li><li><a href="ATTRIBUTION_AND_PROVENANCE.md">Sources, licences déclarées et attributions</a></li></ul><img style="max-width:100%" src="plots/classes-and-partitions.png" alt="Distribution des boîtes et partitions"><img style="max-width:100%" src="plots/v30-review-decisions.png" alt="Décisions assistées en brouillon"><p>Les originaux et les poids existants restent dans leurs dossiers, inchangés. Les variantes et les scènes proches demeurent dans une seule partition connue.</p></main></html>',encoding='utf-8')
    print('Statistics, four plots, eight examples, French report and review index written.',flush=True)

def itertools_groups(rows):
    out=defaultdict(list)
    for r in rows:out[r['source_group']].append(r)
    return out

def report(s,classes,groups):
    class_table='\n'.join(f'| {r["class_name"]} ({r["class_id"]}) | {r["train_boxes"]} | {r["val_boxes"]} | {r["draft_boxes"]} | {r["images_with_class"]} |' for r in classes)
    checks=read(BASE/'verification/automated-checks.json') if (BASE/'verification/automated-checks.json').exists() else None
    validation=f'{len(checks["checks"])} contrôles locaux réussis, détaillés dans `verification/automated-checks.json`.' if checks else 'Les résultats des contrôles exécutés sont consignés dans `verification/automated-checks.json` après leur exécution.'
    text=f'''# SafeVision AI — bilan de préparation V4 intégrant la V30

Date du lot : 14 décembre 2026. Travail dans `D:\\SafeVision-AI`, sans nouvel entraînement, sans inférence de détecteur, sans changement de l’application ou des poids V1/V2/V3. **Statut : NOT_READY_FOR_TRAINING.** Aucun nom de relecteur, date de signature ou seconde revue humaine n’a été créé.

## Résultat concret et périmètre

Le dossier contient **983 candidats annotés en brouillon** : les **861 candidats précédents et 122 images V30** retenues par tri assisté. La partition proposée est **791 Train et 192 Validation**. Une **réserve de test de 25 photos réelles, provenant de trois séries USACE de 2025**, est physiquement séparée ; ses annotations complètes ne sont pas encore disponibles.

Ces 983 candidats ne sont pas 983 images certifiées. Les 122 nouvelles images passent un filtre conservateur après la revue IA ; chaque annotation et chaque droit individuel restent à vérifier humainement. Les **595 autres images V30** sont conservées dans une file de récupération avec raisons, sans exclusion définitive. Toutes les 2 799 anciennes images et les 398 images brutes récupérées restent conservées dans les lots précédents.

L’archive destinée à Colab porte explicitement `DRAFT`. Le notebook laisse l’installation, l’extraction, l’entraînement et l’évaluation désactivés. Son contrôle strict interdit de lancer le Fine-tuning tant que les références humaines et les preuves de provenance ne sont pas réunies.

## Intégrité de la V30 et harmonisation

Archive originale fournie : `datasets/v30-raw/Construction Site Safety.v30-raw-images_latestversion.yolov8.zip`. Copie intacte dans `original-backup/construction-site-safety-v30-yolov8.zip`. **82 155 119 octets**, SHA-256 **`8c625bac61da55a81e89262f9518d5f82cacf058e18b37231c4e4f244e4370b8`** ; contrôle CRC passé. Extraction sûre de **1 437 fichiers**, dont **717 JPEG et 717 TXT**. Chaque fichier extrait figure avec son SHA dans `original-backup/extraction-manifest.json`.

L’export comporte **25 classes**, et non trois. Le remappage a été fait par le nom des classes : **Hardhat source 2 → 0 ; Person source 8 → 1 ; Safety Vest source 11 → 2**. Les 22 autres classes restent dans les fichiers originaux. `NO-Hardhat` et `NO-Safety Vest` ne sont transformés ni en objets positifs ni en boîtes Person extrapolées.

L’audit trouve **5 570 lignes structurellement valides**, dont **2 146 boîtes des classes cible** : **574 Hardhat, 1 148 Person, 424 Safety Vest**. Il ne trouve pas d’erreur de coordonnées selon sa tolérance numérique. **52 fichiers source sont vides**, mais **200 images n’ont plus aucun label après filtrage des trois classes**. Ces deux nombres désignent des situations différentes. Aucun de ces vides n’a été déclaré négatif confirmé.

Le YAML fournisseur utilise `../train/images` alors que l’extraction place `train/images` sous sa propre racine. Le premier audit, conservé dans `audit/source`, échoue sur cette résolution de chemins ; il ne signifie pas que le dataset est vide. L’audit correct `audit/v30-rebased` rebase les chemins en mémoire, sans toucher au YAML original. Le nouveau YAML portable utilise les trois classes harmonisées. Le notebook prépare un YAML d’exécution distinct avec chemin absolu dans Colab.

La [fiche Roboflow V30](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/30) et le README déclarent **CC BY 4.0**, 717 images et aucun ajout d’augmentation lors de cet export. Des collages, répétitions ou effets miroir sont néanmoins déjà visibles dans certains fichiers source : « sans augmentation à l’export V30 » ne certifie pas qu’aucune transformation n’a jamais été appliquée en amont. Aucun de ces effets n’a été créé ici. Des filigranes Shutterstock, Alamy, Getty ou crédits tiers nécessitent une vérification de droits ; les images signalées ne sont pas ajoutées aux candidats.

## Examen visuel et corrections assistées

Examen réellement effectué : **30 planches de contexte couvrant les 717 images**, **21 planches de recadrages couvrant 574 régions Hardhat et 424 régions Vest**, puis **13 vues originales ciblées**. Ce parcours n’est pas une relecture humaine exhaustive en pleine résolution de chaque objet. Les planches, décisions et observations natives sont enregistrées dans `review/`.

Sur les 998 régions d’équipement fournisseur : **737 sont conservées en brouillon**, **228 restent ambiguës ou trop petites**, **31 retraits de classe sont proposés** et **deux boîtes Hardhat sont proposées en Person**. Les 31 retraits concernent **9 Hardhat et 22 Vest**. Deux objets manquants ont été ajoutés en brouillon dans W0546 : **un casque blanc et un gilet distinct sous le harnais**, après inspection de la grille de coordonnées native. Au total : **35 modifications proposées**, tracées par objet, ancienne/nouvelle classe, coordonnées et raison dans `review/proposed-corrections.csv`.

Exemples à vérifier :

- **W0103 / H0171-H0172** : boîtes de corps entiers étiquetées Hardhat. Reclassement Person proposé ; l’image reste en attente pour reprendre le comptage et les chevauchements.
- **H0196/H0197/H0533** : casques de vélo identifiables ; **H0203/H0204/H0538** : cheveux/couvre-chef sans casque de sécurité identifiable. Retraits proposés, source intacte.
- **G0171/G0172 et G0390/G0391** : vêtements ordinaires dans les scènes d’échelle ; **G0330/G0331** : la vue originale montre une tenue bleue à empiècement rose, pas un gilet distinct.
- **W0546** : propositions de casque `[566,81,689,186]` et de gilet `[499,194,694,421]` dans l’original 1 280 × 720. Relations proposées au seul porteur visible, sans signature humaine. **W0544** reste signalée pour son équipement potentiellement manquant.
- **W0531** : véritable casque noir/gris sombre, mais nature du vêtement sous harnais et limites des personnes tronquées à arbitrer ; image conservée en attente.
- **W0698** : le casque est masqué par l’échelle et la boîte fournisseur vise l’échelle. Aucune forme de casque invisible n’a été reconstruite.
- **W0013** : le contrôle natif confirme que les Person encadrent des jambes humaines ; le chien n’est pas étiqueté Person. Aucune suppression de Person sur cette suspicion de miniature.
- **W0558/W0600/W0683** : hauts fluorescents à manches, parfois ouverts, pouvant relever de vêtements de sécurité spécifiques. Ils restent ambigus ; pas de suppression systématique sur la seule présence de manches ou de bandes.

Les originaux des 717 labels à 25 classes sont également copiés dans `v30-review/source-labels-original`. Les décisions restent dans le JSON éditable et les dérivés. Les images avec région `ignore` sont retenues en attente, car YOLO ne sait pas ignorer une zone arbitraire dans un TXT de détection standard. Les 200 TXT filtrés vides générés lors du premier passage sont isolés sous `v30-review/empty-labels-unconfirmed`, avec journal ; ils ne figurent dans aucune liste active.

Les nouveaux candidats contiennent **8 tags IA de casque sombre répartis sur 4 images**, dont une teinte noire/grise et plusieurs bleus sombres. Ce n’est ni un inventaire exhaustif de tous les casques sombres du lot, ni une vérification humaine des couleurs. Les dos, occultations et travailleurs minuscules restent des priorités de revue. Le minuscule n’est jamais converti en « pas de personne » ; les régions de moins de 10 pixels sont mises en attente pour contrôle, sans suppression définitive des objets éloignés.

## Comparaison aux 2 799 images et aux 398 bruts

**261 images V30 ont exactement les mêmes octets que des images du lot brut V1 récupéré.** Trois rapprochements supplémentaires sont compatibles avec une équivalence plein cadre après redimensionnement/recompression : **264 des 398 bruts** ont ainsi un rapprochement V30 confirmé par octets ou proposé par similarité plein cadre. Les **134 autres** restent dans le pool de récupération à réannoter, pas dans une liste de rejet définitif.

Sur les 261 entrées strictement identiques, les labels fournisseur passent de **111/29/14 boîtes H/P/V en V1** à **208/376/140 en V30**. Cela montre une différence de densité d’annotations et impose une revue des omissions anciennes ; **cela ne mesure pas une amélioration de Precision ou de Recall**. Aucune prédiction YOLO n’est utilisée comme référence.

Les noms et les points ORB fournissent aussi des candidats de parents ou de scènes communes aux anciennes images augmentées. Les registres complets sont `comparison/parent-links.csv`, `legacy-reuse-v30.csv` (2 799 lignes) et `raw-v1-reuse-v30.csv` (398 lignes). Les scores ORB restent des indices automatiques à examiner : une correspondance peut porter sur un texte, une forme répétée ou un fragment commun. Aucun parent complet de mosaïque n’a été reconstruit/certifié ; aucune ancienne mosaïque n’a été ajoutée pour gonfler le volume.

Les **146 anciens labels vides et les 10 coïncidences multiclasses** restent traçables dans les audits et revues des lots précédents. Le nouveau lot natif ne les transforme pas automatiquement en annotations correctes. Un ancien fichier vide dispose d’un lien vers un parent V30 candidat, à vérifier ; ce n’est pas une correction certifiée de tous les 146 cas. Les dix cas historiques restent hors du nouveau Train sous leur forme augmentée. La V30 ne contient aucune paire de boîtes multiclasses strictement coïncidentes dans la tolérance de 0,01 pixel ; elle contient d’autres erreurs sémantiques décrites plus haut.

## Séparation, doublons et test indépendant

Les anciennes partitions V30 sont **521/114/82**. Le lot local V27 contient **2 603/114/82** images, avec augmentations/mosaïques historiques. Les labels de classes cible des anciens Validation/Test coïncident en nombre avec ceux de la V30 ; les images partagent la collection. **Les 82 fichiers nommés test dans la V30 ne sont pas un test indépendant des modèles existants.**

Les modèles présents sont **V1/V2/V3**, avec des copies de V1 ; aucun poids V4 n’existe. V1/V2/V3 ont des arguments d’apprentissage sur `/content/PPE-Dataset/data.yaml`, avec initialisation YOLOv8 préentraînée. Pour la future V4 initialisée depuis V3, toute la collection Roboflow V1/V27/V30 est donc traitée comme **un groupe conservateur réservé au Train**.

Les 861 candidats précédents sont tous conservés : 669 restent Train, 97 restent Validation, et les 95 de l’ancienne réserve de développement deviennent Validation, **sans les présenter comme un nouveau test final**. Avec 122 V30 ajoutées au Train :

| Usage | Images | Annotation / indépendance |
|---|---:|---|
| Train | 791 | Brouillons, collection RF unique conservatrice et groupes publics précédents |
| Validation | 192 | Brouillons ; provenance de session des images publiques encore à confirmer |
| Test réservé | 25 | Trois projets USACE 2025 distincts, toutes annotations à créer |

Sur l’ensemble de 1 008 images candidat + réserve : environ **78,5 % / 19,0 % / 2,5 %**. Le souhait 70/15/15 n’est pas forcé : il faudrait des sources indépendantes supplémentaires, pas déplacer artificiellement des variantes corrélées. Les groupes de source connus ne traversent pas les partitions ; les {groups} groupes de Train/Validation comprennent néanmoins des identifiants provisoires qui ne prouvent pas tous une session de capture indépendante. Cette limite reste bloquante pour une validation finale stricte.

Contrôles réellement exécutés : **0 doublon exact octets/pixels** parmi les 983 candidats et les 25 photos réservées ; **7 paires proches dHash ≤ 3**, toutes dans une même partition et un même groupe connu. Ces paires ne sont pas supprimées aveuglément : une paire publique représente notamment un changement avec/sans gilet. Dans la V30 complète : **34 paires proches**, dont 22 traversaient les partitions fournisseur ; les nouveaux candidats RF sont tous dans Train.

Les 25 images réservées ont été comparées par SHA/pixels et dHash aux **4 917 images originales inventoriées** : **122 925 comparaisons**, **0 égalité et 0 candidat dHash ≤ 3**. Le contrôle ORB contre les **999 images de la source publique 2026** a exécuté **24 975 comparaisons** et produit six alertes. Les six paires ont été réellement examinées : scènes différentes, et **seulement 5 à 10 descripteurs cibles uniques** pour 12 à 21 appariements, révélant un problème d’appariements multiples vers le même descripteur. Toutes échouent à un minimum de 12 correspondances distinctes. La décision visuelle est **IA, pas humaine**, et reste consultable dans `review/orb-followups` et `leakage/test-public-orb-adjudication.json`. **Aucune fuite confirmée observée** ; cela ne prouve pas l’absence de tout recadrage inconnu ou d’une provenance cachée.

La réserve fixe contient : **6 photos Natomas**, **5 Louisville VA**, **14 Pittsburgh Saw Mill Run**. Auteurs, URLs, octets, dimensions et SHA sont enregistrés. Ces séries de 2025 sont postérieures à l’export RF d’avril 2023 et aux sources COCO 2017 déclarées des préentraînements connus. La réserve est indépendante **des sources d’entraînement connues et des nouveaux candidats**, avec les limites de contrôle de provenance ci-dessus ; aucune garantie sur un corpus non divulgué n’est inventée. La future V4 doit conserver exactement les mêmes sources hors Train/Validation. Les images ont été sélectionnées en séries complètes par sujet/provenance, sans lire de sortie des modèles.

**Le test final n’est pas encore exploitable : 25 références humaines manquent.** Trois projets restent peu nombreux pour conclure sur toutes les industries, caméras, couleurs et éclairages. Le JSON de test contient des listes de boîtes vides en brouillon, avec `confirmed_empty=null`, et aucun TXT YOLO vide n’est créé pour ces images. Le YAML d’apprentissage n’a volontairement pas de clé `test` avant export des références complètes. Les autres réserves photographiques précédentes (dont le travailleur au casque noir sur le Dali) restent conservées à part pour enrichissement/revue ; le casque de musée isolé ne doit pas être confondu avec une scène industrielle de test.

Les **30 images de diagnostic et leurs trois vidéos source** restent exclues de Train, Validation et test final. La liste d’exclusion est recopiée sans changement. Les hash excluent les fichiers exacts ; l’exclusion de tout extrait recadré ou recompressé d’une source anonyme nécessite encore une vérification de provenance.

## Statistiques du candidat

Toutes les quantités ci-dessous sont des **boîtes en brouillon**, pas des annotations de référence certifiées. Les 25 images réservées de test n’ont pas de distribution par classe connue et ne sont pas comptées comme zéro objet.

| Classe | Train | Validation | Total | Images avec classe |
|---|---:|---:|---:|---:|
{class_table}

Total : **{s['draft_boxes']} boîtes**, dont **425** sur les 122 nouvelles images V30. Les distributions, tailles équivalentes à 640 px avec ratio natif conservé, regroupements et tableaux par image figurent dans `statistics/`. Quatre graphiques et huit exemples annotés en brouillon sont fournis. Les exemples W0546 et W0548 illustrent respectivement une omission proposée et un vêtement proposé hors classe.

## Vérifications humaines avant entraînement

1. Relire toutes les classes et toutes les limites des 983 candidats ; une revue de la seule classe Vest ne garantit pas les Person/Hardhat. Vérifier les deux additions W0546 et la convention des vêtements à manches, gilets spécialisés/flottabilité et harnais.
2. Résoudre ou conserver en quarantaine les 228 régions ambiguës et les 595 images V30 non retenues. Examiner le registre de fonds industriels avant de confirmer des scènes sans personne ni équipement cible. Ne jamais considérer un TXT vide comme une preuve d’absence.
3. Documenter les origines individuelles, droits de réutilisation, scènes/sessions communes et origine réelle/générée des données publiques 2026 ; écarter temporairement les cas sans preuves suffisantes. Les partitions actuelles sont une préparation, pas une certification de ces provenances.
4. Annoter les 25 photos de test sans prédictions des modèles, appliquer la même convention visible, confirmer explicitement les vrais négatifs, faire la revue prévue par l’outil et sceller la réserve avant de comparer V1/V2/V3 puis V4.
5. Après réexport des JSON réellement signés, reconstruire les labels et les manifestes, contrôler de nouveau les groupes/doublons et régénérer l’archive. Ne pas transformer le reçu en `ready` par simple changement de booléens.

L’outil existant distingue brouillon, soumission et statut vérifié ; son statut vérifié exige un annotateur et un second relecteur distinct. Aucune signature n’est préremplie et aucune seconde revue fictive n’est créée. Les preuves de licence ou de provenance restent des tâches de vérification séparées de la validation des boîtes.

## Colab et contrôles de livraison

Le notebook `colab/SafeVision_V4_YOLOv8s_640_DRAFT.ipynb` prépare un **Fine-tuning YOLOv8s, 640 px, depuis une copie intacte de best_v3.pt**, avec contrôle du SHA et des trois noms de classes. Il n’écrit jamais les poids du projet. Les augmentations, lorsqu’elles seront autorisées, s’appliqueront uniquement à Train après séparation des sources. Validation et test ne seront pas augmentés. Le test final restera hors sélection des hyperparamètres.

{validation} Les contrôles portent sur l’archive source et l’extraction, les sources figées, classes/coordonnées, copies, exclusion des diagnostics, cohérence des partitions, contrats JSON réellement embarqués dans HTML, absence de signatures, absence de faux négatifs vides exposés et refus du mode strict. Le contrôle strict doit **refuser ce brouillon**, ce qui est le comportement attendu. Les résultats CRC/SHA de l’archive finale et les vérifications des gardes du notebook sont publiés séparément dans `bundles/archive-verification.json`.

**Aucun résultat de Precision, Recall, F1, mAP ou entraînement V4 n’a été calculé ou inventé dans ce travail.** Les nombres décrivent les fichiers, boîtes fournisseur et décisions de préparation réellement produits. Le lot final validé ne sera déclaré prêt qu’après les vérifications humaines et de provenance encore ouvertes.
'''
    (BASE/'QUALITY_REPORT_FR.md').write_text(text,encoding='utf-8')

def write_guide():
    (BASE/'REVIEW_GUIDE_FR.md').write_text('''# Revue des données et passage vers Colab

Ouvrir `index.html` localement. Aucun serveur et aucun envoi d’images ne sont nécessaires. Les outils copiés n’utilisent ni réseau ni prédictions. Ne pas confondre la proposition fournisseur/IA avec une référence vérifiée.

1. `v30-annotation-pack/annotation.html` : comparer et corriger les 717 originaux. Le JSON importable est `annotations-ai-draft.json` dans le même dossier ; images sous `v30-review/images`. Les 595 images non retenues restent récupérables. Conserver la convention commune explicite ; arbitrer hauts fluorescents à manches, gilets de flottabilité, occultations et personnes tronquées.
2. `candidate-annotation-pack/annotation.html` : relire les 983 candidats de toutes les classes. Les images sont les copies intactes sous `candidate/images/all`. Exporter les JSON réels ; les noms et dates de signature doivent venir des personnes qui ont effectivement travaillé. Le statut vérifié de l’outil existant demande deux personnes distinctes. Aucun bouton de ce paquet ne signe automatiquement.
3. `test-annotation-pack/annotation.html` : créer toutes les boîtes des 25 photos réelles réservées. Les listes vides actuelles sont inconnues, pas des scènes vides confirmées. Ne pas utiliser V1/V2/V3/V4 pour fabriquer la référence de test. Une vraie scène négative doit être confirmée après inspection des travailleurs éloignés, cabines et équipements hors porteur.
4. `review/source-review-template.csv` : renseigner les preuves de capture/session, droits individuels et nature réelle/générée. Une famille de frames, ses recadrages et ses augmentations doivent rester dans une seule partition. Les inconnus restent en attente ; ne pas forcer 70/15/15 en dispersant une même scène.
5. Reconstituer une version de publication distincte à partir des vrais exports vérifiés, sans écraser ce paquet ni les originaux. Le programme `colab/compile_verified_labels.py` automatise les labels YOLO, listes Train/Validation/Test, manifestes et hash uniquement après réussite du contrat strict de l’outil et lecture d’une vraie revue de sources. Le formulaire `review/source-review-template.json` reste non signé et non approuvé. Il exige preuves de capture et droits, origine réelle/générée, noms/dates réellement fournis. Le programme ne signe aucune image et refuse les JSON actuels en brouillon avant de créer un dossier. Toute image avec objet `ignore` doit être résolue ou retirée de la sélection avec justification ; ne pas supprimer simplement cette boîte et considérer la zone comme négative.
6. Régénérer le paquet Colab de la version revue. Le notebook fourni laisse toutes les actions désactivées et refuse le reçu NOT_READY_FOR_TRAINING. Le code de Fine-tuning ne s’exécute qu’après passage du validateur strict ; ne pas contourner cette étape en fabriquant des signatures ou en cochant des booléens.

Le corpus réservé de test n’est actuellement que de 25 images / trois projets. L’enrichir avec d’autres sites/caméras, casques vraiment noirs, faibles éclairages, occultations et dos, en conservant leurs groupes indépendants avant augmentation. Les autres photos conservées dans le lot précédent restent une ressource de revue, pas des références certifiées.

L’archive d’origine V30, ses 25 classes et toutes les anciennes données restent inchangées sur D:. `candidate/data.yaml` n’expose actuellement que Train/Validation pour éviter d’évaluer les photos de test comme de faux négatifs sans labels.
''',encoding='utf-8')

def write_attribution():
    intake=read(BASE/'independent-test/intake.json');parts=['# Sources et attributions\n',
      'Licences déclarées par les sources, vérifiées sur les README/pages publiques. Les droits individuels des images de collection et leur contexte de réutilisation restent à contrôler. Aucun crédit de photographe ne constitue une signature de relecture.\n',
      '- Roboflow Universe Projects — Construction Site Safety V30, CC BY 4.0 déclaré : https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/30 . Classes 2/8/11 remappées en 0/1/2 ; tri et corrections IA en brouillon enregistrés. Originales intactes.\n',
      '- Les 861 candidats publics précédents proviennent d’Ultralytics Construction-PPE novembre 2026, CC BY 4.0 déclaré ; les crédits et preuves du lot précédent sont conservés dans `datasets/v4_20261214_quality/ATTRIBUTION_AND_PROVENANCE.md`. Origine réelle/générée et droits par image à établir.\n',
      '- Anciennes versions RF V27 et bruts V1 : même collection générale, archives et registres conservés ; pas de droit individuel inventé à partir de la seule licence générale.\n',
      '- Licence CC BY 4.0 : https://creativecommons.org/licenses/by/4.0/ . Les modifications de brouillon sont décrites dans le journal, sans prétendre à une approbation des auteurs.\n',
      '\nLes photos suivantes sont affichées PUBLIC DOMAIN sur DVIDS, créditées à des photographes USACE identifiés. Conserver les crédits et respecter la notice publique : https://www.dvidshub.net/about/copyright . Il s’agit des représentations publiques `og:image` de 1 000 px de large, conservées octet pour octet ; pas des originaux caméra réservés au téléchargement connecté. Aucun accès connecté n’a été contourné.\n',
      '\nThe appearance of U.S. Department of War (DoW) visual information does not imply or constitute DoW endorsement.\n']
    for r in intake:
        parts.append(f'\n- **{r["id"]}** — {r["creator"]}, USACE ; {r["width"]} × {r["height"]} px. [Page source]({r["description_page"]}). SHA-256 `{r["sha256"]}`. Groupe `{r["source_group"]}`.\n')
    parts.append('\nLes pages originales, identifiants et hash sont archivés sous `independent-test/source-evidence`. Pour Natomas, la légende indique le 6 mai alors que le champ Date Taken peut indiquer le 7 mai 2025 ; cette divergence est conservée, sans inventer une date de capture plus précise. La série entière reste un seul groupe. Les photographies de Pittsburgh relèvent du même projet même lorsque les angles changent.\n\nLa page USACE Swope Park a renvoyé HTTP 403 lors de la lecture directe : aucune de ses images n’a été intégrée, aucun contournement n’a été tenté. Les séries téléchargées sont celles des pages publiques DVIDS décrites ci-dessus.\n')
    (BASE/'ATTRIBUTION_AND_PROVENANCE.md').write_text(''.join(parts),encoding='utf-8')

if __name__=='__main__':main()
