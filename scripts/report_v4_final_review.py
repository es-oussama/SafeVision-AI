"""Produce final French data report, finite human checklist and actual plots."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE/'datasets/v4_final_review_20261214'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def dump(p,v):p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    summary=read(ROOT/'build-summary.json');quality=read(ROOT/'verification/final-checks.json')
    if not quality['passed']:raise ValueError('Final automated checks did not pass.')
    test=read(ROOT/'test/summary.json');held=read(ROOT/'provenance/held-595-summary.json')
    coverage=rows(ROOT/'statistics/coverage.csv')
    os.environ['MPLCONFIGDIR']=str(ROOT/'verification/matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    folder=ROOT/'statistics';folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(10,5.8));x=np.arange(3);names=['Hardhat','Person','Safety Vest']
    for n,(label,color) in enumerate([('Train','#1665b2'),('Validation','#dc8a25'),('Test, hors ambiguïtés','#218c79')]):
        values=[summary['partitions'][n][name] for name in names]
        bars=ax.bar(x+(n-1)*.24,values,width=.23,label=label,color=color);ax.bar_label(bars,padding=3,fontsize=9)
    ax.set_xticks(x,names);ax.set_ylabel('Boîtes proposées, sans validation humaine');ax.set_ylim(0,2100);ax.legend(frameon=False)
    ax.set_title('V4 — distributions du lot proposé\nAucune métrique de détection ou précision de modèle',loc='left',pad=20)
    ax.grid(axis='y',alpha=.14);ax.set_axisbelow(True);fig.tight_layout();fig.savefig(folder/'class-distribution.png',dpi=170);plt.close(fig)
    labels=['Petits équipements','Petites personnes','Équipement ambigu','Non-sélection seule','Autre question visuelle',
            'Sans label cible, négatif non confirmé','Comptage incomplet','Composite ou miroir suspecté','Omission possible','Droits tiers à clarifier']
    values=list(held['exclusive_primary_reasons'].values())
    fig,ax=plt.subplots(figsize=(11,6));y=np.arange(len(values));bars=ax.barh(y,values,color='#3c708f')
    ax.set_yticks(y,labels);ax.invert_yaxis();ax.bar_label(bars,padding=5);ax.set_xlim(0,270)
    ax.set_xlabel('Images — catégories principales exclusives, somme 595')
    ax.set_title('Pourquoi les 595 images étaient en attente\n5 images récupérées après examen ciblé, 590 hors sélection',loc='left',pad=20)
    fig.tight_layout();fig.savefig(folder/'held-595-reasons.png',dpi=170);plt.close(fig)
    # Record the actual contact-sheet coverage without claiming native or human review.
    dump(ROOT/'candidate-audit/ai-contact-review-log.json',{
        'reviewer_type':'AI visual examination','candidate_images':983,'sheets_actually_displayed':[f'{n:02d}.jpg' for n in range(1,29)],
        'coverage':'All 983 scenes and proposed boxes examined in contact sheets; not exhaustive native inspection.',
        'native_followup_for_every_candidate':False,'human_verified':False,'human_signatures_created':0,
        'new_confident_candidate_box_corrections_from_this_contact_pass':0,
        'separate_native_dark_followups':'../provenance/public-dark-visual-observations.json'})
    source_schema=BASE/'docs/V4_ANNOTATION_SCHEMA.md'
    shutil.copy2(source_schema,ROOT/'V4_ANNOTATION_SCHEMA.md')
    index=ROOT/'index.html';text=index.read_text('utf-8').replace('href="REPORT_FR.md">Contrat JSON','href="V4_ANNOTATION_SCHEMA.md">Contrat JSON')
    index.write_text(text,encoding='utf-8')
    receipt=read(ROOT/'candidate/release-checklist.json')
    receipt['source_independence_evidence']='Six whole project/photographic source groups in real test reserve; exact/pixel/dHash screening and one-to-one ORB documented. Unknown training corpora cannot be ruled out.'
    receipt['blocking_issues']=['full_human_annotation_and_distinct_second_review_missing','source_and_rights_approvals_missing',
        'test_17_ambiguous_objects_unresolved','test_6_negative_candidates_unconfirmed','test_not_human_verified_or_sealed',
        'diagnostic_derivative_sources_need_provenance_attestation']
    dump(ROOT/'candidate/release-checklist.json',receipt)
    # Human checklist has only tasks necessary for the retained selection.
    checklist='''# Checklist finale V4 — 15 décembre 2026

Le point d'entrée unique est [index.html](index.html). Le lot est **préparé pour la revue**, pas autorisé pour l'entraînement.
Toutes les cases et signatures ci-dessous sont initialement vides. Aucun nom n'est proposé à votre place.

1. **Arbitrer les 17 objets ambigus du test dans 11 images.** Filtrer « Test indépendant prioritaire » puis « Zones ambiguës ». Sur chaque original, garder et préciser la boîte si l'objet est identifiable, ou documenter son retrait/correction. Un harnais, gilet de flottabilité ou tee-shirt réfléchissant ne devient pas automatiquement un Safety Vest. Le compilateur refuse toute zone `ignore` restante dans le lot publié.
2. **Vérifier les 6 scènes proposées sans cible.** Filtre « Test » / « Sans boîte ». Examiner notamment les cabines et l'arrière-plan. Les deux grands Commons ont été vus par l'IA en aperçu 2000 px seulement ; vérifier les originaux natifs. Ajouter les objets manquants ou confirmer personnellement l'absence des trois classes. Les fichiers test sans boîte n'ont pas été exportés comme labels YOLO vides.
3. **Revoir les 988 candidats et les 28 photos test.** Les coordonnées, classes et relations sont déjà préparées. Vérifier l'ensemble des trois classes, les limites visibles et les omissions, en commençant par les cinq récupérations C0984–C0988 et les petits objets. Les filtres « Casques sombres », « Petits objets » et la galerie accélèrent le repérage. La revue de l'IA sur planches n'est pas une certification humaine exhaustive.
4. **Soumettre et faire relire réellement par une seconde personne distincte.** Après examen des originaux, la section de soumission par page permet d'attester seulement les images cochées avec votre vrai nom. Le second relecteur fait sa propre revue et utilise son propre nom. Vous n'avez pas besoin de cliquer individuellement sur « Soumettre » pour chaque image. Il reste 1 016 images à soumettre et à vérifier, soit 988 candidats + 28 tests. Toute modification remet l'image en brouillon et révoque ses signatures.
5. **Examiner les huit groupes de provenance et droits dans la même interface.** Deux collections de développement, six sources de test. Les preuves documentaires sont suggérées, mais les approbations ne sont pas préremplies. La licence collective Ultralytics est publiée ; les droits des sources tierces Roboflow restent à examiner. Ne pas approuver sur la seule présence d'un filigrane ou d'une licence fournisseur si les droits réels restent indéterminés.
6. **Confirmer le gel et la provenance du test.** Vérifier l'exclusion des sources des 30 images de diagnostic et de leurs dérivés, la distinction avec les entraînements connus et le gel du test avant toute inférence. Les contrôles automatiques détectent les chevauchements connus ; ils ne prouvent pas l'absence de tout corpus ou recadrage inconnu.
7. **Exporter le JSON sur D:** avec « Exporter le travail JSON ». Le navigateur conserve les modifications en mémoire seulement. Conserver une copie et l'importer pour reprendre. Les mêmes objets V30 présents dans le lot actif n'ont qu'une ligne dans l'interface ; leur export vers les deux contrats est synchronisé.

**Les 590 images V30 non sélectionnées ne sont pas 590 tâches obligatoires avant V4.** Elles restent archivées et réactivables. Les 152 scènes hors priorité/portraits répétitifs n'ont pas à être revues pour entraîner le lot retenu. Ne les réintroduire qu'après une décision explicite et la même procédure de contrôle.

## Après les vraies revues — commandes locales sans entraînement

Remplacer `MON_EXPORT.json` par le JSON réellement exporté depuis l'interface. Les dossiers de sortie doivent être neufs.

```powershell
Set-Location D:\\SafeVision-AI
.\\.venv\\Scripts\\python.exe scripts\\export_v4_unified_review.py --input "D:\\MON_EXPORT.json" --output "D:\\SafeVision-AI\\datasets\\v4_final_review_20261214\\human-export"
.\\.venv\\Scripts\\python.exe datasets\\v4_final_review_20261214\\colab\\compile_verified_labels.py --candidate-json datasets\\v4_final_review_20261214\\human-export\\candidate-human-export.json --test-json datasets\\v4_final_review_20261214\\human-export\\test-human-export.json --source-review-json datasets\\v4_final_review_20261214\\human-export\\source-review-human-export.json --output D:\\SafeVision-AI\\datasets\\v4-HUMAN-VERIFIED
.\\.venv\\Scripts\\python.exe scripts\\build_v4_verified_archive.py --release D:\\SafeVision-AI\\datasets\\v4-HUMAN-VERIFIED --output D:\\SafeVision-AI\\datasets\\safevision-v4-VERIFIED.zip
```

Le séparateur n'invente aucune signature. Le compilateur exige les vraies deux revues, les accords de sources et aucune zone ignorée. Le constructeur d'archive exige une publication strictement vérifiée avant de créer un ZIP, puis contrôle CRC et SHA de chaque membre. Ces trois opérations n'entraînent aucun modèle.

Le notebook [YOLOv8s 640](colab/SafeVision_V4_YOLOv8s_640_REVIEW_REQUIRED.ipynb) reste inactif. Sa future initialisation doit être `yolov8s.pt` COCO, jamais V3, puisque la collection Roboflow sert à la Validation. Copier dans le notebook les deux SHA produits par le constructeur d'archive après les revues. Ne pas utiliser l'ancienne archive 983 images pour cette nouvelle séparation.
'''
    (ROOT/'CHECKLIST_FINALE_FR.md').write_text(checklist,encoding='utf-8')
    table_rows='\n'.join(f"| {r['split']} | {r['images']} | {r['Hardhat']} | {r['Person']} | {r['Safety Vest']} |" for r in summary['partitions'])
    cov_rows='\n'.join(f"| {r['split']} | {r['dark_helmet_tags_AI']} | {r['back_facing_person_tags_AI']} | {r['partial_or_heavy_occlusion_tags_AI']} | {r['person_height_below_64_at_640_proxy']} | {r['occlusion_unknown']} |" for r in coverage)
    report=f'''# SafeVision V4 — bilan final de préparation

**15 décembre 2026 — préparation automatisée terminée, autorisation d'entraînement : NON.**

Point d'entrée : [interface unique](index.html). Suite des actions : [checklist finie](CHECKLIST_FINALE_FR.md). Les originaux, l'application et les poids existants n'ont pas été modifiés. Aucun entraînement ni inférence YOLO sur le nouveau test ; aucune signature humaine créée.

## Livrable concret

Le lot contient **988 candidats**, **28 photos de test réservées** et **590 V30 hors sélection**. Une seule interface présente les 1 606 photographies, sans duplication des images V30 déjà candidates. Elle permet de corriger les boîtes natives, classes, couleurs, orientations, occultations, troncatures et relations, puis d'exporter un seul JSON. L'export peut être séparé automatiquement en contrats candidat, V30 et test. Les contrôles de double revue et provenance restent obligatoires.

Le lot antérieur de 983 candidats a été revérifié : géométrie, identités/hashs, classes, concordance JSON/YOLO à 0,001 pixel et absence de doublons exacts. Les 28 planches couvrant ces983 scènes ont été examinées par l'IA. Ce passage n'a produit aucune correction supplémentaire jugée certaine ; il ne remplace pas un examen natif exhaustif ou humain.

## Pourquoi 595 images étaient en attente et ce qui a été récupéré

La [décomposition exacte](provenance/held-595-summary.json) distingue les motifs exclusifs et ceux qui se chevauchent. **235 images étaient simplement absentes d'une liste positive du précédent script** : ce n'était pas un défaut d'annotation établi. **50 autres** avaient seulement une alerte de taille native ou de taille et non-sélection. Un objet petit ne devient pas incorrect pour cette seule raison.

Les 235 ont été revues sur 10 planches et 15 images distinctes ont fait l'objet de vues natives ciblées. Répartition : 152 scènes hors priorité/portraits répétitifs, 67 cabines ou EPI éloignés non résolus, 6 cas de crédits tiers, 5 questions sémantiques et **5 récupérations proposées**. Les 360 autres attentes ont des motifs plus précis déjà enregistrés : cibles absentes non confirmées, équipements ambigus, petites boîtes, comptage, composites ou droits.

| ID V30 | Récupération proposée après vue native |
|---|---|
| W0028 | Cinq vrais travailleurs dans une scène CCTV ; ne pas annoter les portraits imprimés. |
| W0401 | Personne réelle, ajout d'un gilet visible omis. |
| W0428 | Travailleur éloigné vu de dos. |
| W0482 | Personne et équipements éloignés identifiables sur chantier. |
| W0492 | Deux couvreurs, ajout d'un casque blanc gauche omis. |

Ces cinq images apportent **16 boîtes proposées : 4 Hardhat, 10 Person, 2 Safety Vest**, dont deux nouveaux équipements. Les annotations fournisseur, propositions et justifications sont conservées dans [recovery/](recovery/RECOVERY_REPORT_FR.md). Les identifiants de revue sont C0984–C0988. Elles ne sont pas déclarées vérifiées humainement. Les 590 autres restent intactes et récupérables ; leur résolution n'est pas exigée pour le lot retenu.

## Test réellement préparé

Les 25 DVIDS initiales sont préannotées, complétées par trois photos réelles déjà téléchargées : casque noir sur un travailleur de dos (Dali), local industriel et entrepôt. Aucune nouvelle collecte, pas de casque de musée. Six groupes de sources sont conservés hors Train/Validation. [Galerie annotée](test/gallery.html), [JSON importable](test/annotations-ai-draft.json), [journal de vues](test/visual-review-journal.json).

**144 propositions : Person61, Hardhat51, Safety Vest32.** Parmi elles, 17 ambiguïtés dans11 images restent `ignore` : 6 casques et11 gilets envisagés. Les127 propositions non ignorées se répartissent en Person61, Hardhat45, Safety Vest21. Les vêtements orange sans manches, équipements de flottabilité et zones trop masquées ne sont pas forcés dans une classe certaine. Les relations personne-équipement ne sont proposées que lorsqu'elles sont suffisamment claires.

Six scènes sans cible identifiable restent des candidats négatifs, jamais des négatifs confirmés. Les26 originaux affichables ont réellement été examinés à leur résolution native ; les deux grands Commons ont été vus en aperçu de2000 pixels long côté après dépassement de la capacité d'affichage. Cette limitation est explicitement journalisée et nécessite une revue native humaine. Aucun label YOLO vide de test n'a été publié.

## Répartition et statistiques

| Lot proposé | Images | Hardhat | Person | Safety Vest |
|---|---:|---:|---:|---:|
{table_rows}

Les comptes Test du tableau excluent les17 objets ignorés ; les comptes Train/Validation sont des boîtes proposées et non des vérités terrain certifiées. Les candidats totalisent4 586 boîtes. Les1016 images retenues se répartissent en environ84,7 % Train,12,5 % Validation et2,8 % Test. Les proportions70/15/15 ne sont pas forcées en dispersant une même collection.

![Distribution des classes](statistics/class-distribution.png)

![Causes initiales d'attente](statistics/held-595-reasons.png)

Toute la collection Ultralytics sélectionnée reste dans Train ; tous les bruts Roboflow V1/V27/V30 retenus restent dans Validation. Les anciens groupes anonymes sont conservés comme traces dans `previous_source_group`, mais ne sont plus traités comme des captures différentes répartissables entre Train et Validation. Cela ramène la revue de provenance à **huit groupes conservateurs**, sans prétendre connaître chaque séance de prise de vue.

**Cette séparation exige une initialisation YOLOv8s COCO standard, sans best_v3.pt.** Les poids V3 ont déjà vu RF ; les reprendre contaminerait la validation V4. RF reste un ensemble de développement familier aux anciens modèles, jamais le test indépendant des quatre. Même avec COCO, l'exposition éventuelle de certaines anciennes images web RF au préentraînement n'est pas entièrement vérifiable. Le test postérieur et de nouvelles sources reste le seul lot proposé pour leur comparaison finale.

## Couverture des situations difficiles

Les attributs ci-dessous sont des observations IA, non exhaustives et non calibrées ; « inconnu » n'est pas « absent ». Le critère de petite personne est seulement une hauteur de boîte inférieure à64 pixels à une mise à l'échelle de640, pas une mesure de distance physique.

| Lot | Casques sombres taggés | Personnes de dos taggées | Occultations partielles/fortes taggées | Petites personnes (proxy) | Occultation inconnue |
|---|---:|---:|---:|---:|---:|
{cov_rows}

Une recherche de candidats sombres par luminosité, suivie de48 recadrages natifs effectivement vus, a documenté8 casques sombres dans6 images du Train public : deux noirs/gris sombres, six bleus sombres. La recherche par pixels n'a pas été utilisée comme annotation automatique. Le test comporte4 propositions de casques noirs/sombres, des travailleurs de dos et des occultations, ainsi que6 scènes candidates sans cible. Ces exemples prouvent leur présence dans le brouillon ; ils ne démontrent pas une couverture équilibrée des usines, éclairages, distances ou couleurs. Le petit test demeure exploratoire et ne suffit pas à établir une robustesse générale.

## Provenance, licences et fuite

Le [rapport de provenance](provenance/PROVENANCE_REPORT_FR.md) documente les licences collectives et crédits individuels. La [documentation Ultralytics](https://docs.ultralytics.com/datasets/detect/construction-ppe/) confirme CC BY4.0 et l'origine mixte collectée/générée ; sa classe Vest inclut aussi certains hauts fluorescents. Le décalage avec notre gilet strict est donc en partie une différence de convention. Le HTML source et son SHA sont conservés. La [fiche Roboflow V30](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/30) déclare CC BY4.0 ; les droits des images tierces et filigranées ne sont pas automatiquement résolus par cette déclaration. Les crédits/licences des28 tests sont dans `test/intake.json`.

Les261 copies exactes V1/V30 expliquent pourquoi RF ne doit pas servir de test indépendant des anciens modèles. L'ensemble historique augmenté reste sauvegardé, sans exclusion définitive. Les homonymies et liens de mosaïques ne prouvent pas que toutes les anciennes annotations vides ou multiclasses aient été corrigées.

Les237 anciens rapprochements ORB ont été recalculés avec correspondances uniques un-vers-un : aucun ne passe le seuil. Les trois photos ajoutées passent14 751 comparaisons hash/dHash contre4 917 entrées,2 997 paires ORB contre les999 publiques et75 contre les25 DVIDS, sans nouveau rapprochement. Le contrôle natif final des1016 images actives/réservées confirme l'absence de doublons exacts de pixels et le filtre dHash ne signale aucun rapprochement entre partitions. Ces contrôles ne prouvent pas l'absence de toute transformation ou corpus inconnu.

## Contrôles exécutés et limites

Le journal [final-checks.json](verification/final-checks.json) contient **{len(quality['checks'])} contrôles réussis** : contrats JSON réels, restaurations d'identités, hashs des1 606 images de revue, pixels/dimensions des1016 retenues, signatures absentes, groupes disjoints, sources V30 intactes,31 fichiers applicatifs et5 poids inchangés, refus strict des brouillons avant création de publication ou ZIP vérifié, et syntaxe du notebook inactif.

Un [essai Edge réel](verification/browser-smoke.json) a vérifié le chargement, les filtres, coordonnées natives, huit groupes et refus d'une soumission sans attestation. Un défaut hérité d'affichage des photos avec horodatage `null` a été corrigé **dans la copie de l'outil d'annotation**, sans changement de SafeVision. La course d'import asynchrone a également été remplacée par un événement de succès explicite.

Le notebook [Colab YOLOv8s640](colab/SafeVision_V4_YOLOv8s_640_REVIEW_REQUIRED.ipynb) est préparé sans exécution : installation, extraction, vérification, entraînement et test sont désactivés. L'initialisation COCO est imposée pour ce split. Les scripts d'export, compilation et empaquetage permettent d'aller directement au ZIP après les vraies revues ; ils ne modifient pas les originaux et ne créent aucune attestation.

**Aucune Precision, Recall, F1 ou performance V4 n'est annoncée.** Ce sont des statistiques du dataset et des propositions visuelles, pas des résultats d'évaluation de modèles. Aucun test webcam n'est nécessaire pour cette tâche de préparation ; les essais vidéo/webcam restent séparés et ne sont pas revendiqués ici.

## Décision finale

**Non, le dataset n'est pas encore suffisamment certifié pour lancer V4 en l'état.** Le travail automatisable est livré et la file humaine est finie :17 ambiguïtés Test,6 négatifs possibles, revues réelles des988 candidats et28 tests, huit accords de provenance et gel du test. Les590 hors sélection ne constituent pas un préalable. Après ces interventions et passage du compilateur strict, le lot pourra servir à une première expérience V4 ; aucune amélioration de modèle n'est garantie à l'avance.

Suivre la [checklist finale et ses trois commandes sans entraînement](CHECKLIST_FINALE_FR.md). Ne pas utiliser une ancienne archive983 pour cette nouvelle séparation. Le ZIP destiné à l'entraînement ne sera créé par le constructeur qu'après réussite de la publication humaine vérifiée.
'''
    # Only explicit prose fragments are corrected; paths and model names stay exact.
    for before,after in {'ces983':'ces 983','Person61':'Person 61','Hardhat51':'Hardhat 51','Vest32':'Vest 32',
                         'dans11':'dans 11','et11':'et 11','Les127':'Les 127','Hardhat45':'Hardhat 45','Vest21':'Vest 21',
                         'Les26':'Les 26','de2000':'de 2000','totalisent4':'totalisent 4','Les1016':'Les 1016',
                         'environ84':'environ 84',',12,5':', 12,5','et2,8':'et 2,8','proportions70':'proportions 70',
                         'à64':'à 64','de640':'de 640','de48':'de 48','documenté8':'documenté 8','dans6':'dans 6',
                         'comporte4':'comporte 4','que6':'que 6','des28':'des 28','Les261':'Les 261','Les237':'Les 237',
                         'passent14':'passent 14','contre4':'contre 4',',2 997':', 2 997','les999':'les 999',
                         'et75':'et 75','les25':'les 25','des1016':'des 1016','des1 606':'des 1 606',
                         'retenues,31':'retenues, 31','et5':'et 5','YOLOv8s640':'YOLOv8s 640',
                         ':17':': 17',',6 négatifs':', 6 négatifs','des988':'des 988','et28':'et 28',
                         'Les590':'Les 590','archive983':'archive 983'}.items():
        report=report.replace(before,after)
    (ROOT/'REPORT_FR.md').write_text(report,encoding='utf-8')
    attribution='''# Attributions et sources conservées — SafeVision V4

Les photographies originales sont copiées sans modification et contrôlées par SHA-256. Les annotations sont des propositions ou les corrections de leurs auteurs, avec leur statut de revue séparé. Cette notice documentaire n'est pas une approbation humaine des droits ou des annotations.

## Collection Ultralytics utilisée dans Train

Ultralytics, Construction-PPE dataset, publication originale novembre 2026.
Licence déclarée : [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Documentation et attribution de la collection](https://docs.ultralytics.com/datasets/detect/construction-ppe/).
Collection d'images collectées et générées, sans origine individuelle certifiée pour toutes les photos du lot local. Les classes ont été harmonisées selon la convention stricte de SafeVision, avec propositions d'annotations encore à vérifier.

## Collection Roboflow utilisée dans Validation

Roboflow Universe Projects, Construction Site Safety, V30 raw-images_latestversion.
Licence fournisseur : [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Dataset et notice fournisseur](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/30).
Les bruts V1 et les variantes V27 appartiennent à la même collection connue. Les auteurs ou sources tiers visibles ne sont pas effacés ; les cas dont les droits ne peuvent pas être prouvés restent non approuvés. L'autorisation de publication dépend de leur examen effectif. Les annotations ont des propositions documentées de remappage et correction, sans modification des images originales.

## Photos de test et crédits individuels

Pour chaque fichier : créateur, page source, licence et URL de la licence. Les métadonnées complètes et hashs sont conservés dans [independent-test/intake.json](independent-test/intake.json).

'''
    for e in read(ROOT/'independent-test/intake.json'):
        page=e.get('description_page') or e.get('source_url') or ''
        attribution+=f"- `{e['file']}` — {e.get('creator','voir la page source')} ; {e.get('license','voir la source')} ; [source]({page}) ; [notice de licence]({e.get('license_url','')}).\n"
    attribution+='\nLes travaux fédéraux USACE/DVIDS sont réutilisés suivant leur notice publique ; aucune approbation de SafeVision par les personnes, organismes ou services représentés n’est impliquée. Conserver la [notice DVIDS](https://www.dvidshub.net/about/copyright).\n'
    (ROOT/'ATTRIBUTION.md').write_text(attribution,encoding='utf-8')
    print(json.dumps({'report':str(ROOT/'REPORT_FR.md'),'checklist':str(ROOT/'CHECKLIST_FINALE_FR.md'),'plots':2,'training_ready':False},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
