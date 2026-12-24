"""Document actual prepared files and unresolved review, without inventing scores."""
from collections import Counter,defaultdict
import csv
import hashlib
import html
import json
from pathlib import Path
import shutil
import statistics

from stage_v4_dataset import BASE,ROOT,dump,table,file_sha256


def main():
 c=BASE/'candidate'
 report=BASE/'analysis/candidate-structural-audit-r3/report.json'
 assert report.is_file()
 audit=json.loads(report.read_text());assert audit['totals']['errors']==0
 shutil.copyfile(report,c/'dataset-audit.json')
 receipt=json.loads((c/'release-checklist.json').read_text())
 receipt['audit_report_sha256']=file_sha256(c/'dataset-audit.json')
 shutil.copyfile(BASE/'analysis/diagnostic-exclusions.json',c/'diagnostic-exclusions.json')
 receipt['diagnostic_exclusion_registry_sha256']=file_sha256(c/'diagnostic-exclusions.json')
 receipt['missing_labels_resolved_or_confirmed_negative']=False
 receipt['near_duplicate_candidates_reviewed']=True
 receipt['exact_duplicate_conflicts_resolved']=True
 receipt['blocking_issues'].append('eight_negative_candidates_need_human_confirmation')
 dump(c/'release-checklist.json',receipt)
 stats=json.loads((BASE/'analysis/statistics.json').read_text())
 stats['curated_additional_images_downloaded']=4
 stats['curated_additional_images_in_candidate']=0
 stats['unavailable_remote_curated_images']=1
 stats['remaining_new_empty_labels_requiring_human_review']=8
 stats['new_multiclass_issues_quarantined_images']=1
 dump(BASE/'analysis/statistics.json',stats)
 # A machine-readable list of source/license decisions is kept beside the data.
 sources=[
  {'dataset':'Ultralytics Construction-PPE November 2026','url':'https://docs.ultralytics.com/datasets/detect/construction-ppe/',
   'declared_license':'CC-BY-4.0, embedded LICENSE and README verified','available_locally':1000,'candidate_images':999,
   'decision':'numeric harmonization done, one image quarantined, semantic/provenance review pending',
   'relevance':'people, PPE, industrial scenes; sampled backs, occlusion, distant workers and dark blue/green helmets; black-helmet coverage not certified',
   'limits':'real and generated imagery mixed; source manifest does not identify individual real/generated status or capture sessions; vest includes shirts/jackets'},
  {'dataset':'SH17','url':'https://github.com/ahmadmughees/SH17dataset',
   'declared_license':'CC-BY-NC-SA-4.0 plus source Pexels terms, according to authors',
   'available_locally':0,'candidate_images':0,'decision':'optional academic noncommercial enrichment, kept separate from current CC-BY candidate',
   'relevance':'industrial manufacturing, 17 classes; authors report 8099 images',
   'limits':'not downloaded; target taxonomy/completeness and dark-helmet coverage not verified; NC/SA restrictions require a separate reuse decision'},
  {'dataset':'CHV','url':'https://github.com/ZijianWang-ZW/PPE_detection',
   'declared_license':'authors say free use, no explicit standard image license located',
   'available_locally':0,'candidate_images':0,'decision':'pending explicit dataset licensing clarification',
   'relevance':'person, vest, helmet color classes; 1330 images reported',
   'limits':'no dedicated black-helmet class; blue/red/white/yellow only in authors description; paper license is not proof of image rights'},
  {'dataset':'Simuletic CCTV PPE sample','url':'https://github.com/Simuletic/cctv-ppe-compliance-detection-dataset',
   'declared_license':'CC-BY-NC-4.0 images/labels; MIT code is a different license',
   'available_locally':0,'candidate_images':0,'decision':'optional noncommercial synthetic experiment, not merged into current release',
   'relevance':'CCTV, partial PPE states, varying illumination including infrared; 200 images reported',
   'limits':'synthetic; worker labeling requires visible head and torso, narrower than our Person policy; no real deployment test'},
  {'dataset':'Wikimedia curated industrial backgrounds','url':'https://commons.wikimedia.org/wiki/File:Schakelruimte.jpg',
   'declared_license':'per image CC-BY-4.0 / CC-BY-2.0; creator and source retained',
   'available_locally':2,'candidate_images':0,'decision':'intake, pending human negative-image confirmation',
   'relevance':'empty switch room, warehouse shelves, different indoor illumination',
   'limits':'two pictures are not a representative negative set; no ground truth certified'},
  {'dataset':'Wikimedia curated black helmets','url':'https://commons.wikimedia.org/wiki/Category:Black_hard_hats',
   'declared_license':'one selected CC-BY-SA-3.0 image, one US federal public-domain declaration',
   'available_locally':2,'candidate_images':0,'decision':'intake with individual terms, not merged with CC-BY candidate',
   'relevance':'black helmet worn from behind during industrial handling; dark historic helmet as isolated object',
   'limits':'annotation pending; SA and public-domain jurisdiction retained; FBI artifact source found but download returned HTTP 429'}]
 table(BASE/'source-catalog.csv',sources)
 dump(BASE/'source-catalog.json',sources)

 curated=[]
 for folder in ['background-intake','dark-helmet-intake']:
  src=BASE/'supplemental'/folder
  for row in json.loads((src/'sources.json').read_text(encoding='utf-8')):
   assert file_sha256(src/row['file'])==row['sha256']
   note={'commons-switch-room':'Salle électrique sans personne ou EPI identifiable ; fond négatif candidat.',
     'commons-warehouse':'Rayonnages et colis, aucune classe cible identifiable ; fond négatif candidat.',
     'commons-dark-helmet-steel':'Véritable casque sombre isolé dans un musée ; variation de domaine importante, pas une scène de travail.',
     'commons-dark-helmet-dali':'Casque noir porté de dos ; autres travailleurs et casque(s) clairs. Personne partiellement visible sous le conteneur. Harnais/gilet noir ambigu, ne pas classer automatiquement Safety Vest.'}[row['id']]
   curated.append({**row,'ai_visual_note':note,'status':'draft_intake_not_in_splits','human_verified':False,'labels_verified':False})
 dump(BASE/'review/curated-intake-ai-review.json',curated)
 table(BASE/'review/curated-annotation-queue.csv',({'id':r['id'],'image':str((BASE/'supplemental'/('background-intake' if 'switch' in r['id'] or r['id']=='commons-warehouse' else 'dark-helmet-intake')/r['file']).relative_to(BASE)),
    'source_group':r['source_group'],'suggested_use':'train_enrichment_after_review','label_status':'not_human_annotated',
    'human_verified':False,'reviewer':'','notes':r['ai_visual_note']} for r in curated))
 decisions=[json.loads(x) for x in (BASE/'analysis/annotation-mapping-decisions.jsonl').read_text().splitlines()]
 clipped=[x for x in decisions if x['coordinate_action']!='unchanged']
 table(BASE/'analysis/coordinate-rounding-corrections.csv',({'image':x['image'],'source_line':x['line'],
    'source_class':x['source_class'],'target_class_id':x['target_class_id'],
    'original_xywh':json.dumps(x['xywh']),'derived_xywh':json.dumps(x['derived_xywh']),
    'reason':x['coordinate_action'],'original_preserved':True} for x in clipped))
 dump(BASE/'supplemental/verified-release.json',{
  'archive_sha256':file_sha256(BASE/'supplemental/construction-ppe-official.zip'),
  'version':'November 2026 original 1000-image release, not the separate 1012-image platform view',
  'embedded_image_manifest_entries':1000,'source_annotation_rows':len(decisions),
  'out_of_target_annotation_rows_not_copied_to_derived_labels':sum(x['target_class_id'] is None for x in decisions),
  'target_annotation_rows_before_whole_image_quarantine':sum(x['target_class_id'] is not None for x in decisions),
  'source_boundary_rounding_rows':94,'source_boundary_rounding_affected_files':87,
  'maximum_normalized_edge_overrun':0.000005000000000032756,
  'derived_target_box_boundary_rounding_fixes':len(clipped),
  'source_license_file_sha256':file_sha256(BASE/'supplemental/raw/construction-ppe/LICENSE.txt'),
  'source_labels_rewritten':False,'model_predictions_used_for_annotations':False,'training_performed':False})

 sizes=list(csv.DictReader((BASE/'analysis/box-sizes-640.csv').open(encoding='utf-8-sig')))
 helmet_sizes=[float(x['sqrt_area_at_640']) for x in sizes if x['class_id']=='0']
 review=json.loads((BASE/'review/summary.json').read_text())
 snapshot=json.loads((BASE/'original-backup/manifest.json').read_text())
 image_rows=list(csv.DictReader((c/'split-manifest.csv').open(encoding='utf-8-sig')))
 vest_review=sum('vest_definition_' in r['review_reasons'] for r in image_rows)
 stats['images_requiring_vest_semantic_review']=vest_review
 stats['hardhat_sqrt_area_at_640_median']=statistics.median(helmet_sizes)
 stats['hardhat_sqrt_area_at_640_below16']=sum(x<16 for x in helmet_sizes)
 stats['hardhat_sqrt_area_at_640_below32']=sum(x<32 for x in helmet_sizes)
 dump(BASE/'analysis/statistics.json',stats)
 header='| Partition provisoire | Images | Hardhat | Person | Safety Vest | Boîtes |\n|---|---:|---:|---:|---:|---:|\n'
 for split,label in [('train','Train'),('val','Validation'),('test','Réserve test candidate')]:
  r=stats['splits'][split];cs=r['classes'];header+=f'| {label} | {r["images"]} | {cs.get("0",0)} | {cs.get("1",0)} | {cs.get("2",0)} | {r["boxes"]} |\n'
 text=f'''# SafeVision AI — dataset V4 préparé, état provisoire

Date de dossier : 13 décembre 2026. **Aucun entraînement lancé. Aucun poids, application ou annotation originale modifié.**

Le travail livré est un candidat versionné, accompagné d'une quarantaine et de décisions traçables. Il ne constitue pas une release approuvée pour entraîner V4 : aucune annotation n'a été déclarée vérifiée humainement et le test final indépendant n'est pas scellé. Une diminution du nombre d'images ou une hausse du nombre de boîtes ne démontrent aucune amélioration de précision.

## Contenu réel

- Original : **2 799 images, 16 840 boîtes**, conservées dans le ZIP sauvegardé et une copie de travail complète. Les 2 799 images historiques restent hors du candidat actif, dans un inventaire de quarantaine sans suppression.
- Construction-PPE : **1 000 images téléchargées**, 14 863 annotations sources, licence CC BY 4.0 incluse et vérifiée. Les images et labels sources restent intacts. **999 images / 5 816 boîtes** dans le candidat après mise en quarantaine d'une image et de ses 19 labels.
- Compléments ciblés : **4 photos téléchargées**, deux fonds industriels et deux exemples de casque sombre/noir. Elles sont à annoter/revoir et restent hors des trois partitions. Une cinquième photo repérée n'a pas été téléchargée : Wikimedia a répondu HTTP 429, sans nouvelle tentative.
- Les **30 images de diagnostic et les 3 vidéos sources complètes** sont inscrites au registre d'exclusion. Elles ne sont pas copiées dans les partitions.

{header}
Total : **1 570 Hardhat, 2 436 Person, 1 810 Safety Vest**. Répartition : **70,77 % / 14,61 % / 14,61 %**. **0 image de test indépendante certifiée** ; les 146 images du dossier `test` sont une réserve provisoire, sans score final.

## Sauvegarde intacte

`original-backup/PPE-Dataset.zip`, {snapshot['bytes']:,} octets, 5 599 fichiers, CRC ZIP contrôlés et fichier marqué en lecture seule. SHA-256 identique à l'archive d'origine :

`{snapshot['sha256']}`

La copie de travail conserve chaque image et label originaux, comparés par SHA. `original-backup/manifest.json` contient également les empreintes des 31 fichiers applicatifs et 5 fichiers de poids à contrôler en fin de préparation.

## Revue des 146 labels vides et 10 coïncidences multiclasses

Les 156 images ont été examinées visuellement sur des planches à 640 px par image ; les six cas de personne manquante ont aussi été ouverts individuellement. Ce contrôle IA ne certifie pas les détails minuscules et ne remplace pas une revue humaine à pleine résolution.

- **109 négatifs candidats** : aucun objet des trois classes identifiable lors de la revue. Ce n'est pas une confirmation humaine ; des personnes lointaines peuvent rester difficiles à résoudre.
- **31 cas ambigus** : détails trop petits, cabines masquées, faible lumière, silhouettes imprimées ou troncatures extrêmes.
- **6 omissions de Person proposées** : E035, E040, E043, E046, E079 et E113. Des boîtes brouillon séparées sont fournies, sans insertion dans les labels originaux.
- **10 coïncidences multiclasses examinées** : l'égalité Person/Vest peut être explicable par un torse tronqué. Plusieurs vêtements paraissent être des tee-shirts haute visibilité ou des harnais ; ils exigent une décision selon la convention gilet. M001 contient aussi une boîte Person sur un cône/fond ; une proposition de retrait motivée est fournie. M008 contient une possible boîte déplacée sur le sol, laissée à inspection.

Voir [galerie des 156 cas](review/index.html), `review/review-156.csv`, `review/ai-visual-review.json`, `review/annotations-correction-proposals.json` et les vues `review/draft-corrections/`. **0 signature humaine, 0 seconde revue inventée, 0 annotation originale supprimée.**

## Problèmes corrigés ou isolés

1. **Bords de boîte** : 94 lignes sources, réparties sur 87 fichiers du complément, débordaient de 0,000005 au maximum en coordonnées normalisées, effet des cinq décimales sources. Les 67 boîtes cibles concernées ont été limitées au bord visible dans les seuls labels dérivés. Les autres débordements concernaient des classes hors cible, dont les labels originaux sont conservés. Chaque changement de coordonnées figure dans `analysis/coordinate-rounding-corrections.csv`. Aucune correction de contenu n'est déduite de cet ajustement arithmétique.
2. **Mauvais périmètre de casque probable** : `source-a1ab2dac8d82e19d65f2e1f41195c33e.jpg` contient trois boîtes Hardhat coïncidant avec des personnes entières au loin. Image et 19 labels placés intacts dans `quarantine/public-draft/` ; aucune boîte n'a été effacée sélectivement.
3. **Taxonomie harmonisée numériquement** : `helmet 0 → Hardhat 0`, `Person 5 → Person 1`, `vest 2 → Safety Vest 2`. Les **9 028 lignes des neuf classes hors cible** ne sont pas copiées dans les labels dérivés ; elles restent dans le dataset source et sont toutes journalisées. `no_helmet` et `no_vest` ne deviennent jamais des objets positifs.
4. **Taxonomie sémantique encore ouverte** : le fournisseur inclut vestes et tee-shirts dans `vest`. **{vest_review} images du candidat** ont un label issu de cette classe et doivent être harmonisées humainement avec votre définition plus étroite. Le remappage d'ID ne prouve pas que cette étape est terminée.
5. **Fonds négatifs** : huit images du complément deviennent vides après filtrage des classes. Elles ont toutes été regardées : chariots sans conducteur identifiable, négatifs candidats. Elles restent `confirmed_negative=false` en attendant une vraie vérification humaine.

## Doublons, sources et Data Leakage

Sur l'original, l'audit antérieur trouvait 0 doublon de fichier/pixels et une paire proche au sein de validation. Il signalait aussi huit groupes de noms d'origine et vingt familles vidéo présents dans plusieurs anciennes partitions. Ce sont des indices de fuite, pas 28 fuites établies. Les mosaïques d'entraînement et leurs carrés noirs artificiels empêchent de reconstituer leurs images parentes à partir du seul nom du fichier. Le ZIP ne contient pas de justificatif de licence des photographies ; un filigrane de stock a été observé. Ces points justifient la quarantaine réversible du corpus historique, plutôt que son redécoupage aléatoire. Les 2 799 images restent récupérables pour une réintégration après contrôle.

Sur le complément, 0 doublon de pixels exact et 0 correspondance exacte avec l'original ou les 30 diagnostics. La recherche dHash sur **499 500 paires** trouve une paire proche. Les deux images montrent une scène très semblable, avec et sans gilet : elles restent toutes deux dans un même groupe, car les supprimer comme doublon aurait effacé un changement d'équipement pertinent. S03 et S11, vues d'éolienne semblables repérées visuellement, ont aussi été regroupées par prudence. **{stats['provisional_group_count']} groupes provisoires**, aucun partagé entre partitions.

Le lot numéroté `ultralytics-ppe-nov2026-*` de 707 images reste dans un seul groupe d'entraînement. Les autres identifiants `source-*` identifient des fichiers ; ils ne prouvent pas une prise de vue indépendante. La séparation est faite avant augmentation, mais **l'indépendance réelle reste non vérifiée**. Le fournisseur mélange images collectées et générées sans flag individuel dans son manifeste. Ce candidat peut donc présenter un biais de source entre train et validation. Ne pas utiliser ses scores futurs comme preuve de généralisation sur de vraies caméras.

Le registre exclut les trois vidéos de diagnostic entières, pas seulement leurs 30 frames. Les SHA, pixels normalisés et similitudes connues sont contrôlés. Des noms anonymes ou des mosaïques inconnues ne permettent toutefois pas d'exclure tous les dérivés de ces vidéos avec certitude : ce point reste un blocage explicite de la release.

## Enrichissement disponible et licences

[Construction-PPE officiel](https://docs.ultralytics.com/datasets/detect/construction-ppe/) : archive de novembre 2026 à 1 000 images réellement téléchargée, distincte de la vue plateforme à 1 012 images. Attribution, licence et changements conservés dans le candidat. La revue ciblée de 18 images a confirmé des vues de dos, occultations, personnes éloignées, éclairages variés et casques bleus/verts ; elle n'a pas quantifié les casques noirs. Ces observations ne sont ni des annotations exhaustives ni des résultats statistiques de qualité.

Les quatre photos ciblées et leurs attributions sont dans `supplemental/background-intake/` et `supplemental/dark-helmet-intake/`. Salle électrique par Ger Hagens, CC BY 4.0 ; entrepôt par Shixart1985/Nenad Stojković, CC BY 2.0 ; casque sombre historique par Piotrus, CC BY-SA 3.0 choisie ; travailleur de dos portant un casque noir pendant la manutention du Dali, Bobby Petty/USACE, déclaration de domaine public fédéral. Les conditions SA et la portée territoriale du domaine public restent attachées à ces fichiers ; ils ne sont pas intégrés silencieusement à la release CC BY.

[SH17](https://github.com/ahmadmughees/SH17dataset), sous CC BY-NC-SA 4.0 selon ses auteurs, peut être étudié pour le cadre universitaire non commercial avec ses obligations ; il reste séparé. [Simuletic](https://github.com/Simuletic/cctv-ppe-compliance-detection-dataset), CC BY-NC 4.0 pour les images du sample, est une option synthétique et sa convention Person est plus restrictive. [CHV](https://github.com/ZijianWang-ZW/PPE_detection) est pertinent mais sa mention « free use » ne constitue pas une licence d'images suffisamment explicite pour notre intégration. Aucun de ces trois jeux n'a été téléchargé ou ajouté. Le catalogue `source-catalog.csv` distingue disponibilité locale, déclaration de licence et points non vérifiés.

## Statistiques et vues livrées

`analysis/statistics.json`, `analysis/box-sizes-640.csv`, inventaire des 1 000 images publiques, manifeste des 999 couples image/label, groupes et SHA, galerie du candidat et quatre graphiques. Les casques ont une racine de surface médiane de **{statistics.median(helmet_sizes):.1f} px à 640**, dont **{sum(x<16 for x in helmet_sizes)} boîtes sous 16 px** et **{sum(x<32 for x in helmet_sizes)} sous 32 px**. Ce sont des statistiques de taille des labels publiés, pas un taux de détection.

![Répartition](analysis/plots/split-counts.png)
![Classes](analysis/plots/class-counts.png)
![Tailles](analysis/plots/object-sizes-640.png)
![Revue des vides](analysis/plots/empty-label-review.png)

## Travail humain restant et conditions de release

1. Arbitrer les 31 vides ambigus, vérifier les 109 négatifs candidats, corriger les six omissions proposées et les dix cas multiclasses historiques. Reconstituer les parents des mosaïques et la provenance/licence des sources avant de réintégrer une image historique.
2. Revoir les labels des 999 candidats, en priorité les vêtements issus de `vest`, les petits casques et les huit vrais négatifs possibles. Résoudre la scène publique en quarantaine, sans réutiliser les prédictions V1/V2/V3 comme vérité.
3. Annoter les quatre photos ciblées, confirmer les licences applicables, puis affecter leurs scènes à un seul groupe. Ne pas assimiler un harnais seul ou un casque posé à un EPI porté par une personne donnée.
4. Documenter les scènes/sessions réelles et l'origine réelle ou générée, reconstruire les groupes et refaire la séparation globale autour de 70/15/15 avant augmentation. Un vrai test doit contenir des scènes réelles inédites, sans les vidéos de diagnostic ni des sources d'entraînement des anciens modèles. Les 146 réserves actuelles ne satisfont pas encore cette certification.
5. Compléter l'acquisition réelle : proposer 150 instances de casques noirs/sombres sur au moins six scènes, 100 vues de dos, 100 occultations, 100 petits travailleurs et 50 à 100 fonds industriels sans personne, avec recoupements possibles. **Objectifs de collecte, pas données déjà acquises ni garantie statistique.** Prévoir plusieurs sessions/sites pour un test réel distinct ; aucune augmentation d'une même image ne crée une nouvelle source indépendante.
6. Figer le manifeste et le test, vérifier les SHA et la conformité des labels, puis seulement renseigner une vraie revue dans le reçu `release-checklist.json`. Le reçu reste `not_ready`, sans nom ni signature inventés.

## Notebook Colab YOLOv8s V4, 640

Le nouveau notebook livré dans `notebooks/SafeVision_V4_Dataset_20261213_Colab.ipynb` est lié au candidat et à son archive. Tous les interrupteurs sont faux : installation, Drive, extraction, contrôle de release, entraînement, reprise et test final. Le code charge les poids uniquement dans les cellules explicitement autorisées ; **aucun entraînement n'a été exécuté pour cette préparation**.

Après résolution des blocages, copier la release approuvée et une copie de `best_v3.pt` sur Drive. Initialisation prévue : YOLOv8s V3 vérifié par SHA et architecture ; taille 640, maximum 80 epochs, patience 15, batch 8 (4 puis 2 si VRAM insuffisante), AdamW, lr0 0,0005, seed 42. Ce sont des paramètres de départ, sans optimum démontré. Les augmentations en ligne sont réservées au train : mosaic modéré, variations de luminosité, pas de mélange des partitions. Choisir les variantes sur validation ; garder le test fermé jusqu'à la décision finale.

Conserver best/last, versions Torch/CUDA, paramètres, SHA de release, logs et métriques. Réévaluer le candidat localement sur CPU, sur données vérifiées et vidéos réelles, avant toute future intégration. Aucun changement de défaut applicatif ou de modèle n'est effectué ici. Les validations locales du notebook ne remplacent pas un essai réel Google Colab/GPU.
'''
 (BASE/'REPORT_V4_DATASET.md').write_text(text,encoding='utf-8')
 (c/'README_STATUS.md').write_text('''# Candidat V4 non approuvé\n\n999 images, 5816 boîtes, classes Hardhat 0 / Person 1 / Safety Vest 2.\nTrain 707, validation 146, réserve test 146. Les sources/captures et la sémantique des gilets restent à vérifier.\nLe dossier test ne constitue pas un test final indépendant certifié.\nAucune annotation humaine ou signature créée par cette préparation.\nLe notebook refuse le statut not_ready ; ne pas le remplacer par approved sans revue réelle.\nLes 30 diagnostics et leurs 3 sources sont interdits ; exclusion des dérivés anonymes non certifiée.\nLes images historiques, quatre nouvelles photos ciblées et une image publique suspecte restent hors partitions.\nAucune augmentation hors entraînement. Les fichiers split-manifest.initial/before-annotation-quarantine documentent l'historique, seul split-manifest.csv est actuel.\nLe data.yaml sans path absolu est portable ; fournir son chemin absolu à Ultralytics.\n''',encoding='utf-8')
 cards=''.join(f'<p><a href="analysis/plots/{name}.png"><img src="analysis/plots/{name}.png" alt="{name}" style="max-width:100%;width:850px"></a></p>' for name in ['split-counts','class-counts','object-sizes-640','empty-label-review'])
 (BASE/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>SafeVision V4 — candidat</title><style>body{font:17px system-ui;max-width:1100px;margin:35px auto;padding:0 20px;color:#172b4d;background:#f7f9fc}a{color:#1457bd}td,th{padding:12px;border:1px solid #ccd6e4}table{border-collapse:collapse;background:white}</style>'
  '<h1>SafeVision V4 — préparation provisoire</h1><p><strong>999 images candidates, 5 816 boîtes. Train 707 · Validation 146 · Test candidat 146.</strong></p><p>Aucun entraînement, aucune signature humaine. Test indépendant non certifié. Original intact, 2 799 images en quarantaine réversible. Quatre photos ciblées à annoter en supplément.</p>'
  '<p><a href="REPORT_V4_DATASET.md">Rapport détaillé</a> · <a href="review/index.html">Revue des 156 cas historiques</a> · <a href="candidate/gallery.html">Galerie du candidat</a> · <a href="candidate/split-manifest.csv">Manifeste CSV</a> · <a href="source-catalog.csv">Sources et licences</a></p>'+cards,encoding='utf-8')
 print(json.dumps({'report':str(BASE/'REPORT_V4_DATASET.md'),'candidate':999,'local_curated_intake':4,
    'mapped_annotation_decisions':len(decisions),'coordinate_adjustments':len(clipped),'vest_semantic_review_images':vest_review},indent=2))


if __name__=='__main__':main()
