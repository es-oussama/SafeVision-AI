# Audit du dataset disponible pour V4 — 13 décembre 2026

Le dataset préparé a été **retrouvé sur D: dans une archive extérieure au projet**. Il contient bien 2 799 images et 16 840 lignes de boîtes. L'audit syntaxique ne trouve aucune coordonnée invalide, mais cela ne valide pas la justesse ou l'exhaustivité des annotations. Les mosaïques préencodées et les indices de sources communes entre splits nécessitent une revue avant une nouvelle évaluation.

Aucun poids, label existant, découpage de dataset ou fichier de production n'est modifié. Aucun réseau, modèle, entraînement ou calcul de précision/rappel n'est lancé.

## Ce qui est réellement accessible

Répertoire retrouvé : `D:\ETUDES\EMSI\3 EME ANNEE IIR\vision ordinateur`.

| Fichier | Taille en octets | Contenu effectivement constaté |
|---|---:|---|
| `PPE-Dataset.zip` | 154 482 178 | 5 599 fichiers : 2 799 JPG, 2 799 labels TXT et `data.yaml`. Dataset déjà filtré vers trois classes. |
| `SafeVision_AI_Training_ipynb.ipynb` | 35 955 369 | 94 cellules ; seules les cellules de code pertinentes ont été inspectées, sans exécution ni export des sorties du notebook. |
| `SafeVision_Final.zip` | 34 562 662 | 29 artefacts de modèles/expériences ; aucun `data.yaml` ni dataset brut. |
| `compvisionOussama.zip` | 94 649 946 | 4 335 fichiers, principalement code/dépendances ; aucun YAML de dataset dans l'inventaire. |
| `compvision Naouri-aymane.zip` | 94 604 163 | 4 335 fichiers ; aucun YAML de dataset dans l'inventaire. |

SHA-256 de `PPE-Dataset.zip` : `353adabd45d55309a53e453e429ff5968785fa9a35f15572f2c383d83328de65`.

Les [empreintes et inventaires](../outputs/v4-preparation-20261213/dataset-audit/discovery.json) consignent une recherche ciblée de noms sur D:, les exclusions des dépendances/caches et les erreurs d'accès aux répertoires protégés. Cette recherche n'est pas une preuve d'absence sur tout le disque. Aucun dataset YOLO décompressé n'a été confirmé par cette recherche ; le ZIP suffit pour l'audit en lecture continue, sans extraction massive.

Les bilans antérieurs décrivaient l'absence du dataset et du notebook **dans la copie `D:\SafeVision-AI` et dans l'archive finale importée**. La découverte extérieure du13décembre complète cet état historique. L'export Roboflow **avant filtrage/préaugmentation** n'est pas identifié ; le ZIP retrouvé ne doit pas être présenté comme cet export brut. Des noms, chemins et comptages concordants ne constituent pas àeux seuls une preuve de filiation octet par octet entre ce ZIP et chaque poids entraîné.

## YAML et transformation documentée

Le `data.yaml` réellement lu dans le ZIP contient :

```yaml
path: /content/PPE-Dataset
train: train/images
val: valid/images
test: test/images
nc: 3
names:
- Hardhat
- Person
- Safety Vest
```

Le chemin absolu Colab reste une information de provenance. L'audit du ZIP utilise ses membres relatifs et ne suit pas `/content` sur cet ordinateur. Les trois `args.yaml` historiques désignent `/content/PPE-Dataset/data.yaml` ; ce sont des réglages d'entraînement, pas les annotations elles-mêmes.

Les [cellules de code conservées sans sorties ni identifiants d'accès](../outputs/v4-preparation-20261213/dataset-audit/notebook-code-evidence.json), indices zéro-based13/14/46/47, décrivent le filtrage `0 → 0` Hardhat, `5 → 1` Person et `7 → 2` Safety Vest. Elles copient d'abord toutes les images, puis écrivent chaque label en ne conservant que ces classes. Un label peut donc devenir vide après filtrage. Cette procédure **n'établit pas que les boîtes conservées sont fausses**, ni que chaque image devenue vide est un négatif correct. Le notebook n'a pas été exécuté pour cet audit.

## Statistiques réellement mesurées

Source primaire : [report.json](../outputs/v4-preparation-20261213/dataset-audit/report.json), avec [inventaire image/label/SHA](../outputs/v4-preparation-20261213/dataset-audit/images.csv). Les 2 799 images décodées mesurent toutes **640 × 640**. Les comptages ci-dessous sont recalculés depuis les fichiers du ZIP, pas repris des anciennes métriques Colab.

| Split | Images et labels correspondants | Lignes de boîtes | Hardhat | Person | Safety Vest | Labels vides non revus |
|---|---:|---:|---:|---:|---:|---:|
| Train | 2 603 | 16 209 | 3 362 | 9 691 | 3 156 | 94 (3,61 %) |
| Validation (`valid/`) | 114 | 286 | 79 | 166 | 41 | 30 (26,32 %) |
| Test | 82 | 345 | 110 | 174 | 61 | 22 (26,83 %) |
| Total | **2 799** | **16 840** | **3 551** | **10 031** | **3 258** | **146** |

Les images se répartissent environ 93,0 % / 4,1 % / 2,9 %. Validation et test sont petits et possèdent une proportion de labels vides différente du train. Ces statistiques décrivent ce corpus ; elles ne prouvent ni sa représentativité ni une erreur de label.

La taille médiane `sqrt(largeur × hauteur)` des boîtes est 28,70 pixels pour Hardhat, 158,92 pour Person et 62,84 pour Safety Vest, en pixels du JPEG 640. Respectivement893/397/481boîtes mesurent moins de 16 pixels selon cette grandeur ; les plus petits casques descendent àenviron1,73pixel. Ce sont des tailles de labels existants, pas une preuve automatique d'annotation incorrecte. Leur visibilité réelle et l'étendue acceptable doivent être revues.

## Contrôles automatiques et portée exacte

Le [script réutilisable](../scripts/audit_detection_dataset.py) lit le YAML, un répertoire YOLO ou un ZIP local. Il contrôle les appariements image/label, cinq valeurs par ligne en détection, finitude, classe entière et déclarée, centres/dimensions normalisés, coins dans l'image avec tolérance1e-6, lignes répétées, boîtes identiques multiclasses, SHA fichiers/pixels et similarité perceptuelle optionnelle. Il ne lance aucune commande `download` du YAML.

Résultats :

- **0 label manquant**, 0 label orphelin ; 146 labels vides signalés séparément comme non revus.
- **0 erreur** de nombre de colonnes, valeur non numérique/non finie, classe hors0–2, dimension normalisée invalide ou coin hors image àla tolérance choisie.
- **0 ligne de boîte strictement dupliquée** de même classe ; **10 occurrences d'une boîte numériquement identique portant des classes différentes**, dans dix images train. Il s'agit de candidats de revue, pas de dix erreurs sémantiques confirmées.
- **0 groupe de fichiers image SHA-identiques** et **0 groupe de pixels RGB identiques**, dimensions comprises et orientation EXIF normalisée ; donc aucun doublon exact trouvé entre splits par ces méthodes.
- dHash64, distance maximale 2 : **une paire candidate** (`youtube-391`/`youtube-392`), toutes deux en validation ; 3 915 801 paires comparées, limite de sortie non atteinte. [Liste des paires àrevoir](../outputs/v4-preparation-20261213/dataset-audit/near_duplicate_review.csv). Ce seuil ne détecte pas toute ressemblance, transformation ou sous-image commune.

Les [flags détaillés](../outputs/v4-preparation-20261213/dataset-audit/flags.csv) restent des observations de fichiers. Une syntaxe valide ne détecte pas un casque oublié, une mauvaise classe, une boîte trop large, une personne coupée ou un propriétaire d'EPI erroné.

### Indépendance des sources : point ouvert

Une analyse **séparée des noms** trouve huit groupes ayant le même nom avant `.rf.` dans plusieurs splits et vingt familles vidéo suggérées par les suffixes `_mp4`/`_mov` dans plusieurs splits. Ces groupes peuvent se recouvrir ; ils ne sont pas vingt-huit fuites confirmées. Exemples : `IMG_0871_mp4-23_jpg` en train/test, `IMG_3103_mp4-17_jpg` en train/validation ; familles `IMG_3100_mp4` et `IMG_3103_mp4` présentes dans les trois splits. Les [groupes et fichiers membres](../outputs/v4-preparation-20261213/dataset-audit/source-family-review.json) sont explicitement des indices de noms àdocumenter, sans identité de capture certifiée.

La revue visuelle ci-dessous constate aussi des **mosaïques déjà encodées dans les JPG**. Deux mosaïques différentes peuvent partager une sous-image sans avoir le même SHA ou dHash global. L'absence de doublon exact ne permet donc pas de conclure àl'absence de fuite. Avant V4, retrouver si possible les images avant augmentation et les parents de chaque sous-image, puis définir les groupes source/capture **avant** un nouveau split. Un ancien `mosaic: 0.0` dans les args d'entraînement ne retire pas des mosaïques déjà présentes dans les fichiers.

## Revue visuelle de douze exemples, sans vérité terrain automatique

Une [galerie locale](../outputs/v4-preparation-20261213/dataset-audit/review-sample/index.html) juxtapose douze JPG originaux inchangés et des SVG affichant les labels préexistants. Son [manifeste](../outputs/v4-preparation-20261213/dataset-audit/review-sample/manifest.json) conserve les SHA image/label, motifs de sélection et tailles de boîtes. Les SVG sont une visualisation de l'existant, **pas de nouvelles annotations validées**.

Le coordinateur a inspecté les douze originaux. Cette sélection est déterministe et non aléatoire ; elle privilégie les motifs d'audit :

| Cas galerie | Motif | Constat visuel rapporté par le coordinateur |
|---|---|---|
| 01/02/03 | Un label vide par split | Aucun objet physique cible évident dans ces exemples : mosaïque train 01, cônes valid 02, librairie test 03. Les visages imprimés des couvertures du 03 ne sont pas des travailleurs physiques. Cela ne valide pas les 146 vides. |
| 04–07 | Boîtes identiques multiclasses | Images train déjà composées de plusieurs scènes. Un torse/gilet tronqué peut expliquer des étendues identiques ; aucun label n'est déclaré faux automatiquement. |
| 08/09 | Paire perceptuellement proche | Même scène de charpente avec travailleur ; les deux fichiers appartiennent au même split validation. |
| 10–12 | Petits casques | Images train composées et petits objets, àexaminer avec leurs sources avant augmentation. Aucun défaut sémantique n'est confirmé par leur seule petite taille. |

Le coordinateur relève des mosaïques et petits carrés noirs dans les exemples train 01/04–07/10–12, et une apparence grise pour 11. Ce constat concerne les fichiers vus, pas une quantification de la proportion de mosaïques dans tout le train. Les champs de la galerie restent `review_status: not_reviewed` car aucune annotation exhaustive et signée n'a été produite ; les observations ci-dessus ne remplacent pas cette étape.

La prochaine revue doit suivre le [schéma d'annotation V4](V4_ANNOTATION_SCHEMA.md) : annoter tous les objets visibles, leur étendue, visibilité/occultation, état porté/non porté et appartenance, conserver les incertitudes, puis faire une seconde revue. Aucun score local de précision/rappel/mAP ou de qualité d'association ne sera défendable sans référence complète et protocole fixé.

## Reproduire l'audit sans entraînement

Choisir un dossier de sortie neuf. Aucun fichier existant n'est écrasé et aucun ZIP complet n'est extrait :

```powershell
.venv\Scripts\python.exe scripts\audit_detection_dataset.py "D:\ETUDES\EMSI\3 EME ANNEE IIR\vision ordinateur\PPE-Dataset.zip" --output outputs\v4-preparation-20261213\dataset-audit-r2 --pixel-hash --near-hamming 2 --max-near-pairs 1000
```

Pour un dataset décompressé, remplacer la source par son `data.yaml` ou sa racine `train/images`, `valid/images`, `test/images`. `--root-override` permet de désigner une copie déplacée dont le YAML conserve un ancien chemin absolu ; `--names`/`--nc` permettent une racine sans déclaration de classes. Le parseur accepte le sous-ensemble YAML courant des datasets YOLO ; une syntaxe avancée non prise en charge doit être simplifiée explicitement, sans exécuter son contenu. Pillow est facultatif hors décodage/pixel-hash/dHash.

La [préparation de galerie](../scripts/prepare_dataset_audit_review.py) est également reproductible depuis le rapport, dans un nouveau dossier. Elle copie seulement les originaux choisis et leurs labels existants ; elle n'altère pas le dataset.

Neuf [tests synthétiques ciblés](../tests/test_dataset_audit.py) contrôlent notamment valeurs non finies, bornes, classes, labels vides/manquants, doublons et labels divergents entre splits, ZIP à chemin traversant, images réencodées, paires perceptuelles seulement candidates et refus d'écrasement. Ils n'importent aucun détecteur. **Neuf tests réussissent** ; le [journal](../outputs/v4-preparation-20261213/dataset-audit/tests-dataset-audit.log) et la [preuve avec empreintes des scripts](../outputs/v4-preparation-20261213/dataset-audit/tests-dataset-audit.json) sont archivés. Aucune ancienne preuve de tests ou d'expériences n'est remplacée.
