## Clôture assistée par IA du 22 décembre 2026

La livraison actuelle emploie le mode explicite AI-reviewed-provisional de evaluate_final_models.py sur les 28 photographies, avec un sceau de référence distinct. Les deux passes IA ne remplissent aucun champ humain. Les résultats restent assistés par IA et provisoires. Le mode humain strict décrit ci-dessous pour les 30 frames historiques est conservé. [Méthode et résultats actuels](TECHNICAL_REPORT.md).

---

# Évaluation V4 à partir d'annotations humaines vérifiées

Mise à jour du13décembre2026 : une [voie préliminaire distincte](PRELIMINARY_EVALUATION_2026-12-13.md) a été exécutée àla demande explicite de l'utilisateur sur les brouillons qu'il déclare avoir examinés visuellement. Elle ne change pas les exigences strictes décrites ci-dessous. Son CLI `evaluate_preliminary_annotations.py --preliminary` ne crée aucune signature et ses résultats sont toujours marqués provisoires ; il ne doit pas être confondu avec une évaluation strictement vérifiée.

`scripts/evaluate_human_annotations.py` prépare une évaluation de **détection par classe**, à seuils fixes, pour les checkpoints locaux V1/V2/V3. Il ne remplit aucune annotation et ne transforme aucune prédiction en vérité terrain. Tant que les30 images ne sont pas annotées puis vérifiées par un second humain, le script refuse de calculer des métriques ou de lancer un modèle.

## Données et barrière de validation

Le format humain suit [V4_ANNOTATION_SCHEMA.md](V4_ANNOTATION_SCHEMA.md). Le fichier doit porter `format="safevision_human_ground_truth_v1"`, les classes exactes `0=Hardhat`, `1=Person`, `2=Safety Vest`, et une chaîne `annotation_policy` non vide rédigée par les humains. Cette convention précise notamment ce qui est considéré comme gilet face à un harnais ou à des bandes réfléchissantes ; le script n'en invente aucune.

Le gate exige les30 items du manifeste source, sans sous-ensemble ni doublon. Les identifiants d'image suivent l'ordre du manifeste (1..30). Il compare les noms de PNG, dimensions, SHA du fichier, SHA des pixels RGB, source vidéo/SHA, numéro et temps de frame, type et raisons de sélection. Il vérifie les fichiers PNG originaux eux-mêmes. Aucun chemin sortant du dossier `pack/images` n'est accepté.

Chaque item doit être `verified`, porter `all_visible_target_objects_reviewed=true`, une liste `objects`, les deux signatures humaines distinctes et leurs dates ISO8601 avec fuseau. Le contrôle doit être postérieur ou égal à l'annotation. `confirmed_empty` est un booléen concordant avec la liste entière, objets ignorés inclus : `objects:null` n'est jamais une image négative. Un objet ignoré exige une note humaine d'incertitude. Les boîtes XYXY doivent être finies, strictement positives et contenues dans l'image ; identifiants et boîtes identiques d'une même classe ne peuvent pas être dupliqués. Les relations facultatives restent séparées de la détection ; si elles sont renseignées, leurs références/classes et l'unicité du propriétaire sont vérifiées.

Les attributs absents restent inconnus. `helmet_color` ne peut qualifier qu'un Hardhat, `orientation` qu'une Person ; `occlusion` est explicite. `truncated` absent reste inconnu et doit être booléen lorsqu'il est présent. Aucun script ne déduit la couleur, l'orientation ou une absence d'occultation.

Les noms, dates et cases de validation sont une barrière de procédure : **un programme ne peut pas certifier que deux personnes ont réellement examiné toutes les boîtes**. Une revue humaine indépendante reste nécessaire.

Validation sans inférence ni création de dossier de résultats :

```powershell
.venv\Scripts\python.exe scripts/evaluate_human_annotations.py `
  --annotations CHEMIN/annotations-verifiees.json `
  --pack outputs/final-validation-20261210/annotation-pack `
  --validate-only
```

Un template vierge, une convention non renseignée, un brouillon ou un seul item non vérifié sont refusés. Aucun tableau de zéros n'est produit pour ces états. Le template ancien `safevision_manual_audit_NOT_COCO` est également refusé.

## Conditions comparables

- Politique `native` par défaut : V1/Fast416, V2/Balanced640, V3/Detailed640. Les trois utilisent les mêmes30 PNG RGB originaux, sans redimensionnement préalable du fichier source.
- Points de fonctionnement séparés à confiance0.15 et0.25 ; NMS de classe à IoU0.45, `max_det=300`, `agnostic_nms=false`.
- CPU avec4 threads intra-op vérifiés au forward, FP32, sans suivi, TTA ni demi-précision. La conversion RGB→BGR et le letterboxing carré sont ceux de `PPEDetector` en production. Les coordonnées exportées restent en pixels originaux.
- Option `--resolution-policy controlled640` : une **étude distincte et explicitement nommée** où les trois familles reçoivent640. Le profil global de l'application n'est pas changé. La provenance de l'instance externe et la forme réelle du tenseur déclarent640, y compris pour Fast. Ne pas mélanger ces résultats avec le tableau natif.

Le mode `--infer` est une opération explicite pour une future exécution, après le gate complet. Il charge chacun des trois checkpoints locaux une seule fois et appelle les deux seuils sur chaque image (180 prédictions). Un hook compatible avec la copie interne d'Ultralytics atteste `[1,3,s,s]`, CPU, FP32 et4 threads ; aucune inférence supplémentaire n'est requise pour cette vérification. Le script vérifie l'architecture/classes via le chargeur de production et le SHA des poids. Ce mode n'a pas été exécuté pour préparer l'évaluateur.

```powershell
# À exécuter uniquement après la vraie annotation et sa vérification humaine.
.venv\Scripts\python.exe scripts/evaluate_human_annotations.py `
  --annotations CHEMIN/annotations-verifiees.json `
  --pack outputs/final-validation-20261210/annotation-pack `
  --resolution-policy native --infer --output outputs/v4-evaluation-NOUVEAU
```

Le script n'est pas un benchmark de vitesse : ses vérifications de provenance et exports ne fournissent pas une comparaison de performances CPU.

Pour le futur mode local `--infer`, les répertoires temporaires et caches sont placés dans le workspace : `.cache/tmp` pour `TEMP`, `TMP`, `TMPDIR`, `.cache/torch` pour `TORCH_HOME`, `.cache/ultralytics` pour `YOLO_CONFIG_DIR` et `.cache/matplotlib` pour `MPLCONFIGDIR`. Sur cette installation, ces chemins sont sur **D:**. Ils sont créés seulement après le gate humain complet, avant tout import de Torch/Ultralytics ; le cache Python de `tempfile` est également actualisé si un import précédent avait retenu C:. Cela ne modifie que le processus d'évaluation, jamais les variables Windows de l'utilisateur ou du système. La validation seule et le refus du template ne créent pas ces dossiers. Les chemins réellement utilisés sont enregistrés dans la provenance d'une future inférence.

## Appariement et zones ignorées

Le seuil **IoU d'évaluation est0.50**, distinct de l'IoU NMS0.45. L'IoU est l'aire d'intersection divisée par l'aire d'union de deux boîtes.

Pour chaque image et chaque classe, indépendamment :

1. Trier les prédictions par confiance décroissante, puis par identifiant croissant en cas d'égalité.
2. Pour chaque prédiction, choisir le vrai objet GT non encore apparié avec la plus grande IoU. Si plusieurs IoU sont égales, l'identifiant GT sert de départage déterministe. Une IoU≥0.50 donne un TP et consomme cette GT une seule fois.
3. Sans GT libre admissible, un chevauchement IoU≥0.50 avec une GT réelle déjà appariée reste un **FP de doublon**, même si une zone ignorée recouvre aussi cette région.
4. Sinon, une zone `ignore=true` de la **même classe**, à IoU≥0.50, peut exclure cette prédiction du décompte FP. Chaque exclusion est consignée. Une zone ignorée peut couvrir plusieurs prédictions ; elle ne crée ni TP ni FN.
5. Les autres prédictions donnent des FP. Les objets GT réels non appariés donnent des FN. Une confusion de classe peut ainsi créer un FP dans la classe prédite et un FN dans la vraie classe ; elle n'est jamais appariée entre classes.

La priorité aux GT réelles empêche une zone ignorée de masquer un doublon sur un objet validé. Le nombre de GT ignorées et de prédictions exclues est affiché. Cette politique ignore fondée sur l'IoU est celle de ce script ; elle ne prétend pas reproduire toutes les conventions COCO/crowd.

## Métriques et dénominateurs

Les comptes sont additionnés sur les30 images, séparément pour chaque modèle, seuil et classe. Les images n'ont aucun poids artificiel et leurs ratios ne sont pas moyennés.

| Mesure | Définition | Valeur si dénominateur nul |
|---|---|---|
| Précision | `TP/(TP+FP)` | `null` (N/A) |
| Rappel | `TP/(TP+FN)` | `null` (N/A) |
| F1 | `2TP/(2TP+FP+FN)` | `null` (N/A) |
| Support | `TP+FN` | Compte0 explicite |

Les dénominateurs sont exportés. Si le support GT vaut0 mais qu'il existe des FP, le rappel est N/A, tandis que la précision et F1 valent0 selon leurs dénominateurs non nuls. Si des GT existent sans aucune prédiction, la précision est N/A et rappel/F1 valent0. Une absence simultanée de GT et de prédictions donne les trois ratios N/A. Dans le CSV, `null` est une cellule vide ; dans le JSON, c'est `null`.

Les vrais négatifs ne sont pas définis ni inventés pour cette évaluation d'objets. Les scores aux seuils fixes ne sont ni une courbe précision-rappel, ni une AP/mAP COCO, ni une mesure de conformité réelle.

## Strates et attribution prudente des FP

L'appariement est effectué une fois globalement par image/classe, puis les TP et FN sont répartis selon les **tags GT humains** : couleur du casque, orientation d'une personne, occultation et troncature. Les valeurs inconnues restent dans une strate `unknown`. Les boîtes ignorées sont comptées à part.

Une strate de taille utilise l'aire de la boîte GT divisée par l'aire de l'image originale : `<0.01`, `[0.01,0.10)`, `≥0.10`. Ces seuils relatifs sont propres à cette étude, sans prétendre aux catégories COCO.

Un faux objet n'a souvent aucun tag humain attribuable. Le script ne lui invente donc pas une couleur « sombre », une orientation « dos » ou une occultation à partir d'une GT voisine. Les strates GT exposent **TP, FN, support et rappel** ; leurs FP, précision et F1 restent N/A. Tous les FP sont conservés dans les métriques globales. Une table descriptive séparée peut répartir les FP selon la taille de leur **boîte prédite** ; elle ne doit pas être confondue avec les strates de taille GT.

## Archives et sorties

`--predictions CHEMIN/predictions.json` permet une évaluation sans modèle uniquement si l'archive porte `format="safevision_predictions_for_human_evaluation_v1"` et la totalité des180 cas attendus. Elle doit correspondre exactement au manifeste, aux SHA de chaque fichier/pixels, aux numéros de frame et SHA vidéo, au registre des checkpoints locaux/SHA, à la politique de résolution, aux seuils et paramètres, aux SHA du code de détection/prétraitement et aux preuves de forme/CPU/threads réels. Une archive vidéo, une autre résolution ou un ancien rapport n'est pas converti implicitement. Le chemin simple est une nouvelle exécution après le gate.

L'archive créée par `--infer` peut ensuite être évaluée avec :

```powershell
.venv\Scripts\python.exe scripts/evaluate_human_annotations.py `
  --annotations CHEMIN/annotations-verifiees.json `
  --predictions CHEMIN/evaluation-precedente/predictions.json `
  --resolution-policy native --output outputs/v4-relecture-NOUVEAU
```

Le dossier de sortie doit être nouveau. Il contient `manifest.json`, `summary.json`, `class_metrics.csv` (18 lignes), `per_object_errors.json` (TP/FP/FN et exclusions explicites), et les tables de strates/tailles FP lorsqu'elles ont des observations. Le SHA de la GT, sa convention humaine, les règles d'appariement et le seuil d'évaluation accompagnent les résultats. Les empreintes de GT, images, code, archives et poids sont revérifiées avant publication. Les prédictions fraîches sont conservées dans `predictions.json` et, de façon incrémentale, `predictions.incremental.jsonl`.

Les30 images sont courtes, corrélées et en partie sélectionnées par des déclencheurs de modèle. Même après annotation, ce paquet ne représente pas un échantillon aléatoire de tous les chantiers. La détection par classe reste séparée de l'association personne-EPI, de l'identité temporelle et de la conformité. Aucun résultat réel n'est annoncé tant que les humains n'ont pas complété puis vérifié la GT.

## Tests sans modèle

`tests/test_human_annotation_evaluation.py` utilise uniquement des boîtes et de petits PNG **synthétiques de test**, explicitement identifiés comme tels, dans des dossiers temporaires. Ces fixtures ne sont jamais écrites dans le pack réel ni présentées comme des annotations humaines. Les tests couvrent notamment doublons, ordre des confiances, confusion de classes, ignore de même classe, priorité GT réelle, dénominateurs nuls, absence d'attribution de couleur aux FP, refus des GT incomplètes, provenance incorrecte, doublons GT, boîtes invalides et archives incompatibles.
