# SafeVision AI — préparation d'une éventuelle V4

État du 13 décembre 2026. Travail effectué sur D:. **Aucune modification de l'application, des poids ou des réglages ; aucun entraînement ni nouvelle inférence lancés dans cette phase.** Le notebook Colab livré n'est pas exécuté.

## Ce que cette phase permet, et ce qui exige encore une action humaine

Le dossier prépare une vérité terrain humaine, un évaluateur reproductible des trois modèles et l'audit du dataset historique. **Les 30 images sont encore non annotées. Les vrais TP/FP/FN, Precision, Recall et F1 des modèles ne sont donc pas encore calculables.** Le programme doit refuser ce calcul sur le template vierge ; il ne produit pas des zéros qui donneraient l'impression d'un résultat réel.

| Livrable | Usage |
|---|---|
| [Outil et dossier d'annotation des 30 originaux](../outputs/v4-preparation-20261213/annotation-pack/annotation.html) | Dessiner manuellement, renseigner les conditions, exporter puis faire vérifier les annotations. Aucun préremplissage YOLO. |
| [Contrat d'annotation](V4_ANNOTATION_SCHEMA.md) | Classes, boîtes dans le repère original, incertitudes, double revue, convention de gilet commune. |
| [Méthode d'évaluation et CLI](V4_EVALUATION_METHOD.md) | Matching à IoU fixée, TP/FP/FN et P/R/F1 par classe, exports d'erreurs, contrôle préalable des sources. |
| [Audit du dataset actuel](V4_DATASET_AUDIT.md) | Constats réellement mesurés, erreurs de format certaines et suspects à examiner, limites. |
| [Notebook Colab préparé](../notebooks/SafeVision_V4_Preparation_Colab.ipynb) | Étapes ultérieures ; installation, entraînement, reprise et test final désactivés par défaut. |
| [Reçu de release vierge](../outputs/v4-preparation-20261213/release-checklist.template.json), [manifeste de splits](../outputs/v4-preparation-20261213/split-manifest.template.csv), [YAML de départ](../outputs/v4-preparation-20261213/data-v4.template.yaml) | À compléter avec des données et une revue réelles ; aucun de ces templates n'approuve un dataset. |

## 1. Construire la référence humaine des 30 images

Les 30 frames originales comprennent dix images de chacune des trois vidéos, dont `video3-frame-000576.png`. Elles proviennent du paquet de diagnostic existant, avec hashes, dimensions, source et timestamp conservés. Les boîtes du benchmark ne sont pas copiées dans les annotations. Les originaux et les résultats de modèles doivent rester dans des espaces distincts pendant le premier passage humain, pour limiter l'ancrage sur leurs erreurs.

1. **Fixer la convention avant de dessiner.** Conserver les trois classes `0=Hardhat`, `1=Person`, `2=Safety Vest`. Décider explicitement si un harnais ou des bandes réfléchissantes entrent dans Safety Vest ; la réponse des modèles ne constitue pas cette décision. Annoter l'étendue visible selon une règle commune, pas des parties occultées inventées. Ne pas ajouter des classes « sans casque » ou « sans gilet » dans ce protocole.
2. **Premier annotateur :** dessiner tous les objets identifiables des trois classes, y compris une personne dont les EPI ne sont pas détectables ; renseigner couleur sombre/claire du casque, orientation, occultation et troncature. Une absence de visibilité n'est pas une absence réelle d'EPI. Les attributs non déterminables restent inconnus.
3. **Incertitudes :** les discuter avec le second humain. Une zone non résolue peut être explicitement ignorée avec classe et justification ; l'évaluateur divulgue ces exclusions. Ne pas transformer une image encore inconnue en négatif confirmé.
4. **Seconde revue :** contrôler indépendamment chaque boîte et chaque omission sur l'original, avant examen des prédictions. Un nom différent et une date dans le fichier attestent une procédure déclarée ; ils ne prouvent pas que le contrôle a été bien fait. Résoudre les désaccords et documenter les changements.
5. **Figer la version :** conserver l'export annotateur puis l'export vérifié, calculer leur SHA-256 et utiliser exactement le même export final pour V1/V2/V3. Une correction ultérieure crée une nouvelle version et impose de recalculer tous les modèles.

Les relations entre personnes et équipements sont optionnelles dans le fichier pour cette évaluation de détection. Sans relations humaines complètes, ne pas publier un score d'association ou de conformité. L'interface de préparation ne constitue pas une campagne d'annotation déjà réalisée.

## 2. Évaluer les trois modèles sur les mêmes annotations

Le [protocole détaillé](V4_EVALUATION_METHOD.md) est celui du script livré. Point principal : CPU et mêmes paramètres de post-traitement, confidence fixée à 0,15 puis 0,25, NMS IoU 0,45, **IoU de matching de référence 0,50**. Ces deux IoU ont des rôles distincts. Le premier tableau compare le comportement des profils actuellement livrés : V1/Fast416, V2/Balanced640, V3/Detailed640. Un second passage contrôlé à 640 pour les trois modèles est une expérience séparée, explicitement étiquetée ; il ne doit pas être confondu avec les profils de production.

Le matching s'effectue dans chaque image et classe, sans réutiliser un objet de référence. Une détection correcte vaut TP ; un doublon non apparié vaut FP ; une référence non retrouvée vaut FN. Une confusion de classe peut produire FP pour la classe prédite et FN pour la classe réelle. Aucun True Negative d'objet n'est inventé.

\[
Precision = \frac{TP}{TP+FP},\qquad Recall = \frac{TP}{TP+FN},\qquad
F1 = \frac{2TP}{2TP+FP+FN}.
\]

Un dénominateur nul est publié comme non défini, avec son support et ses comptes. Les scores sont agrégés à partir des comptes, sans moyenner arbitrairement les F1 d'images. Les strates « casque sombre », « dos » ou « occulté » viennent des tags humains des références ; le Recall peut y être calculé. Un FP de décor n'a pas une vraie couleur de casque ou une orientation de personne : **ne pas lui attribuer ces tags pour fabriquer une Precision par strate**. Conserver les FP globaux et les exemples localisés.

Les tailles des objets doivent être examinées à partir des boîtes originales et de leur taille projetée à l'entrée réseau. Les métriques à IoU 0,50 peuvent masquer un défaut de localisation ; prévoir une analyse complémentaire à IoU 0,75 et mAP sur un dataset indépendant suffisamment annoté, en conservant le protocole principal pour comparaison. Les résumés Precision/Recall du validateur Ultralytics peuvent utiliser le seuil qui maximise F1 ; les comparer directement à un score fixé à 0,25 serait ambigu. [Documentation de validation](https://docs.ultralytics.com/modes/val/).

## 3. Difficultés connues à transformer en questions mesurables

Les constats suivants sont des **observations visuelles du benchmark antérieur**, pas des métriques sur vérité terrain ni des preuves d'annotations incorrectes dans le dataset d'entraînement. Voir [l'étude de résolution](V3_RESOLUTION_STUDY_2026-12-13.md).

| Situation | Exemple observé | Ce qu'il faut annoter et mesurer |
|---|---|---|
| Casque sombre, fond peu contrasté, occultation | video3/576 : casque sombre partiellement masqué et coupé, absent aux six réglages. | Boîte visible et tag sombre/occulté/tronqué ; FN et Recall Hardhat avec support. Ne pas conclure que la couleur seule cause l'échec. |
| Travailleur filmé de dos | video3 : EPI réfléchissants, dos et balai devant une partie du corps. | Person et EPI séparément, orientation et occultation ; rechercher aussi des dos sans occultation pour distinguer les facteurs. |
| Petite personne en arrière-plan | iStock/213 et291 : 960 récupère un travailleur manqué à640. | Taille, FN Person et EPI ; vérifier les dimensions natives, sans confondre agrandissement et détail supplémentaire. |
| Faux positifs de structure ou engin | iStock/194/233, video2/82 : Person sur structure, crochet ou pneu. | Ajouter ces objets comme contexte négatif vérifié, sans les annoter Person ; mesurer FP et doublons sur scènes variées. |
| Person fragmentée / tronquée | video2/41/51/62/82 à1280 : plusieurs Person sur un même travailleur. | Une référence cohérente par personne visible ; compter les doublons FP et les erreurs de localisation. |
| Gilet dupliqué / mauvais propriétaire | video2/123 à960 : plusieurs boîtes du seul gilet gauche, l'une attribuée au droit. | Évaluer les doublons Vest ; ajouter une évaluation de relations distincte quand leurs références humaines existent. Un meilleur F1 de détection ne suffit pas à valider l'association. |

## 4. Auditer puis nettoyer le dataset actuel

Le dataset a été retrouvé hors du workspace : `D:\ETUDES\EMSI\3 EME ANNEE IIR\vision ordinateur\PPE-Dataset.zip` (154482178 octets, SHA-256 `353adabd45d55309a53e453e429ff5968785fa9a35f15572f2c383d83328de65`). L'audit a lu l'archive en flux, sans la modifier ni extraire massivement ses fichiers. Les anciennes mentions « absent de la copie locale » ne décrivaient pas la totalité du disque D: ; cette source est maintenant identifiée.

| Split historique | Images | Boîtes Hardhat | Boîtes Person | Boîtes Safety Vest | Labels vides non vérifiés |
|---|---:|---:|---:|---:|---:|
| train | 2603 | 3362 | 9691 | 3156 | 94 |
| valid | 114 | 79 | 166 | 41 | 30 |
| test | 82 | 110 | 174 | 61 | 22 |
| Total | **2799** | **3551** | **10031** | **3258** | **146** |

Constats automatiques réellement obtenus :

- Les **2799 images font toutes 640×640**. Toutes ont un label associé ; aucun label manquant ni orphelin n'a été trouvé dans cette archive.
- Les **16840 lignes** passent les contrôles cinq champs, nombres finis, classes0/1/2, centres et tailles normalisés, coins dans l'image (tolérance1e-6). **Zéro erreur structurelle détectée ne signifie pas zéro erreur d'annotation.**
- **10 occurrences**, toutes dans train, ont exactement les mêmes coordonnées sous des classes différentes. Elles sont des suspects de sémantique ou de duplication à examiner, sans correction automatique.
- **146 labels vides**, dont94/2603 dans train (3,61 %),30/114 dans valid (26,32 %) et22/82 dans test (26,83 %). Le notebook historique conserve les images puis filtre les classes originales0/5/7 vers0/1/2, et peut écrire un fichier vide : cette procédure peut expliquer leur existence, pas certifier que les images ne contiennent aucun objet cible.
- **Aucun doublon exact** de fichier image ou de pixels RGB normalisés, dans un split ou entre splits. Le dHash64 à distance maximale2 a proposé une paire à revoir (`youtube-391`/`youtube-392`, toutes deux dans valid), après3915801 comparaisons, sans atteindre sa limite. Ce test de similarité étroit ne détecte pas tous les recadrages, frames voisines ou mêmes scènes ; **l'absence de fuite de source n'est pas prouvée**.

Le YAML déclare bien les trois classes attendues et les répertoires train/valid/test. Le chemin absolu Colab `/content/PPE-Dataset` n'a pas été suivi sur Windows : l'audit résout les fichiers à l'intérieur de l'archive. Les proportions d'images historiques sont très déséquilibrées entre splits ; la provenance des groupes vidéo/sites doit être reconstruite avant de s'appuyer sur le test comme preuve d'indépendance. Aucun comptage fiable des casques sombres, dos ou occultations n'est disponible dans les seuls labels YOLO : ces propriétés exigent une revue des images.

Les détails et chemins des suspects se trouvent dans [le rapport JSON](../outputs/v4-preparation-20261213/dataset-audit/report.json), [les alertes](../outputs/v4-preparation-20261213/dataset-audit/flags.csv), [le registre des images](../outputs/v4-preparation-20261213/dataset-audit/images.csv) et [les candidats de similarité](../outputs/v4-preparation-20261213/dataset-audit/near_duplicate_review.csv). La [note d'audit](V4_DATASET_AUDIT.md) précise le périmètre et les tests du script.

Une recherche complémentaire des noms avant `.rf.` trouve **8 noms de base présents dans plusieurs splits** et **20 familles de noms vidéo `_mp4`/`_mov` traversant plusieurs splits**. Par exemple, des variantes `IMG_0871_mp4-23_jpg` apparaissent dans train/test et `IMG_3103_mp4-17_jpg` dans train/valid. Ce sont des indices de provenance commune, pas une preuve automatique d'identité de capture ; voir [les groupes à revoir](../outputs/v4-preparation-20261213/dataset-audit/source-family-review.json). Ils rendent insuffisante une conclusion fondée sur les seuls hashes exacts.

Une revue visuelle ciblée a porté sur **12 originaux**, disponibles avec les labels existants dans la [galerie d'audit](../outputs/v4-preparation-20261213/dataset-audit/review-sample/index.html). Elle ne produit pas de nouvelles annotations :

- Plusieurs images train examinées sont **déjà des mosaïques de scènes distinctes**, avec de petits carrés noirs ; l'une est aussi en niveaux de gris. Les copies préparées ne sont donc pas toutes des photographies brutes. Un découpage futur doit retrouver les parents de chaque sous-image, car une similarité de l'image entière peut manquer une partie commune à deux montages.
- Les trois exemples choisis parmi les labels vides montrent respectivement des engins, des cônes et une scène de librairie sans personne physique ou EPI clairement identifiable. Ils ne démontrent pas une omission certaine. Cela ne valide pas les146 fichiers vides ; ils restent à revoir individuellement.
- Quatre suspects de boîtes multiclasses portent sur des personnes/torse ou gilets partiellement coupés dans des montages. Des boîtes Person et Vest identiques peuvent être légitimes si seule cette partie est visible ; aucune suppression automatique n'est justifiée par ce seul signal.
- Les petits casques sélectionnés comprennent des fragments extrêmement petits ou au bord de montages. Leur identifiabilité et la cohérence des labels de troncature doivent être discutées humainement. Une boîte minuscule n'est pas, à elle seule, une annotation fausse.

**Aucune correction sémantique de label n'est certifiée ni appliquée par cet échantillon.** Les alertes forment une file de contrôle concrète. Retrouver autant que possible les originaux avant redimensionnement/mosaïque et leur appartenance train/valid/test est prioritaire. Pour V4, découper les sources brutes avant les augmentations, et réserver validation/test à des images réelles non augmentées, hormis le prétraitement commun d'inférence.

La stratégie de nettoyage doit conserver les sources et labels originaux en lecture seule. Chaque correction est appliquée dans une **nouvelle release**, avec raison, auteur et avant/après. Les alertes automatiques sont une file de revue : une petite boîte, une absence de label, un gros recouvrement ou un désaccord de modèles ne prouvent pas à eux seuls une erreur humaine.

- Corriger les erreurs certaines de format, de classe hors dictionnaire et de coordonnées invalides. Vérifier toute conversion de noms/classes et toute utilisation de `No-Hardhat`/`No-Vest` dans les sources historiques ; ne pas les fusionner aveuglément avec les classes positives.
- Revoir les images où des personnes ou EPI visibles ont été omis, où deux boîtes désignent le même objet, où un objet est mal localisé, et où « gilet » signifie des choses différentes. Les échantillons de contrôle doivent couvrir chaque split, chaque classe, des cas difficiles et des images choisies aléatoirement, sans se limiter aux désaccords du modèle.
- Résoudre les doublons exacts et les annotations contradictoires de la même image. Regrouper aussi les quasi doublons, recadrages, versions réencodées et frames voisines ; les garder dans le même split. Les similarités perceptuelles servent à proposer des candidats, pas à certifier seules une fuite ou une identité de scène.
- Traiter un label absent comme **inconnu** jusqu'à confirmation. Un fichier vide n'est un vrai négatif qu'après revue explicite de toutes les classes. Ne pas lancer l'entraînement pendant que des objets positifs sont laissés sans label.

## 5. Enrichir de façon ciblée

Commencer par un lot pilote de prises de vue variées et de négatifs vérifiés ; ajuster les volumes après les vrais comptes de support et d'erreurs, sans promettre aujourd'hui un nombre d'images suffisant. Les quotas portent sur les **sources et objets indépendants**, pas sur des milliers de frames presque identiques d'un seul clip.

| Axe | Collecte souhaitée | Contrôle |
|---|---|---|
| Casques sombres | Noir/bleu foncé, mats/brillants, fonds clairs/sombres, intérieur/extérieur, plusieurs distances. | Boîtes réellement visibles, couleurs humaines, diversité des travailleurs et sites ; conserver aussi des casques clairs pour éviter une régression. |
| Occultations et bords | Personnes se croisant, outils/balai, racks, casques coupés au bord, occultations partielles variées. | Règle visible cohérente ; aucune complétion imaginaire ; écarter ou ignorer de façon déclarée les objets indécidables. |
| Dos et profils | Travailleurs de face/dos/profil, tournant et entrant/sortant, différents vêtements et EPI. | Ne pas corréler systématiquement dos avec un seul type/couleur de casque. |
| Faux positifs | Structures, crochets, potelets, pneus, vêtements sur supports, EPI seuls ou scènes vides. | Tout objet cible réellement présent reste annoté ; un casque seul est un positif Hardhat, pas une image négative générale. |
| Plusieurs travailleurs | Proximité, tailles différentes, chevauchements, un seul gilet ou casque visible. | Person distinctes, EPI uniques ; conserver des relations humaines séparées pour auditer les transferts d'appartenance. |

Utiliser des prises de vue originales avec autorisations adaptées ou des données dont les droits et la provenance sont documentés. Ne pas intégrer automatiquement les extraits de démonstration iStock dans l'entraînement. Une éventuelle préannotation de **nouvelles données train** par un modèle reste une aide : chaque objet et omission doit être contrôlé ; les 30 références de comparaison restent annotées à l'aveugle.

Des augmentations modérées d'exposition/contraste, échelle et flou peuvent compléter la collecte, sur train uniquement. Elles ne remplacent pas de vrais casques sombres ou des scènes de dos. Éviter des transformations qui effacent la seule partie identifiable d'un objet en conservant son label intact. Les images synthétiques éventuelles restent identifiées et séparées de la preuve de qualité réelle.

## 6. Construire un test indépendant et limiter les fuites

**Les 30 frames ne sont pas ce test.** Elles sont corrélées, ont été sélectionnées en partie sur les erreurs de Balanced et ont guidé l'étude des tailles. Elles restent une suite de diagnostic/développement, hors train dans le plan recommandé. Leur indépendance par rapport aux anciens entraînements n'est pas établie par leur seul nom de fichier.

Avant tout nouvel entraînement, construire les groupes `source_group` : source originale, vidéo/prise continue, site, caméra/période et session de travailleurs lorsque connus. Rattacher à ce groupe tous ses extraits, variantes et augmentations. Le découpage se fait **par groupe**, jamais par frame aléatoire. Un ordre de grandeur proposé est 70 % train / 15 % validation / 15 % test par groupes, à ajuster pour conserver un support utile dans chaque classe et condition ; ce ne sont pas des proportions déjà réalisées.

Le test doit contenir de **nouvelles sources** représentatives absentes du train/val et des réglages, idéalement d'autres prises, jours, caméras et sites. Documenter les origines inconnues ; si elles empêchent de prouver la séparation, ne pas annoncer « sans fuite ». Le dédoublonnage doit comparer les hashes de fichiers, les pixels décodés, les similitudes et la provenance : les hashes exacts seuls ne détectent pas une frame voisine ou un recadrage.

Figer un manifeste de chaque split avec SHA image/label, groupe de source, groupe de quasi doublons, version et reviewer ; sceller le test avant la sélection. Choisir architecture, epochs, seuils et augmentations sur train/validation. Le test n'est ouvert pour comparaison finale qu'après gel du checkpoint et du protocole. Une itération guidée par ses erreurs le transforme en développement et exige un nouveau test pour une nouvelle affirmation d'indépendance.

Les objets d'un même clip ne sont pas des observations indépendantes. Publier les comptes par source et les supports des strates ; si l'on dispose de suffisamment de groupes indépendants, les intervalles de variabilité se construisent au niveau des groupes, pas en rééchantillonnant les frames voisines comme indépendantes.

## 7. Préparer puis entraîner éventuellement dans Google Colab

1. Terminer la double annotation des 30 images et comparer V1/V2/V3. Enregistrer les métriques à paramètres fixes et les erreurs localisées. Cela oriente le nettoyage, sans utiliser ces scores comme résultat de test indépendant.
2. Finaliser la nouvelle release après audit et revue humaine, les groupes et le test scellé. Faire approuver réellement le reçu livré ; il reste actuellement `not_ready`. Les labels YOLO contiennent une ligne par objet, classe puis centre/largeur/hauteur normalisés. Exporter seulement les annotations décidées ; le format simple ne porte pas nos incertitudes `ignore`. [Format officiel](https://docs.ultralytics.com/datasets/detect/).
3. Charger le [notebook préparé](../notebooks/SafeVision_V4_Preparation_Colab.ipynb) dans Colab, sélectionner un GPU disponible, enregistrer Torch/CUDA/GPU et fixer Ultralytics8.4.219. Ne pas installer le lock Windows CPU du projet sur Colab GPU. Copier le dataset de travail sur `/content`, sauvegarder la release et les checkpoints sur Drive. Les ressources Colab peuvent varier et les sessions s'interrompre ; aucune durée de calcul n'est promise. [FAQ officielle](https://research.google.com/colaboratory/faq.html?hl=en).
4. **Première expérience V4 proposée :** repartir d'une copie du V3 existant pour isoler l'effet des données, à640, avec un nouveau dossier de run. Point de départ non validé : maximum80epochs, patience15, batch8 à réduire si manque de VRAM, AdamW/lr0=0,0005, seed42, cache désactivé, augmentations modérées. Ces valeurs sont un protocole d'essai, pas un optimum. Tester ensuite l'enrichissement en gardant le reste fixe ; réserver un modèle nano à une expérience distincte pour la latence CPU. [API train](https://docs.ultralytics.com/modes/train/) et [configuration de la version fixée](https://github.com/ultralytics/ultralytics/blob/v8.4.219/ultralytics/cfg/default.yaml).
5. Répéter les variantes finalistes avec plusieurs graines si les ressources le permettent. Sélectionner sur validation les seuils et le checkpoint selon les erreurs par classe, le rappel des cas difficiles et les FP, avec une contrainte CPU fixée avant le test. Ne pas choisir uniquement le meilleur total de détections ou de statuts verts.
6. Conserver `best.pt`, `last.pt`, paramètres, manifeste, hashes et environnement ; reprendre une interruption depuis `last.pt` avec les mêmes données. Changer le dataset constitue une nouvelle expérience. La provenance du notebook est enregistrée avant le premier epoch pour rester disponible après interruption.
7. Après gel du choix, comparer V4 et les trois anciens modèles sur **le même nouveau test vérifié**, mêmes prétraitement et règles de scoring. Publier TP/FP/FN, P/R/F1 par classe et supports, plus les erreurs d'association séparément. mAP peut compléter ces résultats, sans remplacer le protocole à seuil fixe. **Le CLI livré aujourd'hui est volontairement limité aux30 références et àV1/V2/V3** : cette future campagne exigera d'adapter son chargeur/registre au nouveau holdout et au SHA du candidat V4, en conservant les fonctions de matching testées. La cellule mAP Colab seule ne réalise pas cette comparaison des quatre modèles.
8. Refaire les temps CPU dans SafeVision AI à threads constants, les vidéos et les essais physiques webcam. Les temps GPU de Colab ne valident pas les FPS CPU locaux. Un candidat reste `best_v4_candidate.pt` dans un nouveau répertoire, sans remplacement automatique des anciens poids ni modification des défauts.

## 8. Conditions avant une décision V4

L'objectif est de réduire les erreurs réellement observées, pas de promettre un gain avant annotation. Avant d'ouvrir le test, fixer un critère sur le rappel casque sombre, la précision Hardhat/Person/Vest, les faux conformes dus aux associations et la latence CPU. Choisir un compromis sur validation puis annoncer les résultats test tels quels, y compris les régressions ou supports insuffisants. Un gain de détection ne dispense pas de corriger séparément un problème d'association si celui-ci persiste.

Restent humains : convention de classe, tracé et revue des 30 références, validation des candidats d'erreurs du dataset, provenance des groupes, collecte et annotation du test indépendant, puis essais devant la webcam physique. **Aucune métrique de précision de V4 et aucun poids V4 n'existent à ce stade.**

## Vérifications de préparation réellement exécutées

- **20 tests Python** de l'évaluateur, **23 tests Python** du pack et **9 tests Python** de l'audit, réussis dans leurs lots ciblés ; **12 tests Node** de géométrie et de workflow réussis. Aucun modèle chargé par ces tests. Les anciens tests et benchmarks restent conservés ; ces vérifications ne sont pas une nouvelle mesure de qualité des modèles.
- **19 contrôles dans un vrai Chrome isolé**, à1440 et390pixels : dessin à la souris dans le repère original, déplacement au zoom, tags inconnus, revue par noms distincts, invalidation après reprise, export/import JSON en mémoire et conservation des29 autres images inconnues. Le navigateur de test a été fermé. Les rectangles arbitraires des captures sont des fixtures d'interface, pas une annotation humaine ; le JSON vierge du pack est inchangé. [Preuve navigateur](../outputs/v4-preparation-20261213/browser-qa/verification.json).
- Le notebook comporte six cellules de code syntaxiquement vérifiées, sans outputs ni execution_count. Son chemin désactivé et les contrôles de release ont fait l'objet de **six vérifications locales** sur des données synthétiques : état périmé révoqué, changement de label, mauvais appariement image/label et nouveau fichier bloqués. PyYAML n'étant pas installé dans cet interpréteur local de QA, le parseur restreint audité a servi de substitut uniquement pour ces tests de garde. **Le runtime GPU, PyYAML réel de Colab et l'entraînement n'ont pas été testés.** [Preuve notebook](../outputs/v4-preparation-20261213/notebook-validation-r2.json).
- Les caches d'un éventuel `--infer` futur de l'évaluateur sont dirigés versD: **après** validation humaine, avant import Torch ; le template vierge reste refusé sans créer ces caches ni lancer YOLO.

Le [contrôle final](../outputs/v4-preparation-20261213/final-verification.json) conserve les empreintes du code de production, des cinq poids, du paquet de sources et des nouveaux livrables. Les données réelles sont encore **non annotées** et aucun score réel P/R/F1 ni modèle V4 n'est produit.
