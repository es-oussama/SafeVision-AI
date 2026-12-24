# Datasets et prétraitement — clôture V4

Audit documentaire et structurel du 20 décembre 2026. Les données et annotations originales restent intactes.

| Corpus | Split | Images | Labels vides | Hardhat | Person | Safety Vest |
| --- | --- | --- | --- | --- | --- | --- |
| V4 | train | 861 | 0 | 1195 | 1745 | 1205 |
| V4 | val | 127 | 0 | 148 | 213 | 80 |
| V1-V3 archive compatible | train | 2603 | 94 | 3362 | 9691 | 3156 |
| V1-V3 archive compatible | val | 114 | 30 | 79 | 166 | 41 |
| V1-V3 archive compatible | test | 82 | 22 | 110 | 174 | 61 |


V1, V2 et V3 désignent dans leurs configurations /content/PPE-Dataset/data.yaml, issu du filtrage de Construction Site Safety V27. Le ZIP retrouvé est compatible avec les comptages et le notebook historique. Une filiation complète entre chaque octet de ce ZIP retrouvé et les trois entraînements demeure partiellement documentée.

Le corpus initial possède 2 799 JPEG de 640 × 640 et 16 840 boîtes. Les 146 labels vides et dix coïncidences multiclasses ont été signalés pour revue. Les audits historiques décrivent huit groupes de noms et vingt familles vidéo présents dans plusieurs splits, ainsi que des mosaïques préencodées. La séparation ancienne possède donc des risques de sous-images communes malgré l’absence de doublons exacts.

V4 a été entraînée expérimentalement sur 988 images et 4 586 boîtes provisoires. Le train contient 861 images Construction-PPE, la validation 127 images de la collection Roboflow commune V1/V27/V30. Les 590 images encore en attente restent hors du lot. Les treize conflits de droits explicitement répertoriés parmi ces attentes ont été exclus de cette sélection. Les contrôles de clôture vérifient 1 976 SHA image/label, les classes et les coordonnées. Ils trouvent zéro doublon exact et zéro groupe de collection traversant train/validation. Cette séparation en deux collections expose un décalage de domaine et une diversité de sources limitée.

Les 988 labels V4 contiennent tous au moins une boîte cible provisoire. Le lot entraîné comporte donc zéro label de négatif vide. La réserve propose six scènes considérées vides lors de la revue IA. La couverture du train en casques sombres, occultations, distances et éclairages reste partiellement documentée, avec des statistiques de difficulté plus précises pour le test annoté provisoirement.

Les bruts V4 gardent leurs dimensions natives. Le chargement corrige l’orientation EXIF pour les images, utilise RGB uint8 dans le pipeline puis le format BGR attendu par le prédicteur Ultralytics. Le letterbox carré conserve les proportions, ajoute du padding et normalise vers un tenseur BCHW FP32 /255. Les boîtes reviennent dans les coordonnées originales. Le redimensionnement des aperçus concerne l’affichage.

L’original commons-warehouse.jpg de la réserve dépasse la limite de 24 mégapixels de l’import applicatif. L’évaluateur hors ligne utilise son original scellé. Pour un essai d’interface, un aperçu redimensionné est disponible dans outputs/final-validation-20261217/review, avec les vues de revue conservées.

Les corrections assistées de gilets, boîtes manquantes et classes harmonisées sont conservées en brouillon avec leurs notes et provenance dans les audits de préparation. La convention inclut les personnes identifiables, les vrais casques de toute couleur et les véritables gilets de sécurité. Les vêtements ordinaires, harnais seuls et bandes isolées demandent une distinction visuelle. Les annotations fournisseur et les propositions IA restent sujettes à omission ou mauvaise classe.

Les 30 frames de diagnostic et leurs vidéos restent hors du corpus V4. Les 28 photos réservées sont comparées aux corpus historique et V4 par SHA des fichiers et pixels, avec zéro recouvrement exact. Elles proviennent de six groupes, dont des séries corrélées. Les sources de capture cachées, sous-images transformées et corpus du préentraînement COCO demandent une documentation supplémentaire pour certifier une indépendance complète.

![Distribution des classes](../outputs/final-audit-20261220/dataset-class-distribution.png)

![Exemples historiques, sélection déterministe](../outputs/final-audit-20261220/dataset-examples-historical.jpg)

![Exemples V4, sélection déterministe](../outputs/final-audit-20261220/dataset-examples-v4.jpg)

Ces planches montrent des types d’images. Les neuf exemples par corpus constituent une sélection illustrative. La galerie historique d’audit et les galeries d’annotation conservent les boîtes existantes et les observations de revue.

[Audit historique](V4_DATASET_AUDIT.md) · [Manifeste V4 expérimental](../datasets/v4_experimental_20261215/dataset/EXPERIMENTAL_MANIFEST.json) · [Audit de clôture](../outputs/final-audit-20261220/dataset-audit.json) · [Sources et licences](FINAL_SOURCES_AND_LICENSES.md)
