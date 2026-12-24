# Sources et conditions de licence

La livraison est assemblée localement sur D:. Les registres conservent les auteurs, URL, licences déclarées, empreintes et transformations disponibles. Les droits individuels des images de collections tierces conservent leur périmètre documentaire.

## Code et modèles

Le code SafeVision AI est fourni sous GNU AGPL v3 ou ultérieure, avec le texte dans LICENSE. Les quatre checkpoints personnalisés ont été fournis par le propriétaire du projet et leurs SHA-256 sont conservés. Les conditions d’Ultralytics couvrent le framework et les modèles qui en dérivent. La page officielle présente les voies AGPL-3.0 et Enterprise. Les notebooks historiques livrés ont leurs sorties retirées et une clé intégrée remplacée par une saisie interactive. Les originaux sont conservés sur D:. [Conditions Ultralytics](https://www.ultralytics.com/license)

Les dépendances gardent leurs propres licences. Le suivi utilise l’implémentation ByteTrack d’Ultralytics et lap sous BSD-2-Clause. Les textes et attributions Inter et Lucide se trouvent dans assets/licenses et NOTICE.md.

## Corpus d’apprentissage

| Corpus | Utilisation | Licence déclarée par le fournisseur | Preuve conservée |
|---|---|---|---|
| Construction Site Safety V27 | Corpus historique V1–V3, remappé en trois classes | CC BY 4.0 | Notebook historique, ZIP retrouvé, audit et manifeste d’importation |
| Construction Site Safety V30 | 127 images de validation V4, issues de la collection historique commune | CC BY 4.0 | Export original V30, manifeste de sélection et preuves fournisseur |
| Ultralytics Construction-PPE importé en novembre 2026 | 861 images train V4, collection mixte collectée/générée | CC BY 4.0 | Archives importées, instantané documentaire et manifeste d’images |

Les pages actuelles de Construction-PPE et Roboflow V30 affichent CC BY 4.0. L’instantané utilisé pour V4 reste celui des fichiers et métadonnées du run, dont les contenus peuvent différer des versions actuelles du catalogue. Les corrections de classes et boîtes sont des propositions assistées conservées avec leur provenance. Les crédits fournisseur et l’indication des modifications doivent accompagner les dérivés. [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/), [Roboflow V30](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/30), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Les treize conflits de droits déjà répertoriés dans les données en attente restent exclus du lot expérimental. Le dossier de preuves distingue licence collective déclarée et provenance individuelle documentée. Le [registre V4](../datasets/v4_experimental_20261215/dataset/metadata/publisher-license-evidence.json) contient les limites de ces vérifications.

## Réserve de 28 photos

Les 25 photos DVIDS sont créditées à leurs auteurs et séries USACE dans intake.json. Les conditions DVIDS précisent les usages et limites de ses médias publics. Les trois autres photos ont leurs crédits ci-dessous. [Conditions DVIDS](https://www.dvidshub.net/about/copyright)

| Fichier | Auteur / crédit | Conditions indiquées |
|---|---|---|
| commons-switch-room.jpg | Ger Hagens | CC BY 4.0 |
| commons-warehouse.jpg | Shixart1985 / Nenad Stojković | CC BY 2.0 |
| commons-dark-helmet-dali.jpg | Bobby Petty / U.S. Army Corps of Engineers | Domaine public fédéral américain déclaré sur Commons |

Les pages source, licences et SHA de chaque photo sont conservés dans le [registre des 28 photos](../datasets/v4_final_review_20261214/test/intake.json) et le registre CSV de clôture. Les annotations, boîtes et vues comparatives sont des dérivés de ces images. Les champs de revue humaine restent vierges. [Registre CSV](../outputs/final-audit-20261220/source-register.csv)

## Médias de démonstration et essais vidéo

Les fichiers video2 et video3 sont rapprochés des sources Pexels documentées par leurs SHA. Les crédits Everett Bumstead et Mikael Blomkvist, URL et conditions Pexels restent dans le manifeste des médias. L’extrait iStock fourni sert aux contrôles locaux. Une preuve de licence pour sa diffusion doit accompagner une présentation ou redistribution concernée. Le registre décrit ce point ouvert.

Les photographies de casque et gilet non portés gardent leurs conditions CC BY-SA 3.0 et CC BY-SA 2.0 DE. Les trois illustrations industrielles de l’interface sont des créations image_gen, avec prompts et origine documentés. Les cadres illustratifs sont indiqués dans l’interface. [Crédits des contrôles](../assets/validation-controls/README.md), [Provenance des vidéos](../outputs/streaming/sources/provenance.json), [Pexels License](https://www.pexels.com/license/), [Attributions générales](../NOTICE.md)
