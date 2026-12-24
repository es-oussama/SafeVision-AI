# Attribution et licences

## Livraison finale des expériences V1, V2 et V3

Le propriétaire du projet a fourni l'archive locale `SafeVision_Final.zip` pour l'intégration finale du 3 décembre 2026. Les checkpoints `models/best_v1.pt`, `best_v2.pt` et `best_v3.pt` sont importés sans modification, sans téléchargement et sans nouvel entraînement. L'ancien `models/best.pt` est conservé ; `models/backups/best-before-final-import.pt` en est une copie vérifiée et identique au V1 importé. Aucun de ces poids n'est publié par cette opération.

Les CSV, configurations d'entraînement, courbes, matrices de confusion et lots de prédictions originaux sont conservés dans `models/experiments/final/results/`. Le manifeste `docs/final_import_manifest.json` contient la CRC32, le SHA-256 et la taille des 29 fichiers extraits, ainsi que l'empreinte de l'archive et de la sauvegarde. Les fichiers d'origine ne sont pas réécrits pour arrondir ou harmoniser leurs chiffres.

La figure `models/experiments/final/derived/comparaison_performances.png` est une visualisation dérivée du CSV `comparaison_V1_V2_V3.csv`, réalisée avec Matplotlib par `scripts/plot_model_comparison.py`. Elle présente les évaluations de validation et les temps CPU Colab archivés, sans les attribuer à la machine locale. Les images annotées `Final_Test_V2/val_batch*.jpg` restent des dérivés du dataset et conservent l'attribution de celui-ci ; elles ne sont pas des illustrations générées par IA. Les comptages de dataset et les scores finaux par classe fournis dans la demande sont identifiés séparément dans `models/experiments/final/supplied_context.json`.

Les nouvelles importations ne modifient pas les licences des frameworks, du dataset ou des modèles. Les crédits et informations historiques ci-dessous restent applicables ; cette intégration n'apporte aucune autorisation supplémentaire de redistribution.

## Code et dépendances

Le code de cette application est distribué sous **GNU AGPL v3 ou ultérieure**, voir `LICENSE`. Les dépendances conservent leurs propres licences.

Ultralytics propose une licence AGPL-3.0 et une licence Enterprise. Sa [page officielle](https://www.ultralytics.com/license), consultée le 26 novembre 2026, présente les obligations de mise à disposition du code source pour les projets utilisant la voie AGPL, y compris les modèles personnalisés selon sa documentation. L’utilisation commerciale n’annule pas les obligations AGPL. Pour un produit propriétaire ou pour être exempté de ces obligations, vérifier les conditions Enterprise auprès d’Ultralytics. Ce dépôt local n’a pas été publié et ne constitue pas une validation juridique d’un futur mode de distribution.

## Dataset

**Construction Site Safety, version 27**, par **Roboflow Universe Projects**, distribué sur Roboflow Universe sous [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Source : [version 27](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/27).

Modifications décrites dans le projet : conservation des classes positives `Hardhat`, `Person`, `Safety Vest`, remappées vers les IDs 0, 1, 2 ; jeu après prétraitement communiqué de 2 799 images et 16 840 annotations. Le détail de suppression de deux images par rapport aux 2 801 images affichées dans la version source n’est pas disponible localement. Les fichiers du dataset ne sont pas redistribués ici. Toute redistribution d’images ou d’annotations doit conserver le crédit, le lien de licence et l’indication des changements, sans suggérer une approbation par Roboflow.

## Checkpoint

`models/best.pt` a été fourni par le propriétaire du projet. Il est utilisé tel quel et ignoré par Git pour empêcher une publication involontaire. Sa licence et sa redistribution doivent être examinées avec les licences applicables au modèle, au framework et aux données avant publication. L’exclusion Git ne suffit pas à satisfaire d’éventuelles obligations de fourniture des poids.

## Image de vérification locale

La photographie `outputs/bus-source.jpg` provient de l’[exemple officiel Ultralytics](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/assets/bus.jpg). Elle sert uniquement à la vérification technique locale. La sortie annotée et ses rapports sont ignorés par Git. Cette photo ne représente pas un benchmark de chantier et ne fournit aucune mesure de précision PPE.

## Ressources visuelles V2

- **Inter 4.1**, par Rasmus Andersson / Inter Project Authors, sous **SIL Open Font License 1.1**. Police fournie localement dans `static/fonts/InterVariable.woff2` ; texte complet dans `assets/licenses/Inter-LICENSE.txt`. [Source officielle](https://github.com/rsms/inter/tree/v4.1).
- **Lucide 0.468.0**, sous licence **ISC**, avec les mentions héritées précisées dans le fichier officiel. SVG locaux dans `assets/icons/` ; texte complet dans `assets/licenses/Lucide-LICENSE.txt`. [Source officielle](https://github.com/lucide-icons/lucide/tree/0.468.0).
- Le logo bouclier/vision `assets/logo.svg` est une création spécifique à SafeVision AI, distribuée avec le code de cette application.
- La copie `assets/demo/bus.jpg` de l’exemple officiel Ultralytics a servi au bouton de démonstration V2 et reste une fixture de vérification locale. Sa source est le dépôt Ultralytics sous AGPL-3.0 ; elle est attribuée ici. Cette scène urbaine sert à tester le flux technique, sans être présentée comme une validation PPE sur chantier. Aucun poids pré-entraîné générique n’est utilisé pour l’analyser.

`assets/sources.json` conserve les URL officielles et empreintes des ressources Inter et Lucide. `scripts/fetch_ui_assets.py` est un outil de maintenance optionnel ; aucune ressource distante n’est requise à l’exécution.

## Illustrations industrielles V3

Les scènes `assets/v3/inspection.png`, `video.png` et `monitoring.png` ont été générées pour ce projet le 27 novembre 2026 avec l’outil intégré **image_gen**, à partir de descriptions originales. Elles représentent des personnes et des sites fictifs, sans marque ni identité revendiquée. Le manifeste `assets/v3/generation.json` conserve les prompts complets, le mode de génération, les originaux et les chemins de sortie. Les fichiers WebP locaux sont des conversions de format de ces originaux ; aucun téléchargement tiers n’est requis à l’exécution.

L’interface identifie ces illustrations comme générées. Les boîtes du hero sont décoratives et signalées comme telles. Le bouton de démonstration soumet réellement l’illustration au modèle personnalisé ; ses résultats ne constituent pas une mesure de précision sur des scènes réelles. Les fixtures vidéo et caméra dérivées dans `outputs/v3/` servent aux contrôles techniques et sont étiquetées comme capture émulée ou illustration.

## Suivi temporel et dépendance LAP — évolution streaming

Le suivi des personnes utilise **ByteTrack fourni par Ultralytics 8.4.219**, avec une instance locale par session. Le code de cette dépendance conserve sa licence AGPL-3.0 ; voir [la référence ByteTrack officielle](https://docs.ultralytics.com/reference/trackers/byte_tracker/) et [les paramètres de suivi](https://docs.ultralytics.com/modes/track/). L'adaptation SafeVision gère des IDs qualifiés par session, l'expiration selon timestamps et des événements de vérification temporelle. Elle n'entraîne aucun modèle supplémentaire et n'implémente ni reconnaissance faciale ni réidentification d'apparence.

**lap 0.5.12**, projet gatagat/lap, est installé explicitement pour la résolution d'affectations utilisée par ByteTrack et fixé dans `requirements.txt` et `requirements-lock.txt`. Il conserve sa licence **BSD-2-Clause**, copyright Tomas Kazmar et contributeurs. [Page de la version sur PyPI](https://pypi.org/project/lap/0.5.12/), [dépôt officiel](https://github.com/gatagat/lap). Le texte de licence est fourni par le paquet installé dans `lap-0.5.12.dist-info/LICENSE` ; la licence de SafeVision n'en modifie pas les conditions.

## Vidéos réelles de vérification streaming

Les trois médias ci-dessous ont été téléchargés pour les contrôles logiciels et les mesures locales autorisés. Leur source, auteur, URL de licence, empreinte SHA-256, fichier original et extrait préparé figurent dans [`outputs/streaming/sources/provenance.json`](outputs/streaming/sources/provenance.json). Ils sont distincts des illustrations générées V3 et ne constituent pas un dataset annoté de précision PPE ou d'identités.

| Média source | Auteur / crédit | Conditions indiquées par la source | Dérivé local |
|---|---|---|---|
| [Workers Walking in Construction Site](https://www.pexels.com/video/workers-walking-in-construction-site-5434223/) | Everett Bumstead / Pexels | [Pexels License](https://www.pexels.com/license/) | `indoor_workers-clip.mp4`, fenêtre 4–10 s, côté maximal 640 px |
| [Construction Workers Walking at the Construction Site](https://www.pexels.com/video/construction-workers-walking-at-the-construction-site-8965526/) | Mikael Blomkvist / Pexels | [Pexels License](https://www.pexels.com/license/) | `outdoor_workers-clip.mp4`, fenêtre 0–6 s, côté maximal 640 px |
| [Men at work in building site.webm](https://commons.wikimedia.org/wiki/File:Men_at_work_in_building_site.webm) | Akum20 / Wikimedia Commons | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/), indiquée sur la page du fichier | `building_site-clip.mp4`, clip disponible d'environ 5,24 s, côté maximal 640 px |

Préparation : découpe temporelle et redimensionnement spatial, cadence source conservée, conversion locale en MP4 ; les sorties d'analyse ajoutent les annotations du modèle. Les clips et exports restent dans `outputs/`, ignoré par Git. Les crédits sont conservés volontairement, sans suggérer une approbation de SafeVision par les auteurs ou les personnes filmées. Les prédictions automatiques ne décrivent pas une évaluation individuelle des travailleurs représentés et ne prouvent pas leur non-conformité.

La [licence Pexels](https://www.pexels.com/license/), consultée pour ces médias, permet leur utilisation et modification sous ses conditions, notamment sans présentation offensante des personnes identifiables ni approbation suggérée. Les médias gardent leurs conditions d'origine ; ils ne sont pas replacés sous la licence du code SafeVision. Aucune nouvelle publication ou redistribution n'a été effectuée par le téléchargement local et les tests.
# Contrôles photographiques de validation ajoutés le 10 décembre 2026

Les fichiers originaux `assets/validation-controls/unworn-hardhat.jpg` et `unworn-vest.jpg` proviennent de Wikimedia Commons. Auteurs, pages source, licences CC BY-SA 3.0 et CC BY-SA 2.0 DE, empreintes et conditions des adaptations figurent dans [les crédits dédiés](assets/validation-controls/README.md) et `sources.json`. Ces contrôles ne servent pas à l'entraînement. Les annotations produites sont des adaptations à créditer selon la licence de chaque photographie.
