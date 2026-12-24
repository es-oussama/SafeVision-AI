# SafeVision AI — résultats préliminaires V1/V2/V3

**Ces résultats utilisent une référence provisoire**, assistée par IA puis déclarée visuellement contrôlée par l'utilisateur. Le fichier reste en brouillon. Aucune signature, soumission automatique ou seconde revue indépendante n'a été fabriquée.

Le [rapport détaillé HTML](../outputs/preliminary-evaluation-20261213/report.html) contient les tableaux par classe/source, quatre graphiques et les priorités V4. Sa [version Markdown](../outputs/preliminary-evaluation-20261213/REPORT_PRELIMINARY.md) conserve aussi la méthode et les commandes de reproduction.

## Protocole exécuté

- Le fichier existant `annotations-ai-draft.json` est utilisé directement, sans modification. SHA-256 : `00b94b1288e3fc322f6e12bbaee7395945b1a4e12788def84522c0215812e392`.
- 30 PNG originaux ; 140 objets de référence : Hardhat50, Person50, Safety Vest40. Les 50 boîtes Person sont des observations répétées, pas50 travailleurs distincts.
- Les classes, boîtes XYXY, pixels et empreintes source, identifiants et90relations ont passé les contrôles d'intégrité. Aucun conflit de propriétaire ni relation sous50 % de recouvrement de la boîte d'équipement avec sa personne n'a été trouvé. La géométrie seule ne certifie pas la justesse d'une relation.
- 90 prédictions réelles, CPU FP32,4 threads vérifiés, batch1, sans suivi ni TTA. Tailles natives : V1/Fast416, V2/Balanced640, V3/Detailed640.
- Confiance0,25 ; IoU NMS0,45 ; matching par classe àIoU0,50, une référence au plus par détection correcte, sans réutilisation d'une référence.

## Résultats globaux

Précision, rappel et F1 ci-dessous sont **micro**, calculés après addition des TP/FP/FN des trois classes, pour chaque modèle.

| Modèle | TP | FP | FN | Précision | Rappel | F1 |
|---|---:|---:|---:|---:|---:|---:|
| V1 · 416 |113|9|27|92,62 %|80,71 %|86,26 %|
| V2 · 640 |106|13|34|89,08 %|75,71 %|81,85 %|
| V3 · 640 |114|7|26|94,21 %|81,43 %|87,36 %|

V3 est le meilleur sur ce critère global, avec **1,10point de F1** d'avance sur V1. Le F1 macro (moyenne non pondérée des trois classes) vaut86,57/82,45/86,87 % pour V1/V2/V3. Les écarts sont descriptifs ; aucune significativité statistique n'est établie.

## Compromis et V4

V3 obtient les meilleurs F1 Hardhat (89,13 %) et Person (89,80 %), mais son F1 Vest (81,69 %) est inférieur à V1 (90,41 %) et V2 (89,47 %). Sur les10casques sombres de video3, les TP sont5/1/2 pour V1/V2/V3 ; les scènes et travailleurs ne sont pas indépendants. Une couleur, une occultation et une pose corrélées ne permettent pas d'établir une cause unique.

V4 doit prioriser des données nouvelles de casques sombres et partiellement occultés, les petits travailleurs et gilets éloignés, les vues de dos et les faux Person de décor. Il faut conserver une convention cohérente sur les limites visibles et gilets/harnais, nettoyer une nouvelle release, reconstruire les groupes de sources avant augmentation et réserver un test indépendant. Le [plan V4 existant](V4_PREPARATION_AND_COLAB_PLAN_2026-12-13.md) reste la base de préparation ; aucun entraînement n'est lancé ici.

Les30frames sont un diagnostic corrélé, en partie sélectionné selon des erreurs antérieures. Le classement n'établit pas une supériorité générale ni une qualité d'association, de tracking ou de conformité. Les résultats ne changent aucun modèle par défaut dans l'application.

## Mode préliminaire séparé et contrôles

[evaluate_preliminary_annotations.py](../scripts/evaluate_preliminary_annotations.py) exige `--preliminary`, vérifie le fichier et utilise uniquement0,25. Il accepte la référence provisoire sans écrire de signatures ni changer de statut. Le CLI [strict existant](../scripts/evaluate_human_annotations.py) garde par défaut ses exigences de signatures et ses paramètres historiques. Les fonctions communes prennent des paramètres explicites ; aucun profil global de l'application n'est modifié.

**27 tests ciblés réussis**, dont les20régressions strictes et7tests de la voie préliminaire. Les tables et graphiques sont issus des sorties réellement enregistrées ; les données et erreurs brutes restent dans [metrics](../outputs/preliminary-evaluation-20261213/metrics/summary.json). Les temps de cette campagne, avec l'application laissée ouverte, ne constituent pas un benchmark FPS.

Le [contrôle final](../outputs/preliminary-evaluation-20261213/final-verification.json) conserve les empreintes, l'intégrité des90cas, les sommes des scores et la préservation du JSON, des31fichiers de production et des cinq poids. Le [journal d'exécution](../outputs/preliminary-evaluation-20261213/evaluation.log) et le [journal des tests](../outputs/preliminary-evaluation-20261213/tests.log) sont archivés.
