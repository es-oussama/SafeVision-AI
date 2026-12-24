# SafeVision AI — analyse des 15 fragments de suivi du 10 décembre 2026

Les **15 pistes annoncées sur `video3s.mp4` sont reproduites avant et après correction**. Il s'agit de 15 identifiants locaux de fragments observés, pas de 15 travailleurs réels. Les associations et événements changent tandis que les sorties du détecteur et les observations de suivi restent identiques. Cette analyse des traces n'exécute aucune inférence et ne calcule aucun score d'identité ou de précision sans annotations humaines.

## Source, protocole et preuves

Source locale : `assets/demo/video3s.mp4`, SHA-256 `df2f645caad8d90eee93ad1c5b012de4394981e5eeabd92e37bfc16101ea2fa4`. Le passage utilise **Balanced / V2, YOLOv8n, entrée 640, confiance 0,25, IoU NMS 0,45, N=1, ByteTrack activé**, avec quatre threads effectivement observés après les deux échauffements et chacune des 577 frames. Les poids ne sont pas réentraînés ou modifiés.

Les données proviennent du [résultat baseline complet](../outputs/final-validation-20261210/baseline/jobs/01-df2f645caad8/completed.json), du [JSONL des prédictions et analyses par frame](../outputs/final-validation-20261210/baseline/jobs/01-df2f645caad8/raw-predictions.jsonl), de son [audit de suivi](../outputs/final-validation-20261210/baseline/jobs/01-df2f645caad8/tracking-audit.json) et du [manifeste de campagne](../outputs/final-validation-20261210/baseline/manifest.json). Le script [analyze_final_tracking.py](../scripts/analyze_final_tracking.py) vérifie l'empreinte du JSONL et son accord exact avec les enregistrements du résultat terminé avant de produire les tableaux et graphiques.

Chaque frame du JSONL contient les détections positives au seuil utilisateur, les candidats Person de faible confiance issus du même forward, les dimensions et le SHA des pixels RGB, les associations, les observations ByteTrack et les événements. Il s'agit de sorties **post-NMS**, pas des tenseurs réseau bruts avant NMS.

Le média source couvre **24,065708333 s** selon les horodatages décodés. L'export baseline compte 577 frames, dure 24,065732399 s et conserve une piste audio comme la source, soit environ **24 microsecondes d'écart de durée**. Le nombre de pistes et les horodatages sont contrôlés par le logiciel ; cette analyse de JSON ne constitue pas une écoute ou une validation matérielle de synchronisation audio.

## Méthode de lecture des fragments

Un identifiant complet associe un UUID de session et un numéro local `T0001`, etc. Deux sessions peuvent toutes deux utiliser `T0001` sans représenter la même personne. Aucune réidentification par apparence n'est utilisée.

Une **observation** est une présence du fragment dans une frame analysée. Une **séquence d'observations** ou *run* est une suite de frames consécutives où cet ID est présent. Une **interruption** sépare deux séquences du même ID ; elle ne prouve ni occultation réelle, ni perte d'un travailleur, ni erreur du tracker.

La durée observée additionne seulement les intervalles source couverts par les observations : du timestamp de chaque frame au timestamp suivant, ou à la fin vérifiée du média pour la dernière frame. Les intervalles manquants sont exclus. L'amplitude temporelle s'étend de la première observation à la fin de la dernière. Ces durées décrivent des sorties du logiciel, **pas une durée de visibilité humaine annotée**. Plusieurs IDs simultanés peuvent faire dépasser la durée de la vidéo à la somme des durées observées.

## Résultats du baseline

Le baseline produit **1 242 détections Person cumulées**. ByteTrack retourne **1 197 observations d'ID**, dont **1 161 au seuil utilisateur et 36 faibles**. Les 81 détections Person au seuil utilisateur sans ID ne sont pas ajoutées artificiellement à une piste. Les détections cumulées et les observations suivies n'ont donc pas le même sens.

Les candidats Person sous 0,25 représentent 244 observations candidates ; 36 observations faibles sont effectivement utilisées dans les traces suivies. Ces candidats n'ajoutent pas des propriétaires d'EPI au résultat instantané de conformité. Aucun casque ou gilet n'est reconstruit à partir d'un historique.

Les 15 fragments comportent **53 séquences d'observations**, soit **38 interruptions internes**, réparties sur **10 IDs**. Le plus grand intervalle manquant interne est de 1,293 s sur T0006. T0002 est observé dans 563 frames et T0009 dans 390. À eux deux, ils concentrent 953 des 1 197 observations suivies ; cela ne suffit pas à leur attribuer une identité réelle.

### Les quinze identifiants locaux

Les premières/dernières frames utilisent des indices commençant à zéro. Les durées sont arrondies à trois décimales ; les [CSV complets](../outputs/final-validation-20261210/tracking-analysis/baseline/tracklets.csv) conservent leur précision.

| ID | Frames première–dernière | Observations hautes / faibles | Durée observée (s) | Amplitude (s) | Interruptions | Plus grande interruption (s) | Événements |
|---|---:|---:|---:|---:|---:|---:|---:|
| T0001 | 0–151 | 145 / 0 | 6,048 | 6,340 | 3 | 0,167 | 0 |
| T0002 | 0–576 | 554 / 9 | 23,482 | 24,066 | 9 | 0,125 | 3 |
| T0003 | 3–11 | 6 / 0 | 0,250 | 0,375 | 1 | 0,125 | 0 |
| T0004 | 9–11 | 2 / 1 | 0,125 | 0,125 | 0 | 0,000 | 0 |
| T0005 | 22–66 | 19 / 5 | 1,001 | 1,877 | 5 | 0,334 | 0 |
| T0006 | 47–121 | 16 / 4 | 0,834 | 3,128 | 6 | 1,293 | 0 |
| T0007 | 89–95 | 7 / 0 | 0,292 | 0,292 | 0 | 0,000 | 0 |
| T0008 | 118–122 | 5 / 0 | 0,209 | 0,209 | 0 | 0,000 | 0 |
| T0009 | 179–576 | 377 / 13 | 16,266 | 16,600 | 6 | 0,083 | 2 |
| T0010 | 196–213 | 4 / 0 | 0,167 | 0,751 | 2 | 0,501 | 0 |
| T0011 | 213–223 | 6 / 1 | 0,292 | 0,459 | 2 | 0,083 | 0 |
| T0012 | 253–258 | 2 / 0 | 0,083 | 0,250 | 1 | 0,167 | 0 |
| T0013 | 361–422 | 15 / 2 | 0,709 | 2,586 | 3 | 1,126 | 0 |
| T0014 | 504–506 | 2 / 1 | 0,125 | 0,125 | 0 | 0,000 | 0 |
| T0015 | 559–559 | 1 / 0 | 0,042 | 0,042 | 0 | 0,000 | 0 |

**Neuf fragments ont au plus sept observations** : T0003, T0004, T0007, T0008, T0010, T0011, T0012, T0014 et T0015. « Sept observations » ne signifie pas sept frames consécutives lorsque des interruptions existent. T0015 n'est présent que dans une frame ; le déclarer faux positif ou nouveau travailleur demanderait l'examen humain de cette boîte et de son contexte.

### Chronologie des observations

![Chronologie baseline des quinze fragments](../outputs/final-validation-20261210/tracking-analysis/baseline/track_timeline.png)

Le bleu représente les observations au seuil utilisateur, l'orange les observations faibles de récupération et les croix rouges les événements à vérifier. Les blancs représentent des intervalles sans observation de cet ID. Le panneau central conserve les comptes instantanés de Person, d'EPI non associés et d'observations faibles ; le panneau inférieur distingue fragments cumulés et événements cumulés.

Le [SVG autonome](../outputs/final-validation-20261210/tracking-analysis/baseline/track_timeline.svg), les [interruptions détaillées](../outputs/final-validation-20261210/tracking-analysis/baseline/observation_gaps.csv), les [observations par frame](../outputs/final-validation-20261210/tracking-analysis/baseline/frame_observations.csv) et la [synthèse JSON](../outputs/final-validation-20261210/tracking-analysis/baseline/analysis.json) permettent de vérifier chaque intervalle.

## Événements et variations de statut

Les cinq événements baseline sont des demandes de vérification humaine. Leurs conditions combinent au moins trois observations et 0,5 seconde de confirmation ; dans ces cinq cas à environ 23,976 FPS, treize observations consécutives sont enregistrées. La récupération conforme exige également au moins trois observations et 0,5 seconde pour réarmer une raison déjà signalée. Le cooldown est de dix secondes par raison.

| Temps source (s) | ID | Motif instantané confirmé par la politique |
|---:|---|---|
| 0,834 | T0002 | Casque non détecté (`check_hardhat`) |
| 8,217 | T0002 | Équipements non détectés (`check_equipment`) |
| 10,302 | T0009 | Casque non détecté (`check_hardhat`) |
| 20,479 | T0002 | Équipements non détectés (`check_equipment`) |
| 22,147 | T0009 | Casque non détecté (`check_hardhat`) |

Ces motifs ne prouvent pas un retrait réel d'EPI. Les deux signalements d'une même raison sur une même piste ne sont pas automatiquement des doublons erronés : il faut comparer les pixels, les épisodes de récupération et la règle de réarmement. Inversement, une rupture avec un nouvel ID peut provoquer une nouvelle alerte pour le même travailleur réel ; aucune correspondance entre IDs n'est inventée ici. Source : [events.csv](../outputs/final-validation-20261210/tracking-analysis/baseline/events.csv).

Le baseline compte 163 changements de statut entre deux observations **adjacentes et toutes deux au seuil utilisateur** d'un même ID : 19 sur T0001, 90 sur T0002 et 54 sur T0009. Ce comptage n'impute aucun statut à travers une absence ou une observation faible. Il décrit la variation des sorties instantanées, sans compter des retraits/remises d'EPI réels.

## Constats et hypothèses à ne pas confondre

Les constats sont la succession des IDs, les intervalles mesurés, les scores et boîtes enregistrés, les omissions d'observation et les événements générés. Le suivi conserve une continuité importante pour certains IDs, tout en produisant plusieurs fragments très courts et des variations de statut. Cette phrase décrit les traces et ne constitue pas un score de qualité du suivi.

Plusieurs explications sont possibles pour les fragments courts ou les interruptions : faux positifs du détecteur, personnes partielles, changements de boîte perturbant l'appariement, occultations, sorties réelles du champ ou changement de personne. **Ces causes restent des hypothèses tant que les objets et trajectoires correspondants ne sont pas annotés.** Une reprise sous T0009 après l'arrêt de T0001 ne suffit pas à affirmer qu'il s'agit du même travailleur. Le modèle de mouvement et les recouvrements géométriques de ByteTrack ne remplacent pas un système ReID.

## Comparaison après correction

Les trois jobs après correction sont terminés, soit 1 075 frames par phase sur les mêmes trois fichiers. Les [résultats après correction](../outputs/final-validation-20261210/after/summary.json) gardent les mêmes sources, modèle, résolution, seuils et budget CPU. Sur chaque clip, les pixels et timestamps d'entrée, les détections au seuil utilisateur et les candidats Person faibles sont exactement identiques au baseline. Les boîtes et scores de YOLO n'ont donc pas été améliorés par cette correction de géométrie et de confirmation temporelle.

### Ce qui change sur video3

| Observation enregistrée | Avant | Après |
|---|---:|---:|
| Fragments observés | 15 | 15 |
| Fragments comportant une interruption | 10 | 10 |
| Séquences d'observations | 53 | 53 |
| Interruptions internes | 38 | 38 |
| Fragments ayant au plus sept observations | 9 | 9 |
| Observations suivies faibles | 36 | 36 |
| Candidats Person sous le seuil utilisateur | 244 | 244 |
| Person détectées cumulées | 1 242 | 1 242 |
| Casques détectés cumulés | 750 | 750 |
| Gilets détectés cumulés | 1 143 | 1 143 |
| EPI non associés cumulés | 340 | 131 |
| Personnes détectées conformes cumulées | 613 | 707 |
| Personnes à vérifier cumulées | 629 | 535 |
| Changements de statut adjacents au seuil utilisateur | 163 | 89 |
| Événements à vérifier | 5 | 3 |

Les détails d'association/statut diffèrent sur 128 frames ; 126 de ces frames présentent une différence dans les comptes ou statuts synthétiques. Les observations de rattachement aux IDs locaux ne changent sur aucune frame. L'UUID après correction, `6fef8139-daaf-4ae5-83e6-5f369e471e1f`, est distinct du baseline. Comparer les numéros locaux identiques décrit ici la répétition déterministe d'une trace ; cela ne relie pas des identités réelles entre sessions.

Les deux événements `check_equipment` du baseline ne sont plus émis. Après correction, les trois événements concernent le casque non détecté : T0002 à 0,834 s, T0009 à 10,302 s et T0009 à 21,063 s. Le dernier événement n'est donc pas simplement une copie à l'identique de celui à 22,147 s du baseline. Les raisons instantanées et épisodes de confirmation ont changé avec les associations.

La politique enregistrée active maintenant `temporal_evidence_enabled: true` et `confirm_current_observations_without_retaining_ppe`, avec au moins trois observations et 0,5 seconde de confirmation/récupération. Le champ `instantaneous_status_smoothing` reste faux : le résultat instantané ne conserve pas un EPI disparu pour simuler une conformité stable. Les informations de confirmation temporelle sont séparées de la détection courante. La baisse de 163 à 89 variations décrit les statuts instantanés issus des associations, pas une preuve de retraits/remises mieux reconnus.

Ces différences sont **des changements de comportement mesurés**, pas une précision d'association validée. Moins d'orphelins peut être souhaitable sur un cas de boîte personne tronquée, mais pourrait aussi masquer une mauvaise attribution si les propriétaires réels n'étaient pas revus. Il faut examiner les boîtes et leurs propriétaires, notamment dans les cas ambigus. La fragmentation observée demeure inchangée ; aucune résolution générale du suivi d'identité n'est revendiquée.

Preuves : [comparaison détaillée video3](../outputs/final-validation-20261210/after/jobs/01-df2f645caad8/comparison.json), [comparaison des métriques de suivi](../outputs/final-validation-20261210/tracking-comparison/comparison.csv), [JSON de comparaison](../outputs/final-validation-20261210/tracking-comparison/comparison.json), [table des fragments après correction](../outputs/final-validation-20261210/tracking-comparison/after/tracklets.csv) et [événements après correction](../outputs/final-validation-20261210/tracking-comparison/after/events.csv).

![Chronologie après correction](../outputs/final-validation-20261210/tracking-comparison/after/track_timeline.png)

Le [SVG après correction](../outputs/final-validation-20261210/tracking-comparison/after/track_timeline.svg) conserve les barres d'observations. Le panneau des EPI non associés et les marqueurs d'événements changent ; la structure temporelle des 15 IDs reste la même.

### Comparaison des trois vidéos, sans classement de précision

| Source | EPI non associés avant → après | Conformes détectés avant → après | À vérifier avant → après | Fragments avant → après | Événements avant → après |
|---|---:|---:|---:|---:|---:|
| video3s.mp4 | 340 → 131 | 613 → 707 | 629 → 535 | 15 → 15 | 5 → 3 |
| video 2s.mp4 | 1 → 1 | 206 → 206 | 206 → 206 | 2 → 2 | 1 → 1 |
| iStock | 48 → 48 | 48 → 48 | 293 → 293 | 7 → 7 | 3 → 3 |

**Seule video3 présente des changements d'association dans ces trois passages.** Les associations et comptes restent identiques pour video2 et iStock. Les trois sources ont des durées et contenus différents : comparer leurs cumuls entre elles ne mesure aucune qualité relative.

Les [six lignes CSV avant/après](../outputs/final-validation-20261210/comparison-plots/comparison_six_jobs.csv) conservent les comptes, paramètres, empreintes, durées, ressources et temps d'étape. Les graphiques distinguent les [détections cumulées](../outputs/final-validation-20261210/comparison-plots/detection_observations.png) des [associations et statuts](../outputs/final-validation-20261210/comparison-plots/association_and_status.png). Une association ajoutée ne devient pas une détection YOLO supplémentaire.

![Associations et statuts avant/après sur les trois sources](../outputs/final-validation-20261210/comparison-plots/association_and_status.png)

### Débits bruts instrumentés

| Source | Temps complet avant → après (s) | FPS complets avant → après |
|---|---:|---:|
| video3s.mp4 | 157,740 → 192,330 | 3,658 → 3,000 |
| video 2s.mp4 | 133,096 → 183,812 | 1,548 → 1,121 |
| iStock | 35,595 → 44,021 | 8,203 → 6,633 |

Les trois débits observés baissent dans la seconde phase. Les temps complets incluent le sondage, le décodage, l'analyse, le suivi, le rendu, l'encodage, la validation, la publication **et l'instrumentation SHA/JSONL par frame**. Ils excluent le chargement et les deux échauffements. Le temps de capture des traces est aussi enregistré séparément : il appartient à ces mesures et ne doit pas en être retranché pour afficher un débit artificiellement corrigé. `processing_fps` utilise les frames écrites ; N=1 rend ici leur nombre égal au nombre de frames analysées.

Les forwards et l'encodage varient eux aussi : sur video3, l'encodage total passe de 55,840 à 80,496 s ; sur video2, il passe de 58,036 à 78,802 s et le forward moyen de 87,598 à 130,543 ms. Ces passages uniques, réalisés à des moments différents, n'isolent pas le coût causal de la correction. Aucun pourcentage de ralentissement intrinsèque ou classement statistique de vitesse n'en est déduit. Les timers imbriqués ne doivent pas être additionnés ; le temps CPU du processus Python exclut les processus FFmpeg enfants.

Voir les [débits et temps complets PNG](../outputs/final-validation-20261210/comparison-plots/full_processing.png), les [temps par étape PNG](../outputs/final-validation-20261210/comparison-plots/stage_times.png) et leur [manifeste de provenance](../outputs/final-validation-20261210/comparison-plots/manifest.json). Les versions SVG autonomes sont conservées à côté. Les médias bruts baseline et after restent intacts.

## Échantillon humain et cas exact 569

Le [paquet d'annotation](../outputs/final-validation-20261210/annotation-pack/manifest.json) contient **30 images originales** : les 18 frames initiales espacées dans les trois vidéos et 12 frames supplémentaires choisies par des déclencheurs du modèle. Les fichiers et dimensions ont été revérifiés contre leurs empreintes. Les 30 éléments restent `unannotated` avec `objects: null`, `person_equipment_relations: null` et `confirmed_empty: null` : aucune image n'est silencieusement transformée en négatif COCO.

Le [guide d'annotation humaine](../outputs/final-validation-20261210/annotation-pack/ANNOTATION_INSTRUCTIONS.md) demande les trois classes positives, des boîtes XYXY dans les pixels originaux, les liens personne-équipement avec un propriétaire au plus, l'état porté/non porté/incertain, la visibilité, les occultations et la troncature. Il interdit d'inventer les parties cachées et distingue un propriétaire hors champ d'un équipement non porté. Les annotations doivent être complètes puis revues avant tout calcul de métrique.

Cette sélection est utile pour examiner des cas difficiles, mais les douze ajouts sont guidés par les sorties du modèle. Les frames proches d'une même vidéo sont corrélées ; le paquet n'est pas un échantillon aléatoire de déploiement. Il ne permet pas encore d'estimer précision, rappel, mAP ou justesse d'association. Même après annotation des images, un score d'identité nécessiterait **des trajectoires liées entre frames**, absentes de ce paquet de boîtes isolées.

La frame exacte **569 de video3**, absente des 30 images choisies, est conservée séparément sans modifier le paquet scellé : [original.png](../outputs/final-validation-20261210/sources/case569/original.png) et [preuve SHA](../outputs/final-validation-20261210/sources/case569/proof.json). Elle correspond à 23,732041667 s. Le SHA RGB `f24965a904170f203999f0c95e49807e44ff93dc50c28cb1bc05c6f09a9f42fb` est identique à celui de l'entrée du détecteur dans le baseline. Le PNG est sans overlay et reste non annoté ; il constitue un cas de régression distinct, pas une vérité terrain automatique.

## Reproduction

Le script lit uniquement des campagnes terminées et vérifie les empreintes. Choisir un dossier de sortie neuf pour préserver les preuves précédentes.

```powershell
.venv\Scripts\python.exe scripts/analyze_final_tracking.py --output outputs/mon-analyse-baseline
.venv\Scripts\python.exe scripts/analyze_final_tracking.py --after outputs/final-validation-20261210/after --output outputs/mon-comparatif-suivi
```

L'option `--no-plots` conserve seulement les CSV/JSON. Aucun modèle n'est chargé et aucune frame vidéo n'est redécodée par cette analyse des traces.
