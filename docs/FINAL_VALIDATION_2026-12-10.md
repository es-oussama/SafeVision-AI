# SafeVision AI — finalisation orientée qualité et validation complète

Intervention du **10 décembre 2026** dans `D:\SafeVision-AI`, après la campagne vidéo/CPU précédente. Aucun nouvel entraînement et aucun poids modifié. Le [dossier technique](TECHNICAL_REPORT.md) décrit les besoins, le dataset disponible, le CNN, le transfer learning, les évaluations archivées et l'architecture.

## État initial et conservation des preuves

Les **168 tests antérieurs**, leurs fichiers et leur journal sont conservés. Un snapshot des 50 fichiers Python initiaux et les SHA des cinq fichiers de poids, ancien modèle et sauvegarde compris, se trouvent dans [baseline-manifest.json](../outputs/final-validation-20261210/baseline-manifest.json) et `baseline-code/`. Le [journal des 168 tests](../outputs/final-validation-20261210/baseline-168-tests.txt) est copié sans modification.

La [campagne précédente](VIDEO_OPTIMIZATION_2026-12-10.md), ses 15 configurations, ses métriques et preuves restent des mesures historiques de cette version initiale. Elles ne sont pas réécrites après les nouvelles corrections.

Les trois vidéos ont été retrouvées localement :

| Source dans `assets/demo/` | Résolution | Frames | Durée de la piste vidéo | Audio |
|---|---:|---:|---:|---:|
| `istockphoto-1165368204-640_adpp_is.mp4` | 768 × 432 | 292 | 11,680 s | Non |
| `video 2s.mp4` | 3840 × 2160 | 206 | 8,240 s | Non |
| `video3s.mp4` | 1920 × 1080 | 577 | 24,065 s | Une piste |

Les noms « 2s » et « 3s » n'indiquent donc pas leur durée réelle. Les [sources et frames originales](../outputs/final-validation-20261210/sources/manifest.json) gardent leurs dimensions et empreintes. Aucune source demandée n'est manquante.

## Origine exacte du problème d'association

Le cas utilisateur est reproduit dans **video3s.mp4, frame 569, à 23,732041667 s**, Balanced V2, entrée 640, confiance 0,25 et IoU 0,45. Les scores arrondis sont bien **92 % / 90 % / 87 %** :

| Objet réel détecté | Score non arrondi | Boîte XYXY originale, arrondie ici pour lecture |
|---|---:|---|
| Person | 0,917149186 | [3,710 ; 302,093 ; 695,101 ; 1080] |
| Hardhat | 0,901032686 | [213,133 ; 0,180 ; 506,083 ; 191,696] |
| Safety Vest | 0,870279968 | [11,999 ; 294,564 ; 614,608 ; 1065,965] |

La boîte Person commence au torse, alors que le casque est au-dessus. Le centre vertical relatif du casque est environ −0,265, hors de l'ancienne limite −0,18. La hauteur du gilet représente environ 99,2 % de la hauteur Person, contre une limite de 85 %. La confiance n'intervient pas pour contourner ces rejets. Le bilan initial est donc « équipements non détectés/associés » avec ces deux objets pourtant présents.

Les frames 115 et 576 reproduisent le même défaut. L'inspection des originaux confirme le casque rouge et le gilet rouge portés par le travailleur gauche filmé de dos. Le casque noir du travailleur droit est partiellement masqué par un balai : ce manque ne doit pas être corrigé en lui attribuant le casque gauche.

Ce défaut est distinct du cas iStock où le réseau manque la personne ou la localise sur une charpente. Une association ne doit pas créer une personne absente des sorties au seuil utilisateur.

### Correction bornée, sans changement de prédiction

`src/compliance.py` conserve la règle ordinaire et ses seuils : score minimal 0,52, marge d'ambiguïté 0,09, affectation hongroise par classe et propriétaire unique. Les gilets sont attribués avant les casques afin de permettre une corroboration réellement disponible.

- Un gilet occupant presque tout un torse détecté peut dépasser l'ancienne limite de hauteur : rapport borné à 1,10, recouvrement **réel non paddé d'au moins 85 %**, largeur/centre/proportions et écarts haut/bas contraints. Son score subit une pénalité de 0,08.
- Un casque au-dessus d'une boîte tronquée requiert un **gilet déjà attribué sans ambiguïté**, au score d'au moins 0,70. Alignement, rapport de taille, recouvrement horizontal d'au moins 90 %, écart au gilet et extension supérieure sont bornés. Son score est pénalisé de 0,10. Un casque isolé au-dessus n'active pas cette récupération.
- L'enveloppe élargie est seulement une référence temporaire de score. Les boîtes, scores YOLO et objets réellement détectés ne sont pas modifiés. Deux propriétaires trop proches restent refusés ; un objet n'est jamais partagé.

`association_evidence` rend la règle, ses bornes, le rejet initial et le gilet de support auditables. Le diagnostic image/vidéo utilise cette même implémentation au lieu de maintenir une deuxième formule susceptible de diverger. Les cas sans personne, faux voisins, objets aux pieds, supports ambigus, proximité de personnes et occultations restent couverts par les tests. Cette géométrie ne prouve pas qu'un objet est effectivement porté.

![Cas 569 : pixels originaux, ancienne association et correction bornée](../outputs/final-validation-20261210/case569-validation/contact-01.png)

Le [compte rendu visuel du cas 569](../outputs/final-validation-20261210/case569-validation/QUALITATIVE_REVIEW.md) précise l'association de chaque objet. Le [relevé élargi](../outputs/final-validation-20261210/association-ownership-review/QUALITATIVE_REVIEW.md) inspecte huit frames modifiées et deux contrôles ; aucun transfert d'EPI entre travailleurs n'y a été observé. Cette inspection sélectionnée ne certifie pas les 128 frames modifiées.

## Protocole avant/après

La référence demandée est conservée : **Balanced V2, 640 × 640, confiance 0,25, IoU 0,45, N=1, ByteTrack actif, CPU quatre threads effectifs**. Les trois sources sont traitées dans le même ordre, avec deux warmups exclus par vidéo et nouvelle session de suivi par vidéo. Le serveur est arrêté pendant les mesures afin d'éviter une autre inférence de l'application.

Le runner [final_validation_videos.py](../scripts/final_validation_videos.py) sauvegarde les vrais MP4/CSV/JSON, les détections et candidats faibles après chaque forward, les SHA RGB, les timestamps, les associations et les IDs. Les temps de hashing/trace sont indiqués séparément : ces FPS instrumentés ne doivent pas être comparés directement à un ancien passage sans cette instrumentation. CPU et mémoire sont échantillonnés avec leur périmètre explicite.

La comparaison identifie les différences de pixels, de sorties YOLO, d'associations, d'événements et d'IDs locaux, sans les appeler des améliorations automatiques. Le modèle et ses boîtes restent séparés de l'algorithme d'association et de l'évidence temporelle. Aucune précision, recall ou métrique d'identité vidéo n'est produite sans annotation de référence.

## Résultats vidéo avant/après

Les deux passages sont terminés : **1 075 frames analysées chacun**, soit 2 150 forwards mesurés, plus deux warmups exclus par vidéo. Sur les 1 075 paires, les pixels RGB, timestamps, détections au seuil et candidats Person faibles sont **exactement identiques**. Les trois sessions de chaque passage ont des UUID distincts.

| Vidéo | Person cumulées avant = après | EPI non associés cumulés avant → après | Observations « conforme détecté » avant → après | Fragments avant → après | Événements avant → après |
|---|---:|---:|---:|---:|---:|
| video3s | 1 242 | 340 → 131 | 613 → 707 | 15 → 15 | 5 → 3 |
| video 2s | 412 | 1 → 1 | 206 → 206 | 2 → 2 | 1 → 1 |
| iStock | 341 | 48 → 48 | 48 → 48 | 7 → 7 | 3 → 3 |

Ces nombres comptent des **observations répétées par frame**. Les 209 observations orphelines en moins ne sont pas 209 équipements distincts ni un taux d'erreur corrigée. Video3 possède 128 frames avec un changement d'association, dont 126 changent un compteur/statut. Les deux autres vidéos restent strictement inchangées sur ces associations. Les événements diminuent après modification des observations ; cela n'établit pas un taux d'alertes correctes sans annotations.

Les 15 fragments de video3 restent identiques, ainsi que l'appartenance de chaque détection à ses IDs locaux. Dix fragments présentent des interruptions ; neuf ne dépassent pas sept observations. Il existe 38 intervalles manquants, 53 suites d'observations et 36 observations suivies à faible confiance. Les boîtes Person incomplètes ou dédoublées, la proximité, l'occultation et la sortie partielle sont des explications à examiner visuellement ; aucune métrique de changement d'identité véritable n'est calculée. Voir [l'analyse détaillée des pistes](FINAL_TRACKING_ANALYSIS_2026-12-10.md).

### Temps et consommation, sans promesse d'accélération

| Vidéo | Temps complet avant → après | FPS complets avant → après | Réseau moyen après | ByteTrack + évidence temporelle après / frame |
|---|---:|---:|---:|---:|
| video3s | 157,74 → 192,33 s | 3,66 → 3,00 | 91,05 ms | 1,17 ms |
| video 2s | 133,10 → 183,81 s | 1,55 → 1,12 | 130,54 ms | 1,30 ms |
| iStock | 35,59 → 44,02 s | 8,20 → 6,63 | 109,31 ms | 1,12 ms |

Les temps complets **augmentent** sur ce passage ; aucun gain de vitesse global n'est revendiqué. Il s'agit de deux passages séquentiels uniques, sans répétitions permettant une attribution causale. Les temps incluent le rendu haute résolution, les sondages/décodages de validation, l'encodage et l'instrumentation. Par exemple, l'encodage total video3 passe de 55,84 à 80,50 s, tandis que l'association totale passe de 0,140 à 0,182 s. Une variation de temps ne peut donc pas être attribuée entièrement à la correction géométrique. Aucun arrêt supérieur au seuil de diagnostic réseau de 5 s n'a été détecté ; les valeurs brutes ne sont pas filtrées.

Le RSS maximal échantillonné du processus Python après correction est d'environ 635 / 1 091 / 520 Mio (video3 / video2 / iStock). Le CPU moyen du même processus est 220,6 / 158,3 / 310,4 % sur l'échelle **100 % = un cœur logique**, soit environ 27,6 / 19,8 / 38,8 % de huit cœurs logiques. Ces mesures excluent le CPU des processus FFmpeg externes et ne mesurent pas toute la machine. Les échantillons et temps par étape sont conservés.

### Lecture exportée

Chaque export conserve toutes les frames et sa cadence source : 23,976 FPS pour video3, 25 FPS pour les deux autres. L'écart de durée vidéo de video3 est **0,0000241 s** ; il est nul à la précision mesurée pour les deux autres. La piste audio de video3 est présente dans les deux sorties ; les deux autres sources n'ont pas de piste audio. La vérification des PTS concerne toutes les frames. La conservation d'une piste audio ne constitue pas une évaluation subjective de sa qualité après AAC.

Preuves : [CSV avant](../outputs/final-validation-20261210/baseline/results.csv), [CSV après](../outputs/final-validation-20261210/after/results.csv), [comparaisons exactes et paramètres](../outputs/final-validation-20261210/after/summary.json), MP4/CSV/JSON dans les sous-dossiers `jobs/`. Les sources originales et tous les anciens résultats sont conservés.

Les [six lignes comparatives](../outputs/final-validation-20261210/comparison-plots/comparison_six_jobs.csv) et les figures séparent [détections](../outputs/final-validation-20261210/comparison-plots/detection_observations.png), [associations et statuts](../outputs/final-validation-20261210/comparison-plots/association_and_status.png), [débits complets](../outputs/final-validation-20261210/comparison-plots/full_processing.png) et [temps par étape](../outputs/final-validation-20261210/comparison-plots/stage_times.png). Les versions SVG permettent un export lisible pour le rapport universitaire.

## Images : trois modèles, contrôles négatifs et exports

La campagne [images/summary.json](../outputs/final-validation-20261210/images/summary.json) est terminée : **20 entrées × 3 modèles = 60 analyses**, confiance 0,25, IoU 0,45, quatre threads vérifiés, sans ByteTrack. Les entrées comprennent 18 PNG originaux répartis sur les trois vidéos et deux photographies réelles d'EPI posés sans personne. Pour chaque analyse, un seul forward fournit les mêmes détections à l'ancienne géométrie archivée et à la nouvelle. Aucun modèle ancien n'est relancé pour cet A/B géométrique.

| Modèle | Person / casques / gilets cumulés sur les 20 entrées | Orphelins avant → après | Observations conformes avant → après | Réseau moyen de ce passage |
|---|---:|---:|---:|---:|
| Fast V1 / 416 | 31 / 24 / 19 | 4 → 2 | 15 → 16 | 59,51 ms |
| Balanced V2 / 640 | 32 / 21 / 21 | 9 → 5 | 11 → 13 | 119,94 ms |
| Detailed V3 / 640 | 27 / 26 / 18 | 4 → 4 | 14 → 14 | 268,17 ms |

Ce tableau décrit les sorties, **pas un classement de qualité**. Les scènes ne sont pas annotées exhaustivement et ces temps correspondent à un passage par image après deux warmups, sans l'interface ni l'encodage vidéo. La nouvelle géométrie change le cas Fast video3/frame230 et les cas Balanced115/576 ; les autres compteurs de cet échantillon restent inchangés. Les PNG avant/après et JSON sont conservés dans les sous-dossiers par modèle/cas, avec invariant de propriétaire unique vérifié.

### Observations visuelles et limites constatées

Les contacts [avant/après](../outputs/final-validation-20261210/association-ownership-review/contact-01.png) montrent des récupérations plausibles sur le travailleur gauche aux frames 91/115/214/300/479/569. Les frames 118/186 possèdent des boîtes Person concurrentes sur le même travailleur : le casque est alors retenu comme ambigu, au lieu d'être forcé sur une boîte. Des limites restent visibles : personne droite manquée aux 261/479, casque noir masqué non détecté, gilet droit 118 refusé sur une boîte trop étroite. Ce sont des observations sélectionnées, pas une évaluation exhaustive de localisation/recall.

**Les contrôles sans personne révèlent encore des faux positifs du détecteur.** Sur la photo de casque/gants seuls, les trois modèles produisent une boîte Person ; sur celle du gilet posé, V1 et V2 produisent une boîte Person, V3 aucune. Aucun des trois ne détecte ce gilet posé au seuil 0,25. V3 détecte le casque et l'associe à sa fausse boîte Person, déjà avant la correction. Aucun de ces six cas ne devient conforme, car les deux EPI ne sont jamais associés ensemble. Ces erreurs sont documentées, sans filtre spécifique à ces photographies ni faux résultat « zéro personne ». La correction géométrique ne peut garantir la validité d'une Person fournie par YOLO. Voir le [PNG V3 du contrôle casque](../outputs/final-validation-20261210/images/detailed/unworn-hardhat/current-geometry.png).

Les photos, crédits et licences sont dans [assets/validation-controls/](../assets/validation-controls/README.md). Elles sont hors du domaine des scènes de chantier utilisées pour l'entraînement : leur résultat est un contre-exemple utile, sans score statistique généralisable.

### Exports et annotation manuelle préparée

Les **PNG, CSV, JSON et PDF réels**, pour chacun des trois modèles et les deux langues, ont été produits et vérifiés : signatures PNG/PDF, fin de PDF, en-têtes CSV traduits, contenu non vide, SHA du modèle et paramètres JSON. Les dimensions originales et les résultats par personne sont conservés. Les contrôles de téléchargement par navigateur complètent ces vérifications API dans la recette décrite ci-dessous.

Le [paquet d'annotation](../outputs/final-validation-20261210/annotation-pack/ANNOTATION_INSTRUCTIONS.md) contient **30 frames originales vérifiées par SHA**, sélectionnées uniformément puis sur ruptures/orphelins/scores. Les champs objets/relations sont explicitement `null`, état `unannotated` : aucune liste vide n'est présentée comme une vérité négative. Le [cas569 original](../outputs/final-validation-20261210/sources/case569/proof.json) est livré séparément avec sa preuve RGB ; il complète les exemples mais ne modifie pas le manifeste des 30 frames. Un opérateur doit tracer les boîtes, noter visibilité/occultations, équipements non portés et propriétaire réel avant tout calcul de précision/recall ou de qualité d'association.

## Évidence temporelle et webcam

Les sessions vidéo/webcam de production activent `SessionTracker(temporal_evidence=True)`. L'API historique du tracker garde cette option désactivée par défaut. Chaque observation conserve son **statut instantané** et possède séparément une phase temporelle, le nombre d'observations consécutives, leur durée, les incertitudes et le contexte. Le champ exporté `equipment_source="current_frame_only"` rend explicite l'absence d'EPI reconstruits.

La confirmation nécessite au moins **trois observations sur 0,5 s**. Une première omission quitte immédiatement la phase positive confirmée et devient « à vérifier en attente » ; un retour bref des EPI reste « retour en attente » jusqu'à confirmation. Ambiguïté, faible confiance et statut absent deviennent incertains. Les contextes `partial`/`small` ne sont pas des veto automatiques quand les EPI courants sont clairement associés. Une disparition produit zéro boîte suivie visible et interrompt la confirmation ; expiration, nouvelle session et changement de modèle réinitialisent cet historique.

Les événements existants restent dédupliqués par piste/motif, avec récupération d'au moins trois observations conformes sur 0,5 s avant réarmement. Une observation ambiguë ne réarme plus positivement un événement dans ce mode de production. Les candidats Person faibles ne deviennent ni propriétaires d'EPI ni preuves de non-conformité. Les mêmes motifs peuvent réapparaître après fragmentation en un nouvel ID : il n'existe pas de ReID permettant une déduplication fiable entre personnes réelles.

Les traces réelles video3 contiennent les six phases : 12 confirmations initiales en attente, 494 observations confirmées actuelles, 344 à vérifier en attente, 94 persistantes, 192 retours en attente et 61 incertaines. Ce sont **1 197 observations d'IDs**, pas autant de personnes ou de situations indépendantes. Sur iStock, aucune observation n'atteint la phase positive confirmée dans ce passage, même si 48 détections instantanées ont deux EPI associés : les interruptions et changements ne satisfont pas la confirmation. Cette distinction n'est pas masquée.

### Résultats périmés et file webcam

Un défaut d'affichage a été corrigé : auparavant, le flux annoté expirait à **1,5 s d'âge source**, mais LIVE et les KPI pouvaient encore utiliser une limite de **3 s depuis la fin du calcul** et conserver les derniers résultats sans condition d'âge. Le renderer et le diagnostic partagent maintenant la même règle. Le helper UI refuse un âge/seuil invalide, un résultat absent, une erreur ou une session arrêtée. Une image périmée donne des KPI courants indisponibles et aucun faux LIVE ; les totaux et événements restent clairement historiques. L'illustration d'attente n'est plus réaffichée sur une caméra ayant déjà transmis des images pendant un calcul lent.

L'audit final a aussi identifié une course entre les lectures séparées de l'analyse, de son diagnostic d'âge et du suivi. `coherent_live_snapshot` vérifie l'identité de l'analyse et de l'erreur avant/après ces lectures, avec deux tentatives bornées. Si une publication concurrente empêche un résultat cohérent, aucune analyse n'est affichée courante. Dix nouveaux tests intercalent les publications, erreurs et Stop aux frontières des appels. Cette correction UI n'a pas modifié les sorties ni le backend gelé de la campagne vidéo.

La file demeure bornée à une frame en attente et une en cours ; les nouvelles arrivées remplacent le slot d'attente. Les images annotées répétées gardent leurs propres pixels, puis le flux brut courant reprend à expiration. Les tampons du navigateur, du relais et du transport ne sont pas garantis par cette borne applicative. Les FPS capture/réception/analyses/émission/présentation restent des mesures distinctes ; aucun débit demandé n'est présenté comme mesuré.

### Mesures WebRTC avec caméra simulée

Le [rapport de transport et de calcul R7](../outputs/final-validation-20261210/browser-run-r7/acceptance.json) contient trois observations de 30 secondes, une par mode, avec une vraie connexion WebRTC et un périphérique Chrome explicitement simulé. La fixture Y4M provient de video3, redimensionnée/paddée à 640 × 480 et 10 FPS ; son origine et son SHA sont conservés. **Aucune webcam physique n'est utilisée.** R7 s'interrompt ensuite sur un sélecteur du script de recette lors de l'inspection UI ; son statut global reste `failed`, malgré les composants ci-dessous réellement contrôlés.

| Mode | Capture navigateur /s | Arrivées serveur /s | Analyses nouvelles /s | Émissions serveur /s | Présentations navigateur /s | Âge source du résultat |
|---|---:|---:|---:|---:|---:|---:|
| Balanced V2 | 10,10 | 10,33 | 4,23 | 10,33 | 9,74 | 281 ms |
| Fast V1 | 10,01 | 9,82 | 6,02 | 9,82 | 9,95 | 153 ms |
| Detailed V3 | 9,93 | 10,31 | 2,26 | 10,31 | 9,85 | 405 ms |

Il s'agit des **instantanés de cadences glissantes à la fin de chaque observation**, pas de moyennes sur 30 secondes. La capture est observée par `getStats`, la présentation par `requestVideoFrameCallback`. Une présentation peut répéter une analyse : près de 10 présentations/s ne signifie pas 10 inférences/s. Les dernières latences backend réception→résultat sont 170/124/332 ms dans cet ordre ; elles ne mesurent pas la latence physique capteur→écran.

Aux instantanés, les sessions comptent respectivement 310/317/303 frames reçues,152/156/71 analysées,156/160/231 remplacées et **zéro échec d'analyse**. Ces cumuls commencent au démarrage de la session, avant la fenêtre d'observation, et ne servent donc pas de dénominateurs pour calculer ses FPS. Les couples attente/en cours sont 1/1, 1/0 et 0/1 : leur comptabilité rejoint les frames reçues sans file applicative croissante. Ces observations courtes et les tests déterministes ne prouvent pas une absence de retard progressif dans tous les buffers pendant vingt minutes.

L'arrêt des trois modes termine les anciennes pistes média. Un redémarrage crée une session distincte ; le changement de modèle actif libère les pistes précédentes. Le refus de caméra est injecté comme `NotAllowedError`, ce qui vérifie le traitement logiciel de l'erreur, sans valider une autorisation matérielle Windows. Une pause contrôlée du sender dépasse 1,5 s : LIVE et les cinq KPI courants disparaissent, puis reviennent avec les nouvelles frames. Une réduction réelle d'encodage par facteur 2 est également observée : dimensions du tracker adaptées, compteur de changement positif, résultat frais et aucun échec d'analyse. Les préférences d'encodage sont ensuite restaurées.

Les [résultats CSV de la webcam simulée](../outputs/final-validation-20261210/webcam-component-summary/results.csv) et leur [synthèse avec empreintes et périmètres](../outputs/final-validation-20261210/webcam-component-summary/summary.json) reprennent ces trois fenêtres. CPU et mémoire sont calculés sur cinq intervalles de mesure par mode, entièrement contenus dans chaque fenêtre de 30 secondes ; les intervalles de bordure sont exclus.

| Mode | CPU médian serveur, 100 % = un cœur | CPU médian Chrome, même échelle | RSS maximal serveur | Somme RSS maximale Chrome |
|---|---:|---:|---:|---:|
| Balanced | 330,0 % | 45,9 % | 786 Mio | 846 Mio |
| Fast | 285,5 % | 45,3 % | 774 Mio | 873 Mio |
| Detailed | 314,9 % | 45,9 % | 761 Mio | 874 Mio |

Le CPU serveur représente donc environ 41,2/35,7/39,4 % de la capacité des huit cœurs logiques de cet hôte. Chaque groupe comprend uniquement la racine de processus sélectionnée et ses descendants ; il ne représente pas toute la machine. Les sommes RSS peuvent compter des pages partagées. Les trois modèles étaient déjà en cache : ces valeurs ne sont **pas une empreinte mémoire isolée de chaque modèle**. Le CSV conserve également les maxima CPU, les compteurs privés et le nombre d'échantillons. Ni ces 90 secondes, ni une variation de RSS ne démontrent une absence de fuite, de chauffe ou de dérive sur vingt minutes.

### Recette de l'interface et portée des exports

Le [rapport final composé R10](../outputs/final-validation-20261210/browser-run-r10/acceptance.json) termine avec le statut explicite **`passed_remaining_components_qualified_exports`**. Il associe les composants réellement vérifiés sans renommer les tentatives échouées :

- **R5** fournit six analyses d'images originales, deux sources × trois modèles, et leurs 24 exports PNG/CSV/JSON/PDF terminés dans Chrome. La provenance des poids et les paramètres sont contrôlés.
- **R7** fournit les trois sessions WebRTC, la pause/reprise, le changement de résolution, les arrêts, le redémarrage, le changement de modèle et les 80 échantillons de ressources. Il fournit aussi le calcul vidéo complet depuis l'interface : 577 frames analysées et exportées, 1 197 observations temporelles, audio conservé, PTS comparés indépendamment, lecture et déplacement par timeline réussis. L'écart de durée mesuré vaut 0,000024066 s.
- **R9** fournit les **48 états d'interface** : six pages × deux langues × deux thèmes × deux largeurs, 1440 et 390 px. Les 48 captures sont conservées. Il contrôle aussi les tables temporelles des frames 0/1/576 en français et en anglais, soit six correspondances exactes entre l'interface et le JSON vidéo producteur.
- **R10** complète les quatre erreurs attendues : PNG corrompu et MP4 corrompu dans chaque langue. La page finale Performances est en français, thème clair et Balanced ; aucun LIVE persistant ni exception Streamlit non traitée n'est observé. La santé HTTP répond 200 `ok`.

Les références, SHA des rapports antérieurs, sources de chaque composant et liaison au JSON vidéo conservé sont explicites. Les reprises d'inspection n'effectuent aucune nouvelle inférence et ne réattribuent pas l'ancien résultat aux réglages courants. Les assertions du harness ont été corrigées pour tenir compte des icônes ajoutées aux titres, du titre Performances distinct de son libellé de navigation et des espaces normalisés dans les messages. Les rapports intermédiaires conservent leurs erreurs d'origine ; une assertion incorrecte du script de recette n'est pas présentée comme une panne du produit.

**La recette complète des téléchargements natifs Chrome n'est pas déclarée réussie.** Pour les 15 fichiers de diagnostic/vidéo de la continuation, les liens réellement produits par les boutons de l'interface sont récupérés par GET HTTP 200 ou lus depuis leur Blob via CDP, puis écrits sur D: avec taille et SHA. Chaque capture indique `browser_download_verified=false` et le transport utilisé. Cela contrôle la génération et le contenu des exports ; cela ne prouve pas la fin d'un téléchargement par le gestionnaire de fichiers Chrome. Les 24 exports natifs initiaux restent des preuves distinctes. Le téléchargement français conservé et le bundle de télémétrie interrompus doivent être réessayés après résolution de la saturation du stockage.

Le [manifeste final de vérification](final_validation_verification_20261210.json) termine **`verified_with_environment_limitations`**, et non en validation complète sans réserve : empreintes des cinq poids et des 24 anciens fichiers de tests inchangées, 263 tests Python réussis, neuf contrôles JavaScript réussis, artefacts vidéo/image et chaînes de rapports vérifiés. Le [protocole physique](WEBCAM_MANUAL_TESTS.md), y compris vingt minutes de surveillance, reste à exécuter par l'utilisateur.

### Adaptation de résolution WebRTC

La deuxième recette a détecté un défaut logiciel réel après un cycle Balanced réussi : en Fast, le flux passait de 640 × 480 à 480 × 360, tandis que la source caméra restait 640 × 480. L'encodeur déclarait `qualityLimitationReason="bandwidth"`. ByteTrack refusait alors chaque nouvelle analyse avec « Source resolution or producing model changed; create a new tracking session ». Après 32 analyses terminées, le diagnostic comptait 86 échecs ; les KPI périmés étaient correctement retirés, mais l'analyse ne reprenait pas. Les [mesures de l'encodeur](../outputs/final-validation-20261210/fast-error-probe-r1/encoder-samples.json) et le probe ayant capturé l'erreur sont conservés. Cette valeur de `bandwidth` est une déclaration WebRTC, pas une mesure indépendante de la connexion physique.

Le tracker webcam accepte maintenant ces adaptations à rapport largeur/hauteur conservé, avec une tolérance de 1 % pour les arrondis du codec. **Seules les boîtes d'entrée de ByteTrack** sont mises à l'échelle dans le cadre de la première image. Les boîtes retournées, les associations, les pixels d'annotation et le statut restent ceux de l'image courante. Les IDs et cumuls ne sont pas artificiellement réinitialisés à chaque réduction ; aucun ancien EPI ne suit cette normalisation. Le diagnostic expose dimensions initiales/courantes, nombre de changements et politique de coordonnées.

L'option `adaptive_resolution` est activée seulement par la webcam. La vidéo et l'API historique gardent `False`. Un changement de modèle ou de rapport largeur/hauteur supérieur à 1 % reste refusé avec demande d'arrêt/redémarrage : cette limite est explicitement documentée, sans prétendre une continuité d'identité à travers un changement de cadrage.

Les sources utilisées par le benchmark sont préservées dans [pre-adaptive-source/manifest.json](../outputs/final-validation-20261210/pre-adaptive-source/manifest.json). Après la correction webcam, le [rejeu des traces vidéo](../outputs/final-validation-20261210/tracking-default-replay/proof.json) vérifie **1 075 frames, 1 966 observations de piste et sept événements strictement identiques**, associations comprises, sans charger de poids ni appeler le réseau. Un garde bloque explicitement les forwards. Ce rejeu établit la non-régression des résultats vidéo ; il ne remesure pas leurs FPS et ne réécrit pas les temps historiques.

## Tests et fichiers

La suite complète finale termine avec **263 tests réussis, 0 échec, 0 ignoré, en 47,57 s** : [journal final](../outputs/final-validation-20261210/tests-final-r3.log), [JUnit](../outputs/final-validation-20261210/tests-final-r3.xml). Les 168 tests antérieurs restent présents et leurs **24 fichiers, conftest compris, sont byte-identiques** au snapshot. Les 95 cas ajoutés couvrent la géométrie tronquée/ambiguë, les états temporels et le réarmement, la fraîcheur réelle, les publications concurrentes et l'adaptation de résolution webcam. Les passages complets précédents de 239 tests en 49,78 s et 249 en 42,40 s sont conservés ; ils ne remplacent pas la suite finale après les dernières corrections.

Le diagnostic après correction compare les PNG sans perte et le chemin vidéo des frames 115/569/576 de video3, Balanced, suivi activé/désactivé : **six paires identiques**, 12 captures. Tenseurs prétraités, sorties, coordonnées et associations sont comparés. [Manifeste](../outputs/final-validation-20261210/diagnostic-after-case/manifest.json). Le diagnostic initial sur les six frames uniformes comporte aussi 12 paires identiques ; cela confirme que le défaut n'était pas une différence RGB/BGR ou de redimensionnement entre les chemins. La campagne antérieure de 108 paires reste historique.

Les neuf contrôles JavaScript de cycle de télémétrie passent aussi sous Node : [journal](../outputs/final-validation-20261210/live-metrics-node.log). `pip check` termine avec **No broken requirements found**. Les fichiers de poids restent inchangés ; le manifeste final réunit les empreintes et contrôles de conservation. Aucun entraînement, modification de poids ou installation de dépendance nouvelle n'est réalisé pour ces corrections.

### Échec de téléversement expliqué et corrigé

La première recette navigateur a échoué sur un upload, avant les essais WebRTC. Le traceback serveur identifie `OSError: [Errno28] No space left on device` lors du débordement disque d'un `SpooledTemporaryFile` multipart. Le contrôle disque a trouvé environ 8 Mo libres sur C:, contre 143 Go sur D:. Ce constat explique le reset HTTP observé ; il ne s'agissait pas d'une preuve d'erreur XSRF. L'échec et les probes restent archivés.

`run.ps1` affecte maintenant TEMP/TMP du serveur à `.cache/tmp` sur D:, puis restaure l'environnement appelant après sortie. Le serveur a été relancé avec cet environnement, sans désactiver XSRF/CORS, sans élévation du serveur et sans supprimer de fichiers. Le test réel de rollover écrit et relit 4 Mio sur D: : [preuve](../outputs/final-validation-20261210/project-temp-proof.json). La syntaxe PowerShell du lanceur est vérifiée. Les anciens PID arrêtés sont vérifiés comme appartenant à SafeVision et consignés dans [server-temp-restart.json](../outputs/final-validation-20261210/server-temp-restart.json).

Les essais suivants ont séparé un timeout du canal de contrôle CDP d'une interruption de téléchargement côté Chrome. Un téléchargement PNG interrompu après 64 Kio a pourtant été récupéré intégralement par GET HTTP 200 avec son SHA correct. L'histogramme natif du navigateur donne deux occurrences du code 3, `FILE_NO_SPACE`, défini par la [source officielle Chromium](https://raw.githubusercontent.com/chromium/chromium/main/components/download/public/common/download_interrupt_reason_values.h). C: avait alors zéro octet libre et le Chrome de test utilisait encore son TEMP sur C:. Voir les [preuves de la quatrième tentative](../outputs/final-validation-20261210/browser-run-r4/environment-failure-evidence.json).

Le seul Chrome isolé de validation a été fermé puis relancé avec TEMP/TMP et cache sur D:. Le navigateur personnel n'a pas été modifié. Cette relance ne suffit pas : la cinquième tentative retrouve le même PNG français interrompu, bien que `chrome://downloads` confirme une destination sur D: et affiche « Échec – Disque saturé ». Les 24 exports primaires des six analyses et les quatre exports de la vue conservée anglaise sont terminés ; le PNG français interrompt le bloc suivant, dont les trois autres formats n'ont donc pas été validés par ce chemin. La sixième tentative est ensuite interrompue par un export de télémétrie navigateur, alors que le serveur Fast continue sans échec d'analyse. Ces tentatives restent signalées comme échouées.

Le harness conserve les événements d'avancement et des timeouts explicites ; son keepalive CDP a été adapté pour éviter une expiration pendant l'attente de fichiers. Aucun échec intermédiaire n'est supprimé ou requalifié en succès. Le [contrôle de stockage en lecture seule](../outputs/final-validation-20261210/storage-inspection.json) trouve zéro octet libre sur C: et seulement 339 172 octets dans les répertoires temporaires pytest inspectés ; aucun nettoyage n'est effectué. **Le disque C: reste à libérer par son propriétaire** : le contournement des temporaires de SafeVision et du navigateur de test ne répare pas le stockage de Windows ni celui du navigateur habituel.

Après la recette, le seul Chrome isolé est fermé proprement. La [preuve finale de fermeture et de santé](../outputs/final-validation-20261210/browser-owned-shutdown.json) constate environ 74,8 Mo libres sur C: après libération du processus, 142,6 Go sur D:, et HTTP 200`ok` sur `localhost:8501` ainsi que `127.0.0.1:8501`. Ce faible espace retrouvé ne valide pas rétroactivement les téléchargements interrompus. Le serveur SafeVision reste démarré ; le navigateur personnel n'est pas fermé.

| Groupe | Fichiers principaux modifiés ou ajoutés |
|---|---|
| Association | `src/compliance.py`, `scripts/diagnose_video_frames.py` |
| Suivi et médias | `src/tracking.py`, `src/video_processor.py`, `src/webcam.py` |
| Interface | `src/ui/pages.py`, `media.py`, nouveaux `live_state.py` et `temporal.py`, `src/locales/fr.json`, `en.json` |
| Régressions | Nouveaux `tests/test_association_quality.py`, `test_temporal_evidence.py`, `test_live_freshness.py`, `test_live_snapshot_consistency.py`, `test_tracking_adaptive_resolution.py`, fixture `tests/fixtures/association_video3s.json` |
| Validation reproductible | `scripts/final_validation_videos.py`, `final_validation_images.py`, `prepare_annotation_sample.py`, `analyze_final_tracking.py`, `inspect_association_cases.py`, `replay_final_tracking.py`, `sample_runtime_resources.py`, `fetch_validation_controls.py` |
| Démarrage | `run.ps1` : temporaires du serveur sur le disque du projet |
| Documentation et provenance | `README.md`, `NOTICE.md`, ce bilan, `TECHNICAL_REPORT.md`, `FINAL_TRACKING_ANALYSIS_2026-12-10.md`, `WEBCAM_MANUAL_TESTS.md`, notes historiques dans `VALIDATION.md`, `VIDEO_OPTIMIZATION_2026-12-10.md`, `models/training/README.md`, `notebooks/README.md`, crédits des photos |

Les artefacts d'exécution sont sous `outputs/final-validation-20261210/` : snapshots et SHA, sources, journaux, CSV, PNG, MP4, PDF, traces JSONL, diagnostics et recettes navigateur. Le détecteur et les poids n'ont pas été remplacés. L'absence de git dans cette copie ne permet pas de fournir un commit ; le snapshot initial et les SHA rendent les changements audités.

L'[inventaire de livraison](../outputs/final-validation-20261210/delivery-manifest.json) conserve les empreintes du code, des tests et des documents finaux, les références des vérifications, la santé du serveur et les limites ouvertes au terme du travail.

## Configurations recommandées

Ces choix sont des **points de départ motivés**, pas le résultat d'une optimisation de précision sur ces vidéos non annotées. Le recall fourni de V2 est le plus élevé des trois évaluations de validation (78,00 %) ; V3 a la meilleure mAP50-95 (53,72 %) et V1 la meilleure precision (95,35 %). Ces mesures de validation d'objets ne certifient ni l'association ni les cas sans personne décrits plus haut.

| Usage | Configuration de départ | Motif et limites |
|---|---|---|
| Image industrielle | **Balanced V2, 640 px, confiance 0,25, IoU 0,45** | Candidat principal pour le rappel fourni et l'inspection des personnes/EPI. Comparer avec Detailed si une localisation demande un second examen ; vérifier les boîtes et orphelins visuellement. |
| Image demandant une inspection des localisations | Detailed V3, 640 px, confiance 0,25, IoU 0,45 | Meilleure mAP50-95 fournie, sans supériorité prouvée sur toutes les scènes. Plus lent ; des personnes manquées et faux positifs subsistent. |
| Vidéo pour qualité et audit | **Balanced V2, 640 px, confiance 0,25, IoU 0,45, N=1, ByteTrack actif** | Chaque frame est analysée ; associations et phases temporelles restent auditables. Le temps de calcul dépasse la durée média sans changer sa lecture. |
| Webcam | Balanced V2, 640 px, confiance 0,25, IoU 0,45, ByteTrack actif, maximum 8 analyses/s | Candidat qualité à essayer sur la scène réelle ; observer les analyses nouvelles et l'âge source. La capacité dépend de la machine et les essais physiques restent nécessaires. |
| Ressources limitées / fluidité prioritaire | Fast V1, 416 px, confiance 0,25, IoU 0,45 | Choix explicite si le débit de Balanced est insuffisant. La vitesse ne prouve pas une meilleure détection. Pour la vidéo, augmenter N seulement en acceptant une moindre résolution temporelle du suivi. |

Conserver quatre threads CPU effectifs sur la machine mesurée. Pour la webcam, la demande navigateur est 640 × 480 à 10 FPS (maximum 15), la file contient une frame en attente et une en cours et l'âge maximal d'un résultat annoté est 1,5 s. Ces demandes ne sont pas présentées comme des FPS obtenus. Les identifiants et l'évidence temporelle sont réinitialisés pour chaque session. Ne pas abaisser automatiquement la confiance pour compenser une erreur de géométrie : les trois vidéos gardent 0,25, et la campagne antérieure de seuils montre que davantage de boîtes n'établit pas une meilleure précision.

## Limites à conserver

Les vidéos ne constituent pas un dataset annoté exhaustif. Les observations visuelles sont ponctuelles et séparées des statistiques de sorties. Le cumul de Person ne mesure pas le nombre de travailleurs distincts ; une piste ByteTrack peut se fragmenter et un faux positif peut lui aussi être suivi. Une géométrie plausible ne prouve pas le port correct d'un EPI.

Le dataset brut et ses labels individuels ne sont pas fournis localement. Les évaluations Colab archivées de V1/V2/V3 ne sont pas réinterprétées comme une nouvelle évaluation des vidéos ou de l'association. Les planches annotées servent à la présentation du dataset, pas d'entrées brutes pour fabriquer de nouveaux scores.

Les essais de webcam physique, l'effet de l'éclairage, les croisements, les vrais retraits d'EPI, les entrées/sorties et l'essai prolongé nécessitent encore un opérateur. Les cases du [protocole physique](WEBCAM_MANUAL_TESTS.md) restent vierges tant que l'utilisateur ne les a pas réalisées. Une caméra simulée ne valide pas le capteur matériel.
