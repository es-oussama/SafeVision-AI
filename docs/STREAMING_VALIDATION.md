# SafeVision AI — validation du streaming, du suivi et des vidéos réelles

> **Rectificatif du 10 décembre 2026 :** le budget CPU « quatre threads » de cette campagne historique était demandé mais pas observé après l'initialisation paresseuse d'Ultralytics. Un écrasement du budget a depuis été identifié et corrigé. Les mesures brutes ci-dessous restent historiques ; voir le [correctif et les nouvelles mesures vérifiées](VIDEO_OPTIMIZATION_2026-12-10.md).

**Bilan rédigé le 5 décembre 2026**, fuseau utilisateur `Africa/Casablanca`. La campagne de mesure porte le timestamp exact **`2026-12-04T16:16:45.122653+00:00`** dans [streaming_benchmark.json](streaming_benchmark.json) ; sa date n'a pas été remplacée par celle de rédaction.

Les trois modèles ont traité trois clips issus de prises de vue réelles, avec ByteTrack, puis Fast a traité les mêmes clips sans suivi. Les **12 traitements ont réussi**, soit **1 700 frames écrites et analysées**, avec exports MP4/CSV/JSON conservés. La suite complète se termine par **127 tests réussis en 90,35 s**.

Cette campagne valide le fonctionnement et mesure des temps locaux. **Aucune annotation de vérité terrain n'a été fournie : elle ne mesure ni accuracy, ni MOTA, ni un nombre réel de travailleurs uniques.** Les trajectoires observées sont des fragments de suivi, sans reconnaissance d'identité.

## Sources et préparation des clips

Le [manifeste de provenance](../outputs/streaming/sources/provenance.json) conserve les pages sources, auteurs, licences déclarées, URL téléchargées, empreintes originales et empreintes des clips préparés. Les attributions ci-dessous reprennent ce manifeste ; elles ne constituent pas une autorisation supplémentaire de redistribution.

| Repère | Clip utilisé | Provenance et attribution | Préparation | Images / cadence / dimensions |
|---|---|---|---|---|
| A — intérieur | [indoor_workers-clip.mp4](../outputs/streaming/sources/indoor_workers-clip.mp4) | Everett Bumstead, [Pexels 5434223](https://www.pexels.com/video/workers-walking-in-construction-site-5434223/), [Pexels License](https://www.pexels.com/license/) | Fenêtre source 4–10 s, grand côté réduit à 640 px | 144 / 23,976024 FPS / 640 × 360 |
| B — extérieur | [outdoor_workers-clip.mp4](../outputs/streaming/sources/outdoor_workers-clip.mp4) | Mikael Blomkvist, [Pexels 8965526](https://www.pexels.com/video/construction-workers-walking-at-the-construction-site-8965526/), [Pexels License](https://www.pexels.com/license/) | Fenêtre source 0–6 s, grand côté réduit à 640 px | 150 / 25 FPS / 360 × 640 |
| C — chantier | [building_site-clip.mp4](../outputs/streaming/sources/building_site-clip.mp4) | Akum20, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Men_at_work_in_building_site.webm), [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) | Source complète, conversion MP4 et grand côté réduit à 640 px | 131 / 25 FPS / 360 × 640 |

La préparation conserve la cadence des frames et applique un découpage temporel/redimensionnement spatial, sans remplacer ces vidéos par des illustrations générées. Les trois clips préparés sont CFR. Les empreintes SHA-256 mesurées dans la campagne correspondent à celles du manifeste :

```text
A : afbb204d522d494e9b7b949e5df3ec2cacf3213f79366dc5187b3d795cafb6b7
B : 2dafe87e42292bbeb1070b26c05a6c72598a0fff5ee002ccd557159c83fad3ce
C : c54d00c887135ed93455ecb6adc58f3a5e06837858ed9297a9909af773b79a4d
```

## Protocole local réellement exécuté

Machine consignée : **Intel Core i5-1135G7**, quatre cœurs physiques/huit logiques, **15,7 Gio de RAM**, Windows build 26200, Python 3.11.9. Les modèles utilisent **quatre threads CPU**, une confiance de **0,25**, une IoU NMS de **0,45** et `every_n=1` : toutes les frames passent dans le modèle.

| Mode | Poids | Entrée réseau | Suivi dans la campagne |
|---|---|---:|---|
| Fast | `best_v1.pt`, YOLOv8n | 416 × 416 | Activé, puis baseline désactivé |
| Balanced | `best_v2.pt`, YOLOv8n | 640 × 640 | Activé |
| Detailed | `best_v3.pt`, YOLOv8s | 640 × 640 | Activé |

Les modèles sont chargés une fois et réutilisés dans le processus CLI. Deux passages d'échauffement sur la première image de chaque clip sont réalisés pour chaque modèle, hors chronométrage des traitements vidéo. Le backend ByteTrack est initialisé avant les jobs mesurés. Chaque vidéo traitée reçoit ensuite son propre tracker et son propre espace d'IDs.

La campagne contient **une répétition** dans l'ordre Fast, Balanced, Detailed, puis le baseline Fast sans suivi. Le CLI sait faire tourner l'ordre entre répétitions, mais cette rotation n'a pas eu lieu dans cette campagne à une seule répétition. Les variations thermiques, l'ordonnancement et l'ordre des jobs ne sont donc pas neutralisés par plusieurs campagnes indépendantes.

### Chargement et échauffement, séparés de l'inférence

| Mode | Construction du premier détecteur | Chargement du checkpoint consigné |
|---|---:|---:|
| Fast | 12,030 s | 214,17 ms |
| Balanced | 0,214 s | 206,97 ms |
| Detailed | 0,299 s | 293,33 ms |

La première construction inclut l'import et l'initialisation à froid des bibliothèques. Le champ de chargement du checkpoint ne couvre pas cette totalité. Le premier échauffement Fast du clip A a également pris 9,149 s pour deux passages ; ce coût de démarrage est conservé dans le JSON et exclu des FPS ci-dessous. Il ne doit pas être présenté comme une latence réseau stabilisée. Les FPS vidéo mesurés n'incluent aucun nouveau chargement de poids.

## Résultats des 12 traitements

Les durées sont celles du flux vidéo exporté. La colonne audio indique le nombre de pistes source → sortie. « Détections personnes » est la somme des détections au seuil utilisateur dans les frames analysées ; elle compte plusieurs fois la même personne visible. « Pistes » compte les fragments de trajectoire observés dans la session, pas des individus vérifiés. Les événements sont des demandes de vérification temporellement confirmées, sans preuve certaine de non-conformité.

| Clip | Mode / suivi | FPS complets | Réseau moyen (ms) | Suivi / frame (ms) | Durée sortie (s) | Audio | Détections personnes | Pistes | Événements |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Fast, activé | 5,56 | 95,82 | 2,47 | 6,006006 | 1 → 1 | 266 | 3 | 1 |
| B | Fast, activé | 5,84 | 88,95 | 2,74 | 6,000000 | 0 → 0 | 393 | 5 | 2 |
| C | Fast, activé | 5,23 | 99,29 | 2,66 | 5,240000 | 1 → 1 | 238 | 6 | 2 |
| A | Balanced, activé | 3,90 | 166,99 | 2,48 | 6,006006 | 1 → 1 | 277 | 5 | 1 |
| B | Balanced, activé | 4,00 | 169,82 | 2,50 | 6,000000 | 0 → 0 | 312 | 3 | 1 |
| C | Balanced, activé | 3,94 | 159,40 | 2,73 | 5,240000 | 1 → 1 | 260 | 7 | 3 |
| A | Detailed, activé | 1,05 | 841,24 | 2,85 | 6,006006 | 1 → 1 | 237 | 3 | 1 |
| B | Detailed, activé | 1,51 | 579,16 | 2,44 | 6,000000 | 0 → 0 | 301 | 2 | 0 |
| C | Detailed, activé | 1,58 | 532,35 | 2,55 | 5,240000 | 1 → 1 | 217 | 6 | 2 |
| A | Fast, désactivé | 5,68 | 111,01 | — | 6,006006 | 1 → 1 | 266 | — | — |
| B | Fast, désactivé | 6,69 | 88,26 | — | 6,000000 | 0 → 0 | 393 | — | — |
| C | Fast, désactivé | 6,62 | 83,78 | — | 5,240000 | 1 → 1 | 238 | — | — |

« — » signifie non mesuré parce que le suivi est désactivé. Il ne signifie ni zéro personne, ni une mesure de coût nul d'un tracker actif. Le temps de suivi est `tracking_seconds_total × 1 000 / frames_analyzed`, relevé autour de `SessionTracker.update` ; il inclut l'association ByteTrack et sa gestion de session/événements, mais pas toute l'annotation et le changement du pool de candidats du détecteur.

### Lecture correcte des débits

Le débit complet est `frames_written / elapsed_seconds_including_encoding`. Il inclut l'inspection des timestamps, les lectures OpenCV, l'analyse, le suivi, l'annotation, l'écriture intermédiaire, l'encodage/muxage final, la validation de sortie et la publication du fichier. Un clip de six secondes peut prendre plusieurs dizaines de secondes à calculer tout en conservant une lecture de six secondes dans le MP4 produit.

Le réseau moyen ne couvre que le passage avant chronométré par Ultralytics. Son inverse est une **capacité d'inférence**, pas un débit de capture, de traitement complet ou d'affichage navigateur. Par exemple, Fast sur A atteint environ **10,44 passages réseau/s**, mais seulement **5,56 frames vidéo/s** pour le pipeline complet. Aucun de ces résultats ne prouve un affichage ou une caméra à ce débit.

En cumulant les frames et temps muraux des trois clips, sans faire une moyenne arithmétique des FPS :

| Configuration | Frames | Temps complet cumulé | Débit complet agrégé | Réseau moyen pondéré | Suivi moyen / frame |
|---|---:|---:|---:|---:|---:|
| Fast avec suivi | 425 | 76,626 s | 5,55 FPS | 94,46 ms | 2,62 ms |
| Balanced avec suivi | 425 | 107,637 s | 3,95 FPS | 165,65 ms | 2,56 ms |
| Detailed avec suivi | 425 | 319,191 s | 1,33 FPS | 653,53 ms | 2,61 ms |
| Fast sans suivi | 425 | 67,541 s | 6,29 FPS | 94,59 ms | — |

**Aucun mode n'atteint ici la cadence source de 23,976 ou 25 FPS en traitement complet sur ce CPU.** Fast reste le plus adapté de ces trois modes lorsque la latence prime. La possibilité de diffuser ou répéter une image vidéo à une cadence supérieure ne signifie pas que chaque image a été analysée à cette cadence.

Le baseline Fast sans suivi est une comparaison de pipeline complet, exécutée après les autres jobs. L'activation du suivi modifie également le pool de personnes candidates et le rendu des IDs. Les différences de FPS ne peuvent donc pas être attribuées intégralement au calcul ByteTrack, et aucun gain causal isolé ou intervalle de confiance n'est revendiqué.

## Conservation des frames, de la durée et de l'audio

Les quatre configurations de chaque clip conservent toutes les frames : **144/144**, **150/150** et **131/131**, avec les mêmes nombres de frames analysées puisque `every_n=1`. Le contrôle compare aussi chaque timestamp de présentation source/sortie, la durée vidéo et le nombre de pistes audio.

| Clip | Durée vidéo source | Durée vidéo sortie | Cadence PTS source → sortie | Écart de durée maximal |
|---|---:|---:|---|---:|
| A | 6,006000 s | 6,006006 s | 23,976024 → 23,976000 FPS | Environ 6 µs |
| B | 6,000000 s | 6,000000 s | 25 → 25 FPS | 0 s |
| C | 5,240000 s | 5,240000 s | 25 → 25 FPS | 0 s |

L'écart du clip A relève de la quantification de la cadence du flux exporté ; le JSON conserve les valeurs non arrondies. Les pistes audio sont présentes en sortie pour A et C et absentes pour B comme dans les entrées. Cette campagne contrôle leur nombre et les durées ; elle ne consigne pas une écoute humaine évaluant leur qualité sonore.

Le pipeline lit les pixels frame par frame avec OpenCV. En CFR, il conserve le chemin d'écriture OpenCV, puis produit un H.264 lisible par le navigateur avec FFmpeg local. En VFR, une branche PyAV/libx264 attribue à chaque image son PTS, sa base de temps et sa durée, sans B-frames de réordonnancement ; FFmpeg copie ensuite ce flux vidéo et traite l'audio. Il n'impose pas silencieusement une cadence constante à une source VFR.

Les trois clips réels de cette campagne sont CFR. Le chemin **VFR a été testé séparément sur une fixture technique**, avec et sans audio : les PTS 0, 40, 100, 140, 240 et 280 ms, ainsi que la dernière durée de frame et la durée totale de 320 ms, sont conservés. Ce test de codec/timeline ne constitue pas une évaluation sur un corpus VFR de terrain.

L'échantillonnage `every_n` reste disponible : seules les frames sélectionnées sont analysées, mais toutes sont écrites avec leur durée. Les autres portent « Frame non analysée » et ne réutilisent pas les boîtes d'une image antérieure. Les tests automatisés couvrent ce comportement et la suppression des fichiers temporaires après une erreur.

## IDs, cumuls et événements

Un tracker est créé par traitement vidéo et n'est pas attaché au modèle partagé en cache. Les IDs de session complets sont conservés en JSON/CSV, avec un ID de présentation `T0001`, etc. Un nouvel appel pour le même clip ouvre une nouvelle session ; il ne mélange pas les trajectoires d'une analyse précédente.

Le suivi utilise les personnes candidates à plus faible confiance pour récupérer certaines trajectoires. Les détections, équipements, associations et cumuls de conformité restent filtrés au seuil utilisateur. Les casques et gilets conservent des **comptages de détections par frame**, sans décompte inventé d'EPI uniques.

Les événements requièrent des observations répétées et une durée de confirmation. L'historique récapitulatif est borné à 200 événements retenus ; un compteur total distinct reste disponible. Un événement « À vérifier » signifie un équipement non détecté ou une situation nécessitant un examen humain, jamais une non-conformité certaine. Les événements consignés dans ce benchmark n'ont pas été validés contre des annotations humaines de référence.

Les ruptures dues aux occlusions, aux sorties du cadre ou aux détections manquées peuvent créer plusieurs pistes pour une même personne. Ainsi, cinq pistes observées ne prouvent ni cinq personnes distinctes ni une meilleure précision qu'un modèle ayant produit trois pistes.

### Scénarios observés et scénarios contrôlés

Les planches de contact des sources ont été examinées : A montre deux travailleurs en déplacement dans un intérieur, avec chevauchement partiel et colonne ; B montre deux travailleurs distants qui avancent vers la caméra ; C montre un travailleur penché au premier plan et une personne partiellement cadrée à droite, sans casque ni gilet visibles sur ces vues. Ces descriptions visuelles ne constituent pas des annotations de référence. Les trois modèles ont effectivement analysé chacune des 425 frames de ces scènes.

Les tests déterministes du vrai backend ByteTrack vérifient séparément déplacements, entrée/sortie, occultation courte, perte longue avec fragmentation, récupération à faible confiance, EPI manquants et confirmation/déduplication des événements. Ils injectent des boîtes connues pour isoler la logique de suivi : ils ne prouvent pas que YOLO retrouve correctement chaque objet d'une vidéo réelle. Les retraits/remises d'EPI devant la caméra, croisements difficiles et entrées/sorties contrôlés sur une prise de vue physique restent dans le protocole manuel. Aucun scénario de terrain absent des clips n'est déclaré validé.

## Tests exécutés et preuves enregistrées

La [sortie de la suite complète](../outputs/streaming/tests-final.txt) indique **127 passed in 90.35s**. Le périmètre inclut les anciens tests, les trois modèles réels, les exports, la navigation bilingue et les nouveaux contrôles de suivi/temps réel.

| Périmètre | Preuves et portée |
|---|---|
| Vidéo, PTS et audio | [test_video_timing.py](../tests/test_video_timing.py) : CFR, VFR avec/sans audio, durée et cadence, échantillonnage, absence de boîtes périmées, nettoyage et IDs isolés |
| Suivi temporel | [test_tracking.py](../tests/test_tracking.py) : association, IDs de session, disparitions et confirmation prudente des événements |
| Webcam et file bornée | [test_webcam_realtime.py](../tests/test_webcam_realtime.py), [test_webcam_lifecycle.py](../tests/test_webcam_lifecycle.py) : compteurs, remplacement des frames en attente et protection après arrêt |
| Interface temps réel | [test_realtime_ui.py](../tests/test_realtime_ui.py) : recommandation Fast, suivi optionnel et traduction |
| Vidéos réelles | [streaming_benchmark.json](streaming_benchmark.json) : les 12 jobs sont marqués `passed`, avec 36 fichiers MP4/CSV/JSON conservés |
| Provenance | [provenance.json](../outputs/streaming/sources/provenance.json) : sources publiques, préparation et empreintes |

Les exports sont dans [outputs/streaming/real-benchmark](../outputs/streaming/real-benchmark/), avec un sous-dossier par clip, mode et état du suivi. Par exemple : [MP4 Fast A](../outputs/streaming/real-benchmark/video_1-fast-tracking-true-repeat-1/annotated.mp4), [JSON Fast A](../outputs/streaming/real-benchmark/video_1-fast-tracking-true-repeat-1/analysis.json), [CSV Fast A](../outputs/streaming/real-benchmark/video_1-fast-tracking-true-repeat-1/analysis.csv). Le [journal d'exécution](../outputs/streaming/real-benchmark.log) garde la progression de la campagne.

Ces tests et exports ne valident pas automatiquement un périphérique physique, un affichage navigateur, une session de vingt minutes ou tous les codecs possibles.

## Preuves navigateur de la version streaming

Le 5 décembre 2026, Chrome a échangé de vraies pistes WebRTC avec le serveur local, à partir d'une **caméra émulée** alimentée par l'extrait public A. Le fichier Y4M reprend ces images à 10 FPS, avec des marges noires pour 640 × 480 ; cette adaptation est réservée au test navigateur et n'est pas la source des mesures vidéo CLI. Aucun périphérique de caméra physique n'a été utilisé.

Les deux téléchargements JSON ont été ouverts pour chaque mode : [preuve WebRTC et diagnostics](../outputs/streaming/webrtc-acceptance.json), [fichiers téléchargés](../outputs/streaming/browser-downloads/acceptance-final/). Les UUID serveur et navigateur sont corrélés, les UUID serveur diffèrent entre les trois modes, et les trois flux ont produit de véritables analyses avec `background=True`, suivi activé et zéro frame en erreur dans ces instantanés.

Le champ `frames_failed=0` compte uniquement les erreurs **dans le processeur applicatif**, après réception d'une frame décodée. Le [journal serveur de ces essais](../outputs/streaming/server-acceptance.stderr.log) contient aussi des avertissements de décodage (« Failed to decode frame », paquets tronqués) et une fermeture de socket Windows `WinError 10054`. Ces pertes/avertissements en amont ne sont pas comptés dans `frames_failed` ; le flux final a continué à produire des analyses et les contrôles de fermeture ont réussi, mais aucune absence de perte transport ni cause certaine de ces messages n'est revendiquée. Leur fréquence sur une vraie caméra et une longue session reste à mesurer.

| Mode | Capture navigateur | Analyses terminées/s | Émissions serveur/s | Présentations navigateur/s | Frames reçues / analysées | Remplacées / répétées | Latence backend / âge (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fast | 9,75 | 3,36 | 10,49 | 9,89 | 138 / 40 | 97 / 88 | 472,23 / 481,97 |
| Balanced | 9,94 | 2,70 | 10,29 | 9,84 | 136 / 29 | 105 / 81 | 259,91 / 428,30 |
| Detailed | 10,05 | 1,33 | 10,49 | 9,96 | 126 / 15 | 109 / 63 | 867,79 / 1048,04 |

Ces valeurs sont des **instantanés de fenêtres glissantes**, prélevés après environ douze secondes de fonctionnement pour chaque mode. Les horloges et fenêtres du navigateur et du serveur diffèrent ; leurs compteurs ne constituent pas une chronométrie caméra-écran. Les présentations incluent des images analysées répétées. La latence backend part de la réception du callback serveur, et l'âge de l'image inclut le temps depuis cette réception ; ils excluent la capture et la présentation physiques. Ces essais courts ne remplacent pas un benchmark thermique ou un essai matériel prolongé.

La file applicative était limitée à une frame en attente et une en cours. Les frames remplacées sont comptées, et les diagnostics distinguent observations cumulées et pistes. Les buffers des bibliothèques WebRTC, du navigateur et du pilote restent hors de cette limite. Les comptages/événements ne sont pas comparés à une vérité terrain d'identités.

Les arrêts des trois modes, le changement de modèle en cours de flux et la navigation ont libéré les pistes de capture. Un [contrôle de redémarrage dans le même mode](../outputs/streaming/restart-acceptance.json) a également vérifié deux UUID distincts et la fermeture des pistes à chaque arrêt. Les [neuf contrôles Node](../outputs/streaming/live_metrics_node_check.log) vérifient séparément l'invalidation des anciens UUID/callbacks, les statistiques indisponibles et la libération des ressources du compteur.

Un essai initial s'était refermé avant LIVE, puis le retry avait fonctionné ([journal du retry](../outputs/streaming/browser-retry.log)). Sa cause n'est pas établie. Le driver final attend l'iframe correspondant au mode, unique et stable, avant Start ; les trois cycles finaux ont réussi. Cela ne garantit pas le démarrage sur tout navigateur ou toute caméra.

Le [contrôle vidéo dans l'interface](../outputs/streaming/video-ui-acceptance.json) a chargé le vrai clip A en Fast avec suivi et N = 3 : 144 frames écrites, 48 analysées, lecture effective, déplacement à 2 s via l'événement de chronologie, téléchargements MP4/CSV/JSON et conservation du modèle producteur Fast après sélection de Detailed. L'affichage des nouveaux compteurs a été contrôlé en français/clair et anglais/sombre, ainsi que les pages vidéo et webcam à 390 px sans débordement horizontal. Il ne s'agit pas d'une nouvelle campagne exhaustive sur les 24 états historiques.

Captures examinées : [vidéo FR](../outputs/streaming/screenshots/video-fast-tracking-fr-light.png), [webcam Fast FR](../outputs/streaming/screenshots/live-fast-fr-light.png), [vidéo mobile EN](../outputs/streaming/screenshots/video-mobile-en-dark.png), [webcam mobile EN](../outputs/streaming/screenshots/live-mobile-en-dark.png). Les sources de mesure navigateur sont les API [RTCVideoSourceStats](https://developer.mozilla.org/en-US/docs/Web/API/RTCVideoSourceStats) et [requestVideoFrameCallback](https://developer.mozilla.org/en-US/docs/Web/API/HTMLVideoElement/requestVideoFrameCallback) ; un champ indisponible reste vide, sans remplacement par les FPS négociés.

## Limites et validation physique restante

- **Mesure de durée et formats** : les PTS absents, non monotones ou non représentables exactement dans la base de temps attendue provoquent une erreur explicite. Les fichiers incohérents ne sont pas exportés avec une durée inventée.
- **Décalage audio/vidéo** : une source avec audio et un premier PTS vidéo non nul est refusée ; sa synchronisation ne fait pas l'objet d'une normalisation silencieuse. Ce cas requiert une normalisation explicite ou une extension testée du pipeline.
- **Corpus court** : trois clips de 5,24 à 6,006 s, un passage par configuration. Ils ne couvrent pas les longues vidéos, les vingt minutes de webcam, la chauffe prolongée, tous les niveaux d'éclairage ou tous les changements de domaine.
- **VFR** : conservation vérifiée sur une fixture technique avec et sans audio ; aucun corpus réel VFR varié n'a été évalué dans cette campagne.
- **Audio** : présence des pistes et durées vérifiées ; pas de jugement auditif humain consigné, ni garantie générale sur tous les décalages et codecs.
- **Suivi et conformité** : aucun jeu d'IDs réels ou d'événements de référence ; pas d'accuracy, MOTA, évaluation de faux événements ou décompte de personnes uniques revendiqué.
- **Débits** : les capacités réseau, émissions serveur, analyses terminées et présentations navigateur sont différentes. Une file applicative bornée ne borne pas tous les buffers du pilote, du navigateur et du transport.
- **Caméra physique** : non validée par cette campagne. Suivre le [protocole manuel](WEBCAM_MANUAL_TESTS.md), avec mouvements, croisements, occlusions, arrêt/redémarrage, diagnostics serveur/navigateur et essai prolongé. Les cases de ce protocole restent à remplir après exécution réelle.

L'application locale s'ouvre à **http://localhost:8501** lorsque son serveur est en cours d'exécution. Pour redémarrer depuis le projet : `powershell -ExecutionPolicy Bypass -File run.ps1`. Ce rapport ne nécessite aucune clé ni service de détection externe et ne publie aucun credential.
