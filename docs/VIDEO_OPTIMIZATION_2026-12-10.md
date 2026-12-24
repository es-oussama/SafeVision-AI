# SafeVision AI — finalisation vidéo et CPU du 10 décembre 2026

> Version mesurée avant la finalisation des associations et de l'évidence temporelle. Le [bilan de validation complète](FINAL_VALIDATION_2026-12-10.md) décrit l'intervention suivante ; les CSV, JSON et temps bruts ci-dessous restent conservés comme preuves historiques.

Ce rapport regroupe les mesures et preuves sur le fichier local `assets/demo/istockphoto-1165368204-640_adpp_is.mp4`, séparément des mesures manuelles fournies et des campagnes historiques.

## Correction du budget CPU historique

L'audit du code installé a révélé que `ultralytics.utils.torch_utils.select_device()` appelle `torch.set_num_threads(NUM_THREADS)` lors du premier `predictor.setup_model`. Sur cette machine à huit processeurs logiques, la constante vaut sept. Le détecteur configurait quatre threads avant cette initialisation paresseuse : cette seule configuration et sa métadonnée ne garantissaient donc pas quatre threads dans les forwards.

Les anciens JSON de benchmark et les temps observés sont conservés. Leur champ de threads indique le budget demandé ; il n'est pas une preuve du nombre effectif pendant l'inférence. La première campagne du 10 décembre a été arrêtée après huit commits et gardée avec [`SUPERSEDED.json`](../outputs/video-confidence-2026-12-10/SUPERSEDED.json). Ses résultats ne sont pas mélangés à la nouvelle matrice vérifiée.

Le détecteur rétablit maintenant le budget avant chaque prédiction et dans le callback officiel `on_predict_start`, après le setup paresseux et avant le forward. Un verrou du runtime CPU protège les prédictions et constructions concurrentes de détecteurs. Les tests observent le budget dans le thread exécutant réellement le forward : trois profils froids/chauds à quatre threads, alternance de détecteurs à un/deux threads et compétition entre construction et prédiction.

La nouvelle matrice vérifie le budget après chacun des deux warmups et après chaque frame, avec arrêt explicite en cas d'écart. Aucun poids n'est réécrit.

## Source et protocole effectivement exécuté

Le fichier a été retrouvé dans `assets/demo/istockphoto-1165368204-640_adpp_is.mp4` : **768 × 432, 292 frames, 25 FPS, 11,68 s, aucune piste audio**. Empreinte SHA-256 : `e51c9e7e95bed0fe10e3488199d6fcafac6d344d6d0d3a073fcbe4d878ec2975`. Cette campagne ne valide donc pas la conservation audio sur une vidéo sonore.

Machine : Intel Core i5-1135G7, quatre cœurs physiques/huit logiques, environ 15,7 Gio de RAM ; Python 3.11.9, PyTorch 2.9.1+cpu, Ultralytics 8.4.219. La comparaison utilise **quatre threads CPU effectifs**, vérifiés sur **4 380 frames et 30 warmups**, IoU 0,45, N=1, suivi désactivé. Les trois résolutions sont celles des modes livrés : V1 416, V2/V3 640. Pas d'interface effectuant des inférences ni d'autre benchmark neuronal exécuté simultanément par cette intervention. La charge et la fréquence du reste du système ne sont pas entièrement contrôlées.

Les quinze jobs sont complets et leurs empreintes/exports sont validés. Chacune des quinze sorties conserve **292 frames, 25 FPS et 11,68 s**, soit une erreur de durée mesurée de zéro sur cette source CFR. Les chargements et deux warmups par job sont exclus du temps complet, qui inclut le décodage, l'analyse, le rendu, l'encodage et la validation.

## Comparaison automatique sans suivi

| Mode | Confiance | Temps complet (s) | FPS complets | Personnes cumulées | Frames sans personne | EPI orphelins cumulés |
|---|---:|---:|---:|---:|---:|---:|
| V1 / Fast | 0.10 | 27.82 | 10.50 | 618 | 5 | 33 |
| V1 / Fast | 0.15 | 29.71 | 9.83 | 449 | 30 | 32 |
| V1 / Fast | 0.20 | 25.18 | 11.59 | 341 | 55 | 26 |
| V1 / Fast | 0.25 | 20.47 | 14.26 | 248 | 97 | 28 |
| V1 / Fast | 0.35 | 28.21 | 10.35 | 118 | 187 | 28 |
| V2 / Balanced | 0.10 | 289.55 | 1.01 | 510 | 20 | 83 |
| V2 / Balanced | 0.15 | 46.44 | 6.29 | 429 | 30 | 61 |
| V2 / Balanced | 0.20 | 187.64 | 1.56 | 376 | 38 | 51 |
| V2 / Balanced | 0.25 | 56.26 | 5.19 | 341 | 52 | 48 |
| V2 / Balanced | 0.35 | 48.70 | 6.00 | 301 | 65 | 29 |
| V3 / Detailed | 0.10 | 94.80 | 3.08 | 339 | 50 | 100 |
| V3 / Detailed | 0.15 | 109.92 | 2.66 | 268 | 74 | 97 |
| V3 / Detailed | 0.20 | 125.07 | 2.33 | 217 | 95 | 97 |
| V3 / Detailed | 0.25 | 199.10 | 1.47 | 193 | 108 | 91 |
| V3 / Detailed | 0.35 | 258.72 | 1.13 | 158 | 135 | 79 |

Données : [CSV complet](../outputs/video-confidence-2026-12-10-verified/results.csv), [manifeste](../outputs/video-confidence-2026-12-10-verified/manifest.json), [performances PNG](../outputs/video-confidence-2026-12-10-verified/plots/performance.png), [détections cumulées PNG](../outputs/video-confidence-2026-12-10-verified/plots/cumulative_detections.png), [comptages par frame PNG](../outputs/video-confidence-2026-12-10-verified/plots/per_frame_counts.png). Les versions SVG autonomes sont conservées à côté. Les MP4, CSV/JSON détaillés et engagements par job se trouvent dans les sous-dossiers `segments/` et `jobs/`.

Ces nombres décrivent les sorties du logiciel. Une frame sans personne n'est pas automatiquement un faux négatif ; plusieurs boîtes dans une frame ne prouvent pas plusieurs travailleurs. Les EPI orphelins sont des observations cumulées, pas des objets uniques.

### Mesures manuelles fournies, distinctes de cette campagne

| Essai communiqué | Temps communiqué | FPS communiqués | Personnes cumulées communiquées | Cumul reproduit ici |
|---|---:|---:|---:|---:|
| V2, confiance 0,25 | 72,4 s | 4,03 | 341 | 341 |
| V3, confiance 0,25 | 170,5 s | 1,71 | 193 | 193 |
| V2, confiance 0,15 | 87,4 s | 3,34 | 429 | 429 |

Les trois cumuls sont exactement retrouvés. Les conditions d'alimentation, la charge système, l'état du cache et les threads effectifs des essais manuels ne sont pas établis : leurs différences de temps ne prouvent pas un gain causal du correctif.

### Anomalies de temps conservées

- V2 à 0,10 : **201,73 s d'encodage final** dans 289,55 s au total ; maximum réseau 1,09 s. Ce n'est pas une pause de forward.
- V3 à 0,35 : forwards de **124,69 s et 6,86 s**, frames 168 et 169.
- V2 à 0,20 : forwards de **33,21 s et 8,52 s**, frames 224 et 237 ; frame 236 à **82,98 s de pipeline**, dont seulement 0,24 s de détecteur. Le cumul de rendu atteint 84,67 s ; le timer de rendu n'est pas disponible par frame.

Toutes les valeurs restent dans les moyennes, FPS et graphiques bruts. Aucune durée n'est retranchée pour fabriquer une cadence « corrigée ». Les timers imbriqués ne doivent pas être additionnés. Les [anomalies réseau](../outputs/video-confidence-2026-12-10-verified/stability/timing_anomalies.csv), [anomalies d'étapes](../outputs/video-confidence-2026-12-10-verified/stability/stage_timing_anomalies.csv) et [métriques de stabilité](../outputs/video-confidence-2026-12-10-verified/stability/metrics.csv) donnent aussi médianes, P95 et maxima. Le P95 observé n'est pas un intervalle de confiance.

Une seule répétition complète par configuration, avec plusieurs longues pauses et des variations entre passages, ne permet pas de classer statistiquement les seuils par vitesse. La configuration CPU demandée et constatée est la même ; l'état physique du portable n'est pas une variable contrôlée. Aucun ralentissement n'est attribué à la chauffe, la veille ou un autre processus sans preuve.

## Diagnostic image / vidéo et origine des EPI orphelins

Six frames originales (0, 50, 100, 150, 200, 291), trois profils, trois confiances (0,10 / 0,25 / 0,35) et les deux états du suivi ont donné **108 paires image/vidéo, soit 216 appels**. Chaque paire reçoit exactement les mêmes pixels et paramètres. Le diagnostic compare le PNG relu sans perte à la frame OpenCV correspondante, le tenseur présenté au réseau, sa sortie brute, les boîtes post-NMS et les associations.

**Les 108 paires sont strictement identiques.** Les 216 captures constatent FP32, quatre threads et la forme d'entrée du profil. Les empreintes des six originaux et des poids restent stables. Les 54 comparaisons image sans suivi / vidéo avec suivi conservent aussi les mêmes boîtes au seuil utilisateur, malgré le seuil inférieur des candidats ByteTrack. Cela valide ces cas contrôlés, pas toutes les images ou versions futures.

Le chemin OpenCV BGR → RGB, puis l'entrée BGR attendue par Ultralytics et sa conversion interne RGB, est cohérent. Le letterbox carré conserve le rapport d'aspect et les boîtes sont remises dans les coordonnées originales. Aucun filtrage vidéo supplémentaire n'explique les omissions observées. Le NMS est par classe ; au maximum six boîtes sont sorties dans ces captures, loin du plafond 300. Aucun anchor avec score Person au-dessus du seuil n'a perdu ici face à une classe EPI gagnante. Les boîtes aux seuils élevés sont incluses dans celles des seuils faibles sur les 18 cas frame/profil comparés.

Sur les **54 analyses sans suivi** échantillonnées, 15 observations d'EPI orphelins sont expliquées : **10 sans personne au seuil utilisateur et 5 par géométrie incompatible**. Aucune ambiguïté ou concurrence globale n'apparaît dans ces seuls cas. Les mêmes bilans avec suivi ne sont pas comptés une seconde fois.

### Observations visuelles ponctuelles

Les originaux et annotations pleine résolution ont été examinés. Le travailleur central porte visiblement un casque jaune et un gilet orange aux quatre instants présentés dans les contacts. Les exemples ci-dessous sont des constats humains ponctuels, sans taux d'erreur calculé.

| Cas | Observation et cause localisée |
|---|---|
| Balanced, frame 0 | La boîte personne a un score de **0,1493**. À 0,10, casque et gilet lui sont associés ; à 0,25, elle est filtrée et les deux EPI deviennent orphelins. |
| Balanced, frame 100, 0,25 | La vraie personne centrale a un score de **0,1345** et disparaît. Une fausse Person sur la charpente en haut à droite reste à **0,3486**. Le vrai gilet central (**0,4619**) est orphelin : le rejet géométrique évite de l'associer à cette mauvaise boîte distante. |
| Fast, frame 200, 0,25 | Le crochet suspendu à gauche et la charpente à droite sont pris pour des personnes ; le travailleur central n'est pas encadré. À 0,10, sa boîte faible revient avec ces faux positifs. |
| Detailed, frame 200 | Le casque réel est détecté à **0,4220**, mais la seule boîte Person est sur la structure à droite. L'association horizontale est correctement refusée. |
| Balanced, frame 291 | Le compte P=1 aux trois seuils correspond à une boîte sur la charpente, pas au travailleur central. Un compte correct ne garantit pas une localisation correcte. |
| Detailed, frames 0 et 100, 0,25 | Personne et casque sont bien placés, mais le gilet orange visible est manqué. À frame 100, 0,10 récupère le gilet faible et ajoute aussi un faux Person dans le décor. |
| Fast, frame 291 | À 0,25, le travailleur, son casque et son gilet sont détectés, avec un faux Person dans le décor. À 0,35, le faux positif et le véritable casque disparaissent ensemble. |

Le problème est donc reproduit dans les **scores et localisations des modèles, puis le filtrage par confiance**, avec parfois des boîtes erronées qui ne peuvent pas recevoir les bons équipements. Le relâchement global des règles d'association créerait de mauvaises attributions. Ni une conversion de couleurs, ni une reconstruction de personne à partir d'un casque ne constitue une correction justifiée ici. L'omission du détecteur n'est pas résolue au niveau des poids : ceux-ci restent intacts.

Preuves : [table frame par frame](../outputs/confidence-20261210/diagnostic-summary/frame_statistics.csv), [motifs des orphelins](../outputs/confidence-20261210/diagnostic-summary/orphan_equipment.json), contacts [0,10](../outputs/confidence-20261210/diagnostic-summary/contact_c10_tracking_off.png), [0,25](../outputs/confidence-20261210/diagnostic-summary/contact_c25_tracking_off.png), [0,35](../outputs/confidence-20261210/diagnostic-summary/contact_c35_tracking_off.png), [audit du code](VIDEO_PATH_AUDIT.md). Les dossiers `diagnostic-r2-c10`, `diagnostic-r2-c25` et `diagnostic-r2-c35` conservent les PNG, NPZ bruts et JSON complets. Un premier essai de l'adaptateur avait échoué sur un attribut interne déplacé ; le dossier partiel et son log sont conservés, sans être présentés comme un test réussi.

## ByteTrack sur les trois vidéos complètes

Les trois profils ont été repris à 0,25 / IoU 0,45 / N=1 / quatre threads vérifiés, avec une nouvelle session par job et deux warmups exclus. Les sorties conservent 292 frames, 25 FPS et 11,68 s. Le nombre de personnes, d'EPI, les statuts et les associations sont identiques frame par frame aux références sans suivi.

| Mode | Personnes cumulées | Fragments suivis | Événements à vérifier | FPS complets observés | ByteTrack moyen / P95 (ms) | Rendu moyen (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Fast | 248 | 8 | 1 | 13,265 | 0,951 / 1,446 | 4,011 |
| Balanced | 341 | 7 | 3 | 8,877 | 0,894 / 1,376 | 4,882 |
| Detailed | 193 | 6 | 1 | 3,947 | 0,767 / 1,137 | 4,087 |

Les trois UUID de session sont distincts, les 21 identifiants qualifiés et les cinq événements ne se mélangent pas. Les **8/7/6 fragments ne sont pas des personnes uniques réelles** : faux positifs, interruptions et reprises peuvent créer de nouveaux IDs. Les observations Person sans ID sont respectivement 26/16/17. Aucun MOTA, score d'identité ou taux de fragmentation réel n'est calculé sans trajectoires annotées.

Le coût ByteTrack chronométré directement est faible sur ce CPU. Les meilleurs FPS complets Balanced/Detailed de cette seconde campagne ne prouvent pas un gain causé par le suivi : le temps réseau moyen a aussi changé entre passages, de 123,58 à 80,92 ms et de 592,67 à 221,95 ms. Comparer seulement leurs temps complets attribuerait à tort cet écart à ByteTrack.

Les candidats Person de faible confiance aident le suivi ; ils ne deviennent pas automatiquement des propriétaires d'EPI dans la conformité. Une absence ne génère aucune personne certaine. La déduplication opère sur une piste et une raison ; un nouvel ID après rupture peut provoquer un nouvel événement pour le même travailleur réel. Le tracker n'est pas un système de réidentification et son modèle de mouvement avance par mise à jour, sans garantie de continuité lors d'analyses très espacées.

Preuves : [résultats suivi CSV](../outputs/confidence-20261210/tracking-on/results.csv), [comparaison sans/avec suivi](../outputs/confidence-20261210/tracking-on/comparison_to_primary.csv), [synthèse et exports](../outputs/confidence-20261210/tracking-on/summary.json).

## Paramètres recommandés

Ces recommandations sont **opérationnelles et provisoires**, pas un classement de précision sur données annotées. Aucun modèle ne détecte correctement tous les cas inspectés.

| Usage | Configuration de départ | Motif et limite |
|---|---|---|
| Image | **Balanced / V2, 0,25, IoU 0,45** | Mode général conservé ; comparer avec Detailed et inspecter les boîtes si un résultat est douteux. Un score élevé peut rester faux. |
| Vidéo CPU | **Fast / V1, 0,25, IoU 0,45, N=1** | Priorité au délai de traitement, sans saut d'analyse pour les petits clips. Activer ByteTrack pour les IDs et événements ; conserver les limites des fragments. |
| Webcam CPU | **Fast / V1, 0,25, IoU 0,45, file 1+1** | Dernière frame en attente prioritaire, suivi optionnel ; les analyses peuvent être moins rapides que la capture. Balanced/Detailed restent disponibles. |
| Inspection d'un cas manqué | Essai comparatif à **0,15 puis 0,10**, contrôle visuel obligatoire | Récupère certaines faibles boîtes, tout en ajoutant de vrais faux positifs dans le décor. 0,15 ne suffit pas à récupérer la personne de la frame 100 en Balanced. |

Le budget commun reste quatre threads. Aucun seuil n'est présenté comme optimal statistiquement. Monter systématiquement à 0,35 peut supprimer un casque réel ; descendre systématiquement à 0,10 peut multiplier les erreurs. Pour une vidéo longue, N>1 réduit le nombre d'analyses mais peut manquer un changement entre deux analyses : les frames exportées et la vitesse de lecture doivent rester celles de la source.

## Recette navigateur et webcam émulée

Le parcours final **r5 est réussi** : vraie connexion WebRTC locale alimentée par une caméra simulée, Fast avec suivi, arrêt, redémarrage avec nouveaux IDs navigateur/serveur et changement actif Fast → Balanced libérant les anciennes pistes. Les deux diagnostics exportés sont reliés à la même session. La politique de récupération 0,5 s / trois observations et les temps par étape sont présents. Le navigateur vérifie les métadonnées du modèle ; l'observation directe des threads au forward appartient aux tests CPU et aux campagnes instrumentées, pas au JavaScript du navigateur.

La fixture provient de cette vidéo locale, ramenée explicitement à **10 FPS et 640 × 480 avec bandes noires**. Elle est distincte de l'entrée des benchmarks vidéo, conservée à 768 × 432 / 25 FPS. Les flags de caméra simulée et son chemin exact ont été observés dans le processus Chrome isolé ; `Browser.getBrowserCommandLine` était indisponible. Aucun essai de caméra physique n'est revendiqué.

Dernier instantané Fast, fenêtres de mesure distinctes :

| Mesure réellement disponible | Valeur observée | Périmètre |
|---|---:|---|
| Capture navigateur | 10,00 FPS | Statistique `media-source` de la caméra émulée |
| Arrivées backend | 9,62/s | Frames reçues par le callback |
| Analyses terminées | 6,64/s | Analyses effectivement terminées |
| Émissions serveur | 9,62/s | Inclut les répétitions d'images analysées |
| Présentation navigateur | 9,76 FPS | `requestVideoFrameCallback`, inclut les répétitions |
| Dernière latence réception → résultat | 74,28 ms | Backend seulement ; pas une latence capteur → écran |

Ce snapshot compte **149 frames reçues = 96 analysées + 53 remplacées**, zéro échec, 149 émissions dont 52 répétitions ; attente/en cours 0/0, capacité d'attente 1. Les snapshots précédents contrôlent également la borne 1+1. Après Stop, la connexion devient inactive, les pistes sont fermées et les FPS navigateur deviennent indisponibles. Ces quelques secondes ne prouvent pas l'absence de dérive sur vingt minutes.

L'analyse vidéo via l'interface en **Balanced, N=3, suivi actif** a réussi : **292 frames écrites, 98 analysées, 11,68 s exportées**. Le traitement observé prend 16,606 s : **17,584 frames écrites/s** et **5,902 analyses/s**, à ne pas confondre. Les MP4/CSV/JSON sont téléchargés et contrôlés ; la lecture, la recherche temporelle, les langues FR/EN et huit contrôles d'affichage desktop/390 px passent. Changer le mode actif conserve les exports V2 d'origine, identiques octet par octet. Le SHA des bytes du fichier réellement importé dans le navigateur correspond à la source.

Preuves : [recette finale r5](../outputs/confidence-20261210/browser-acceptance-r5/acceptance.json), [flags du processus Chrome](../outputs/confidence-20261210/chrome-process-proof.json), [fixture déclarée](../outputs/confidence-20261210/current-camera.json), [capture webcam](../outputs/confidence-20261210/browser-acceptance-r5/screenshots/webcam-fast-fr.png), [capture vidéo](../outputs/confidence-20261210/browser-acceptance-r5/screenshots/video-balanced-fr.png). Les tentatives précédentes restent conservées : lancement isolé initial sans endpoint CDP, sélecteur de slider du driver, encodage stdout du driver et nom visuel tronqué du fichier. La recette finale vérifie le vrai fichier par nom, taille et SHA ; aucun défaut produit n'a été établi à partir de ces erreurs du driver.

## Étude CPU 1 / 2 / 4 threads

Les six frames fixes sont déjà décodées en RGB. Pour chaque configuration, deux échauffements sont exclus puis douze analyses sont mesurées sur deux parcours inversés. Le temps ci-dessous inclut détecteur, association et rendu, mais exclut décodage, chargement et encodage. Ces microbenchmarks ne mesurent pas un débit webcam.

| Mode / passage | 1 thread : moyenne (ms) | 2 threads : moyenne (ms) | 4 threads : moyenne (ms) |
|---|---:|---:|---:|
| Fast, premier passage | 77,32 | 157,31 | 14 134,44 — pause incluse |
| Fast, répétition séparée | 61,53 | 44,18 | 45,15 |
| Balanced, premier passage | 222,93 | 171,46 | 131,29 |
| Detailed, premier passage | 609,91 | 360,38 | 253,03 |

Le premier Fast à quatre threads contient un forward de **167,55 s**, conservé. Sa médiane d'analyse est 147,71 ms ; remplacer sa moyenne par cette médiane ne serait pas une nouvelle mesure complète. La répétition séparée ne retrouve pas cette pause et place deux/quatre threads proches. Le changement d'ordre et d'état du système limite une conclusion générale ; le budget de production reste **quatre threads**, contrôlé pendant l'exécution.

Les 108 analyses initiales et 36 répétées respectent le budget effectif. Aucun cas n'est différent de la référence quatre threads au-delà des tolérances de comparaison (1e−3 pixel, score 1e−5). Des différences numériques inférieures aux tolérances restent consignées : cela ne signifie pas une égalité bit à bit ni une précision évaluée sur le terrain.

Preuves : [premier passage CSV](../outputs/confidence-20261210/cpu-threads/summary.csv), [répétition Fast CSV](../outputs/confidence-20261210/cpu-threads-fast-repeat/summary.csv), [figure initiale](../outputs/confidence-20261210/cpu-threads/cpu_threads.png), [figure répétée](../outputs/confidence-20261210/cpu-threads-fast-repeat/cpu_threads.png). Les JSON contiennent les mesures individuelles, l'ordre et la provenance.


## Corrections de production

- Le traitement OpenCV reste séquentiel, frame par frame. Une frame sur N ne modifie pas la cadence de sortie : les frames non analysées sont conservées avec leurs propres pixels, sans projection d'anciennes boîtes. Les horodatages source, le nombre de frames et la durée sont contrôlés après export.
- Avec suivi, l'analyse ne dessine plus une annotation intermédiaire immédiatement remplacée par l'annotation portant les IDs. L'appel image conserve son rendu par défaut. Les temps d'association et de rendu sont maintenant distingués.
- Un cache LRU borné à 512 entrées réutilise uniquement la géométrie des libellés. Il ne conserve ni boîtes, ni statut, ni image annotée. Le benchmark A/B compare l'ancien moteur conservé et le nouveau sur les mêmes pixels.
- La webcam conserve une seule frame en attente et une seule analyse en cours. Une nouvelle arrivée remplace la frame en attente. Le callback WebRTC n'attend pas l'inférence ; une ancienne image annotée peut être répétée avec ses propres pixels, puis le flux brut courant reprend si elle est trop âgée. Les buffers des bibliothèques WebRTC et du navigateur ne sont pas bornés par cette seule file applicative.
- ByteTrack reste optionnel. Les identifiants sont isolés par UUID de session ; une trajectoire est un fragment observé, pas une identité réelle. Les détections cumulées et le nombre de fragments de trajectoires sont exportés séparément.
- Les événements sont dédupliqués par trajectoire et raison. Les sessions de production exigent au moins trois observations conformes sur 0,5 seconde pour réarmer une raison déjà signalée. Une observation isolée, une disparition ou une observation de faible confiance ne réarme pas l'alerte. Le statut et les équipements instantanés ne sont pas lissés : aucun casque ou gilet n'est inventé.

Le comportement historique direct de `SessionTracker` est conservé lorsque cette récupération confirmée n'est pas explicitement demandée. Aucun poids, entraînement, classe ou fonctionnalité d'export n'est supprimé.

## Validation logicielle déjà exécutée

La suite Python finale a réussi : **168 tests en 32,16 secondes**, preuve dans [`tests-final-r2.txt`](../outputs/confidence-20261210/tests-final-r2.txt). Elle couvre notamment le budget CPU réel, la file webcam, les arrêts tardifs, les sessions, la récupération des événements, les horodatages vidéo et le rendu différé. Les six tests CPU utilisent les vrais modèles ; les tests de cycle de vie contrôlés ne constituent pas une validation de précision sur caméra physique. L'exécution antérieure de 167 tests reste conservée dans `tests-final.txt`. `pip check` ne trouve aucune dépendance incohérente.

Le benchmark de rendu a réussi **72 comparaisons de pixels strictement identiques**. Sur ses 18 cas chronométrés, la moyenne non pondérée des moyennes par cas passe de 8,753 à 6,394 ms, avec 20 répétitions alternées après échauffement. Cela mesure uniquement le rendu sur des scènes de contrôle et une image de fond réelle, pas un gain garanti du pipeline YOLO. Preuve : [`rendering_benchmark_20261210.json`](rendering_benchmark_20261210.json).

La [vérification finale d'intégrité](video_optimization_verification_20261210.json) est réussie : manifestes, observations individuelles des threads des 18 jobs, 45 empreintes d'exports engagés, source, trois checkpoints, ancien `best.pt` et sauvegarde contrôlés. Le backend correspond au code mesuré. Le serveur est relancé sur `http://localhost:8501` ; les réponses de santé et d'accueil sont HTTP 200. Le navigateur de test isolé a été fermé après la recette ; le serveur reste actif.

## Limites de validation

Le fichier est une courte vidéo de stock avec filigrane, sans annotations de référence. Le contact original montre un travailleur central portant visiblement un casque et un gilet aux douze instants inspectés ; il ne constitue pas une annotation exhaustive des 292 frames. Aucun chiffre de précision, rappel, mAP, MOTA ou personnes uniques réelles n'est calculé à partir de ce clip.

Une augmentation des détections peut ajouter des faux positifs ou des doublons. Un EPI orphelin peut venir d'une personne absente, d'une boîte personne incorrecte, d'une géométrie incompatible, d'une ambiguïté ou d'une concurrence entre équipements. Une absence temporaire de détection reste une demande de vérification humaine, sans non-conformité certaine.

Les longues pauses observées restent dans les mesures brutes. L'utilisateur ne sait pas si le PC est passé en veille ; aucune cause de veille, chauffe ou contention n'est établie. Les essais courts et les variations d'état du portable limitent toute généralisation des débits.

La caméra physique, les croisements de travailleurs, les vraies occultations, le retrait/remise d'EPI, les entrées/sorties et l'essai prolongé de vingt minutes nécessitent encore l'intervention d'un opérateur. Le [protocole manuel](WEBCAM_MANUAL_TESTS.md) conserve ses cases vierges. Un flux caméra émulé valide le transport et le cycle de vie logiciel ; il ne remplace pas ces essais.

## Reproduire les contrôles

Depuis `D:\SafeVision-AI`, arrêter les inférences de l'interface pendant les mesures CPU. Choisir des dossiers de sortie neufs ; les scripts refusent d'écraser une campagne existante. La reprise de la matrice exige un manifeste strictement identique et des exports intacts.

```powershell
.venv\Scripts\python.exe scripts/benchmark_video_confidence.py --video assets/demo/istockphoto-1165368204-640_adpp_is.mp4 --output outputs/ma-nouvelle-campagne --threads 4 --iou .45 --warmup 2
.venv\Scripts\python.exe scripts/analyze_video_stability.py --benchmark outputs/ma-nouvelle-campagne
.venv\Scripts\python.exe scripts/diagnose_video_frames.py --video assets/demo/istockphoto-1165368204-640_adpp_is.mp4 --frames 0 50 100 150 200 291 --modes fast balanced detailed --confidence .25 --iou .45 --tracking both --threads 4 --output outputs/mon-nouveau-diagnostic
.venv\Scripts\python.exe scripts/evaluate_video_tracking.py --video assets/demo/istockphoto-1165368204-640_adpp_is.mp4 --baseline outputs/ma-nouvelle-campagne --output outputs/mon-nouveau-suivi --threads 4
.venv\Scripts\python.exe scripts/benchmark_cpu_threads.py --video assets/demo/istockphoto-1165368204-640_adpp_is.mp4 --output outputs/mes-nouveaux-threads
.venv\Scripts\python.exe -m pytest -q
```

La matrice utilise les cinq confiances 0,10 / 0,15 / 0,20 / 0,25 / 0,35, IoU 0,45, toutes les frames et le suivi désactivé. Les jobs sont exécutés séquentiellement dans un ordre fixé, non croissant en confiance. Les deux inférences d'échauffement par job sont exclues du chronométrage complet. Chargement et échauffement sont décrits séparément ; le temps complet inclut sondage, décodage, analyse, rendu, encodage, validation et publication. Les trois profils gardent leur résolution propre : ce protocole compare les modes livrés, pas les architectures à résolution égale.

## Lire les débits

`processing_fps` est le nombre de frames écrites divisé par le temps mural du traitement complet ; `analyzed_frames_per_second` utilise les frames analysées. Les deux coïncident pour N=1 dans la matrice. Pour N>1, ils diffèrent et doivent être distingués. `network_capacity_fps` est l'inverse du temps réseau moyen ; ce n'est pas le débit vidéo complet. Le fichier exporté conserve sa cadence média de 25 FPS indépendamment de la vitesse du calcul.

Pour la webcam, les arrivées backend, les analyses terminées, les émissions serveur et les présentations observées par `requestVideoFrameCallback` sont des mesures distinctes. Les images répétées peuvent accroître les émissions et présentations sans nouvelle analyse. Le compteur de capture du navigateur est fourni seulement si l'API expose réellement une statistique ; un réglage négocié ne remplace pas ce comptage. L'âge du résultat backend ne mesure pas la latence complète capteur → écran.
