# SafeVision AI — protocole de validation sur caméra physique

Le [protocole rapide en sept minutes](WEBCAM_QUICK_TEST_FR.md) est prévu pour la clôture V4. Les essais détaillés ci-dessous permettent d’approfondir les anomalies relevées.

**Statut : NON VALIDÉ ICI.** Ce document décrit des essais à réaliser par une personne devant une vraie caméra. Les cases restent volontairement vierges. Les tests automatisés de frames synthétiques, de file d’attente et de transport émulé ne valident ni la caméra physique, ni la précision sur des personnes réelles.

## Fiche d’exécution

| Information | À renseigner |
|---|---|
| Date, heure et fuseau | |
| Opérateur | |
| Version du projet / copie testée | |
| Windows, CPU, RAM | |
| Navigateur et version | |
| Caméra, pilote, connexion USB/intégrée | |
| Résolution et cadence négociées | |
| Alimentation secteur/batterie, mode énergie | |
| Éclairage, distance, arrière-plan | |
| Nombre de participants consentants | |
| Dossier des preuves et diagnostics | |

Préparer une scène de démonstration universitaire avec un casque et un gilet visibles. Ouvrir `http://localhost:8501`, aller dans la surveillance webcam et autoriser cette caméra. Garder les paramètres identiques entre modes : confiance **0,25**, IoU NMS **0,45**, même cadrage, lumière, mouvements et état du suivi. Consigner toute modification.

- [ ] Vérifier qu’aucun flux n’apparaît avant le démarrage volontaire.
- [ ] Vérifier que l’illustration d’attente est identifiée comme illustration.
- [ ] Vérifier que LIVE ne s’active qu’après réception et analyse de frames réelles.
- [ ] Noter les réglages effectivement négociés par le navigateur : une résolution ou cadence demandée ne garantit pas sa réalisation par la caméra.

## Trois modes, puis essai prolongé

**Fast est la configuration initiale conseillée pour la webcam CPU**, avec confiance 0,25, IoU 0,45 et ByteTrack actif. Les mesures locales donnent 6,94 analyses par seconde pour ce profil. V4 est le choix proposé pour les images et vidéos hors ligne et peut être comparée brièvement devant la caméra. Balanced et Detailed restent disponibles. Une émission vidéo fluide peut répéter une image analysée. Relever séparément les analyses et les présentations réelles.

Pour chaque ligne, arrêter le flux précédent, sélectionner le mode, puis démarrer une nouvelle session pendant au moins deux minutes. Noter le `session_id` dans le diagnostic serveur et relever le checkpoint, le SHA et la taille d’entrée dans le champ `model` du diagnostic navigateur. Vérifier que son `backend_session_id` correspond au `session_id` serveur. Le chargement initial et le warm-up doivent être distingués du fonctionnement stabilisé.

| Essai | Modèle attendu | Entrée réseau | Session / observations | Réalisé |
|---|---|---|---|---|
| Fast | `best_v1.pt`, YOLOv8n | 416 × 416 | | ☐ |
| Balanced | `best_v2.pt`, YOLOv8n | 640 × 640 | | ☐ |
| Detailed | `best_v3.pt`, YOLOv8s | 640 × 640 | | ☐ |

Répéter les scénarios de mouvement et de conformité ci-dessous dans les trois modes. Les performances et erreurs peuvent différer ; ne pas reporter les résultats d’un mode dans les colonnes d’un autre.

## Mouvement, IDs et occlusions

Les IDs `T…` sont des fragments de trajectoire observés dans une session. Ils ne constituent ni une identité, ni une reconnaissance faciale, ni un décompte garanti de personnes uniques. Une occlusion ou une sortie prolongée peut créer un nouvel ID pour la même personne.

| Scénario à exécuter | Vérification / attendu prudent | Réalisé | Observations, mode et preuve |
|---|---|---|---|
| Une personne immobile, puis marche de gauche à droite et retour, 30 s | Observer la continuité des IDs tant que la personne reste suffisamment visible ; relever chaque rupture, faux positif et retard. | ☐ | |
| Deux personnes se croisent dans les deux sens, cinq passages | Rechercher les échanges d’IDs et les équipements attribués à la mauvaise personne. Ne pas déclarer le croisement réussi à partir d’un seul passage. | ☐ | |
| Une personne masque l’autre pendant moins d’une seconde, cinq fois | Mesurer la durée réelle. La récupération du même ID est souhaitée ; consigner les changements au lieu de les masquer. | ☐ | |
| Occlusion ou absence de plus de deux secondes, puis retour | Une expiration et un nouvel ID sont possibles. Vérifier qu’aucune identité certaine ou personne « unique » n’est affirmée après cette rupture. | ☐ | |
| Entrée, sortie complète, attente de plus de deux secondes, retour | Vérifier l’absence de boîtes persistantes sur la scène vide et le comportement de réinitialisation/fragmentation. | ☐ | |
| Personne partiellement hors cadre, puis entière | Les EPI invisibles ne sont pas inventés. Relever les limites des boîtes personne et de l’association. | ☐ | |
| Deux personnes rapprochées et un équipement placé entre elles | Un même équipement ne doit pas être attribué simultanément aux deux. Une association incertaine doit conduire à une vérification humaine. | ☐ | |

Pour les occlusions, consigner aussi le nombre d’analyses réalisées pendant l’intervalle : une seconde peut ne contenir que peu d’analyses en mode Detailed. Les secondes de disparition et le nombre de frames analysées ne sont pas interchangeables.

## Équipements, prudence et événements

Faire ces manipulations dans la scène de démonstration. **« À vérifier » signifie équipement non détecté ou association incertaine ; cela ne prouve jamais une non-conformité.** Une association géométrique ne permet pas de prouver à elle seule qu’un objet est effectivement porté.

| Scénario | Vérification / attendu prudent | Réalisé | Observations et preuves |
|---|---|---|---|
| Une personne avec casque et gilet bien visibles | « Conforme détecté » seulement lorsque les deux équipements sont détectés et correctement associés. Relever séparément les ratés du détecteur et ceux de l’association. | ☐ | |
| Masquer ou retirer brièvement le casque, puis le remettre ; répéter pour le gilet | Les états instantanés peuvent passer à « À vérifier ». Un événement temporel ne doit pas être créé sur une seule observation isolée. | ☐ | |
| Maintenir l’un des équipements non visible pendant plusieurs secondes | Vérifier les observations répétées et la durée de confirmation inscrites dans les paramètres du diagnostic. L’événement doit conserver une formulation prudente. | ☐ | |
| Maintenir cet état pendant 15 s supplémentaires | Vérifier la déduplication : ne pas produire un événement identique à chaque frame pour la même trajectoire et la même situation continue. | ☐ | |
| Rétablir durablement les deux équipements, puis reproduire la situation après le cooldown | Vérifier la récupération, puis la possibilité d’un nouvel événement confirmé après le délai configuré. Consigner les heures, IDs et raisons. | ☐ | |
| Casque au sol, près des pieds, puis à l’écart de toute personne | Le casque au sol ne doit pas compléter artificiellement une conformité. Examiner les équipements non associés. | ☐ | |
| Casque/gilet seuls, sans personne, puis scène vide | Aucun taux de conformité de 100 % ni travailleur inventé. Les objets détectés restent non associés. | ☐ | |
| Personne lointaine, lumière réduite, rotation et dos tourné | Documenter les omissions et incertitudes ; ne pas convertir l’absence de détection en preuve d’absence d’EPI. | ☐ | |

Les événements exigent plusieurs observations et une durée de confirmation ; leurs valeurs exactes figurent dans `tracking.parameters`. Vérifier les valeurs présentes dans la session testée plutôt que supposer des constantes. Les compteurs de détections cumulées, de fragments de trajectoires et d’événements mesurent des objets différents.

Depuis la correction du 10 décembre 2026, les sessions vidéo et webcam demandent une récupération confirmée pendant **au moins 0,5 seconde et trois observations conformes** avant de réarmer les raisons déjà signalées. Une seule frame conforme, une disparition ou un candidat de faible confiance ne suffit pas. Le statut affiché reste celui des détections instantanées ; ce mécanisme ne reconstruit aucun EPI.

- [ ] Après un événement confirmé, alterner brièvement les raisons « casque non détecté » et « gilet non détecté » : une raison déjà signalée ne doit pas réapparaître à chaque alternance.
- [ ] Intercaler une seule observation conforme, puis une disparition : vérifier que cela ne réarme pas l’événement précédent.
- [ ] Rétablir casque et gilet pendant au moins 0,5 seconde et trois analyses réellement conformes, puis reproduire le manque apparent : vérifier qu’un nouvel événement reste possible après confirmation et respect du cooldown.

Dans « Détection actuelle et suivi temporel », consigner séparément le statut de l'image et la phase temporelle : confirmation en attente, EPI actuels confirmés, à vérifier en attente/persistant, retour des EPI en attente ou observation incertaine. La confirmation exige au moins trois observations sur 0,5 s. Les indications `partial`/`small` décrivent le contexte ; `ambiguous` et `low_confidence` décrivent une incertitude.

- [ ] Après un état confirmé, masquer ou retirer réellement le casque : dès la première omission, aucune ancienne association casque ne doit compléter le résultat actuel et la phase positive doit disparaître.
- [ ] Replacer brièvement le casque : le statut actuel peut retrouver ses deux EPI, mais la phase reste « retour en attente » jusqu'à confirmation, sans inventer de continuité.
- [ ] Masquer entièrement une personne : aucune boîte ne doit être reconstruite sur son ancien emplacement. Consigner séparément la récupération ou le changement d'ID.
- [ ] Sous charge, vérifier que les résultats courants expirent à la limite `max_result_age_ms` (1 500 ms par défaut) : KPI en tirets, aucune déclaration de conformité courante et retour au flux brut. Les totaux historiques restent explicitement des mesures de session.

Pour ces trois vérifications, conserver le même `session_track_id` et limiter la disparition sous le `lost_seconds` enregistré. Une disparition prolongée peut créer une nouvelle piste : la déduplication d'une piste ne garantit pas la reconnaissance du même travailleur après cette rupture. Consigner séparément la fragmentation et le réarmement.

## Arrêt, redémarrage et changements de réglages

Pour chaque scénario, vérifier le bouton Stop, l’état du composant, l’indicateur caméra du navigateur et, si disponible, `MediaStreamTrack.readyState`. Le voyant matériel seul ne suffit pas si une autre application utilise la même caméra.

- [ ] Arrêter pendant une analyse lente : aucune fin d’inférence tardive ne doit réactiver LIVE ou repeupler les résultats de la session arrêtée.
- [ ] Attendre au moins cinq secondes après Stop : aucune piste de cette session ne doit rester active. Une inférence PyTorch déjà engagée peut se terminer en arrière-plan sans publication de son résultat.
- [ ] Redémarrer trois fois : obtenir un nouveau `session_id`, des compteurs de session distincts et aucun mélange d’IDs ou d’événements antérieurs.
- [ ] Arrêter, changer Fast → Balanced → Detailed, puis redémarrer : vérifier la fermeture de l’ancienne piste, les nouveaux poids, la résolution et la nouvelle provenance.
- [ ] Arrêter, changer français → anglais → français, puis redémarrer : vérifier la traduction et la fermeture de chaque ancienne piste.
- [ ] Tester également un changement de mode/langue pendant le flux : l’ancienne session doit être fermée ; noter si un nouveau démarrage volontaire est nécessaire et vérifier l’absence de deux captures simultanées.
- [ ] Désactiver puis réactiver ByteTrack entre deux démarrages : sans suivi, aucun compteur de trajectoires observées ne doit être présenté comme mesuré.
- [ ] Quitter la page, puis revenir : vérifier la fermeture de l’ancien flux et l’absence de session ressuscitée.
- [ ] Refuser la permission caméra, puis réautoriser : vérifier le message explicite et l’absence de faux LIVE pendant le refus.

Observations et anomalies de fermeture : ________________________________

## Débits et deux diagnostics à conserver

Exporter pendant que la session tourne, avant de l’arrêter, puis consigner l’heure de chaque export. Conserver **deux JSON distincts** : le diagnostic serveur (`safevision-webcam-session.json`) et le diagnostic navigateur téléchargé depuis la zone de diagnostic. Noter le nom réel de ce second fichier. Vérifier qu’ils concernent la même session ; ne pas fusionner des exports pris avant et après un redémarrage.

| Mesure | Ce qu’elle mesure | Limite à conserver dans le bilan |
|---|---|---|
| Réception serveur — `arrival_fps` | Arrivées des frames au callback backend, sur une fenêtre monotone. | Ce n’est pas la cadence du capteur physique. |
| Débit des analyses — `analysis_fps` | Analyses terminées par seconde, suivi et annotation compris dans leur cadence de fin. | Diffère des émissions vidéo et des frames présentées. |
| Capacité réseau — `inference_capacity_fps` | Réciproque du temps réseau moyen récent mesuré, sans tout le pipeline. | Une capacité théorique d’inférence n’est pas le débit complet réel. |
| Émission serveur — `server_emit_fps` | Retours de frames par le callback. | Inclut les répétitions d’une image annotée ; ne mesure pas l’affichage reçu par le navigateur. |
| Présentation navigateur — diagnostic `requestVideoFrameCallback` si disponible | Frames vidéo présentées observées par cette API dans le navigateur. | Peut compter des images répétées ; ce n’est ni une nouvelle analyse, ni une mesure de la cadence physique. Si l’API est absente, noter « indisponible ». |
| Cadence/résolution de capture déclarées par les API navigateur | Paramètres négociés ou statistiques réellement disponibles, à identifier dans le JSON. | `getSettings().frameRate` décrit un réglage ; ne pas le présenter comme un comptage indépendant de frames du capteur. |
| `latest_latency_ms` et `latest_result_age_ms` | Réception backend → résultat, puis âge depuis la réception de la source analysée. | Excluent la capture antérieure, le réseau amont et l’affichage aval. Les PTS média utilisent une autre horloge. |

- [ ] Vérifier que les champs non mesurables sont absents/indisponibles, sans leur substituer une autre cadence.
- [ ] Examiner `frames_received`, `frames_dropped`, `frames_analyzed`, `frames_failed`, `frames_emitted`, `frames_repeated`, `frames_raw_emitted` et les champs de file.
- [ ] Observer `pending_frames ≤ 1`, `in_flight_frames ≤ 1` et `queue_capacity = 1`, y compris lorsque le CPU ralentit.
- [ ] Sur un instantané cohérent, rapprocher les frames reçues des frames analysées, abandonnées, échouées, en attente et en cours. Noter l’activité en cours au moment de l’export.
- [ ] Vérifier que le remplacement de frames augmente sous charge au lieu d’accumuler une longue file d’inférence.
- [ ] Vérifier qu’une image annotée répétée conserve ses propres pixels et ne projette pas d’anciennes boîtes sur une nouvelle image ; après expiration, vérifier le retour au flux brut courant.
- [ ] Relever `tracking.reference_dimensions`, `current_dimensions` et `resolution_change_count` si WebRTC réduit la résolution encodée sous charge. Les adaptations conservant le rapport largeur/hauteur doivent continuer sans erreur permanente et sans reprendre d'anciens EPI.

Le tracker webcam normalise ses coordonnées internes vers le premier cadre reçu ; les boîtes affichées et les associations restent dans les pixels de chaque image courante. La tolérance de rapport largeur/hauteur est de 1 % pour les arrondis du codec. Un changement de ratio plus important ou de modèle demande un arrêt/redémarrage explicite ; ne pas l'interpréter comme une continuité d'identité prouvée. Les dimensions du `media-source` navigateur peuvent rester à640×480 tandis que l'encodeur envoie moins de pixels : relever les deux si disponibles.

La file applicative est bornée à **une frame en attente et une en traitement**, avec `background=True` et `async_processing=False`. Les buffers du relais, du transport WebRTC, du navigateur et du pilote restent gérés par leurs bibliothèques ; cette borne applicative ne constitue pas une garantie sur tous ces buffers ni une latence totale maximale.

## Essai prolongé de 20 minutes

Effectuer au minimum vingt minutes continues en Balanced avec le suivi actif ; si ce mode est inutilisable sur la machine, consigner les valeurs avant de passer à Fast, puis refaire une session indépendante. Documenter séparément toute répétition prolongée en Fast/Detailed. Éviter d’exécuter simultanément un benchmark ou d’autres calculs lourds. Consigner les changements d’alimentation et de température ; une fréquence CPU réduite par la chauffe peut modifier les débits.

Noter le PID du serveur SafeVision et le périmètre de chaque mesure CPU/RAM. Avec psutil, 100 % CPU correspond à un cœur logique ; sur huit cœurs logiques, diviser par huit pour obtenir le pourcentage de capacité totale. Le RSS d'un processus n'est pas la mémoire exclusive : additionner plusieurs processus peut recompter des pages partagées. Séparer serveur et navigateur ; relever le même périmètre à chaque instant. Si aucune mesure n'est disponible, inscrire « indisponible ».

Dans le Gestionnaire des tâches, onglet **Détails**, afficher les colonnes **PID** et **Ligne de commande**. Relever le processus Python de cette session qui exécute `-m streamlit run app.py` dans `D:\SafeVision-AI` (ou le chemin absolu vers ce même `app.py`). Ne pas utiliser un autre serveur Python ou un ancien PID. `run.ps1` lance au premier plan et ne crée pas de fichier `.cache/streamlit.pid` ; un tel fichier laissé par une recette automatique n'est pas une preuve du serveur courant.

Dans un deuxième terminal PowerShell ouvert dans `D:\SafeVision-AI`, saisir ce PID vérifié. Le sampler fourni peut enregistrer le serveur et ses descendants pendant vingt minutes. Le dossier de sortie doit être neuf :

```powershell
$safevisionManualPid = [int](Read-Host 'PID du serveur SafeVision verifie dans le Gestionnaire des taches')
Get-Process -Id $safevisionManualPid | Format-List Id,ProcessName,Path
.venv\Scripts\python.exe scripts/sample_runtime_resources.py --server-pid $safevisionManualPid --duration 1200 --interval 5 --output outputs/manual-webcam-essai1
```

La vérification du nom et du chemin affichés complète celle de la ligne de commande dans le Gestionnaire des tâches. Pour mesurer un navigateur isolé, ajouter son PID explicite avec `--chrome-pid`. Ne pas attribuer la consommation de toutes les fenêtres personnelles du navigateur à SafeVision. Conserver les `samples.csv`, `samples.jsonl` et `summary.json`, les heures des étapes et les deux diagnostics de session. Effectuer si possible soixante secondes d'observation au repos avant/après dans des dossiers séparés. Les caches des modèles peuvent rester en RAM après Stop ; cela seul ne prouve pas une fuite.

| Temps écoulé | Mode / session | CPU %, RAM processus, température/fréquence si disponibles | Analyses/s, réseau ms/capacité, émissions/s, présentation navigateur | Latence/âge, reçues/remplacées/analysées, attente/en cours | Deux JSON / anomalies |
|---|---|---|---|---|---|
| Après warm-up | | | | | |
| 1 min | | | | | |
| 5 min | | | | | |
| 10 min | | | | | |
| 15 min | | | | | |
| 20 min | | | | | |

- [ ] Refaire une marche, un croisement et une occlusion vers la vingtième minute.
- [ ] Rechercher une dérive durable de la latence, une croissance mémoire continue ou un blocage ; noter les valeurs et intervalles plutôt qu’une impression de fluidité.
- [ ] Vérifier que la file applicative reste bornée et que les abandons sont explicites sous saturation.
- [ ] Arrêter à la fin, vérifier les pistes fermées, puis redémarrer une session neuve.

## Compte rendu à compléter

Date et machine : ________________________________

Modes et scénarios réellement exécutés : ________________________________

Chemins des diagnostics serveur/navigateur, captures et vidéos autorisées : ________________________________

Anomalies reproduites, paramètres et étapes exactes : ________________________________

Limites ou scénarios non testés : ________________________________

Décision motivée de l’opérateur et signature : ________________________________

Ne cocher un scénario qu’après exécution et examen des preuves. Un test manuel fonctionnel n’établit pas une précision statistique sur un dataset représentatif. Consulter également les bilans automatisés et leurs limites dans [FINAL_DELIVERY.md](FINAL_DELIVERY.md), [VALIDATION.md](VALIDATION.md) et les rapports de streaming livrés avec la version testée ; leurs chiffres ne doivent pas être recopiés comme résultats de cette intervention physique.
