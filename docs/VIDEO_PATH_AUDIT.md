# SafeVision AI — audit des chemins image et vidéo

Audit initial statique du **10 décembre 2026**, complété par une correction validée du budget CPU décrite ci-dessous. Aucun fichier de poids, seuil, prétraitement, règle d'association ou résultat déjà enregistré de la campagne de référence n'a été modifié. Les constats sur le code sont séparés des hypothèses à vérifier sur les prédictions.

## Source et limites de l'observation

Vidéo locale fournie : `assets/demo/istockphoto-1165368204-640_adpp_is.mp4`, 1 122 217 octets. SHA-256 contrôlé :

```text
e51c9e7e95bed0fe10e3488199d6fcafac6d344d6d0d3a073fcbe4d878ec2975
```

La sonde de la campagne de référence indique 768 × 432 pixels, 292 frames, 25 FPS, 11,68 secondes. Ces mesures sont celles de la campagne ; l'audit initial n'a pas relancé le décodeur ou l'inférence pendant ses 15 traitements CPU.

Le contact original `outputs/confidence-20261210/original-contact.png` a été inspecté visuellement : un travailleur central avec casque et gilet orange est clairement visible aux 12 instants affichés. Les structures du chantier et le filigrane occupent l'arrière-plan. Ce contact ne constitue pas une annotation exhaustive de chaque personne, équipement et frame. Aucun rappel, précision, mAP ou taux de fausses alertes n'est calculé sans annotations de référence.

Les droits de redistribution de cette vidéo de stock ne sont pas établis par cet audit. Le script travaille sur le fichier local fourni ; aucune nouvelle source ou image générée ne remplace ses pixels.

## Chemin des pixels

| Étape | Image importée | Frame vidéo analysée |
| --- | --- | --- |
| Lecture | `src/utils.py:39`, `load_image` : JPEG/PNG vérifié, orientation EXIF appliquée, RGB uint8 ; alpha composé sur blanc | `src/video_processor.py:268` : `VideoCapture.read()` OpenCV séquentiel, BGR uint8 |
| Couleurs avant pipeline | RGB conservé à sa résolution complète | `src/video_processor.py:279` : `cvtColor(BGR2RGB)` |
| Appel commun | `src/ui/workspace.py:103` → `analyze_frame` | `src/video_processor.py:281` → le même `analyze_frame` |
| Conversion pour Ultralytics | `src/detector.py:138` : RGB → tableau BGR contigu | La même conversion RGB → BGR, une fois |
| Prétraitement modèle | Letterbox Ultralytics, aspect conservé, entrée carrée du profil, BGR → RGB, BCHW float32 / 255 | Identique pour les mêmes pixels, profil et paramètres |
| Boîtes retournées | XYXY float, remises à l'échelle et limitées à l'image originale par Ultralytics | Même opération ; aucune transformation de coordonnées vidéo supplémentaire |
| Affichage/export | Annotation sur RGB original ; miniature de comparaison ≤ 1600 pixels pour l'affichage uniquement | Annotation sur RGB original, RGB → BGR après l'analyse, encodage MP4 ensuite |

**Aucun échange RGB/BGR erroné ni redimensionnement propre à la vidéo n'est identifié dans le code lu.** Le retour BGR attendu par Ultralytics puis sa conversion interne en RGB sont cohérents. Une frame PNG issue du même décodeur est le contrôle approprié : une capture d'écran, une frame JPEG, une image déjà annotée ou une autre frame ne constituent pas les mêmes pixels.

L'encodage MP4 de sortie est compressé avec pertes. Ses pixels ne doivent donc pas être réintroduits comme contrôle d'entrée pour prouver une divergence image/vidéo. Les PNG de diagnostic sont sans perte supplémentaire par rapport aux pixels déjà décodés du MP4 ; ils ne recréent pas un original caméra non compressé.

### Résolution réellement présentée au réseau

`src/model_registry.py` fixe le checkpoint et la résolution :

| Profil explicite | Checkpoint | Architecture | Entrée BCHW attendue | Contenu utile de cette source 16:9 avant padding |
| --- | --- | --- | --- | --- |
| Fast | `best_v1.pt` | YOLOv8n | 1 × 3 × 416 × 416 | 416 × 234 ; padding vertical total 182 |
| Balanced | `best_v2.pt` | YOLOv8n | 1 × 3 × 640 × 640 | 640 × 360 ; padding vertical total 280 |
| Detailed | `best_v3.pt` | YOLOv8s | 1 × 3 × 640 × 640 | 640 × 360 ; padding vertical total 280 |

Ces tailles utiles sont déduites du letterbox installé, de `rect=False` et de la source 768 × 432. Le script enregistre la forme réelle du tenseur et vérifie sa correspondance au profil. Il ne suffit pas d'agrandir la prévisualisation pour augmenter les détails vus par le réseau.

L'appel historique `PPEDetector()` reste `best.pt` / 416 pour compatibilité. L'application et les CLI de comparaison doivent utiliser un profil **explicite** pour éviter de comparer implicitement ce mode historique à Balanced. L'architecture, les classes et le SHA réel sont déjà validés par le détecteur ; aucun modèle de secours n'est sélectionné.

## Seuils et post-traitement

`src/detector.py:125` est le point commun. Paramètres déclarés : CPU, quatre threads demandés par défaut, `rect=False`, `agnostic_nms=False`, `max_det=300`, `half=False`. Le nombre de threads effectif après initialisation doit être contrôlé séparément, voir ci-dessous. Le NMS est propre à chaque classe ; une boîte casque ne supprime pas directement une boîte personne de la classe Person.

Une différence de configuration existe lorsqu'on active ByteTrack :

| Configuration | Seuil passé au NMS | Détections admises dans le bilan EPI | Candidats du tracker |
| --- | --- | --- | --- |
| Image normale / vidéo sans suivi | Seuil utilisateur | Boîtes retournées par le NMS | Aucun |
| Vidéo avec suivi | `min(0.10, seuil_utilisateur / 2)` | Après le NMS, boîtes dont la confiance est ≥ au seuil utilisateur | Personnes post-NMS, y compris les scores inférieurs au seuil utilisateur |

Exemples du seuil candidat avec suivi : utilisateur 0,10 → 0,05 ; 0,25 → 0,10 ; 0,35 → 0,10. Cette valeur effective est enregistrée par le diagnostic. La campagne initiale de 15 traitements utilise le suivi **désactivé** : la différence de seuil liée à ByteTrack ne doit pas être invoquée pour expliquer ses résultats.

Dans la version Ultralytics installée, le NMS commence par retenir les anchors dont le meilleur score de classe est **strictement supérieur** au seuil. Chaque anchor n'adopte que sa meilleure classe dans ce chemin de détection. Viennent ensuite la suppression par IoU et la limite `max_det`. Le détecteur conserve seulement les boîtes de surface positive ; avec suivi, il applique ensuite son filtre utilisateur `>=`. Les boîtes de faible confiance retenues uniquement pour ByteTrack ne créent pas une nouvelle personne dans le bilan EPI et ne permettent pas d'associer un équipement à une personne absente de ce bilan.

Le `max_det=300` est appliqué dans le NMS installé **après** `nms_boxes`, par une découpe des indices retenus. Abaisser ce plafond ne réduit donc pas le forward ni le calcul NMS de ce chemin. Sur un cas dont les sorties sont déjà inférieures au plafond, il ne réduit pas non plus les boîtes converties ou rendues. Le diagnostic expose le nombre de sorties et `max_det_reached` pour vérifier ce point sur les vrais cas ; atteindre exactement la limite ne prouve pas à lui seul qu'une sortie supplémentaire existait.

Le résumé pré-NMS distingue aussi le nombre d'anchors dont le score Person dépasse le seuil mais dont la meilleure classe est un EPI. Une telle ligne n'est pas proposée comme Person par le NMS mono-label. Elle peut cependant représenter correctement un casque ou un gilet : ce compteur d'anchors ne permet pas, sans examen des positions et des pixels, de conclure qu'une vraie personne a été manquée.

Pour un NMS glouton classique, ajouter des candidats de score inférieur ne devrait pas supprimer une boîte de score supérieur déjà retenue. Ce n'est pas une preuve d'égalité de toutes les sorties : les limites de boîtes, les égalités de score, la frontière stricte du seuil et la détermination numérique doivent être observées. Le diagnostic capture les sorties effectives ; il ne suppose pas leur identité.

Les IDs `D001`, etc. proviennent de l'ordre des lignes post-NMS de chaque appel. Ajouter des lignes de faible confiance peut décaler ces IDs, même si les mêmes boîtes de forte confiance sont présentes. Le diagnostic compare donc aussi classe, score et coordonnées indépendamment de ces IDs locaux. Un ID de piste ByteTrack est une autre information ; il n'est pas une identité vérifiée.

### Point matériel : budget de threads déclaré et effectif

La lecture du code installé a identifié une réinitialisation à contrôler en exécution : `PPEDetector.__init__` appelle `torch.set_num_threads(threads)` avant la première prédiction ; le prédicteur Ultralytics initialise ensuite paresseusement `AutoBackend`, qui appelle `select_device('cpu')`. Dans `.venv/Lib/site-packages/ultralytics/utils/torch_utils.py:364`, ce chemin exécute `torch.set_num_threads(NUM_THREADS)` ; la constante est définie par `min(8, max(1, os.cpu_count() - 1))`. Pour huit CPU logiques, elle vaut sept. Le code initial n'avait pas de garde réappliquant le budget demandé après cette initialisation.

Il s'agit d'un risque concret de provenance des mesures, identifié statiquement ; la valeur réelle du processus de référence n'a pas été mesurée par cet audit pendant son exécution. Les champs historiques `threads: 4` décrivent le budget déclaré et ne suffisent pas à prouver quatre threads effectifs après warmup. Ce point peut changer la latence, et de petites différences numériques restent possibles ; il n'explique pas à lui seul une personne manquée.

Le diagnostic enregistre désormais `actual_torch_intraop_threads` à la frontière du post-traitement, ainsi que `declared_detector_threads`. La campagne initiale a été arrêtée après huit jobs validés ; ses preuves sont conservées et marquées remplacées pour le benchmark final. Le correctif de production a été appliqué **après l'arrêt de son processus** :

- verrou runtime CPU réentrant commun aux constructeurs et prédictions de tous les détecteurs, puis verrou local du prédicteur dans un ordre constant ;
- restauration conditionnelle du budget avant `predict` et callback officiel `on_predict_start`, après le setup paresseux et avant le prétraitement/warmup/forward ;
- métadonnée immuable `thread_budget_enforced: true`, décrivant une politique et non une valeur effective inventée avant mesure ;
- aucune modification du budget par défaut demandé, qui reste quatre threads, ni changement des règles EPI.

`tests/test_cpu_runtime.py` a été exécuté après ce correctif : **6 tests réussis en 12,89 s**, log `outputs/confidence-20261210/cpu-runtime-tests-20261210-r2.log`. Les hooks des vrais réseaux constatent quatre threads dans les forwards froids et chauds des trois profils, même après un réglage externe à un thread. Deux détecteurs Fast réels alternant un et deux threads restaurent leur propre budget. Deux tests synchronisés par Events bloquent un forward et vérifient qu'un autre constructeur ou prédicteur ne peut entrer en concurrence avec ce budget.

La première exécution de ces tests a donné quatre réussites et deux échecs d'assertions : les tests lisaient le budget du thread principal pour conclure sur celui du worker. La correction des tests conserve les invariants de blocage et échantillonne les budgets sur les threads qui exécutent réellement leurs opérations. Sur ce build Windows/OpenMP, une lecture dans un autre thread ne remplace pas cette observation. Les logs initiaux sont conservés.

La nouvelle campagne de référence doit enregistrer et vérifier le budget effectif après chaque warmup et frame ; ses résultats ne doivent pas être fusionnés avec les huit jobs initiaux. Le benchmark dédié 1/2/4 threads décrit ci-après compare les sorties réellement produites à quatre threads.

### Benchmark local 1 / 2 / 4 threads préparé

`scripts/benchmark_cpu_threads.py` utilise les six mêmes frames réelles, mises en cache RGB une seule fois et vérifiées inchangées. Suivi strictement désactivé, confiance 0,25, IoU 0,45, deux analyses de warmup exclues par configuration, deux rounds mesurés : **108 analyses mesurées et 18 warmups exclus**. L'ordre des candidats est Fast [1, 2, 4], Balanced [2, 4, 1], Detailed [4, 1, 2]. Les indices sont parcourus en ordre croissant puis décroissant pour toutes les configurations.

```powershell
.venv\Scripts\python.exe scripts/benchmark_cpu_threads.py --video assets/demo/istockphoto-1165368204-640_adpp_is.mp4 --frames 0 50 100 150 200 291 --modes fast balanced detailed --threads 1 2 4 --rounds 2 --warmup 2 --confidence .25 --iou .45 --output outputs/confidence-20261210/cpu-threads
```

À lancer après les autres campagnes et les tests, sans charge CPU concurrente. Le script est seulement préparé lors de cet audit ; aucun résultat de ce benchmark n'est annoncé avant son exécution.

Les mesures sont le timer réseau Ultralytics, le temps complet du détecteur, et un timer mural autour de `analyze_frame` incluant association, annotation et construction du résultat. Décodage, extraction PNG, chargement, warmup, comparaison, exports et encodage vidéo sont exclus. Les résultats donnent moyenne, médiane et P95 observé avec interpolation linéaire ; ce P95 n'est pas un intervalle de confiance.

Le budget effectif est vérifié et écrit après chaque warmup et analyse. L'OpenCV multithreading désactivé par l'import Ultralytics est enregistré après initialisation et reste constant entre configurations. Aucune callback supplémentaire propre au benchmark ne modifie les mesures : le détecteur applique sa politique de production.

La référence de sorties est la même frame et le même round à quatre threads. Un matching géométrique par classe, indépendant des IDs de lignes NMS, quantifie différences de comptes, coordonnées et scores ; les boîtes non appariables sont exposées. Tolérance coordonnées : 1e−3 pixel ; tolérance score : 1e−5. Une comparaison séparée montre aussi la répétabilité des sorties quatre threads entre rounds. Il ne s'agit jamais d'une mesure d'accuracy.

Artefacts : `benchmark.json` complet (provenance source/code/checkpoints, versions, machine, ordre et limites), `summary.csv`, `measurements.csv`, `prediction_comparisons.csv`, et figure locale autonome `cpu_threads.png` / `cpu_threads.svg`. La figure est générée seulement après toutes les mesures, pour exclure son initialisation des timings. Les dossiers existants sont refusés. Le script ne change aucun réglage de production sur la base d'une recommandation non mesurée.

### Sources installées examinées

Les fichiers locaux constituent les sources primaires du comportement réellement exécuté :

- `.venv/Lib/site-packages/ultralytics/engine/predictor.py` : `preprocess`, `pre_transform`, passage à `postprocess`.
- `.venv/Lib/site-packages/ultralytics/data/augment.py` : `LetterBox.get_params` et `apply_image`.
- `.venv/Lib/site-packages/ultralytics/models/yolo/detect/predict.py` : NMS puis `ops.scale_boxes` dans `construct_result`.
- `.venv/Lib/site-packages/ultralytics/utils/nms.py` : filtre strict de confiance, meilleure classe, NMS par classe, plafonds de sorties.

Le manifeste de chaque diagnostic enregistre les versions installées ; la copie brute permet de vérifier le comportement sans attribuer à tort un réglage implicite à l'application.

## Pourquoi un équipement peut rester non associé

`src/pipeline.py:38` envoie uniquement `inference.detections` à `assess_compliance`. La règle d'association ne détecte pas de personnes et n'utilise pas les candidats de suivi comme propriétaires d'EPI.

`src/compliance.py` applique les règles suivantes, à partir des boîtes originales :

| Condition | Casque | Gilet |
| --- | --- | --- |
| Largeur EPI / largeur personne | ≤ 1,15 | ≤ 1,15 |
| Hauteur EPI / hauteur personne | ≤ 0,50 | ≤ 0,85 |
| Centre horizontal relatif autorisé | [−0,08 ; 1,08] | [−0,05 ; 1,05] |
| Centre vertical relatif autorisé | [−0,18 ; 0,42] | [0,12 ; 0,82] |
| Containment de l'EPI dans la boîte personne légèrement étendue | ≥ 0,60 | ≥ 0,60 |

Après ces filtres, le score combine containment (0,45), position verticale (0,25), distance au centre attendu (0,25) et confiance EPI (0,05). Un score < 0,52 est rejeté. Si deux propriétaires plausibles ont un écart de score < 0,09, l'équipement est volontairement laissé ambigu. L'affectation hongroise maximise ensuite le score global avec au plus un casque et un gilet par personne ; chaque équipement a au plus un propriétaire.

Les origines distinctes d'un équipement orphelin sont donc :

1. **Aucune personne détectée au seuil utilisateur.** L'EPI peut être détecté indépendamment. L'association ne reconstruit pas une personne à partir d'un casque ou d'un gilet.
2. **Personne détectée, géométrie incompatible.** Une boîte personne tronquée, centrée sur une partie du corps, très étroite ou erronée peut rejeter un EPI pourtant voisin dans l'image.
3. **Propriétaires ambigus.** Deux boîtes personne, y compris des doublons issus du modèle, peuvent provoquer le rejet prudent d'un EPI.
4. **Concurrence d'affectation.** Plusieurs EPI de même type peuvent être plausibles pour une même personne ; seul un exemplaire est associé.
5. **EPI sous le seuil utilisateur.** Un candidat brut peut exister mais n'est jamais soumis à cette association de conformité.

Les drapeaux `partial` (proximité ≤ 2 pixels du bord) et `small` (hauteur < 60 pixels) sont informatifs : ils ne suppriment aucune personne et ne changent pas directement le statut. Une personne avec casque + gilet associés reçoit le statut `detected_compliant` ; l'application ne possède pas de classe entraînée « absence d'EPI ».

Une personne manquée **avant** association peut provenir d'un score sous le seuil, d'une autre classe gagnante sur un anchor, d'une suppression NMS par une boîte personne concurrente, d'une limite de sorties ou d'une boîte dégénérée après clipping. Sans les sorties brutes de la frame concernée, il serait prématuré de choisir une de ces causes ou de conclure à un bug de coordonnées.

## Cadence vidéo et compteurs

La page vidéo propose par défaut une frame analysée sur trois (`src/ui/media.py:28`). `process_video` n'analyse que les indices divisibles par N et marque explicitement les autres frames « non analysée ». Toutes les frames source restent dans la vidéo ; les anciennes boîtes ne sont pas appliquées aux nouvelles frames sautées. N = 1 est nécessaire pour examiner le résultat de chaque frame.

La frame est analysée **avant** son encodage de sortie. PyAV inspecte les PTS source ; OpenCV fournit les pixels de l'inférence. Les branches CFR/VFR de l'export conservent les frames et contrôlent les temps. Cet audit ne mesure pas de délai caméra-écran et le script de frames ne valide pas un export vidéo complet.

Les totaux vidéo sont des sommes de détections sur les frames analysées, pas un nombre de personnes réelles distinctes. Sur une scène où une seule personne est effectivement annotée par frame, un cumul supérieur au nombre de frames analysées justifie la recherche de doublons et de faux positifs ; il ne prouve pas un meilleur rappel. Les nombres 341 / 429 rapportés pendant l'investigation restent à relier aux boîtes et frames correspondantes, sans les transformer en mesure de qualité.

## Outil de diagnostic reproductible

`scripts/diagnose_video_frames.py` n'importe ni Torch ni Ultralytics à son chargement. `--extract-only` n'instancie aucun détecteur et vérifie explicitement que Torch n'a pas été importé pendant l'extraction.

Pour chaque indice sélectionné, le script :

1. lit séquentiellement le fichier source via OpenCV, sans seek approximatif ; conserve l'indice zéro-based et les PTS de la sonde source ;
2. convertit la frame en RGB, écrit `original.png` sans redimensionnement, puis la recharge par le vrai `load_image` de l'application ; exige une égalité exacte des pixels ;
3. avec chaque profil explicite, compare l'entrée frame et son PNG aux mêmes seuils/réglages, séparément avec suivi désactivé puis activé ;
4. copie les arguments effectifs, le hash et la forme du tenseur réseau, le tenseur YOLOv8 décodé complet **avant NMS**, les lignes post-NMS dans les coordonnées réseau puis originales, et l'effet du filtre applicatif ;
5. calcule une trace de chaque paire personne–EPI et lit l'affectation réelle ; vérifie que la formule explicative reste égale à `association_score` pour chaque paire ;
6. compare également image normale/suivi désactivé et vidéo/suivi activé en indiquant explicitement leur différence de seuil candidat ;
7. enregistre SHA source, checkpoints et fichiers de code, versions, paramètres et assertions d'intégrité.

L'instrumentation remplace temporairement des méthodes **sur l'instance de prédicteur détenue uniquement par le CLI** et les restaure à la sortie, même en cas d'exception. Elle ne modifie ni les poids ni le calcul NMS et n'effectue pas d'inférence additionnelle pour obtenir les bruts. La copie, les hashes et la compression ajoutent du temps : les timings de cette exécution ne sont pas un benchmark CPU.

Le tenseur pré-NMS contient les XYWH décodés et trois scores de classe dans les coordonnées de l'entrée letterbox, **pas des logits d'entraînement ni des boîtes déjà exprimées dans l'image originale**. Les candidates affichées dans le JSON incluent tous les anchors admissibles au NMS et les 20 meilleurs par classe ; le NPZ conserve tous les anchors. Un anchor non retenu n'est pas automatiquement étiqueté « supprimé par NMS » : la trace distingue l'éligibilité et la rétention sans inventer le détail d'une suppression interne.

### Exécution après la campagne CPU de référence

Les trois commandes suivantes sont à exécuter **séquentiellement**, sans tests lourds, autre benchmark ou modèle actif en parallèle. Les dossiers doivent être nouveaux ; le script refuse d'écraser une preuve existante.

```powershell
.venv\Scripts\python.exe scripts/diagnose_video_frames.py --video assets/demo/istockphoto-1165368204-640_adpp_is.mp4 --frames 0 50 100 150 200 291 --modes fast balanced detailed --confidence .10 --iou .45 --tracking both --threads 4 --output outputs/confidence-20261210/diagnostic-c10
.venv\Scripts\python.exe scripts/diagnose_video_frames.py --video assets/demo/istockphoto-1165368204-640_adpp_is.mp4 --frames 0 50 100 150 200 291 --modes fast balanced detailed --confidence .25 --iou .45 --tracking both --threads 4 --output outputs/confidence-20261210/diagnostic-c25
.venv\Scripts\python.exe scripts/diagnose_video_frames.py --video assets/demo/istockphoto-1165368204-640_adpp_is.mp4 --frames 0 50 100 150 200 291 --modes fast balanced detailed --confidence .35 --iou .45 --tracking both --threads 4 --output outputs/confidence-20261210/diagnostic-c35
```

Chaque commande effectue 6 frames × 3 profils × 2 réglages de suivi × 2 entrées = **72 analyses instrumentées**, plus un warmup par profil. Les trois commandes effectuent donc 216 analyses et neuf warmups. Les paramètres bas niveau sont identiques **à l'intérieur de chaque paire image/frame** ; le comparatif image-off/vidéo-on fait apparaître sa différence réelle. Les IDs de suivi ne sont pas mis à jour : l'outil isole la détection et l'association, pas la continuité temporelle de ByteTrack.

Extraction seule, si nécessaire :

```powershell
.venv\Scripts\python.exe scripts/diagnose_video_frames.py --video assets/demo/istockphoto-1165368204-640_adpp_is.mp4 --frames 0 50 100 150 200 291 --output outputs/confidence-20261210/extracted-png --extract-only
```

Artefacts principaux :

| Fichier | Contenu utile |
| --- | --- |
| `manifest.json` | Identité source/code/checkpoints, versions, paramètres, comparaisons et état d'exécution |
| `frame_XXXXXX/original.png` + `source.json` | Pixels source sans perte additionnelle, hash RGB, indice et timestamp |
| `frame_XXXXXX/<profil>/comparison.json` | Égalité image/frame à configuration identique ; différence image-off/vidéo-on |
| `.../tracking_off|tracking_on/image_png|video_frame/prediction.json` | Arguments effectifs, bruts post-NMS, filtres, association et motifs de rejet |
| `.../pre_nms_candidates.json` | Scores des anchors, meilleure classe, éligibilité et correspondance avec la rétention post-NMS |
| `.../raw_network_output.npz` | Tenseur complet pré-NMS, clé `prediction`, disposition BCN |
| `.../annotated.png` | Lecture visuelle sur les pixels originaux, sans encodage vidéo intermédiaire |

Code de sortie 0 : paires équivalentes et fichiers source/code inchangés ; 1 : différence de paire ou intégrité changée ; une exception conserve un manifeste `failed`. Une différence image-off/vidéo-on ne fait pas échouer une paire de contrôle, puisque son seuil candidat est volontairement différent. Le comparatif exact et la tolérance absolue (par défaut 1e−5) sont tous deux exposés.

### Contacts et synthèse après les diagnostics

`scripts/summarize_video_diagnostics.py` lit uniquement les JSON et PNG déjà produits. Il refuse les diagnostics incomplets, les SHA source/checkpoint incohérents et les originaux PNG changés. Il ne charge jamais Torch, Ultralytics ou un modèle et ne réalise aucune nouvelle inférence.

```powershell
.venv\Scripts\python.exe scripts/summarize_video_diagnostics.py --diagnostics outputs/confidence-20261210/diagnostic-c10 outputs/confidence-20261210/diagnostic-c25 outputs/confidence-20261210/diagnostic-c35 --frames 0 100 200 291 --tracking off --output outputs/confidence-20261210/diagnostic-summary
```

Le résultat attendu est trois contacts PNG, un par seuil : lignes des frames 0/100/200/291, colonnes Original/Fast/Balanced/Detailed. Seules les miniatures de présentation sont redimensionnées. Les PNG d'inférence gardent leurs pixels et leur résolution. `--tracking both` produit également les contacts des candidats avec suivi activé.

`frame_statistics.csv` reprend toutes les six frames de diagnostic, les comptes de boîtes, les limites NMS et les scores/candidats pertinents. `orphan_equipment.json` conserve les motifs réels et toutes les paires d'association des équipements non affectés. `summary.json` et `report.md` relient ces données aux preuves et contrôles image/frame. La lecture humaine des contacts doit ensuite distinguer boîtes correctes, partielles, supplémentaires dans le décor ou dupliquées ; aucun verdict visuel n'est inventé avant que ces sorties existent.

Sur le contact original déjà lu, la scène présente un filigrane de stock, un éclairage contrasté et un travailleur vu surtout de dos. Ces conditions et les détails réduits par letterbox peuvent différer du domaine de validation. Ce sont des limites possibles à vérifier, pas une cause quantitativement démontrée. Les trois checkpoints peuvent aussi avoir des scores différemment calibrés ; appliquer le même seuil ne fournit pas un classement de leur qualité. Toute revendication d'accuracy exige une annotation exhaustive distincte et un protocole de comparaison défini.

## Corrections : décision après preuves

Le correctif du budget CPU ci-dessus répond à un mécanisme identifié et vérifié. Aucune modification des prétraitements de `src/detector.py` / `src/pipeline.py` ou des règles de `src/compliance.py` n'est justifiée comme correction certaine de détection à ce stade.

- Si les mêmes pixels et paramètres donnent les mêmes sorties, un correctif RGB/BGR ou un resize vidéo spécial n'a pas de fondement. L'investigation doit alors porter sur les scores/classes/boîtes du modèle et sur les règles d'association effectivement déclenchées.
- Si un candidat personne est sous le seuil, tester un seuil plus bas peut montrer le compromis sur cette séquence. Cette observation ne suffit pas à choisir un nouveau seuil global : les faux positifs et les doublons doivent aussi être vérifiés.
- Si la personne est bien détectée mais la géométrie rejette son EPI, conserver la paire et les valeurs de la trace comme cas de test avant de proposer une modification localisée. Élargir toutes les zones à l'aveugle peut attribuer l'EPI à un mauvais propriétaire.
- Si des doublons Person sont présents après NMS, comparer leur IoU et leurs scores avant de proposer un réglage NMS. Une seconde suppression arbitraire ou la fusion de classes différentes peut retirer une vraie personne.
- L'optimisation du double rendu d'annotation éventuel avec suivi est une question de coût CPU, distincte de l'exactitude des boîtes. Elle doit être mesurée et validée après la référence immuable.

## Vérifications effectuées pour l'audit initial

- Lecture du code application et du prétraitement/NMS Ultralytics installé ; vérification du SHA vidéo ; inspection visuelle du contact original.
- `python -m py_compile scripts/diagnose_video_frames.py` et aide CLI : réussis, sans modèle chargé.
- `tests/test_video_diagnostic.py` ajouté : intégrité RGB/PNG et indices séquentiels, distinction des motifs d'orphelins, comparaison indépendante des IDs locaux, traces des scores pré-NMS, capture avant scaling et restauration après erreur. **Pas exécuté pendant la campagne CPU**.
- Aucune extraction/inférence diagnostique ou nouvelle mesure d'accuracy n'est annoncée comme réussie dans cet audit initial. Les six tests runtime CPU exécutés après le correctif sont explicitement décrits plus haut ; les diagnostics et benchmarks réels doivent être interprétés depuis leurs propres manifestes, sans les confondre avec cette lecture statique.
