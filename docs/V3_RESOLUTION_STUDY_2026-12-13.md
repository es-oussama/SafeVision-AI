# V3 : influence de la résolution d'inférence

Étude locale du 13 décembre 2026, dans `D:\SafeVision-AI`. Les poids `models/best_v3.pt` sont réutilisés sans entraînement. La configuration de l'application reste inchangée pendant l'étude.

## Question et sources

Le cas principal est `video3-frame-000576.png` : le casque noir du travailleur droit est partiellement occulté par le balai et coupé par le bord supérieur. La résolution peut modifier la réponse du réseau sur les pixels disponibles ; elle ne restaure pas les parties occultées.

Cette image fait déjà partie du [paquet de 30 frames](../outputs/final-validation-20261210/annotation-pack/manifest.json). Il y a donc **30 images uniques et 180 combinaisons**, pas 31 images. Le lot contient dix frames par vidéo : iStock, video2 et video3. Dix-huit frames sont espacées ; douze ont été sélectionnées sur des situations difficiles du passage Balanced antérieur. Ce lot n'est pas un échantillon aléatoire de tous les chantiers.

Les objets et relations dans `annotation-pack/annotations.json` restent explicitement non annotés. Les sommes de sorties et l'inspection visuelle sont séparées : **aucune précision, recall, mAP ni mesure d'identité n'est calculée** sur ce lot.

## Protocole

- Même checkpoint V3, CPU, quatre threads effectifs, batch 1 et FP32.
- Résolutions demandées : **640, 960 et 1280** ; seuils : **0,15 et 0,25** ; IoU NMS : **0,45**.
- Prétraitement de production conservé : RGB source immuable, conversion attendue par le détecteur et letterbox carré (`rect=False`). La forme BCHW réellement reçue par le réseau et le nombre effectif de threads sont contrôlés.
- NMS par classe, `max_det=300`, suivi et augmentation de test désactivés.
- Trois répétitions chronométrées par combinaison : **540 inférences mesurées**. L'ordre des tailles est alterné : 640/960/1280, puis 960/1280/640, puis 1280/640/960.
- Deux échauffements exclus à chaque changement de bloc, soit **18 échauffements**. Chargement des poids, lecture/décodage des PNG et génération des annotations sont exclus des temps réseau.
- Une seule image RGB est chargée à la fois pour limiter la mémoire. Les images annotées sont produites après la phase d'inférence.
- Le serveur Streamlit est arrêté pendant les mesures puis relancé. Les temporaires, caches de calcul et résultats restent sur D:. Une trace de ressources précise son périmètre ; les autres activités de Windows ne sont pas considérées comme contrôlées.

Le [précontrôle](../outputs/v3-resolution-20261213/preflight.json) conserve les empreintes des cinq poids, du code de production et du paquet de sources avant les calculs. Le [script de benchmark](../scripts/benchmark_v3_resolution.py) reste extérieur au détecteur utilisé par l'application. Ses métadonnées expérimentales déclarent la résolution réellement testée au lieu de réutiliser abusivement celle du profil Detailed 640.

## Résultats et inspection

### Mesures sur les 30 images

Campagne valide : [benchmark-r2](../outputs/v3-resolution-20261213/benchmark-r2/summary.json). Les **180 combinaisons et 540 mesures sont terminées**, ainsi que les 18 échauffements exclus. Les 558 passages réels ont été contrôlés : CPU, FP32, quatre threads et tenseurs `1×3×640×640`, `1×3×960×960`, `1×3×1280×1280`. Les prédictions sont identiques entre les trois répétitions de chaque combinaison.

Chaque ligne ci-dessous comprend 30 images et 90 mesures de temps. Les compteurs utilisent seulement le premier passage : les répétitions ne les multiplient pas par trois.

| Entrée carrée | Confiance | Réseau médian (ms) | Détecteur médian (ms) | Person | Hardhat | Safety Vest | Conformes détectés | À vérifier | EPI non associés |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 0,15 | 280,1 | 325,8 | 51 | 43 | 32 | 23 | 28 | 9 |
| 640 | 0,25 | 296,9 | 335,5 | 48 | 42 | 31 | 24 | 24 | 7 |
| 960 | 0,15 | 665,1 | 713,5 | 62 | 43 | 39 | 23 | 39 | 13 |
| 960 | 0,25 | 686,8 | 768,4 | 59 | 42 | 35 | 22 | 37 | 10 |
| 1280 | 0,15 | 1137,8 | 1192,9 | 55 | 41 | 36 | 8 | 47 | 36 |
| 1280 | 0,25 | 1160,0 | 1263,2 | 43 | 41 | 31 | 8 | 35 | 36 |

`Réseau` correspond au temps d'inférence remonté par Ultralytics, avec la sonde de vérification du forward. `Détecteur` inclut conversion RGB/BGR, préparation du tenseur, réseau, NMS et coordonnées remises à l'échelle originale. `Analyse` ajoute l'association géométrique courante, sans rendu. Ces chronomètres sont imbriqués et ne s'additionnent pas. Les CSV donnent aussi moyenne, P95, minimum et maximum. À 0,25, les P95 du détecteur sont respectivement **583,2 / 1034,1 / 1928,8 ms** : la variabilité locale reste visible.

Les totaux Person/EPI et les statuts sont des **sorties cumulées sur des frames corrélées**, avec doublons et faux positifs possibles. Ils ne comptent pas des personnes distinctes. Une hausse de Person à 960 n'établit donc pas une amélioration de précision. Une absence d'EPI donne un statut à vérifier ; elle ne démontre pas qu'un équipement est réellement absent.

![Temps CPU mesurés](../outputs/v3-resolution-20261213/comparison/timing_comparison.png)

![Détections et associations descriptives](../outputs/v3-resolution-20261213/comparison/detection_and_association_counts.png)

### Image principale : video3-frame-000576.png

Les deux seuils donnent exactement les mêmes boîtes et scores à résolution donnée. Les temps ci-dessous sont les médianes des trois passages sur cette image uniquement.

| Taille / confiance | Person | Casques | Gilets | Casque noir droit | Détecteur médian (ms) |
|---|---:|---:|---:|---|---:|
| 640 / 0,15 | 2 | 1 | 2 | Non détecté | 306,6 |
| 640 / 0,25 | 2 | 1 | 2 | Non détecté | 333,4 |
| 960 / 0,15 | 3 | 1 | 1 | Non détecté | 703,8 |
| 960 / 0,25 | 3 | 1 | 1 | Non détecté | 715,7 |
| 1280 / 0,15 | 1 | 1 | 1 | Non détecté | 1206,7 |
| 1280 / 0,25 | 1 | 1 | 1 | Non détecté | 1262,0 |

- **640 :** deux vrais travailleurs, deux gilets et le casque rouge gauche sont localisés et associés. Le travailleur droit reste à vérifier faute de casque détecté.
- **960 :** deux boîtes Person se superposent sur le travailleur gauche ; la troisième correspond au droit. Le gilet droit disparaît. Le gilet gauche devient ambigu entre les deux boîtes Person et reste non associé. Le casque rouge reste détecté. Trois Person ne représentent donc pas trois travailleurs.
- **1280 :** le travailleur droit et son gilet disparaissent. Seuls le torse gauche, son gilet et son casque rouge restent détectés et associés. Le statut vert du seul travailleur restant n'indique pas une meilleure couverture de l'image : un éventuel « 100 % conforme » aurait perdu le travailleur manqué de son dénominateur.

Le casque noir reste un **faux négatif observé visuellement dans les six configurations**. La portion visible est sombre, coupée par le bord haut et partiellement occultée par le balai. Ces conditions sont visibles ; cette expérience ne permet pas d'attribuer causalement l'échec à la couleur seule.

Images à 0,25 : [640](../outputs/v3-resolution-20261213/benchmark-r2/cases/s0640-c025/video3-000576/annotated.png), [960](../outputs/v3-resolution-20261213/benchmark-r2/cases/s0960-c025/video3-000576/annotated.png), [1280](../outputs/v3-resolution-20261213/benchmark-r2/cases/s1280-c025/video3-000576/annotated.png). Les six configurations et les originaux sont accessibles dans la galerie.

### Observations visuelles sur les autres images

Ces observations comparent les originaux, les PNG annotés et les coordonnées/scores des rapports. Elles ne remplacent pas une annotation indépendante exhaustive.

| Source et frame | Observation confirmée visuellement |
|---|---|
| iStock 0 et 44 | 960 retrouve le vrai gilet manqué à 640 et l'associe au travailleur. À 1280, le gilet est conservé en 0 mais de nouveau manqué en 44. |
| iStock 213 et 291 | 960 retrouve le travailleur central avec son casque et son gilet ; 640 et 1280 manquent cette Person. En 213, 960 ajoute aussi une fausse Person sur la charpente droite ; à 0,15 une autre apparaît sur le crochet. En 291, aucun faux Person n'est visible à 960/0,25. |
| iStock 58 | La vraie Person détectée à 640 disparaît à 960 et 1280 ; seul le casque reste détecté. |
| iStock 194 | La Person à 640 et 960 est une fausse détection sur la charpente. Le vrai travailleur reste manqué. À 1280 cette fausse boîte disparaît sans récupérer le vrai travailleur. |
| iStock 233 | 640 retrouve le travailleur et ses deux EPI. 960 ajoute une fausse Person sur la structure droite. 1280 perd le vrai travailleur et le gilet. |
| video3 0 | 960/0,15 retrouve une petite partie visible du casque noir (score 0,1517) et le vrai gilet droit, mais laisse un doublon Person gauche et un casque rouge non associé. À 640, l'un des deux gilets détectés est en réalité un faux positif sur un potelet rouge du fond. |
| video3 91 | Le casque noir est détecté à 640 (0,3118), mais reste non associé en présence d'un doublon Person droit. Il disparaît à 960 et 1280. |
| video3 197 | Le casque noir est détecté aux trois tailles. 640 garde deux personnes et deux gilets associés. 960 ajoute un doublon gauche ; 1280 perd la Person gauche et génère un gilet supplémentaire. |
| video3 346 | Le casque noir est détecté à 640 (0,8280) et 960 (0,4692), mais disparaît à 1280. 960 introduit un doublon Person gauche. |
| video3 461 | 960 récupère la Person droite manquée à 640, mais ajoute aussi une fausse Person sur le pilier/ruban à l'extrême droite. Le casque et le gilet droits restent manqués. |

Sur les dix frames video3 examinées, une boîte correspond au casque sombre droit sur **3 / 3 / 3 / 2 / 1 / 1 images** dans l'ordre 640/0,15, 640/0,25, 960/0,15, 960/0,25, 1280/0,15, 1280/0,25. Ce décompte décrit cette inspection, y compris des occultations variables et des associations parfois incorrectes ; **ce n'est pas un Recall**. Les détails figurent dans la [revue video3](../outputs/v3-resolution-20261213/visual-review-video3/review.md) et son [tableau de casques sombres](../outputs/v3-resolution-20261213/visual-review-video3/dark_helmet_observations.csv).

Pour **video2**, les 60 rapports ont été comparés et 18 PNG ont été vus, couvrant les dix frames, dont les deux seuils à 1280 pour les frames 41/51/62/82. Deux travailleurs et deux casques sont visibles ; un seul gilet fluorescent est porté, à gauche. Les coordonnées mentionnées restent dans les pixels originaux 3840×2160, même lorsque l'outil de visualisation réduit l'aperçu.

| Cas video2 | Observation et association |
|---|---|
| Les dix frames à 640 | Les deux seuils donnent les mêmes détections : 2 Person, 2 casques, 1 gilet, 1 conforme détecté, aucun EPI orphelin. L'attribution est cohérente dans les PNG examinés. Cela ne constitue pas une mesure d'exactitude sur une annotation exhaustive. |
| 41/51/62/82 à 1280/0,15 | Les Person supplémentaires représentent des boîtes partielles ou doublons du travailleur gauche, pas une troisième personne. Les EPI sont parfois répartis entre deux boîtes du même travailleur. À 0,25, retirer une boîte faible peut laisser le casque orphelin plutôt que résoudre l'association. |
| 41 et 62 à 1280 | Les deux boîtes Vest recouvrent le même gilet gauche ; elles ne représentent pas un deuxième gilet sur le travailleur droit. Elles restent non associées. En 41/0,25, la Person gauche disparaît complètement. |
| 82 à 960/0,15 | Fausse Person sur le pneu/engin en bas à gauche, score 0,2432, boîte `[1,4; 1342,9; 948,2; 2158,4]`. Elle disparaît à 0,25. |
| 123 à 960, deux seuils | Trois boîtes Vest couvrent le seul gilet gauche. L'une (D006, 0,5634, `[1470,2; 788,6; 1895,5; 2081,8]`) est attribuée à la Person droite D005, dont la grande boîte commence à x=1669,6. Le travailleur droit porte une tenue bleue sans gilet fluorescent visible. **Le statut « conforme détecté » des deux personnes est donc visuellement erroné.** À 640, un seul conforme est produit. |

L'image [video2 123 à 960/0,25](../outputs/v3-resolution-20261213/benchmark-r2/cases/s0960-c025/video2-000123/annotated.png) et son [rapport](../outputs/v3-resolution-20261213/benchmark-r2/cases/s0960-c025/video2-000123/report.json) montrent cette attribution. Une affectation exclusive empêche qu'une même boîte soit partagée, mais des boîtes distinctes du même gilet peuvent encore conduire à un transfert au mauvais propriétaire. Cette limite de l'association géométrique reste **signalée, sans correction opportuniste dans l'étude de résolution**. La hausse des conformes à 960 ne doit pas être utilisée comme preuve d'amélioration.

Traçabilité complémentaire : [revue iStock](../outputs/v3-resolution-20261213/visual-review/review-istock.md), [revue video2](../outputs/v3-resolution-20261213/visual-review/review-video2.md). Les observations de faux positifs/faux négatifs désignent des exemples localisés, pas des statistiques de précision calculées sur l'ensemble du lot.

## Limites et recommandations

**Aucune taille supérieure n'améliore uniformément la qualité.** Des gains locaux à 960 sont confirmés, notamment iStock 213/291, mais accompagnés de régressions et de faux positifs sur d'autres frames. 1280 coûte davantage et dégrade plusieurs cas, dont la frame principale. Il n'est pas recommandé comme réglage général.

Pour l'analyse d'image V3, **conserver 640 et 0,25 comme point de départ** dans l'état actuel ; 0,15 reste un essai diagnostique qui peut ajouter un vrai EPI ou un faux positif. Cette recommandation concerne le compromis observé sur ce lot, pas une preuve d'optimalité statistique. Le défaut global de l'application reste Balanced V2 ; son profil Detailed V3 reste à 640. Les poids, le code de production et les trois modes sont conservés.

Les gains ponctuels justifient de **proposer une option avancée pour l'image**, sans activer de changement par défaut :

- Libellé : « Résolution d'inférence V3 » ; choix **640 (actuel), 960 (essai détaillé), 1280 (expérimental)**.
- Choix explicite par l'utilisateur, associé au modèle V3 et réinitialisé à 640 lors d'une nouvelle session. Aucun changement automatique selon le nombre de détections.
- Afficher la résolution réellement reçue par le réseau dans le badge et l'export, avec les nouveaux temps et les annotations recalculées. À 960/1280, prévenir simplement du coût CPU mesuré et du fait que des objets peuvent disparaître.
- Conserver des clés de cache distinctes par modèle/résolution et invalider le résultat courant lorsqu'un paramètre change ; ne pas réutiliser un ancien résultat étiqueté avec la nouvelle taille.

**Cette option est proposée, pas ajoutée à l'interface dans cette étude.** Le moteur de benchmark prouve qu'un test externe aux trois tailles est possible sans modifier les profils de production. Un déploiement UI devra vérifier l'isolation des sessions et les exports. Aucun résultat de cette campagne d'images ne valide la vidéo, le suivi ni les FPS de capture/affichage webcam à ces tailles. Ne pas convertir les médianes en promesse de FPS temps réel ; les essais devant une webcam physique restent manuels.

Le lot est petit, corrélé et sélectionné en partie sur des difficultés antérieures. Les images iStock font 768×432 : leur agrandissement n'ajoute pas de détail natif. Les images video2 font 3840×2160 et video3 1920×1080 ; la taille d'entrée désigne le carré de letterbox, pas une image étirée. Les prédictions changent avec l'échelle : les doublons, faux négatifs et associations ambiguës observés expliquent pourquoi un total supérieur ne suffit pas.

L'ordre des tailles est alterné, mais le seuil 0,15 précède toujours 0,25 dans chaque image/bloc. Les différences de temps entre seuils ne démontrent pas un effet causal du seuil sur le forward. Le PC reste une machine Windows utilisée localement, avec peu de RAM libre au départ ; les activités de fond ne sont pas isolées et la cause des fluctuations n'est pas établie. Aucun échantillon lent n'a été supprimé des statistiques.

Pour conclure sur la précision, il reste à annoter indépendamment les objets et leurs associations sur des images représentatives, puis comparer les erreurs par classe et condition d'occultation. Le formulaire [review_template.csv](../outputs/v3-resolution-20261213/comparison/review_template.csv) est volontairement vide : il ne contient pas de fausse vérité terrain ni de mesures de précision fabriquées.

## Livrables et reproduction

- [Galerie des 30 images, chacune avec les six sorties](../outputs/v3-resolution-20261213/comparison/gallery.html) : ouverte initialement sur la frame 576 ; charge six images annotées à la fois et l'original à la demande. Les 180 PNG conservent les dimensions originales.
- [Tableau CSV des six configurations](../outputs/v3-resolution-20261213/comparison/configuration_summary.csv), [résultats par source](../outputs/v3-resolution-20261213/comparison/source_summary.csv), [différences appariées par rapport à 640](../outputs/v3-resolution-20261213/comparison/paired_deltas_vs_640.csv).
- [CSV détaillé des 180 cas](../outputs/v3-resolution-20261213/benchmark-r2/cases.csv), [540 chronométrages bruts](../outputs/v3-resolution-20261213/benchmark-r2/measurements.jsonl), [18 échauffements](../outputs/v3-resolution-20261213/benchmark-r2/warmups.jsonl), [manifest et empreintes](../outputs/v3-resolution-20261213/benchmark-r2/manifest.json).
- Graphiques [temps PNG](../outputs/v3-resolution-20261213/comparison/timing_comparison.png) / [SVG](../outputs/v3-resolution-20261213/comparison/timing_comparison.svg) et [comptages PNG](../outputs/v3-resolution-20261213/comparison/detection_and_association_counts.png) / [SVG](../outputs/v3-resolution-20261213/comparison/detection_and_association_counts.svg).
- [Journal d'exécution](../outputs/v3-resolution-20261213/run-r2/benchmark.log), [trace de ressources](../outputs/v3-resolution-20261213/run-r2/resources/summary.json), [préservation et relance](../outputs/v3-resolution-20261213/restart-and-preservation.json), [contrôle des comparatifs](../outputs/v3-resolution-20261213/comparison-verification.json).
- [Contrôle final sans inférence](../outputs/v3-resolution-20261213/final-verification.json) : 31 fichiers de production et cinq poids inchangés, 30 sources préservées, dimensions des 180 PNG, 558 formes de tenseurs, répétitions, liens et état du serveur.

Dans la trace de ressources, le groupe nommé `server` désigne le processus de benchmark et ses descendants, **pas Streamlit**, arrêté pendant les mesures. Le pourcentage CPU du processus utilise 100 % par cœur logique ; le pourcentage rapporté à la machine est divisé par huit. Le RSS cumulé n'est pas une mémoire physique unique. L'échantillonnage de cinq secondes couvre aussi le rendu PNG ultérieur ; les temps NN se lisent dans les fichiers de mesures.

Les sept tests du runner utilisent la bibliothèque standard, sans Torch ni chargement de poids. Ils contrôlent notamment les métadonnées de résolution, les formes/threads réels, l'ordonnancement, les empreintes et l'instrumentation. Les comparatifs vérifient les 180 cas, les statistiques et tous leurs liens locaux ; les graphiques ont été vus. Le JavaScript de la galerie a été exécuté sur un DOM minimal pour les changements de frame et le chargement limité à six PNG ; cela ne constitue pas une validation visuelle dans tous les navigateurs.

Le premier essai, conservé dans `outputs/v3-resolution-20261213/benchmark/`, a échoué **avant tout forward**, lors de la copie du modèle avec une sonde liée à des objets non copiables. Seule l'instrumentation externe a été corrigée et testée. Ses zéro mesure et zéro échauffement ne sont jamais mélangés avec `benchmark-r2` ; les fichiers historiques sont conservés.

Pour une nouvelle campagne, choisir un dossier de sortie neuf et arrêter les autres inférences. Les sorties existantes sont refusées pour éviter leur écrasement :

```powershell
$env:TEMP = 'D:\SafeVision-AI\.cache\tmp'
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
$env:TORCH_HOME = 'D:\SafeVision-AI\.cache\torch'
$env:MPLCONFIGDIR = 'D:\SafeVision-AI\.cache\matplotlib'
$env:YOLO_CONFIG_DIR = 'D:\SafeVision-AI\.cache\ultralytics'
.\.venv\Scripts\python.exe -X utf8 scripts/benchmark_v3_resolution.py --output outputs/v3-resolution-new --threads 4 --repeats 3
.\.venv\Scripts\python.exe -X utf8 scripts/summarize_v3_resolution.py --study outputs/v3-resolution-new --output outputs/v3-resolution-new-comparison
.\.venv\Scripts\python.exe -X utf8 -m unittest tests.test_v3_resolution_runner -v
```
