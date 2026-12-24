# SafeVision AI — bilan de livraison universitaire

Le bilan actuel de clôture V4 est [FINAL_AUDIT_CONCLUSION.md](FINAL_AUDIT_CONCLUSION.md). Le document ci-dessous conserve la livraison historique du 4 décembre 2026 et ses résultats datés.

Date de livraison : **4 décembre 2026**. Projet existant : `D:\SafeVision-AI`.

L'application a été finalisée dans son architecture Streamlit existante, avec trois modèles PPE locaux, un mode Balanced par défaut, une page de performances alimentée par les résultats expérimentaux authentiques et une traçabilité du modèle producteur dans les analyses et rapports. Aucun nouvel entraînement, téléchargement de poids, publication de service ou ajout de clé API n'a été effectué.

La suite complète termine avec **95 tests réussis en 82,61 secondes**. Les **56 tests antérieurs ont été conservés sans modification** et 39 cas supplémentaires couvrent les nouveaux modèles, leurs données, l'interface et le cycle d'arrêt de la webcam. Les performances locales sont mesurées séparément des références Colab.

## Modèles livrés et importation vérifiée

L'archive fournie `SafeVision_Final.zip`, de **34 562 662 octets**, a été contrôlée puis intégrée. Le SHA-256 de l'archive est :

```text
3db11fdefbdfb0c7361121f7e7ce4e13e4e1b08a6d0283c3f32874d23f2dcd9a
```

Le script vérifie les chemins du ZIP, les doublons, les types de fichiers, la destination dans le projet et l'intégrité CRC avant extraction. Il refuse d'écraser un fichier existant de contenu différent. Les **29 fichiers importés** — trois checkpoints et 26 artefacts expérimentaux — sont identiques aux contenus de l'archive, avec CRC32, taille et SHA-256 enregistrés dans le [manifeste d'importation](final_import_manifest.json).

| Mode | Checkpoint | Architecture vérifiée | Entrée réseau | Taille exacte |
|---|---|---|---:|---:|
| Fast | [best_v1.pt](../models/best_v1.pt) | YOLOv8n | 416 × 416 | 6 476 714 octets |
| **Balanced — défaut** | [best_v2.pt](../models/best_v2.pt) | YOLOv8n | 640 × 640 | 6 507 626 octets |
| Detailed | [best_v3.pt](../models/best_v3.pt) | YOLOv8s | 640 × 640 | 22 521 258 octets |

Les architectures sont contrôlées à partir des modules chargés, des classes et des formes des tenseurs, et non d'un simple nom de fichier. Les classes attendues sont `0: Hardhat`, `1: Person`, `2: Safety Vest`. Le chargement d'un modèle absent ou incompatible échoue explicitement, sans modèle générique de remplacement.

L'ancien [best.pt](../models/best.pt) est conservé. Sa [sauvegarde avant importation](../models/backups/best-before-final-import.pt) est identique, et le V1 importé possède également la même empreinte :

```text
V1 / ancien best.pt / sauvegarde :
97983e18cfd032c94887b5ffe7886434229b09cfccc965e9a363c3441ade735c

V2 :
a2be9dc1802016ba356589570fac89963a0cec60dcbc003f1160f878b6c540bc

V3 :
cf6568100464b3ce7a212e6b3c1446805f65ed451b3083b2c920f82baa5146aa
```

Les CSV et figures d'origine restent dans [models/experiments/final/results](../models/experiments/final/results/). Les artefacts dérivés sont séparés dans `derived/`. Aucune courbe d'apprentissage ni matrice de confusion artificielle n'a été créée.

## Fonctionnement intégré

Le sélecteur Fast / Balanced / Detailed charge réellement les poids et la résolution correspondants. Le cache Streamlit est limité à trois modèles, chargés et chauffés à la demande. Chaque prédicteur est protégé par un verrou ; les traitements utilisent quatre threads CPU par défaut, en FP32.

Balanced est le défaut de l'application et des CLI d'analyse/vérification. L'appel Python historique `PPEDetector()` conserve `best.pt` et 416 px ; cette compatibilité évite de modifier silencieusement les anciens usages et tests. Le script historique `benchmark.py` garde lui aussi son mode `legacy` par défaut ; la comparaison finale emploie `benchmark_models.py`.

La confiance initiale reste **0,25** et l'IoU NMS **0,45**. Le modèle actif, son checkpoint et sa résolution sont affichés. Le changement de thème, langue, mode ou options de dessin ne lance pas automatiquement une nouvelle analyse d'image. Les résultats précédents restent identifiés par leur modèle producteur, et un avertissement indique qu'il faut relancer l'analyse pour appliquer le nouveau mode.

Chaque analyse conserve un instantané de provenance indépendant : poids, empreinte SHA-256, architecture, résolution, version et paramètres pertinents. Les exports JSON/PDF d'une ancienne analyse ne sont donc pas réétiquetés avec le modèle actuellement sélectionné. Le traitement vidéo conserve lui aussi une copie des paramètres effectivement utilisés.

L'identité visuelle V3, les six espaces, les thèmes clair/sombre, les interfaces française/anglaise, les exports et l'historique existants sont conservés. Le parcours image comprend comparaison, annotations, scores, zoom et quatre exports. Le parcours vidéo conserve le lecteur, la progression réelle, l'échantillonnage et les exports MP4/CSV/JSON. La surveillance conserve le transport WebRTC local sans serveur STUN/TURN externe.

Une course entre l'arrêt d'une piste webcam et une inférence encore en cours a été corrigée : `on_ended()` termine le processeur, et un résultat ou une erreur arrivé après cet arrêt ne réactive pas les statistiques. Deux tests de concurrence déterministes couvrent ces deux issues. Cette correction logicielle ne remplace pas un contrôle avec une caméra physique.

## Résultats expérimentaux et provenance

### Validation des trois expériences

Source : [comparaison_V1_V2_V3.csv](../models/experiments/final/results/comparaison_V1_V2_V3.csv), sur les mêmes **114 images de validation et 286 instances**.

| Métrique | V1 | V2 | V3 |
|---|---:|---:|---:|
| Precision | 95,35 % | 89,66 % | 87,87 % |
| Recall | 70,84 % | 78,00 % | 76,64 % |
| mAP50 | 79,92 % | 83,85 % | 84,15 % |
| mAP50-95 | 47,88 % | 48,97 % | 53,72 % |
| Inférence CPU **Colab** | 96,53 ms | 152,36 ms | 396,94 ms |
| FPS d'inférence **Colab** | 10,36 | 6,56 | 2,52 |
| Taille décimale | 6,48 Mo | 6,51 Mo | 22,52 Mo |

Les arrondis correspondent au tableau communiqué ; le [contrôle de cohérence](final_experimental_consistency.json) conserve les valeurs originales. L'ancien `comparaison_V1_V2.csv` contient d'autres mesures CPU, 85,46 et 154,53 ms, issues d'un autre passage. Ces données sont préservées sans les mélanger avec le tableau des trois modèles. Les tailles utilisent 1 Mo = 1 000 000 octets.

V2 améliore le recall de **7,16 points** par rapport à V1, tout en gardant la taille compacte de YOLOv8n. V3 atteint la meilleure mAP50-95, mais ses poids sont plus volumineux et son inférence est plus lente dans les mesures fournies. Balanced privilégie ainsi le rappel et un coût CPU inférieur à Detailed ; ce choix ne garantit pas le meilleur résultat sur chaque scène.

### Test final V2

Source globale : [resultats_finaux_test_V2.csv](../models/experiments/final/results/resultats_finaux_test_V2.csv), **82 images de test et 345 instances**.

| Precision | Recall | mAP50 | mAP50-95 | Inférence CPU Colab |
|---:|---:|---:|---:|---:|
| 91,86 % | 77,83 % | 86,32 % | 51,82 % | 164,93 ms |

| Classe | Precision | Recall | AP50 |
|---|---:|---:|---:|
| Hardhat | 96,8 % | 81,8 % | 89,8 % |
| Person | 86,9 % | 73,0 % | 84,3 % |
| Safety Vest | 91,9 % | 78,7 % | 84,8 % |

Les scores finaux par classe et les comptages des jeux proviennent de la demande utilisateur, identifiée et hachée dans [supplied_context.json](../models/experiments/final/supplied_context.json). Le CSV de comparaison par classe de l'archive correspond à la **validation**, pas au test final. Aucune AP50-95 de test par classe ni métrique de test V1/V3 n'a été inventée.

Ces évaluations portent sur la détection d'objets. Elles n'évaluent pas directement la justesse des associations entre personnes et EPI. Le dataset annoté complet n'a pas été fourni pour une nouvelle mesure locale d'accuracy.

### Courbes, apprentissage et page de performances

La page comprend quatre onglets distincts : **Validation**, **Test final V2**, **Apprentissage** et **CPU local**. Elle fournit huit graphiques Plotly interactifs dans la configuration initiale, les tableaux des trois modèles, la comparaison par classe, les courbes/matrices authentiques et les paramètres expérimentaux.

Chaque historique V1/V2/V3 contient **50 epochs**. Les configurations originales indiquent AdamW, LR initial 0,001, batch 16, seed 42, patience 10, `pretrained: true`, `freeze: null` et une entrée 416 ou 640 selon le modèle. Le champ `device: "0"` n'identifie pas à lui seul le type de GPU. Les modèles initiaux déclarés sont `yolov8n.pt` pour V1/V2 et `yolov8s.pt` pour V3. Les cartes de caractéristiques CNN, le transfer learning et le fine-tuning sont expliqués sans prétendre relancer ces phases dans l'application.

Les courbes par epoch sont distinctes des évaluations finales. Les PNG originaux, matrices et lots annotés restent consultables. La figure manquante [comparaison_performances.png](../models/experiments/final/derived/comparaison_performances.png) a été reconstruite avec Matplotlib depuis le CSV réel par [plot_model_comparison.py](../scripts/plot_model_comparison.py), sans génération d'image par IA.

Un AppTest isolé a contrôlé la page en français et en anglais : quatre onglets, quatre KPI de test V2 exacts, huit graphiques et aucune exception. Les SHA-256, architectures, résolutions et threads du benchmark local ont aussi été vérifiés. Voir [performance-app-test.json](../outputs/final/performance-app-test.json).

## Analyse de conformité PPE

L'association géométrique existante a été auditée et conservée. Elle impose un seul propriétaire par équipement, au plus un casque et un gilet par personne, et conserve les équipements non associés. Les cas de propriétaires proches peuvent être laissés ambigus plutôt que forcés. Les personnes partiellement visibles et les petits travailleurs sont signalés.

« Conforme détecté » requiert un casque et un gilet associés. Lorsqu'un équipement manque dans les détections ou ne peut pas être attribué, le résultat appelle une vérification humaine. Sans personne détectée, aucun taux de conformité de 100 % n'est produit : la valeur est absente ou `null` selon le support. Les classes sont positives ; aucune absence de détection ne constitue une preuve certaine de non-conformité.

Les tests couvrent l'exclusivité, l'ambiguïté, les objets orphelins, les positions peu plausibles, la visibilité partielle et les images sans personne. Ces tests contrôlent des règles et des exemples ; ils ne mesurent pas leur précision générale dans une foule ou sur un chantier réel.

## Tests et vérifications exécutés

| Contrôle | Résultat et preuve |
|---|---|
| Suite complète finale | **95 réussis, 0 échec, 82,61 s** — [tests-final.txt](../outputs/final/tests-final.txt) |
| Tests antérieurs | 56 conservés ; les neuf fichiers de tests/support de référence sont inchangés par comparaison SHA-256 avec [baseline-hashes.json](../outputs/final/baseline-hashes.json) |
| Nouveaux cas | 39 cas supplémentaires dans cinq nouveaux fichiers |
| Dépendances | `pip check` réussi |
| Importation | CRC et SHA-256 des 29 fichiers ; sauvegarde de `best.pt` vérifiée |
| Trois modèles réels | Chargement, architecture, classes, poids et dimensions du tenseur d'inférence vérifiés |
| Modes et interface | Balanced par défaut, cache réutilisé, paramètres initiaux, changements FR/EN et conservation du modèle producteur vérifiés |
| Exports | PNG/CSV/JSON/PDF image et MP4/CSV/JSON vidéo contrôlés avec les trois modèles |
| Arrêt webcam | Concurrence arrêt/inférence testée sans caméra : résultat ou erreur tardif ignoré |

Les nouveaux fichiers de tests sont [test_model_modes.py](../tests/test_model_modes.py), [test_experimental_results.py](../tests/test_experimental_results.py), [test_home_modes.py](../tests/test_home_modes.py), [test_final_ui.py](../tests/test_final_ui.py) et [test_webcam_lifecycle.py](../tests/test_webcam_lifecycle.py). Ils s'ajoutent aux tests existants, sans supprimer ni assouplir ceux-ci.

La vérification a également corrigé un import de `yaml` absent de l'environnement : la lecture des configurations utilise le parseur YAML natif de l'Ultralytics installé, sans nouvelle dépendance. La suite complète ci-dessus a été relancée après cette correction.

### Vérifications dans un vrai navigateur

Chrome a ouvert le serveur Streamlit local, avec **24 états de page** : six pages × deux langues × deux thèmes, à une largeur de 1 440 px. Les contrôles n'ont relevé aucune exception ni débordement horizontal de document. Ce nombre correspond à des états d'interface ; il ne doit pas être interprété comme 24 scénarios indépendants d'accuracy.

Une image a été analysée et ses quatre exports téléchargés dans chacun des trois modes. Le JSON identifie les poids et la résolution réellement utilisés. Sur `monitoring.png`, illustration générée utilisée comme contrôle fonctionnel, Fast a produit deux personnes, un casque et un gilet ; Balanced et Detailed, deux personnes, deux casques et deux gilets. Ce cas illustre l'effet d'un changement de mode ; il ne remplace pas un jeu de vérité terrain.

La vidéo technique de **1,2 seconde** a été traitée dans les trois modes : **12 frames écrites, quatre analysées**, avec MP4/CSV/JSON téléchargés pour chaque modèle. Le zoom à 300 % au clavier et le comparateur ont été contrôlés. Voir [browser-acceptance.json](../outputs/final/browser-acceptance.json).

Les contrôles complémentaires sont terminés : les quatre onglets de performances ont été ouverts et capturés ; les six pages à **390 × 844 px**, en français et thème clair, ne présentent plus de débordement horizontal. Le libellé du modèle actif a été adapté au mobile et les libellés radio conservent leur contraste en thème sombre.

Le lecteur vidéo joue réellement le MP4 et un clic sur la chronologie rejoint le temps demandé après chacune des trois réanalyses. Le défaut de liaison à un graphique recréé a été corrigé ; un observateur unique rattache l'action au graphique courant. Les trois JSON vidéo téléchargés contiennent aussi les paramètres réels `confidence=0.25`, `nms_iou=0.45`, `every_n=3`.

Un navigateur Chrome utilise une **source caméra Y4M émulée**, dérivée d'une illustration générée : le transport WebRTC et les inférences des trois modèles sont réels, le périphérique physique ne l'est pas. Des frames analysées et un débit positif ont été observés dans chaque mode. Arrêter le flux, changer de mode pendant la diffusion et quitter la page libèrent les pistes de capture. Preuve : [webrtc-acceptance.json](../outputs/final/webrtc-acceptance.json).

Le premier essai émulé, mené pendant la suite de tests, s'est déconnecté avant l'affichage LIVE. Une trace ultérieure a confirmé ICE connecté et LIVE actif ; les cycles séquentiels des trois modes ont ensuite réussi sans modification supplémentaire du moteur. La cause initiale n'est pas établie : une connexion WebRTC sous charge et les sessions prolongées restent des limites à contrôler en démonstration.

## Benchmark CPU local des trois modèles

Source : [final_benchmark.json](final_benchmark.json), mesuré le 3 décembre 2026 sur **Intel Core i5-1135G7**, quatre cœurs physiques/huit logiques, **15,7 Gio de RAM**, Windows, Python 3.11.9 et PyTorch 2.9.1+cpu. Les trois modèles utilisent **quatre threads**, une confiance de 0,25 et une IoU NMS de 0,45.

Le protocole emploie les mêmes pixels décodés de `bus.jpg`, `inspection.png` et `monitoring.png`. Les deux dernières sont des illustrations générées, identifiées comme telles. Chaque modèle est chauffé quatre fois par image ; le premier passage et le chargement sont exclus. Trois rounds de cinq exécutions par image donnent **45 analyses mesurées par modèle**. L'ordre des modèles tourne entre les rounds pour limiter un biais systématique d'ordre. Les empreintes des fichiers, pixels et modèles sont conservées.

| Mode | Réseau moyen | Détecteur moyen | Analyse moyenne | P95 analyse | Débit analyse |
|---|---:|---:|---:|---:|---:|
| Fast | 90,61 ms | 118,08 ms | 145,11 ms | 268,02 ms | 6,89 FPS |
| Balanced | 128,83 ms | 158,93 ms | 188,01 ms | 231,30 ms | 5,32 FPS |
| Detailed | 337,48 ms | 376,64 ms | 410,74 ms | 482,74 ms | 2,43 FPS |

Le **réseau** correspond au passage avant chronométré par Ultralytics. Le **détecteur complet** inclut le prétraitement, le réseau, la NMS et la conversion des sorties. L'**analyse** ajoute l'association PPE et l'annotation. Le décodage du fichier, l'affichage Streamlit, les exports et l'encodage vidéo sont exclus de ces latences. Les FPS indiquent l'inverse du temps moyen d'analyse ; ils ne garantissent pas les FPS d'un flux webcam ou d'un MP4 complet.

Le P95 de Fast est ici supérieur à celui de Balanced malgré une moyenne plus faible. Les distributions mesurées sont conservées, sans les lisser pour imposer un classement. Les scènes, la température, l'ordonnancement et les autres processus influencent les temps. Les mesures Colab emploient un autre matériel/protocole et restent affichées séparément ; aucun gain relatif local/Colab n'est revendiqué.

Pour reproduire le protocole avec un nouveau fichier de sortie :

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_models.py --threads 4 --warmup 4 --rounds 3 --runs 5 --output outputs\benchmark-reproduction.json
```

## Fichiers intégrés ou modifiés

| Ensemble | Fichiers et rôle |
|---|---|
| Profils et inférence | [model_registry.py](../src/model_registry.py), [detector.py](../src/detector.py) : profils immuables, chargement réel, validation d'architecture et résolution |
| Traçabilité | [pipeline.py](../src/pipeline.py), [reporting.py](../src/reporting.py), [video_processor.py](../src/video_processor.py) : provenance du modèle producteur et paramètres du traitement |
| Webcam | [webcam.py](../src/webcam.py) : arrêt définitif et protection contre les résultats/erreurs tardifs |
| Données expérimentales | [model_performance.py](../src/model_performance.py) : lecture CSV, tables validation/test et historiques réels |
| Application | [app.py](../app.py) : sélecteur, mode par défaut et cache de trois modèles |
| Présentation | [components.py](../src/ui/components.py), [home.py](../src/ui/home.py), [workspace.py](../src/ui/workspace.py), [media.py](../src/ui/media.py), [pages.py](../src/ui/pages.py), [state.py](../src/ui/state.py) : modèle actif, avertissements et conservation des résultats |
| Performances | [education.py](../src/ui/education.py) : quatre onglets, tableaux, graphiques et contrôles de provenance du benchmark |
| Style responsive | [v3.css](../assets/v3.css) : étiquette du modèle sur mobile et contraste des boutons radio |
| Traductions | [fr.json](../src/locales/fr.json), [en.json](../src/locales/en.json) : modes et textes actualisés |
| Import et figure | [import_final_archive.py](../scripts/import_final_archive.py), [plot_model_comparison.py](../scripts/plot_model_comparison.py) |
| CLI et mesures | [analyze_image.py](../scripts/analyze_image.py), [verify_model.py](../scripts/verify_model.py), [benchmark.py](../scripts/benchmark.py), [benchmark_models.py](../scripts/benchmark_models.py) |
| Tests ajoutés | Les cinq fichiers indiqués dans la section tests ; les neuf fichiers antérieurs sont inchangés |
| Documentation | [README.md](../README.md), [NOTICE.md](../NOTICE.md), ce bilan, manifestes et benchmark final |
| Protection du partage | [.gitignore](../.gitignore) : exclusion récursive des poids, y compris leur sauvegarde |
| Artefacts | Trois poids, sauvegarde de l'ancien poids, 26 résultats originaux, contexte utilisateur explicite, figure comparative dérivée et preuves locales dans `outputs/final/` |

Les scripts d'acceptation, journaux, téléchargements et captures dans `outputs/final/` sont des preuves locales. Les fichiers d'environnement, clés et secrets ne sont pas publiés. Les licences et attributions du dataset, d'Ultralytics, d'Inter, de Lucide et des illustrations restent documentées dans [NOTICE.md](../NOTICE.md). L'intégration de nouveaux poids ne constitue pas une autorisation supplémentaire de les redistribuer.

## Démarrage et captures

Adresse locale : **http://localhost:8501**. Si le serveur a été arrêté :

```powershell
cd D:\SafeVision-AI
powershell -ExecutionPolicy Bypass -File run.ps1
```

Le serveur doit rester en cours d'exécution pendant l'utilisation. Une page « localhost refused to connect » indique que le service n'écoute pas sur ce port ; relancer la commande permet de rétablir l'accès.

Contrôle final : serveur Streamlit conservé en fonctionnement, processus vérifié **15908**. Les pages `/` et `/_stcore/health` répondent **HTTP 200** sur `localhost:8501` et `127.0.0.1:8501`. Le navigateur isolé de test est fermé et aucune piste caméra de test ne reste active. Preuves : [final_verification.json](final_verification.json).

Captures déjà disponibles : [accueil Balanced](../outputs/final/screenshots/home-balanced-fr-light.png), [analyse Balanced](../outputs/final/screenshots/image-balanced-fr-light.png), [analyse Fast](../outputs/final/screenshots/image-fast-fr-light.png) et [analyse Detailed](../outputs/final/screenshots/image-detailed-fr-light.png). Captures complémentaires : [validation](../outputs/final/screenshots/models-validation-fr-dark.png), [test V2](../outputs/final/screenshots/models-test-fr-dark.png), [apprentissage](../outputs/final/screenshots/models-learning-fr-dark.png), [CPU](../outputs/final/screenshots/models-cpu-fr-dark.png), [mobile](../outputs/final/screenshots/mobile-0-fr-light.png), [webcam émulée Balanced](../outputs/final/screenshots/live-emulated-balanced-fr-dark.png).

## Limites et validations restantes

- **Accuracy locale non mesurée** : absence du dataset annoté complet. Les scores Colab sont intégrés et sourcés, sans prétendre les reproduire sur cet ordinateur.
- **Caméra physique non validée** : un callback synthétique ou une capture WebRTC émulée ne vérifie pas un périphérique matériel réel, ses permissions, son pilote ou une session prolongée.
- **Vidéos longues et audio non validés dans cette campagne finale** : les essais courts contrôlent les frames et exports ; ils ne couvrent pas toutes les durées, pistes audio et combinaisons de codecs.
- **Limites CPU** : Detailed est plus lent dans cette campagne. Le maximum de huit analyses/s du processeur webcam est une limite logicielle, pas un débit garanti.
- **Limites visuelles et géométriques** : petits objets, distance, occlusion, éclairage, flou, EPI tenus à la main et personnes proches peuvent produire des détections ou associations erronées.
- **Interprétation** : aucune classe négative, certification d'EPI, preuve de port correct, décision de sécurité automatique ou décompte de travailleurs uniques n'est fourni. Un résultat reste une aide à la vérification humaine.

La livraison préserve les fonctionnalités et preuves historiques. Les bilans [initial](VALIDATION.md), [V2](UI_V2_VALIDATION.md) et [V3 de l'interface](UI_V3_VALIDATION.md) restent disponibles ; leurs chiffres correspondent à ces versions historiques et ne remplacent pas la campagne des trois modèles décrite ici.
