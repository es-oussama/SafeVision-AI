# SafeVision AI — version finale V4

Application universitaire de détection des personnes, casques et gilets de sécurité sur images, vidéos et webcam. Le traitement utilise le CPU local, YOLOv8, PyTorch, OpenCV et Streamlit. L’interface et les exports sont disponibles en français et en anglais.

V4 est la version retenue pour clôturer le projet. Les quatre modèles existants composent la livraison. Les résultats de qualité sur les 28 images indépendantes sont provisoires, avec une référence visuelle revue par IA à la demande de l’utilisateur et zéro signature humaine créée.

Le dossier de clôture se trouve dans **outputs/final-audit-20261220**. Il réunit l’audit, les preuves de tests, les notebooks historiques assainis et la livraison locale. La revue finale des 28 photos en deux passes IA est terminée. Les gestes devant la webcam restent à réaliser personnellement. Les nouveaux résultats se trouvent dans outputs/final-ai-validation-20261222. Le [bilan final](docs/FINAL_AUDIT_CONCLUSION.md) indique la portée de la préparation à la soutenance.

## Lancer le projet

Dans PowerShell, utiliser l’environnement déjà installé sur D.

```powershell
Set-Location -LiteralPath 'D:\SafeVision-AI'
.\run.ps1
```

Ouvrir [SafeVision AI](http://localhost:8501), puis sélectionner **Expérimental · V4** dans le mode de détection. Le profil historique **Balanced / V2** reste le choix par défaut. Le lanceur place les temporaires sur le volume du projet.

Une installation neuve demande Python 3.11 x64 et les dépendances de requirements-lock.txt. Le script scripts/setup.ps1 prépare cet environnement. Les quatre checkpoints fournis doivent rester présents dans models.

Sur une copie neuve du dossier, lancer l’installation puis le serveur depuis PowerShell.

```powershell
Set-Location -LiteralPath 'D:\SafeVision-AI'
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

Le script installe PyTorch CPU et les dépendances verrouillées dans .venv sur D:. Les caches pip, Torch, Ultralytics et les temporaires sont dirigés vers le volume du projet pendant cette installation.

## Modèles et usages

| Profil | Checkpoint | Architecture | Entrée applicative | Usage proposé |
|---|---|---|---|---|
| Fast | models/best_v1.pt | YOLOv8n | 416 | Webcam CPU et contrainte de latence |
| Balanced, défaut | models/best_v2.pt | YOLOv8n | 640 | Alternative compacte à 640 pixels |
| Detailed | models/best_v3.pt | YOLOv8s | 640 | Meilleure Precision à 0,25 sur le lot indépendant |
| Expérimental · V4 | models/best_v4.pt | YOLOv8s | 640 | Version retenue, meilleures mAP sur le lot indépendant |

Les classes sont **Hardhat (0), Person (1), Safety Vest (2)**. Le chargement vérifie les classes, l’architecture et le SHA-256 du checkpoint. Les résultats conservent les poids et les paramètres qui les ont produits.

## Résultats mesurés sur les 28 images

Évaluation finale assistée par IA, référence corrigée en deux passes du même assistant, aucune signature humaine ou revue humaine indépendante. Les quatre modèles utilisent 640 pixels, CPU quatre threads, confiance 0,25, NMS 0,45 et correspondance IoU 0,50. AP avec confiance minimale 0,001 et IoU 0,50 à 0,95, intégration à 101 niveaux de rappel. P/R/F1 globaux micro, mAP moyenne sur les classes.

| Modèle | TP | FP | FN | Precision | Recall | F1 | mAP50 | mAP50–95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V1 | 74 | 31 | 56 | 70,48 % | 56,92 % | 62,98 % | 54,46 % | 29,21 % |
| V2 | 76 | 24 | 54 | 76,00 % | 58,46 % | 66,09 % | 55,16 % | 28,81 % |
| V3 | 74 | 20 | 56 | 78,72 % | 56,92 % | 66,07 % | 56,35 % | 33,26 % |
| V4 | 77 | 27 | 53 | 74,04 % | 59,23 % | 65,81 % | 61,63 % | 38,70 % |


La référence comprend 130 objets évaluables et 9 régions ignorées. Les six groupes de sources contiennent des vues corrélées. V4 conserve les meilleures mAP. V3 a la meilleure Precision micro et V2 le meilleur F1 micro, avec des écarts limités. Les annotations restent provisoires.

[Rapport technique](docs/TECHNICAL_REPORT.md) · [Galerie comparative](outputs/final-ai-validation-20261222/gallery/index.html) · [JSON corrigé](outputs/final-ai-validation-20261222/annotations-ai-corrected.json) · [Revue des 16 régions](outputs/final-ai-validation-20261222/review/index.html) · [CSV par classe](outputs/final-ai-validation-20261222/independent28-controlled640/class-metrics.csv)

## Utiliser les trois espaces d’inspection

**Image** — choisir V4 et importer un JPEG ou PNG. Les seuils initiaux sont 0,25 et 0,45. La limite est de 20 Mio et 24 mégapixels. L’original est conservé pour les coordonnées et les exports. Les fichiers PNG, PDF, CSV et JSON identifient le modèle producteur.

**Vidéo** — importer un MP4, choisir N=1 pour analyser chaque frame et lancer le traitement. Les exports conservent la cadence, la durée et toutes les frames source. Les frames non analysées lorsque N dépasse 1 sont indiquées dans l’export. ByteTrack peut suivre les personnes, avec des IDs propres à la session et une temporisation des alertes.

**Webcam** — choisir Fast pour commencer, autoriser la caméra et utiliser le protocole manuel fourni. L’application conserve une frame en attente et une en traitement. Les diagnostics distinguent analyses terminées, émissions serveur et présentations observées par le navigateur.

[Protocole webcam physique simplifié](docs/WEBCAM_QUICK_TEST_FR.md)

## Lire les statuts et les limites

**Conforme détecté** indique une personne avec casque et gilet détectés puis associés. Les autres états demandent une vérification du casque, du gilet ou des deux. Une occlusion ou une omission temporaire appelle une vérification humaine.

V4 retrouve trois des quatre casques sombres du lot indépendant. Elle manque les dix occurrences corrélées de casque sombre dans le diagnostic vidéo antérieur. Les petits travailleurs, les personnes de dos, les conducteurs derrière une vitre et les gilets masqués restent difficiles. Sur video3, des frames intermédiaires montrent une personne omise et un gilet non associé.

Le diagnostic de 30 frames donne un F1 V4 de 92,37 %. La réserve de 28 photos donne 67,84 %. Leurs sources, difficultés et résolutions de référence diffèrent. La page Performances présente ces mesures avec leurs protocoles et conserve les archives Colab.

Les essais complets comprennent 12 passages sur les trois vidéos, soit 4 300 frames. Un contrôle chronométrique ciblé V2/video3 reproduit les comptes et associations en 203,75 s après un premier passage perturbé. Les temps bruts restent consultables.

## Données et fichiers de contrôle

- Les poids V4 et l’archive originale du run Colab sont dans downloads/v4-colab-20261215. Le reçu contient les SHA et les contrôles CRC.
- La référence des 28 images revue par IA, les changements justifiés, le journal des vues et le scellement se trouvent dans outputs/final-ai-validation-20261222. Les références précédentes restent archivées.
- Les originaux et annotations précédentes restent dans datasets/v4_final_review_20261214/test.
- Les résultats publiés de l’interface sont liés aux checkpoints dans docs/final_model_validation.json.
- Les preuves de provenance, crédits et licences sont conservées dans les fichiers intake.json et les audits de préparation.

## Reproduire les vérifications

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/evaluate_final_models.py --ai-reviewed-provisional --reference outputs/final-ai-validation-20261222/annotations-ai-corrected.json --reference-seal outputs/final-ai-validation-20261222/reference-seal.json --validate-only
```

L’évaluation complète est déjà enregistrée. Pour une répétition scientifique, le script evaluate_final_models.py accepte un nouveau dossier --output et conserve les prédictions à 0,25 et 0,001. Son mode explicite --ai-reviewed-provisional déclare la nature de la référence. Les contrôles stricts historiques continuent à demander leurs validations humaines.

Le rapport technique et les journaux JUnit décrivent les tests effectivement exécutés. La webcam physique demande encore les gestes et les observations de l’utilisateur indiqués dans le protocole.

## Dossier de soutenance

- [Guide d’utilisation](docs/USER_GUIDE_FR.md) et [scénario de démonstration](docs/DEFENSE_DEMO_FR.md).
- [Rapport des tests](docs/FINAL_TEST_REPORT.md), [rapport dataset](docs/FINAL_DATASET_REPORT.md) et [sources et licences](docs/FINAL_SOURCES_AND_LICENSES.md).
- [Revue assistée par IA et qualification](docs/HUMAN_REVIEW_28_FR.md) et [interface des 28 photos](outputs/final-ai-validation-20261222/annotation-tool/annotation.html).
- [Dossier final local](outputs/final-audit-20261220/SafeVision-AI-V4-FINAL/) et [archive de livraison](outputs/final-audit-20261220/SafeVision-AI-V4-FINAL.zip).

Le dossier contient le code, les quatre checkpoints et best.pt historique, les configurations, notebooks assainis, graphiques et preuves retenues. L’environnement Python s’installe à partir du verrou de dépendances. Les grandes archives originales de données et vidéos restent conservées à leurs chemins sur D: et sont référencées dans les rapports. La suite historique complète utilise aussi des fixtures présentes dans le workspace original.
