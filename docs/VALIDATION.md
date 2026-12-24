# Bilan de livraison — 26 novembre 2026

> Document historique. Pour la version finalisée du 10 décembre, consulter [le bilan courant](FINAL_VALIDATION_2026-12-10.md) et [le dossier technique](TECHNICAL_REPORT.md). Les mesures ci-dessous restent celles de la livraison initiale.

Application créée directement dans `D:\SafeVision-AI`, sans entraînement ni publication distante. Ce document distingue les fonctionnalités implémentées, les vérifications exécutées et les validations encore nécessaires.

## Environnement et checkpoint

| Élément | Observation locale |
|---|---|
| Python | 3.11.9, Windows x64 |
| CPU | Intel Core i5-1135G7 à 2,40 GHz, 4 cœurs / 8 processeurs logiques |
| RAM visible | 15,7 Gio |
| Threads PyTorch | 4 |
| PyTorch / torchvision | 2.9.1+cpu / 0.24.1+cpu |
| Ultralytics | 8.4.219, identique à la version inscrite dans le checkpoint |
| Streamlit | 1.67.0 |
| Checkpoint | `models/best.pt`, 6 476 714 octets |
| SHA-256 | `97983e18cfd032c94887b5ffe7886434229b09cfccc965e9a363c3441ade735c` |
| Classes contrôlées au chargement | 0 Hardhat, 1 Person, 2 Safety Vest |

L’environnement virtuel `.venv` a été créé et les dépendances réellement installées. `torch.version.cuda` vaut `None`. `pip check` ne signale aucune incompatibilité. Le modèle se charge et effectue un vrai passage CPU à 416 × 416. Aucun remplacement COCO, téléchargement de poids ou entraînement n’a été effectué.

## Fichiers créés

- `app.py` : interface bilingue, six sections, gestion de session et cache du modèle.
- `src/detector.py`, `schemas.py`, `pipeline.py`, `utils.py` : inférence, validation, données et orchestration.
- `src/compliance.py` : association exclusive, optimisation globale et rejet d’ambiguïtés.
- `src/visualization.py`, `reporting.py`, `i18n.py`, `model_performance.py` : annotation, rapports, langues et mesures Colab.
- `src/video_processor.py`, `webcam.py` : vidéo locale H.264 et traitement média WebRTC.
- `assets/styles.css`, `.streamlit/config.toml` : identité visuelle et configuration locale.
- `tests/conftest.py`, `test_detector.py`, `test_compliance.py`, `test_reporting.py`, `test_video_processor.py`, `test_webcam.py`, `test_app.py` ; `pytest.ini`.
- `scripts/setup.ps1`, `verify_model.py`, `analyze_image.py`, `benchmark.py` ; `run.ps1`.
- `requirements.txt`, `requirements-lock.txt`, `.gitignore`, `README.md`, `NOTICE.md`, `LICENSE`.
- `models/training/README.md`, `notebooks/README.md` et emplacements réservés.
- `docs/local_benchmark.json` et le présent compte rendu.
- `outputs/` : rapports de vérification réels, résultat JUnit, captures et petits scripts QA locaux, tous ignorés par Git.

Le fichier `models/best.pt` préexistait ; il n’a pas été modifié.

## Fonctionnalités implémentées

Image JPG/PNG : validation du contenu, EXIF, comparaison original/annotations, confiance, NMS IoU réglable, personnes/casques/gilets, statuts prudents, métriques, tableaux, graphiques Plotly, PNG/CSV/JSON/PDF. Le PDF est paginé et inclut l’original, les annotations, les statistiques, le tableau de personnes, les temps, le checkpoint, les seuils et les limites.

Vidéo MP4 : décodage OpenCV, une frame sur N, progression, export de toutes les frames aux FPS/résolution source, H.264 local, audio AAC optionnel, CSV/JSON par frame analysée, nettoyage des ressources. Une frame ignorée n’hérite pas d’anciennes boîtes. Aucun cumul de travailleurs uniques n’est présenté.

Webcam : composant WebRTC local, démarrage/arrêt natifs, audio désactivé, callback asynchrone, traitement de la frame la plus récente, limitation CPU et statistiques via fragment. Le code du callback est testé ; la caméra physique reste non validée.

Performances et présentation : valeurs Colab fournies, résultats par classe, explication Backbone/Neck/Head, normalisation, feature maps, transfert, fine-tuning, métriques, limites et emplacements pour les artefacts authentiques manquants.

## Tests automatisés exécutés

Commande :

```powershell
.\.venv\Scripts\python.exe -m pytest -q --junitxml=outputs\pytest-results.xml
```

**Dernière exécution complète : 47 réussis, 0 échoué, 0 ignoré, en 42,66 s.**

Couverture : chargement réel de `best.pt`, IDs et refus d’un autre mapping, checkpoint absent/invalide, inférence CPU, paramètres, images invalides/corrompues/EXIF/transparence ; quatre statuts PPE ; plusieurs personnes ; exclusivité ; ambiguïtés ; cas limites des régions ; personne partielle ou petite ; équipement orphelin ; aucune personne ; CSV/JSON et taux `null` ; PDF français/anglais et table de 80 personnes ; MP4 court réel ; callback WebRTC et erreurs média ; navigation FR/EN et tableau de bord avec analyse réelle.

Le test vidéo utilise six frames de 160 × 120 à 10 FPS et un intervalle N=2 : **6 frames exportées, 3 analysées**. La sortie H.264 est rouverte et sa résolution, ses FPS, son nombre de frames et sa décodabilité sont contrôlés ; les temporaires sont supprimés. Ce test ne valide pas tous les codecs, l’audio, les fréquences variables ou les longues séquences.

Les tests d’interface utilisent `streamlit.testing.v1.AppTest`. WebRTC nécessite un gestionnaire de session réel absent d’AppTest : sa page au repos est vérifiée dans Chrome, et son callback est testé séparément. Aucun test ne prétend avoir utilisé la caméra physique.

## Vérification sur photographie réelle

La photo d’exemple officielle Ultralytics `bus.jpg` a été téléchargée dans `outputs/bus-source.jpg`. Le **modèle PPE personnalisé** y détecte deux personnes et aucun casque/gilet au seuil 0,25 : les deux statuts restent « À vérifier : équipements non détectés ». Cette image urbaine ne constitue pas une validation métier sur chantier, ni un jeu de vérité terrain.

La commande `scripts/analyze_image.py` a généré effectivement :

- `outputs/real-image-check/annotated.png` ;
- `outputs/real-image-check/report.csv` ;
- `outputs/real-image-check/report.json` ;
- `outputs/real-image-check/report.pdf`.

L’image annotée a été inspectée visuellement. Dans Chrome sans fenêtre, avec un profil temporaire isolé, les opérations import d’image → analyse → préparation des quatre boutons de téléchargement → tableau de bord ont également été exécutées. L’original et l’image annotée sont décodables dans le navigateur. Le composant webcam au repos se charge sans exception ; aucun accès caméra n’a été demandé pour ce contrôle. Le serveur a répondu `ok` sur `/_stcore/health`.

Le contrôle navigateur a aussi confirmé le retour à l’analyse après navigation, le basculement en anglais et une vue mobile de **390 pixels sans débordement horizontal**. Captures locales : `outputs/dashboard-results-desktop.png`, `outputs/dashboard-results-mobile.png`, `outputs/image-analysis-desktop.png`, `outputs/image-analysis-english-desktop.png` et `outputs/webcam-idle-desktop.png`. Ces captures illustrent une vérification technique sur la photo d’exemple, pas une validation terrain.

## Benchmark CPU local mesuré

Commande :

```powershell
.\.venv\Scripts\python.exe scripts\benchmark.py --image outputs\bus-source.jpg --runs 30
```

Entrée : photographie réelle de 810 × 1 080 pixels, letterbox réseau 416 × 416. Confiance 0,25, IoU NMS 0,45, FP32 CPU, quatre threads. Quatre passages d’échauffement exclus, puis 30 passages mesurés, avec deux détections par passage. Le benchmark a précédé le lancement du navigateur et des tests UI.

| Périmètre | Moyenne | Médiane | 95e percentile |
|---|---:|---:|---:|
| Réseau seul, temps Ultralytics | 88,13 ms | 87,87 ms | 90,85 ms |
| Détecteur : préparation + réseau + NMS | 120,19 ms | 120,44 ms | 123,89 ms |
| Analyse : détecteur + association + annotation | 154,44 ms | 154,45 ms | 160,53 ms |

Débit d’analyse complète : **6,47 images/s**. Le chargement initial du détecteur, imports inclus, a pris **7,63 s** ; la toute première analyse a pris **8,32 s**, avant échauffement. Le cache Streamlit évite de répéter ce coût pour chaque image. Les temps excluent le décodage du fichier et les exports ; la génération PDF ou vidéo ajoute son propre coût.

Référence CPU Colab fournie : **86,09 ms/image**. Les CPU, images et périmètres diffèrent ; aucune accélération comparée ou équivalence de protocole n’est revendiquée. Les résultats sur d’autres scènes, sur webcam et sur de longues vidéos peuvent varier. Le fichier JSON conserve les versions, l’empreinte du checkpoint, le hash des pixels d’entrée et les distributions complètes. Aucun score de précision n’est déduit de ce benchmark.

## Problèmes rencontrés et résolus

- Accès réseau bloqué dans l’exécution restreinte : installation et téléchargement de l’image d’exemple effectués avec les permissions réseau adaptées.
- Interrogation Windows WMI refusée : les informations CPU ont été obtenues en lecture depuis le registre et `psutil`.
- Patch `PIL.Image.open` d’Ultralytics tentant un plugin HEIF sur un contenu invalide : décodage JPEG/PNG explicite, sans installation à l’inférence ; tests de corruption ajoutés.
- Chemin relatif d’AppTest résolu depuis `tests/` : utilisation du chemin absolu de l’application.
- AppTest ne simule pas le gestionnaire de session WebRTC : contrôle réel dans Chrome au repos, en plus des tests de callback.
- Contraste du bouton de nettoyage dans la barre latérale : règle CSS corrigée après inspection de la capture.
- Suppression automatique des widgets d’import masqués par Streamlit : conservation des résultats image/vidéo en session pour pouvoir les retrouver et les exporter après navigation.
- À la fermeture du navigateur QA puis du serveur, Windows/asyncio a journalisé des réinitialisations de connexion (`WinError 10054`). Elles sont survenues au nettoyage des connexions ; aucune erreur n’a été observée pendant les analyses. Le comportement complet d’arrêt avec caméra active reste à vérifier manuellement.
- Le nettoyage final des profils Chrome isolés `.cache/qa-chrome*` n’a pas été exécuté : l’examen automatique des permissions a dépassé son délai. Les profils restent dans le cache ignoré par Git. Une vérification ultérieure confirme l’arrêt du navigateur et du serveur QA, ainsi que l’absence de sessions vidéo temporaires restantes.

## Vérifications encore nécessaires

- **Caméra physique** : autorisation navigateur, démarrage, images réelles, arrêt, reconnexion et FPS soutenus.
- Validation de l’association sur un jeu de chantier annoté, notamment foule, EPI tenus à la main, troncatures et occlusions. Les tests synthétiques ne garantissent pas l’absence de faux statuts.
- Réévaluation locale des métriques Colab : dataset et vérité terrain non présents. Aucun résultat fictif, courbe ou matrice de confusion n’a été créé.
- Vidéos longues, divers codecs, audio et fréquences variables ; charge mémoire et comportement multi-session prolongé.
- Distribution du code et des poids : examiner les obligations AGPL/Enterprise et l’attribution CC BY 4.0 avant publication. Aucun dépôt distant, commit ou déploiement n’a été créé.

## Lancer la démonstration

```powershell
cd D:\SafeVision-AI
powershell -ExecutionPolicy Bypass -File run.ps1
```

Ouvrir `http://localhost:8501`, sélectionner **Détection sur image**, importer une photo autorisée et lancer l’analyse. Les fichiers sont traités localement. L’installation complète est reproductible avec `scripts/setup.ps1`, et les informations de licence figurent dans `NOTICE.md`.
