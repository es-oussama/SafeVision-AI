# SafeVision AI — Validation produit V3

Validation locale du 27 novembre 2026 sur Windows, dans `D:\SafeVision-AI`. La V3 recompose les six espaces produit et reste sur Streamlit. Aucun entraînement, remplacement du checkpoint ou changement silencieux des décisions PPE n’a été effectué. L’application est laissée en service sur [localhost:8501](http://localhost:8501).

## Résultat livré

L’accueil privilégie les modes d’inspection et des photographies de domaine, avec le hero « Identifier les risques. Améliorer la sécurité. ». Les vrais scores de test et la référence CPU historique sont explicitement sourcés. Aucun KPI de travailleurs n’apparaît avant une analyse. L’état vide est compact ; les inspections récentes proviennent uniquement des opérations réelles de la session, avec miniature, date et possibilité de réouverture si le résultat est encore en mémoire.

L’espace image présente un bandeau compact de fichier/actions, les grandes vues original/annotations et un panneau de résultats latéral. Le comparateur est pilotable au clavier et conserve sa position lors des reruns. Zoom jusqu’à 300 %, plein écran natif, annotations, scores, détails par personne triables et exports PNG/CSV/JSON/PDF sont fonctionnels. Les options de présentation, le thème et la langue ne relancent pas l’inférence.

L’espace vidéo privilégie le lecteur, avec contrôles de sous-échantillonnage, progression réelle, frames analysées/exportées, débits mesurés et chronologie interactive reliée à la lecture. Les comptes restent par frame ; aucun nombre de travailleurs uniques n’est inventé. Le direct utilise le vrai transport WebRTC et le modèle existant, avec statistiques de la dernière frame. LIVE nécessite une analyse réussie de moins de trois secondes. Les rafraîchissements périodiques sont désactivés lorsque le flux est arrêté.

La page modèle sépare évaluation, architecture/apprentissage et exécution CPU. Les courbes absentes ne sont pas remplacées par des illustrations. La sidebar de 248 px est rétractable ; langue et thème sont compacts, les paramètres avancés sont dans un panneau natif et l’effacement des inspections est une action tertiaire.

## Traductions et ressources

Les 287 textes du catalogue produit sont centralisés dans `src/locales/fr.json` et `en.json`, avec contrôle de parité des clés et paramètres. Le vocabulaire de rapports existant dans `src/i18n.py` reste compatible. La langue est résolue avant de composer la navigation ; les valeurs canoniques des widgets sont resynchronisées. Les parcours FR → EN → FR conservent thème, section et analyse. Les contrôles natifs de fichiers, dialogues, menus et plein écran sont localisés par un petit adaptateur local. Les noms de classes du checkpoint et les clés des données techniques restent leurs identifiants standards ; les menus vidéo appartenant au navigateur suivent sa langue.

Trois scènes originales ont été générées avec l’outil intégré **image_gen.imagegen**, puis enregistrées en PNG et WebP locaux : `assets/v3/inspection`, `video`, `monitoring`. Les prompts complets et le mode sont dans [generation.json](../assets/v3/generation.json). Elles représentent des personnes et sites fictifs et sont signalées comme générées. Les cadres du hero sont explicitement illustratifs. Le bouton de démonstration déclenche une vraie analyse du PNG généré ; ses détections ne constituent pas une mesure de précision sur des scènes réelles. Inter et Lucide restent locaux et attribués dans [NOTICE.md](../NOTICE.md).

## Vérifications fonctionnelles

- **56 tests Python réussis** : les 52 tests existants, conservés, et quatre tests V3 sur les catalogues, le cache borné, l’historique vidéo et les changements de langue avec conservation des résultats. [Journal complet](../outputs/v3/tests-final.txt).
- **42 cas navigateur réussis** : les six pages dans deux langues et deux thèmes à 1 366 × 768, puis les six pages en anglais/sombre à 1 920 × 1 080, 768 × 1 024 et 390 × 844. Absence d’exception et de débordement horizontal ; navigation traduite, accueil sans KPI vides, upload localisé et direct inactif vérifiés. Le contraste des onglets du modèle est aussi contrôlé. [Matrice JSON](../outputs/v3/browser-matrix.json).
- **12 contrôles de parcours réussis** : JPEG réel avec `best.pt`, deux personnes détectées sur la fixture officielle, téléchargement et lecture des quatre exports, zoom 300 % au clavier, comparateur souris/clavier, conservation de sa position et des résultats, changement de thème/langue sans nouvelle entrée d’historique, réouverture d’inspection, lecture MP4, saut à 0,3 s depuis la chronologie, trois exports vidéo et refus caméra sans faux LIVE. [Parcours JSON](../outputs/v3/browser-workflows.json).
- **8 contrôles complémentaires réussis** : véritable analyse du PNG industriel généré, tri du tableau, ouverture/fermeture du plein écran avec libellés traduits, deux seuils et cinq options avancées, onglets pédagogiques et effacement réel des résultats. [Contrôles JSON](../outputs/v3/browser-details.json).
- **Cycle WebRTC émulé réussi** : image industrielle générée injectée comme capture 640 × 480 à 10 FPS, négociation locale, vraies frames traitées par `best.pt`, LIVE activé sur ces résultats et six valeurs réellement mesurées. Valeurs observées à la capture : 2, 1, 1, 2, 1, puis 5,2 FPS. Les pistes sont à l’état `ended` après Arrêter et après navigation vers une autre page. Aucun périphérique physique n’a été utilisé. [Preuve JSON](../outputs/v3/webrtc-cycle.json). Le protocole emploie les [options officielles de test WebRTC](https://webrtc.org/getting-started/testing), avec autorisation et lecture automatiques réservées au navigateur de QA.

La vidéo de contrôle est une répétition de l’illustration générée, sans audio, d’une durée de 1,2 s. Le vrai pipeline produit 12 frames et en analyse quatre au pas de trois. Cette fixture teste lecteur/traitement/exports, sans représenter une scène réelle ni une évaluation de précision PPE. Les sorties téléchargées sont dans `outputs/v3/downloads-*`, `video-downloads-*` ; les quatre exemples image sont aussi regroupés dans [outputs/v3/examples](../outputs/v3/examples).

## Performances et conservation du moteur

Le checkpoint conserve son SHA-256 :

`97983e18cfd032c94887b5ffe7886434229b09cfccc965e9a363c3441ade735c`

Les **20 fichiers protégés** sont identiques octet pour octet à l’état précédant la V3 : poids, modules d’inférence/association/annotation/exports/vidéo/webcam/données scientifiques et huit fichiers contenant les tests existants. [Contrôle d’intégrité](../outputs/v3/integrity.json).

Mesure V3 après fermeture du navigateur de QA, sur le même bus 810 × 1 080, mêmes pixels, modèle, seuils, quatre threads CPU, échauffement de quatre passages puis 30 analyses. CPU : 11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz, RAM 15.7 Gio, Python 3.11.9, PyTorch 2.9.1+cpu, Ultralytics 8.4.219. Le serveur Streamlit reste au repos.

| Mesure locale | Réseau moyen (ms) | Détecteur complet (ms) | Analyse complète (ms) | Débit (FPS) |
|---|---:|---:|---:|---:|
| Historique initial | 88,13 | 120,19 | 154,44 | 6,47 |
| V2 | 107,87 | 140,23 | 172,56 | 5,80 |
| V3 | 37,07 | 47,81 | 60,07 | 16,65 |

Le moteur est inchangé. Ces mesures sont des observations séquentielles sur un portable avec charge et fréquence CPU variables, sans attribution d’un gain au redesign. Elles ne mesurent ni précision, ni temps de décodage, ni exports, ni rendu navigateur. La référence historique affichée à l’accueil reste 88,13 ms et 6,47 FPS, clairement distincte de la mesure V3 accessible dans l’onglet CPU. Les valeurs Colab, dont 86,09 ms/image, ne constituent pas une comparaison contrôlée avec cette machine. [Mesure V3 et protocole](ui_v3_benchmark.json).

Commande reproductible :

```powershell
.\.venv\Scripts\python.exe scripts\benchmark.py --image outputs\bus-source.jpg --runs 30 --output docs\ui_v3_benchmark.json
```

## Captures avant/après

Les captures « avant » documentent l’accueil et l’espace image V2 réellement inspectés avant intervention ; les six pages V3 disposent de captures finales. Les dossiers conservent aussi les tailles et variantes anglaises.

| Vue | Avant V2 | Après V3 |
|---|---|---|
| Accueil, français clair | [Avant](../outputs/v3/before/home-fr-light.png) | [Après](../outputs/v3/after/fr-light-1-1366.png) |
| Image | [Avant](../outputs/v3/before/image-fr-light.png) | [Inspection industrielle](../outputs/v3/after/image-industrial-demo-fr-light.png) |
| Vidéo | — | [Résultat et lecteur](../outputs/v3/after/video-results-fr-dark.png) |
| Direct | — | [Au repos](../outputs/v3/after/fr-dark-4-1366.png), [capture émulée active](../outputs/v3/after/live-emulated-camera-active-fr-dark.png) |
| Modèle | — | [Évaluation](../outputs/v3/after/fr-dark-5-1366.png), [architecture](../outputs/v3/after/model-architecture-fr-dark.png), [CPU](../outputs/v3/after/model-cpu-fr-dark.png) |
| Projet | — | [Après](../outputs/v3/after/fr-light-6-1366.png) |
| Mobile 390 px | — | [Accueil](../outputs/v3/after/en-dark-1-390.png), [inspection](../outputs/v3/after/image-results-fr-dark-390.png) |

Contrôles visuels et corrections : légendes natives rendues trop pâles par une opacité héritée ; chiffres KPI réduits par une règle de paragraphes ; dépôt de fichiers et placeholder caméra blancs en thème sombre ; commandes image trop hautes ; onglets inactifs et choix de comparaison trop sombres ; introduction de démonstration conservée après analyse ; ancien sélecteur de plein écran incompatible avec la structure native actuelle. Les captures finales intègrent ces corrections. Le test WebRTC a également révélé un emplacement Streamlit non réservé dans le fragment ; chaque exécution le réserve désormais correctement.

## Fichiers de livraison

- Composition/navigation : `app.py`, `.streamlit/config.toml`, `src/ui/home.py`, `workspace.py`, `media.py`, `pages.py`, `education.py`.
- Design et comportement : `src/ui/design.py`, `components.py`, `state.py`, `native.py`, `assets/v3.css`, `assets/native-locale.js`.
- Langues : `src/i18n.py`, `src/locales/fr.json`, `en.json` ; tests ajoutés dans `tests/test_ui_v3.py`.
- Visuels : trois PNG originaux, trois WebP et manifeste dans `assets/v3/`.
- Documentation : `README.md`, `NOTICE.md`, [design system](DESIGN_SYSTEM.md), [audit V3](UI_V3_AUDIT.md), ce bilan et `ui_v3_benchmark.json`. Les bilans et mesures historiques restent conservés.
- Preuves locales : `outputs/v3/` contient scripts QA, empreintes, captures, exemples et JSON de validation. Les sources de présentation V2 sont archivées dans `outputs/v3/baseline/`. Ces sorties et profils QA restent ignorés par Git ; le dossier local n’est pas un dépôt Git initialisé et aucune publication n’a été effectuée.

## Limites restantes

La caméra physique, une véritable séance de chantier, les vidéos longues et l’audio n’ont pas été validés par cette session V3. Le flux émulé ne remplace pas ces essais. Le dataset de test et les courbes Colab ne sont pas présents : les scores restent les données expérimentales fournies. Le cache d’inspections est limité et propre à la session ; une miniature historique peut rester visible après éviction du résultat restaurable. Les adaptateurs natifs ciblent les dépendances épinglées et doivent être revérifiés lors d’une mise à jour. Les statuts restent une aide « À vérifier », sans certification ni preuve d’absence d’EPI.

Le lancement ultérieur reste `powershell -ExecutionPolicy Bypass -File run.ps1` depuis le dossier du projet. Le serveur courant reste actif sur le port 8501 ; PID local enregistré dans `.cache/streamlit.pid`, journaux dans `.cache/streamlit-v3.stdout.log` et `.cache/streamlit-v3.stderr.log`.
