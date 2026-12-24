# SafeVision AI — livraison UI/UX V2

Refonte implémentée directement dans `D:\SafeVision-AI`, contrôlée le 26 novembre 2026 sur Windows. L’application reste en Streamlit, avec six pages, deux langues et deux thèmes. Aucun entraînement ni calcul de nouvelles métriques expérimentales n’a été lancé.

## Résultat livré

- Identité originale bouclier/vision en SVG, favicon et marque PDF cohérents, slogan Industrial Safety Intelligence.
- Design system centralisé, Inter locale, 35 SVG Lucide locaux, palette du brief et variantes de texte contrastées. Aucun asset distant obligatoire au démarrage.
- Sidebar SaaS avec catégories, icônes distinctes, état actif, contrôles accessibles, repli natif et état réel du checkpoint.
- Dashboard avec six KPI principaux, détails de la dernière image, graphiques Plotly adaptés au thème, actions rapides et historique borné aux 50 analyses explicitement déclenchées. Aucun chiffre fictif avant analyse.
- Espace image : import local, démonstration attribuée, comparaison de deux images, dix indicateurs, inspection avec zoom, contrôle des annotations, tableau de personnes et exports PNG/CSV/JSON/PDF.
- Les commandes d’affichage et le changement de langue redessinent les annotations sans relancer YOLO. Les résultats et réglages restent en session. Les téléchargements ne déclenchent pas de rerun.
- Vidéo : progression réelle, aperçu pendant le calcul, puis lecteur annoté, temps/FPS mesurés, statistiques par frame et exports. L’aperçu temporaire est retiré après encodage. Aucun nombre de travailleurs uniques n’est déduit des frames.
- Surveillance : WebRTC conservé, commandes traduites, statistiques issues du processeur réel, badge LIVE conditionné à une frame analysée récente, état hors ligne et erreurs explicites.
- Analytics et présentation : métriques authentiques, comparaison validation/test, résultats par classe, benchmark local, pipeline pédagogique et provenance. Les artefacts d’apprentissage ne sont affichés que s’ils existent.

La navigation conserve sa clé native `section` et l’accès clavier. Un rappel lors du changement de langue resynchronise les options traduites de Streamlit ; la page et le thème restent sélectionnés lors de l’interaction suivante. Le CSS utilise les classes propres au projet, les clés de widgets, les rôles ARIA et les `data-testid`, sans classes générées.

## Fichiers modifiés et ajoutés

| Fichiers | Changement |
|---|---|
| `app.py` | Shell, sidebar, préférences et routage des six pages |
| `.streamlit/config.toml` | Palette initiale, police, assets locaux, barre d’outils minimale |
| `src/visualization.py` | Options de dessin, cache des polices, libellés repliés et recherche bornée de positions limitant les chevauchements |
| `src/reporting.py` | Marque dans l’en-tête PDF ; données et formats conservés |
| `src/i18n.py` | Libellé de navigation de surveillance FR/EN |
| `README.md`, `NOTICE.md` | Utilisation V2, structure et attributions |
| `src/ui/__init__.py`, `design.py`, `components.py`, `state.py`, `pages.py`, `education.py` | Nouvelle couche de présentation modulaire, tokens, états et pages |
| `assets/v2.css`, `logo.svg`, `logo.png`, `favicon.png` | Styles actifs et marque originale |
| `assets/icons/*.svg`, `assets/licenses/*`, `assets/sources.json` | 35 icônes, licences et inventaire des sources avec empreintes |
| `assets/demo/bus.jpg`, `static/fonts/InterVariable.woff2` | Démonstration réelle attribuée et Inter 4.1 locale |
| `scripts/fetch_ui_assets.py`, `scripts/benchmark_ui.py` | Acquisition de maintenance facultative et mesure alternée du dessin V1/V2 |
| `tests/test_ui_v2.py` | Cinq nouveaux cas : options, historique, contrastes clair/sombre et conservation des résultats |
| `docs/UI_V2_AUDIT.md`, `DESIGN_SYSTEM.md`, `UI_V2_VALIDATION.md` | Audit, design system et présent bilan |
| `docs/ui_v2_baseline.json`, `ui_v2_benchmark.json`, `ui_v2_render_comparison.json` | Mesures brutes V1, V2 et comparaison du dessin |

`assets/styles.css` conserve le CSS V1 et n’est plus chargé. Les captures, archives V1, téléchargements et scripts de contrôle navigateur sont dans `outputs/v2/`, déjà exclu du partage Git par la configuration du projet. Aucune dépendance d’exécution supplémentaire n’est requise.

## Intégrité du modèle et des règles

Empreinte SHA-256 de `models/best.pt`, identique avant/après :

```text
97983e18cfd032c94887b5ffe7886434229b09cfccc965e9a363c3441ade735c
```

Les empreintes de `src/detector.py`, `src/compliance.py`, `src/schemas.py`, `src/model_performance.py` et de tous les fichiers des tests d’origine sont également identiques. [Contrôle détaillé](../outputs/v2/integrity.json).

Le vrai checkpoint est chargé sur CPU, en 416 × 416, avec quatre threads et les mêmes classes 0 Hardhat / 1 Person / 2 Safety Vest. Le JSON réellement téléchargé dans le navigateur contient `best.pt` et cette empreinte. Les scores Colab restent inchangés : précision test 90,20 %, recall 71,76 %, mAP50 79,46 %, mAP50-95 46,68 %.

## Tests exécutés

Commande :

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Dernière suite complète : **52 passed in 53.22s**, soit les **47 tests d’origine conservés** et cinq cas V2. [Sortie de la suite](../outputs/v2/tests-final.txt).

Les nouveaux cas vérifient notamment que masquer boîtes et libellés laisse les pixels d’origine et décisions inchangés, que seuls les appels explicites enrichissent l’historique borné, que les tokens de texte testés atteignent 4,5:1 sur les cartes et que thème/langue/affichage préservent l’analyse et ses exports. Cela ne constitue pas un audit d’accessibilité complet.

Contrôles réalisés dans un vrai Chrome sans interface, avec profil isolé :

| Parcours | Résultat observé |
|---|---|
| Six pages × FR/EN × clair/sombre à 1440 × 1000 | 24 configurations sans exception ni débordement horizontal |
| Six pages à 1024 × 1000 et 390 × 844, EN sombre | 12 configurations supplémentaires sans débordement horizontal |
| Logo et navigation | SVG chargé et six masques d’icônes distincts |
| Import JPEG | Photo réelle analysée par `best.pt` ; deux personnes, zéro équipement sur cet exemple urbain |
| PNG/CSV/JSON/PDF | Quatre fichiers téléchargés ; PNG décodable, CSV et JSON lus, checkpoint du JSON contrôlé, signature PDF vérifiée |
| Changement de thème/langue puis commandes d’annotation | Résultats conservés ; les deux images deviennent identiques quand boîtes et libellés sont masqués |
| Zoom | Passage réel à 150 % contrôlé ; couleur du dialogue sombre et contraste des graduations vérifiés séparément |
| Historique | Une seule analyse enregistrée malgré les changements d’affichage et de langue |
| Résultats à 1024 et 390 px | Dashboard et image contrôlés sans débordement de page |
| Image invalide | Message d’erreur utile affiché |
| MP4 synthétique de six frames, 160 × 120, 10 FPS | Deux frames analysées avec intervalle 3, six exportées ; lecture navigateur et durée de 0,6 s contrôlées |
| Exports vidéo | MP4/CSV/JSON téléchargés et compteurs JSON vérifiés |
| Caméra refusée | Permission effectivement refusée dans le navigateur ; message du composant visible et aucun faux LIVE |
| Navigation mobile | Bouton visible sur fond sombre et ouverture de la sidebar par un clic souris au point affiché |

Preuves : [matrice 36 configurations](../outputs/v2/browser-matrix.json), [parcours fonctionnels](../outputs/v2/browser-workflows.json), [dialogue et vidéo finale](../outputs/v2/final-visual.json), [contrôles natifs](../outputs/v2/native-controls.json).

Les corrections visuelles issues de ces essais incluent les SVG supprimés par le sanitizer HTML (remplacés par images/masques locaux), les couleurs Plotly sombres, la conservation des sélections traduites, les téléchargements sans rerun, le dialogue de zoom et les commandes natives sombres, ainsi que le retrait de l’aperçu vidéo terminé.

## Captures avant/après

Les captures sont réelles. Les comparaisons avec résultats utilisent la même photo urbaine officielle ; elles ne constituent pas une validation métier PPE. Les latences visibles proviennent de passages différents.

| Vue | Avant | Après |
|---|---|---|
| Dashboard avec résultats | [V1](../outputs/v2/before/dashboard-result.png) | [V2 sombre](../outputs/v2/after/dashboard-result-dark.png) |
| Image avec résultats | [V1](../outputs/v2/before/image-result.png) | [V2 claire](../outputs/v2/after/image-result-light.png) |
| Dashboard vide | — | [Clair](../outputs/v2/after/dashboard-light-final.png) · [Sombre](../outputs/v2/after/fr-dark-1.png) |
| Image vide | — | [Clair](../outputs/v2/after/image-empty-light-final.png) · [Sombre](../outputs/v2/after/fr-dark-2.png) |
| Vidéo | — | [Clair](../outputs/v2/after/fr-light-3.png) · [Sombre](../outputs/v2/after/fr-dark-3.png) · [Résultat](../outputs/v2/after/video-result-dark.png) |
| Surveillance | — | [Clair](../outputs/v2/after/fr-light-4.png) · [Sombre](../outputs/v2/after/fr-dark-4.png) · [Permission refusée](../outputs/v2/after/camera-permission-denied.png) |
| Modèle | — | [Clair](../outputs/v2/after/fr-light-5.png) · [Sombre](../outputs/v2/after/fr-dark-5.png) |
| Projet | — | [Clair](../outputs/v2/after/fr-light-6.png) · [Sombre](../outputs/v2/after/fr-dark-6.png) |
| Inspection | — | [Dialogue sombre](../outputs/v2/after/image-inspector-zoom.png) |
| Mobile avec données | — | [Dashboard](../outputs/v2/after/dashboard-result-390.png) · [Image](../outputs/v2/after/image-result-390.png) |
| Tablette / mobile modèle | — | [1024 px](../outputs/v2/after/responsive-1024-5.png) · [390 px](../outputs/v2/after/responsive-390-5.png) |

Les variantes anglaises sont également conservées dans `outputs/v2/after/en-light-*.png` et `en-dark-*.png`. Des exemples de rapports effectivement téléchargés se trouvent dans [outputs/v2/examples](../outputs/v2/examples).

## Performances CPU avant/après

Matériel : Intel Core i5-1135G7, quatre cœurs physiques / huit logiques, 15,7 Gio de RAM, Python 3.11.9, PyTorch 2.9.1+cpu, Ultralytics 8.4.219. Même checkpoint, mêmes pixels 810 × 1080, entrée réseau 416 × 416, quatre threads, confiance 0,25 et IoU 0,45. Quatre passages d’échauffement, puis 30 mesures par version. Le benchmark exclut décodage de fichier, interface et rapports.

| Mesure moyenne | V1 avant refonte | V2 après refonte |
|---|---:|---:|
| Réseau | 196,70 ms | 107,87 ms |
| Détecteur complet | 230,08 ms | 140,23 ms |
| Analyse avec association et dessin | 264,29 ms | 172,56 ms |
| Débit d’analyse | 3,78 FPS | 5,80 FPS |

Médiane V2 de l’analyse complète : **168,06 ms** ; p95 : **194,38 ms**. [V1 brute](ui_v2_baseline.json) · [V2 brute](ui_v2_benchmark.json).

Ces relevés successifs ne contrôlent pas toute la charge ni les variations thermiques du portable. La mesure V2 a été effectuée après fermeture du navigateur QA et fin des tests. La baisse du temps réseau ne peut donc pas être attribuée à la refonte : le code réseau est inchangé. Le benchmark historique de l’installation, **154,44 ms** d’analyse complète, reste conservé dans `local_benchmark.json` ; il illustre aussi cette variabilité.

Pour isoler la partie réellement modifiée, un second essai alterne les moteurs de dessin V1/V2 dans le même processus, sur les mêmes deux détections : quatre échauffements puis **40 mesures par moteur**.

| Annotation seule | V1 | V2 |
|---|---:|---:|
| Moyenne | 34,54 ms | 32,46 ms |
| Médiane | 34,14 ms | 32,56 ms |
| p95 | 39,86 ms | 36,83 ms |

[Mesures alternées et empreintes des renderers](ui_v2_render_comparison.json). Aucun surcoût de dessin n’est observé sur cet exemple, malgré le placement amélioré des libellés. Ce contrôle ne mesure ni la précision PPE, ni le rendu navigateur, ni une scène dense. Les résultats ne garantissent pas les mêmes FPS sur d’autres images ou une webcam.

Reproduction :

```powershell
.\.venv\Scripts\python.exe scripts\benchmark.py --image outputs\bus-source.jpg --runs 30 --output outputs\benchmark-reproduction.json
.\.venv\Scripts\python.exe scripts\benchmark_ui.py --baseline outputs\v2\visualization-v1.py --image outputs\bus-source.jpg --runs 40
```

## Limites et vérifications restantes

- Caméra physique : capture réelle, négociation WebRTC, arrêt/reprise et durée de surveillance restent à valider avec votre matériel. Le refus d’autorisation et le callback CPU ont été testés.
- Le parcours vidéo navigateur utilise un MP4 synthétique court sans audio. Les longues vidéos, codecs variés et flux audio réels restent à contrôler sur vos fichiers.
- Les niveaux de zoom sont implémentés à 100/150/200/300 % ; le parcours automatisé a exercé 150 %, sans prétendre tester chaque niveau ni chaque commande native de plein écran.
- La précision terrain et les associations PPE ne sont pas réévaluées : aucun jeu annoté local approprié n’a été fourni. Les courbes d’apprentissage et feature maps manquantes ne sont pas inventées.
- Une partie de l’habillage des vues natives secondaires appartient à Streamlit. Des adaptations de ses widgets utilisent leur structure stable dans la version épinglée ; relancer le contrôle navigateur après mise à jour.
- La validation responsive couvre les résolutions citées, pas tous les appareils. Les libellés natifs de certains contrôles restent gérés par Streamlit ou le navigateur.

## Lancement

Le serveur local est maintenu en arrière-plan sur **http://localhost:8501**. Les routes de santé et d’accueil répondent HTTP 200 après validation.

Pour un prochain démarrage, depuis le dossier du projet :

```powershell
cd D:\SafeVision-AI
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Le script existant `powershell -ExecutionPolicy Bypass -File run.ps1` reste disponible. Le navigateur QA isolé a été fermé ; le serveur de l’application reste lancé.
