# Audit avant refonte V2

## Périmètre examiné

Application complète, modules d’inférence/conformité/annotation/rapports/vidéo/webcam, schémas, traductions, scripts, 47 tests, configuration, dépendances, documentation, checkpoint et mesures CPU. Le dossier `.venv` est une dépendance installée, pas une surface de refonte. Aucune instruction AGENTS.md supplémentaire n’a été trouvée.

## État initial

- Six pages, navigation radio, paramètres globaux, cache du modèle et résultats image/vidéo persistants.
- Couleurs initiales #12283F / #245D9B, Segoe UI, rayons de 7 à 10 px, cartes blanches.
- Aucun vrai sélecteur de thème ; couleurs Plotly codées dans les fonctions.
- Branding texte et favicon Material, sans logo original.
- Dashboard centré sur la dernière analyse, pas d’historique réel de session ni de raccourcis.
- Image : import natif et grand état vide, exports préparés explicitement, annotations longues parfois superposées.
- Vidéo et webcam fonctionnelles côté pipeline ; présentation peu hiérarchisée. Caméra physique non validée.
- Page modèle : données authentiques conservées, mais JSON technique trop présent et peu de structure pédagogique.

## À préserver

`best.pt`, IDs 0/1/2, CPU 416, seuils, verrou/cache, règles et avertissements de conformité, formats d’export, traitement vidéo sans travailleurs uniques, WebRTC non bloquant, français/anglais, mesures Colab, tests existants. Le moteur et l’algorithme d’association ne sont pas modifiés.

## Direction retenue

Refonte visuelle complète autorisée. Variance 4/10, mouvement 2/10 (retour d’action uniquement), densité 6/10. Design system natif Streamlit et composants HTML/CSS locaux ; aucune migration de framework ni prétention d’utiliser Fluent ou Carbon. Palette du brief, Inter locale, SVG Lucide officiels locaux, marque bouclier/vision originale. Thèmes clair et sombre centralisés, composants réutilisables, présentation compacte et accessible.

Navigation et états de session restent pilotés par les contrôles Python existants pour préserver le clavier, les tests et la fiabilité ; leur apparence devient une navigation SaaS. Les nouvelles séries historiques ne contiennent que des analyses réellement déclenchées dans la session. Le contrôle de l’affichage n’effectue aucune nouvelle inférence.

## Vérification prévue

Captures réelles avant/après, six pages en deux thèmes et deux langues, images et exports, états sans données, tailles 1440/1024/390, contrôle des débordements, 47 tests conservés plus tests des nouveaux comportements. Benchmark identique avant/après et comparaison des hashes des fichiers protégés. Application locale maintenue disponible sur le port 8501 après livraison.
