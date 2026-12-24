# Scénario de soutenance

Prévoir environ huit minutes. Démarrer l’application et ouvrir les médias sur D: avant la présentation.

| Temps | Démonstration | Message à donner |
|---|---|---|
| 0–1 min | Accueil, sélection V4, langue et thème | Détection de trois classes et assistance à la vérification humaine |
| 1–3 min | Image réelle de diagnostic, zoom et annotations | Montrer une association correcte puis une omission réelle, notamment le casque sombre |
| 3–4 min | Préparer les exports, ouvrir le JSON ou le PDF | Montrer le checkpoint producteur, les seuils et les statuts prudents |
| 4–5 min | Lire un export vidéo déjà calculé | Expliquer durée source, N=1, détections cumulées et trajectoires |
| 5–6 min | Webcam Fast si le test physique a été réalisé | Montrer mouvement, arrêt et nouvelle session, relever les mesures disponibles |
| 6–7 min | Performances, référence 28 puis diagnostic 30 | Expliquer la nature provisoire des annotations et la différence entre les deux lots |
| 7–8 min | Courbes Colab, distribution des classes et conclusion | Présenter l’entraînement V4 achevé, les limites de données et les résultats mesurés |

## Préparer les fichiers

- Image réelle reproductible dans outputs/v4-preparation-20261213/annotation-pack/images/video3-frame-000576.png.
- Comparateur des modèles dans outputs/final-ai-validation-20261222/gallery/index.html.
- Exemples vidéo dans outputs/v4-comparison-20261215/video-examples/index.html.
- Rapport technique, guide d’utilisation et rapport des tests dans docs.

La référence des 28 images compte 130 objets évaluables et 9 régions ignorées. Les scores publiés correspondent à une revue IA provisoire. Présenter une validation humaine uniquement après son exécution et l’export de ses preuves.

Le protocole webcam physique doit être exécuté avant la soutenance. Si la caméra échoue le jour de la présentation, montrer les exports vidéo et les résultats documentés, puis consigner la panne. Les tests de callbacks et du navigateur en attente décrivent leur périmètre logiciel.
