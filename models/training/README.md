# Artefacts Colab

La clôture V4 inclut les résultats authentiques du run V4_20261215T184231Z_446ad1 dans outputs/v4-comparison-20261215/intake-complete/results. La page Performances charge son results.csv, ses configurations et sa figure d’apprentissage en plus des trois historiques ci-dessous. Les quatre historiques comportent 50 epochs. Les matrices originales disponibles concernent le test historique V2 et les validations V4.

Les artefacts authentiques importés pour les trois modèles se trouvent désormais dans `models/experiments/final/results/` : `V1`, `V2`, `V3` et `Final_Test_V2`. Les trois historiques contiennent chacun 50 epochs. La page de performances utilise ces sources ; ce répertoire historique ne remplace pas les résultats importés. Voir `docs/TECHNICAL_REPORT.md` pour la provenance et les limites du dataset disponible.

Copier ici les fichiers authentiques du même entraînement :

- `results.csv` : mesures par epoch ;
- `results.png` : courbes exportées par Ultralytics ;
- `confusion_matrix.png` : matrice de confusion du modèle.

La page **Model Performance** les affiche automatiquement. Leur absence est signalée ; aucune mesure de remplacement n’est inventée. Ces fichiers sont ignorés par Git par défaut. Vérifier leur contenu et leur provenance avant de décider de les versionner.
