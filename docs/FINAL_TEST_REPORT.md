# Rapport des tests de clôture V4

État du 22 décembre 2026. Les preuves du 20 décembre sont conservées et les nouveaux journaux appartiennent au dossier final-ai-validation-20261222.

La dernière exécution complète contient 370 enregistrements JUnit, zéro échec, zéro erreur et zéro test ignoré.

Le navigateur réel a vérifié 24 combinaisons de pages, langues et thèmes, les quatre modèles et quatre exports image téléchargés.

La copie livrée a chargé réellement les quatre checkpoints copiés et affiché cinq pages hors webcam sans exception, avec les métriques révisées en français et en anglais. Le contrôle utilise l’environnement existant du projet. Une installation neuve sur une autre machine reste une procédure documentée.

Le nouveau calcul comprend 224 forwards réels sur les originaux, soit 28 × 4 × 2 seuils de confiance. Les hooks contrôlent la forme 1×3×640×640, CPU, FP32 et quatre threads. Les métriques globales, par classe, par objet et par condition sont recalculées sur la référence corrigée scellée avant inférence.

Le contrat de l’outil accepte le JSON corrigé comme brouillon et le refuse en mode humain strict. Les tests de régression vérifient le sceau distinct, les empreintes des images, l’intégrité des poids publiés, les appariements, doublons et régions ignorées. Les champs humains restent nuls.

Les 12 passages vidéo comparatifs antérieurs, le passage ciblé V2/video3 et les trois vidéos V4 avec ByteTrack constituent les preuves vidéo existantes, sans nouvelle prétention de précision sur des frames non annotées. Les exports conservent les durées, cadences, frames et l’audio disponible. La rupture de piste et l’échec initial d’encodage 4K restent documentés.

Les scénarios logiciels de webcam incluent callbacks, session, file bornée et interface au repos. Aucun de ces contrôles ne mesure la capture et l’affichage d’une caméra physique. Les essais personnels sont non exécutés par l’assistant. Les cas sans matériel, sans casque sombre ou sans seconde personne doivent être marqués non réalisables par l’utilisateur.

[JUnit](../outputs/final-ai-validation-20261222/qa-complete.xml) · [Contrôle du contrat JSON](../outputs/final-ai-validation-20261222/annotation-contract-check.json) · [Rapport navigateur](../outputs/final-ai-validation-20261222/browser/browser-report.json) · [Copie livrée](../outputs/final-ai-validation-20261222/packaged-app-check.json) · [Protocole webcam](WEBCAM_QUICK_TEST_FR.md)
