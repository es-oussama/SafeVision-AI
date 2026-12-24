# Essai webcam physique en sept minutes

Ce protocole reste à exécuter devant votre caméra. Les tests logiciels et le contrôle du navigateur en attente sont consignés dans le rapport de tests.

## Préparer la scène

Ouvrir [SafeVision AI](http://localhost:8501), sélectionner **Fast · V1**, puis **Surveillance en direct**. Garder confiance 0,25, IoU 0,45 et ByteTrack activé. Autoriser la caméra et démarrer. Utiliser une scène de démonstration avec un casque et un gilet disponibles.

## Effectuer les gestes

| Étape | Durée indicative | Action personnelle | Observation à consigner |
|---|---:|---|---|
| 1 | 20 s | Montrer la scène vide | Compteurs, fausses détections et état LIVE |
| 2 | 30 s | Porter casque et gilet, se tourner face puis dos | Boîtes, associations, statut courant, ID |
| 3 | 30 s | Présenter un casque sombre si disponible | Détections et omissions du casque |
| 4 | 30 s | Masquer brièvement un EPI puis le remettre, répéter | État À vérifier, confirmation temporelle et déduplication des événements |
| 5 | 45 s | Marcher, sortir puis revenir, faire un croisement à deux si possible | Ruptures et échanges d’IDs, équipements mal attribués |
| 6 | 45 s | Arrêter cinq secondes et redémarrer, trois fois | Nouvelle session, compteurs distincts, arrêt effectif de la capture |
| 7 | 60 s | Arrêter, sélectionner V4, répéter le déplacement | Qualité observée et latence, mêmes gestes et cadrage |
| 8 | 60 s | Revenir à Fast et bouger continuellement | Retard perceptible, âge des résultats et stabilité |

Une disparition temporaire d’un équipement appelle une vérification. Les associations courantes utilisent les détections de la frame. Les trajectoires représentent des fragments suivis dans une session.

## Enregistrer les preuves

Dans les diagnostics, relever séparément réception des frames, analyses terminées, émissions serveur et présentations navigateur. Reporter une mesure indisponible comme inconnue. Consigner latence, âge du résultat, frames abandonnées et répétées. La file attendue comporte au maximum une frame en attente et une en traitement.

Exporter les diagnostics serveur et navigateur vers D:. Vérifier que leurs identifiants de session correspondent. Remplir la [fiche CSV](../outputs/final-audit-20261220/webcam-physical-test-template.csv) avec le résultat observé de chaque étape.

Si un scénario reste difficile à juger, relever le mode, l’heure et les conditions. Le [protocole détaillé](WEBCAM_MANUAL_TESTS.md) fournit les essais supplémentaires d’occultation, de récupération et de stabilité prolongée.
