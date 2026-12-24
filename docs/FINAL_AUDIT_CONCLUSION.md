# Bilan définitif SafeVision AI V4

Clôture du développement et livraison finalisée le 23 décembre 2026, après la revue du 22 décembre. La livraison comprend V1–V4, les résultats réels et la revue corrigée assistée par IA. Aucun nouvel entraînement, aucune V5 et aucun changement de poids.

| Élément | État vérifié | Limite |
| --- | --- | --- |
| 28 originaux | Deux passes IA, 16 ambiguïtés examinées, JSON corrigé distinct | Aucune revue humaine indépendante créée |
| Annotations | 130 objets évaluables, 9 régions ignorées, 6 arrondis corrigés | Statut draft, décisions IA provisoires |
| Évaluation | 224 forwards réels, paramètres identiques, métriques globales et par classe | Petit lot, séries corrélées, référence IA |
| Vidéos | 12 comparaisons complètes et 1 075 frames V4 suivies archivées | Trajectoires fragmentables, annotations vidéo exhaustives absentes |
| Application | Quatre modèles sélectionnables, données Performances actualisées, exports conservés | Balanced reste le défaut, V4 expérimental |
| Webcam | Interface et protocole préparés | Gestes, matériel et FPS physiques à vérifier personnellement |


| Modèle | TP | FP | FN | Precision | Recall | F1 | mAP50 | mAP50–95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V1 | 74 | 31 | 56 | 70,48 % | 56,92 % | 62,98 % | 54,46 % | 29,21 % |
| V2 | 76 | 24 | 54 | 76,00 % | 58,46 % | 66,09 % | 55,16 % | 28,81 % |
| V3 | 74 | 20 | 56 | 78,72 % | 56,92 % | 66,07 % | 56,35 % | 33,26 % |
| V4 | 77 | 27 | 53 | 74,04 % | 59,23 % | 65,81 % | 61,63 % | 38,70 % |


V4 est retenu pour images et vidéo hors ligne grâce à ses meilleures mAP sur la référence assistée par IA. V3 maximise la Precision micro à 0,25. V2 garde une légère avance en F1 micro. Fast/V1 est recommandé pour la webcam CPU sur la base des latences natives mesurées. Aucun de ces résultats ne prouve une supériorité universelle.

Les casques sombres, les petits objets et les occultations restent difficiles. Le casque noir de la photo Dali est manqué par V4. Ses quinze FP Safety Vest indiquent notamment des confusions vestimentaires. Ne pas présenter les statuts comme une certification de sécurité.

Le dossier est livré pour une soutenance qui annonce clairement la nature assistée par IA et provisoire des annotations. Aucune manipulation d’import/export supplémentaire n’est exigée pour cette clôture. Le mode strict reste disponible et exige de vraies revues humaines si une validation scientifique humaine est souhaitée ultérieurement.

La seule validation fonctionnelle personnelle encore prévue concerne la caméra physique. Exécuter le protocole rapide, enregistrer les observations et marquer les scénarios impossibles. Elle ne figure pas parmi les résultats déjà obtenus. Les conditions de diffusion de chaque média restent décrites dans le registre des sources.

[Rapport technique](TECHNICAL_REPORT.md) · [Rapport des tests](FINAL_TEST_REPORT.md) · [Webcam](WEBCAM_QUICK_TEST_FR.md) · [Revue IA](HUMAN_REVIEW_28_FR.md) · [Guide](USER_GUIDE_FR.md) · [Soutenance](DEFENSE_DEMO_FR.md)
