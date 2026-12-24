# SafeVision AI V4 — rapport technique de clôture

Revue et mesures du 22 décembre 2026, livraison finalisée le 23 décembre 2026 sur D:. Le développement se termine avec V4 et les quatre modèles conservés. Aucun nouvel entraînement ni changement des poids n’a été effectué. Les annotations et métriques sont explicitement qualifiées d’assistées par IA et provisoires. Aucune signature humaine ni seconde revue humaine n’est créée.

## Application et pipeline

L’application Streamlit bilingue traite images, vidéos et webcam sur CPU avec PyTorch, Ultralytics YOLOv8, OpenCV, PyAV et ByteTrack. Les classes sont Hardhat (0), Person (1), Safety Vest (2). Un gilet doit être identifiable comme vêtement de sécurité distinct. La fluorescence, les bandes réfléchissantes ou un harnais seuls ne suffisent pas. Le modèle ne certifie aucune homologation matérielle.

V1 et V2 utilisent YOLOv8n, V3 et V4 YOLOv8s. Fast utilise 416 pixels dans l’application. Balanced, Detailed et V4 utilisent 640. Balanced/V2 reste le défaut historique. V4 se sélectionne explicitement comme expérimental. Les classes, l’architecture et les empreintes des poids sont contrôlées au chargement.

Les fichiers image sont vérifiés, orientés selon EXIF puis convertis en RGB. Les frames OpenCV BGR rejoignent le même pipeline avec conversion contrôlée. Le réseau reçoit un letterbox carré avec rect=False. Les coordonnées exportées restent celles de la source. Une frame originale n’est pas préredimensionnée pour fabriquer une référence.

## Données et entraînement déjà réalisé

Le corpus historique contient 2 799 images carrées de 640 pixels et 16 840 boîtes. Les 146 labels vides, les dix coïncidences de boîtes multiclasses et les familles de sources communes aux splits sont documentés. Les mosaïques préencodées et les variantes d’une même scène limitent la séparation historique. Les originaux et sauvegardes restent intacts.

Le corpus V4 expérimental contient 988 images, réparties en 861 train et 127 validation, avec 4 586 boîtes, dont 1 343 Hardhat, 1 958 Person et 1 285 Safety Vest. Deux collections principales alimentent ces splits, avec un changement de domaine entre train et validation. Les annotations restent provisoires. Aucune image négative entièrement vide n’appartient à ce corpus V4. Les données retenues, exclusions, crédits et licences figurent dans les rapports dataset et sources.

Le run V4_20261215T184231Z_446ad1 a achevé 50 epochs sur Tesla T4. Il part du YOLOv8s standard COCO, avec 640 pixels, batch 16, AdamW, lr0 0,001, seed 42, patience 0 et mosaic 0,5. Le best est sélectionné sur la validation du run. Le meilleur mAP50–95 consigné pendant l’apprentissage vaut 55,605 % à l’epoch 35. L’évaluation Colab séparée du best donne mAP50 81,9505 % et mAP50–95 54,7781 % sur 127 images. Ces nombres proviennent du run archivé et de son protocole. Les historiques V1–V3 et les notebooks assainis restent consultables.

## Revue des 28 originaux en deux passes IA

Les 28 originaux ont été examinés à nouveau. Vingt-six ont été affichés directement. Les deux grands originaux ont été parcourus par aperçu et 27 tuiles natives couvrant toute leur surface. Les 16 détails ambigus ont été vus sans boîtes ni libellés. Une seconde passe du même assistant a comparé les annotations aux pixels, puis contrôlé automatiquement classes, dimensions, coordonnées, attributs, doublons, relations et empreintes. Aucune prédiction YOLO n’a servi à décider des annotations. Le fichier corrigé est distinct des originaux et du fichier de travail humain.

Cinq régions orange représentent le même tee-shirt sans manches à encolure fermée, observé sous plusieurs angles. Elles sont retirées de Safety Vest, avec leurs anciennes boîtes et leurs motifs conservés dans le journal des changements. Les relations correspondantes sont retirées. Deux casques blancs auparavant ignorés deviennent évaluables. Six boîtes Person incluent maintenant le pixel supérieur de leur casque attribué. Les deux corrections visuelles antérieures, main de l’opérateur et panneau latéral du gilet jaune, sont conservées. Aucun nouvel objet supplémentaire clairement identifiable n’a été trouvé.

La référence révisée contient 139 régions, dont 130 objets évaluables, répartis en 47 Hardhat, 61 Person et 22 Safety Vest. Les 9 zones ignorées comprennent quatre casques et cinq gilets indéterminables. Les six scènes sans cible identifiable ont été revues. V01 de la première image conserve mot pour mot la justification donnée par l’utilisateur. Les autres décisions sont celles de l’IA. Les statuts JSON restent draft et les champs humains restent nuls. Deux passes du même assistant ne constituent pas une revue indépendante.

Le SHA-256 de la référence utilisée est `1bf0b4e073546557220399e5d58bd454045a10fe749371991eacaea4b9660b17`. Elle a été scellée avant les 224 nouveaux forwards réels. Les 28 images et leurs annotations originales, le fichier humain de travail et les quatre poids conservent leurs empreintes. Le contrat JavaScript de l’outil accepte le JSON comme brouillon et le refuse en validation humaine stricte.

| Image | Objet | Décision IA ou décision utilisateur conservée | Justification |
| --- | --- | --- | --- |
| 1 | V01 | keep_indeterminate_ignored | Le vêtement semble fluorescent, mais sa faible résolution et son occultation partielle ne permettent pas de confirmer qu'il s'agit d'un véritable gilet de sécurité. |
| 6 | V02 | keep_indeterminate_ignored | Petit vêtement fluorescent en arrière-plan ; la nature gilet n’est pas suffisamment résolue. |
| 10 | V01 | keep_indeterminate_ignored | Fragment orange au bord ; nature et étendue du gilet incertaines, ne pas valider automatiquement. |
| 14 | H05 | keep_indeterminate_ignored | La tête est identifiable dans la scène mais les quelques pixels et le flou ne permettent pas de distinguer de façon fiable la calotte et les limites d’un véritable casque. Région Hardhat indéterminable ignorée, sans affirmer présence ou absence de casque. |
| 16 | V01 | exclude_non_target_garment | Le vêtement présente une encolure fermée, un tissu continu et une coupe de tee-shirt sans manches. Les vues de face, de dos et de côté de cette série sont cohérentes. Les bandes réfléchissantes seules ne justifient pas la classe Safety Vest selon la convention retenue. Décision visuelle IA provisoire. |
| 16 | H04 | keep_indeterminate_ignored | La tête est identifiable dans la scène mais les quelques pixels et le flou ne permettent pas de distinguer de façon fiable la calotte et les limites d’un véritable casque. Région Hardhat indéterminable ignorée, sans affirmer présence ou absence de casque. |
| 16 | H05 | include_ai_identifiable_hardhat | Le gros plan sans boîte montre une calotte blanche et un bord au-dessus du visage, compatibles avec un casque de sécurité identifiable. Limites existantes conservées. Objet très petit, décision IA provisoire sans validation humaine. |
| 17 | V01 | exclude_non_target_garment | Le vêtement présente une encolure fermée, un tissu continu et une coupe de tee-shirt sans manches. Les vues de face, de dos et de côté de cette série sont cohérentes. Les bandes réfléchissantes seules ne justifient pas la classe Safety Vest selon la convention retenue. Décision visuelle IA provisoire. |
| 17 | H04 | include_ai_identifiable_hardhat | Le gros plan sans boîte montre une calotte blanche et un bord au-dessus du visage, compatibles avec un casque de sécurité identifiable. Limites existantes conservées. Objet très petit, décision IA provisoire sans validation humaine. |
| 17 | V02 | keep_indeterminate_ignored | Vêtement presque entièrement masqué ; le type gilet ne peut être certifié visuellement ici. |
| 18 | V01 | exclude_non_target_garment | Le vêtement présente une encolure fermée, un tissu continu et une coupe de tee-shirt sans manches. Les vues de face, de dos et de côté de cette série sont cohérentes. Les bandes réfléchissantes seules ne justifient pas la classe Safety Vest selon la convention retenue. Décision visuelle IA provisoire. |
| 19 | H04 | keep_indeterminate_ignored | La tête est identifiable dans la scène mais les quelques pixels et le flou ne permettent pas de distinguer de façon fiable la calotte et les limites d’un véritable casque. Région Hardhat indéterminable ignorée, sans affirmer présence ou absence de casque. |
| 19 | H05 | keep_indeterminate_ignored | La tête est identifiable dans la scène mais les quelques pixels et le flou ne permettent pas de distinguer de façon fiable la calotte et les limites d’un véritable casque. Région Hardhat indéterminable ignorée, sans affirmer présence ou absence de casque. |
| 21 | V01 | exclude_non_target_garment | Le vêtement présente une encolure fermée, un tissu continu et une coupe de tee-shirt sans manches. Les vues de face, de dos et de côté de cette série sont cohérentes. Les bandes réfléchissantes seules ne justifient pas la classe Safety Vest selon la convention retenue. Décision visuelle IA provisoire. |
| 25 | V01 | exclude_non_target_garment | Le vêtement présente une encolure fermée, un tissu continu et une coupe de tee-shirt sans manches. Les vues de face, de dos et de côté de cette série sont cohérentes. Les bandes réfléchissantes seules ne justifient pas la classe Safety Vest selon la convention retenue. Décision visuelle IA provisoire. |
| 28 | V01 | keep_indeterminate_ignored | Équipement orange spécialisé, possiblement gilet de flottabilité ; ne pas certifier la classe gilet haute visibilité industriel. |


[Comparaison annotée](../outputs/final-ai-validation-20261222/gallery/index.html) · [Revue des 16 régions sans boîtes](../outputs/final-ai-validation-20261222/review/index.html) · [JSON corrigé](../outputs/final-ai-validation-20261222/annotations-ai-corrected.json)

## Conditions communes et métriques

V1–V4 sont tous évalués à 640 × 640, CPU FP32, quatre threads, sans suivi, sans augmentation, NMS class-aware IoU 0,45 et max_det 300. La Precision, le Recall et le F1 utilisent confiance 0,25 et correspondance IoU 0,50, avec un appariement par classe, en ordre décroissant de confiance et une seule prédiction par objet. Les doubles détections comptent comme FP. Les prédictions non appariées recouvrant une zone ignorée de même classe sont exclues au seuil évalué.

Les AP utilisent un second passage réel à confiance minimale 0,001 et les dix seuils IoU de 0,50 à 0,95 par pas de 0,05. L’intégration à 101 niveaux de rappel utilise compute_ap de la version installée d’Ultralytics. La mAP est la moyenne des trois AP de classe. P/R/F1 globaux utilisent les comptages micro. Les AP, P/R/F1 de classe et comptages sont conservés séparément. La convention d’appariement et les zones ignorées sont propres à cet évaluateur documenté, ce qui limite les comparaisons directes avec d’autres évaluateurs.

| Modèle | TP | FP | FN | Precision | Recall | F1 | mAP50 | mAP50–95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V1 | 74 | 31 | 56 | 70,48 % | 56,92 % | 62,98 % | 54,46 % | 29,21 % |
| V2 | 76 | 24 | 54 | 76,00 % | 58,46 % | 66,09 % | 55,16 % | 28,81 % |
| V3 | 74 | 20 | 56 | 78,72 % | 56,92 % | 66,07 % | 56,35 % | 33,26 % |
| V4 | 77 | 27 | 53 | 74,04 % | 59,23 % | 65,81 % | 61,63 % | 38,70 % |


| Modèle | Classe | Objets | TP | FP | FN | Precision | Recall | F1 | AP50 | AP50–95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V1 | Hardhat | 47 | 24 | 4 | 23 | 85,71 % | 51,06 % | 64,00 % | 53,44 % | 28,77 % |
| V1 | Person | 61 | 35 | 10 | 26 | 77,78 % | 57,38 % | 66,04 % | 63,99 % | 29,26 % |
| V1 | Safety Vest | 22 | 15 | 17 | 7 | 46,88 % | 68,18 % | 55,56 % | 45,95 % | 29,60 % |
| V2 | Hardhat | 47 | 26 | 3 | 21 | 89,66 % | 55,32 % | 68,42 % | 57,30 % | 30,43 % |
| V2 | Person | 61 | 37 | 10 | 24 | 78,72 % | 60,66 % | 68,52 % | 66,67 % | 32,10 % |
| V2 | Safety Vest | 22 | 13 | 11 | 9 | 54,17 % | 59,09 % | 56,52 % | 41,53 % | 23,89 % |
| V3 | Hardhat | 47 | 25 | 4 | 22 | 86,21 % | 53,19 % | 65,79 % | 53,99 % | 33,18 % |
| V3 | Person | 61 | 34 | 5 | 27 | 87,18 % | 55,74 % | 68,00 % | 62,87 % | 34,70 % |
| V3 | Safety Vest | 22 | 15 | 11 | 7 | 57,69 % | 68,18 % | 62,50 % | 52,20 % | 31,89 % |
| V4 | Hardhat | 47 | 25 | 8 | 22 | 75,76 % | 53,19 % | 62,50 % | 55,90 % | 33,99 % |
| V4 | Person | 61 | 36 | 4 | 25 | 90,00 % | 59,02 % | 71,29 % | 69,46 % | 44,14 % |
| V4 | Safety Vest | 22 | 16 | 15 | 6 | 51,61 % | 72,73 % | 60,38 % | 59,54 % | 37,97 % |


V4 obtient les meilleures mAP50 (61,63 %) et mAP50–95 (38,70 %), ainsi que le Recall micro le plus élevé de ce lot. V3 a la meilleure Precision micro. V2 a le F1 micro le plus élevé, avec une différence très faible face à V3 et V4. Les résultats par classe nuancent le choix. V4 a le meilleur F1 Person et Recall Safety Vest, mais huit FP Hardhat et quinze FP Safety Vest. V2 a le meilleur F1 Hardhat et V3 le meilleur F1 Safety Vest. Ces effectifs ne permettent pas de conclure à une supériorité statistique générale de V4.

![Métriques globales](../outputs/final-ai-validation-20261222/figures/independent28-global.png)

![AP par classe](../outputs/final-ai-validation-20261222/figures/independent28-class-ap.png)

## Différences entre les évaluations

La validation Colab appartient au dataset d’apprentissage et sert à sélectionner le best. Le diagnostic de 30 frames compte 140 objets provisoires provenant de trois vidéos, avec des vues corrélées et des sélections ciblées sur les difficultés. Il utilise les profils natifs, dont V1 à 416 pixels. V4 y obtient 121 TP, 1 FP, 19 FN et F1 92,37 %. Les 28 photographies ont d’autres sources, plus de petites cibles et d’occultations, et utilisent toutes 640 pixels. Les trois protocoles ne s’agrègent pas.

La référence précédente des 28 photos comptait 128 objets évaluables et 16 zones ignorées. La révision évalue deux casques de plus et cesse de neutraliser cinq hauts orange classés hors cible. Elle augmente donc les FN possibles et révèle des FP gilet auparavant ignorés. Le changement de scores résulte de la référence corrigée. Les poids, seuils et conditions sont identiques. Les anciennes références, prédictions et métriques sont conservées.

| Modèle | F1 ancienne référence 128 objets | F1 référence révisée 130 objets | FP avant | FP après |
| --- | --- | --- | --- | --- |
| V1 | 64,63 % | 62,98 % | 27 | 31 |
| V2 | 67,56 % | 66,09 % | 21 | 24 |
| V3 | 67,58 % | 66,07 % | 17 | 20 |
| V4 | 67,84 % | 65,81 % | 22 | 27 |


Les empreintes fichier et pixels ne trouvent aucun doublon exact des 28 photos dans les 988 images du corpus V4. Les audits historiques des anciennes données sont conservés. La réserve représente six groupes de sources avec des séries corrélées. Les sources cachées, transformations et préentraînements ne peuvent pas être exclus par des SHA seuls. Ce lot a été inspecté et évalué à plusieurs reprises. Il constitue une réserve hors entraînement accessible, avec référence IA, et ne constitue plus un test aveugle inédit ni une validation humaine indépendante.

## Cas difficiles et incertitudes restantes

| Classe | Attribut | Valeur | TP | FN | Support | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| Person | relative_area | lt_0.01 | 10 | 18 | 28 | 35,71 % |
| Person | occlusion | heavy | 3 | 12 | 15 | 20,00 % |
| Safety Vest | occlusion | partial | 8 | 4 | 12 | 66,67 % |
| Hardhat | helmet_color | dark | 3 | 1 | 4 | 75,00 % |
| Person | orientation | back | 16 | 5 | 21 | 76,19 % |


V4 retrouve trois des quatre casques sombres du lot photographique et manque H02 de commons-dark-helmet-dali. V1–V3 en retrouvent quatre sur quatre. Dans les dix occurrences corrélées de casque sombre du diagnostic vidéo antérieur, V4 donne 0/10, V1 5/10, V2 1/10 et V3 2/10. Un export vidéo suivi montre toutefois un casque sombre détecté à la frame 384 et manqué aux frames 0 et 576. La performance varie donc avec la vue et l’instant. Ces supports sont petits et leurs taux ne généralisent pas à tous les casques noirs.

Les personnes éloignées, les conducteurs derrière vitres, les occultations fortes et les équipements partiellement visibles restent difficiles. Les deux petits casques rendus évaluables sont manqués à confiance 0,25. Les limites de quelques pixels ont un effet sensible à IoU 0,50–0,95. Les neuf régions ignorées et les décisions de coupe vestimentaire restent documentées comme incertitudes de référence IA. Aucun taux de précision vidéo exhaustif, IDF1 ou MOTA n’est annoncé sans annotations correspondantes.

![Deux lots de casques sombres](../outputs/final-ai-validation-20261222/figures/dark-helmets.png)

## Associations et conformité

| Modèle | Liens TP | Liens FP | Liens FN | Liens attendus | EPI non associés |
| --- | --- | --- | --- | --- | --- |
| V1 | 34 | 15 | 35 | 69 | 11 |
| V2 | 35 | 12 | 34 | 69 | 6 |
| V3 | 37 | 15 | 32 | 69 | 3 |
| V4 | 38 | 21 | 31 | 69 | 5 |


| Modèle | Conforme corroboré à IoU 0,50 | Conforme non entièrement corroboré | Conforme avec région ignorée |
| --- | --- | --- | --- |
| V1 | 11 | 11 | 0 |
| V2 | 9 | 9 | 1 |
| V3 | 11 | 10 | 1 |
| V4 | 12 | 15 | 1 |


Les relations attendues portent sur 69 liens personne–équipement évaluables. Une mauvaise détection, une boîte sous IoU 0,50 ou une attribution différente peuvent rendre un lien FP. Le détail par lien indique la cause mesurable. L’absence d’un objet dans la référence ignorée ne prouve pas son absence physique.

Conforme détecté signifie qu’une personne reçoit un casque et un gilet détectés puis associés. Ce statut dépend donc des FP, FN et des limites de localisation. Les autres statuts demandent une vérification et ne certifient pas l’absence d’équipement. Une disparition brève ne devient pas automatiquement une non-conformité certaine. Les événements temporels sont temporisés et dédupliqués par piste, avec réarmement possible après récupération confirmée. Les ID sont propres à une session. Les pistes observées comptent des fragments et peuvent excéder le nombre réel de travailleurs.

## Mesures CPU et vidéos réelles

| Modèle | Résolution native | Réseau moyen (ms) | Analyse moyenne (ms) | FPS analyse |
| --- | --- | --- | --- | --- |
| V1 | 416 | 59.78 | 144.08 | 6.94 |
| V2 | 640 | 123.82 | 219.2 | 4.56 |
| V3 | 640 | 313.02 | 415.99 | 2.4 |
| V4 | 640 | 294.75 | 391.63 | 2.55 |


Le benchmark CPU archivé a réellement mesuré 72 analyses par modèle après échauffement, sur six images, avec rotations de l’ordre de passage. Les profils gardent leurs résolutions natives. Les temps d’analyse incluent association et dessin, avec chargement, décodage, interface et exports exclus. Ces FPS ne sont pas les FPS physiques de webcam et ne constituent pas une comparaison de latence contrôlée à résolution identique.

Les douze passages comparatifs antérieurs couvrent les trois clips, soit 1 075 frames par modèle et 4 300 analyses, avec suivi désactivé. Les sorties MP4, JSON et CSV sont archivées. Toutes les frames, la cadence, la durée vidéo et la piste audio source disponible sont conservées. L’écart maximal de durée mesuré est inférieur à 0,025 ms. Les vidéos intégrales ne disposent pas d’une référence exhaustive permettant de calculer leurs Precision et Recall.

Le premier passage V2/video3 contient des pauses de 222,33 et 2 350,81 secondes, de cause indéterminée. Le nouveau passage ciblé de 577 frames a donné 203,75 secondes et 2,83 FPS mural, avec les mêmes comptages et associations. Les deux mesures restent conservées. Un premier encodage 4K a échoué, puis la reprise aux mêmes paramètres a produit un export complet vérifié. La cause précise reste inconnue.

La campagne réelle V4 avec ByteTrack a ensuite analysé 1 075 frames, avec trois sessions distinctes. Les mesures archivées sont les suivantes.

| Vidéo | Frames | Pistes observées | Personnes cumulées | Événements | Temps mural (s) | Écart durée (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| istock | 292 | 1 | 297 | 1 | 99.16 | 0.0 |
| video2 | 206 | 2 | 412 | 1 | 196.58 | 0.0 |
| video3 | 577 | 3 | 1013 | 2 | 286.71 | 0.024066 |


Les exemples exportés ont été examinés. Dans video3, une piste droite T0002 devient T0003 après une rupture. Les deux événements de T0003 correspondent à des observations d’équipement différentes après récupération. Le suivi ne garantit donc pas une identité permanente. Les scènes vides, objets manqués, gilets non associés et retours d’équipement sont décrits dans les reçus et le rapport vidéo.

## Configuration recommandée

| Utilisation | Configuration | Justification et limite |
| --- | --- | --- |
| Image | V4, 640, confiance 0,25, NMS 0,45 | Meilleures AP de ce lot, inspecter casques sombres et FP gilet |
| Vidéo hors ligne | V4, 640, N=1, mêmes seuils | Version V4 retenue, sorties complètes, suivi disponible avec fragmentation possible |
| Webcam CPU | Fast/V1, 416, ByteTrack actif | Meilleure latence native mesurée, test physique personnel nécessaire |
| Alternative compacte | Balanced/V2, 640 | Meilleur F1 micro de ce lot à 0,25, défaut historique conservé |
| Priorité Precision | Detailed/V3, 640 | Meilleure Precision micro à 0,25, latence CPU supérieure à Fast |


Ces choix n’utilisent aucun nouveau réglage optimisé sur la réserve. Les seuils restent fixés. Aucun modèle V5 ni entraînement supplémentaire n’est prévu.

## Vérifications logicielles et test physique personnel

La dernière exécution complète contient 370 enregistrements JUnit, zéro échec, zéro erreur et zéro test ignoré.

Le navigateur réel a vérifié 24 combinaisons de pages, langues et thèmes, les quatre modèles et quatre exports image téléchargés.

Les tests existants couvrent associations, statuts, classes, chargement des quatre modèles, sessions distinctes, files vidéo/webcam bornées, exports et interface bilingue. La nouvelle révision IA doit accepter son propre sceau, refuser l’ancien sceau et rester refusée par le mode humain strict. Les fichiers JUnit, téléchargements et reçus précisent le périmètre réellement exécuté.

La caméra physique n’a pas été ouverte par l’assistant. Les FPS de capture et d’affichage physiques restent inconnus. Le protocole personnel demande une scène vide, face/dos, EPI disponibles, occultation brève, sortie/retour, arrêt/reprise et une courte comparaison V4. Marquer non réalisables les essais sans casque sombre, sans gilet ou sans seconde personne. Exporter les deux diagnostics après une session réelle et vérifier leurs identifiants. [Protocole de sept minutes](WEBCAM_QUICK_TEST_FR.md). Les cases de résultats physiques restent non renseignées.

## Reproduction et livraison

Lancer `run.ps1` depuis le dossier du projet sur D:, puis ouvrir http://localhost:8501. L’installation neuve utilise Python 3.11 x64, scripts/setup.ps1 et requirements-lock.txt, avec caches et temporaires sur le volume du projet. L’environnement .venv n’est pas inclus. Un démarrage dans la copie livrée est contrôlé avec l’environnement existant. Une installation sur une machine vierge n’a pas été exécutée.

Les nouveaux résultats, références, décisions, vues et graphiques sont dans outputs/final-ai-validation-20261222. Les grandes archives originales restent sur D: et leurs registres sont livrés. L’archive finale contient code, quatre modèles et poids historiques, notebooks assainis sans exécution, documentation des datasets, statistiques et visualisations, preuves, rapports et scénario de soutenance. La suite historique complète peut demander les fixtures du workspace original.

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_final_models.py --ai-reviewed-provisional --reference outputs/final-ai-validation-20261222/annotations-ai-corrected.json --reference-seal outputs/final-ai-validation-20261222/reference-seal.json --validate-only
# Pour répéter les 224 forwards, choisir un NOUVEAU dossier de résultats
.\.venv\Scripts\python.exe scripts/evaluate_final_models.py --ai-reviewed-provisional --reference outputs/final-ai-validation-20261222/annotations-ai-corrected.json --reference-seal outputs/final-ai-validation-20261222/reference-seal.json --output outputs/independent28-reproduction
```

[Résultats globaux CSV](../outputs/final-ai-validation-20261222/independent28-controlled640/global-metrics.csv) · [Par classe CSV](../outputs/final-ai-validation-20261222/independent28-controlled640/class-metrics.csv) · [Rapport dataset](FINAL_DATASET_REPORT.md) · [Sources et licences](FINAL_SOURCES_AND_LICENSES.md) · [Guide](USER_GUIDE_FR.md) · [Soutenance](DEFENSE_DEMO_FR.md)
