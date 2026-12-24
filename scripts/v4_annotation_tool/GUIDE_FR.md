# Annotation humaine à l'aveugle — SafeVision V4

**État livré : 30 images non annotées. Aucune vérité terrain humaine n'a été créée ou validée par le script.** Les PNG sont des copies identiques des originaux, sans prédictions ni boîtes préremplies. Ne consultez pas les sorties V3 avant votre premier passage.

## Ouvrir et conserver son travail

1. Conservez ensemble `annotation.html`, `annotation.js`, `annotation.css` et le dossier `images`. Ouvrez `annotation.html` dans un navigateur récent. L'outil fonctionne depuis le disque, sans serveur, CDN ou accès réseau.
2. Le travail vit uniquement dans la mémoire de cet onglet. **Exporter le travail JSON** demande un téléchargement au navigateur. Vérifiez le fichier téléchargé, sa date et sa taille ; l'outil ne peut pas garantir que le navigateur a effectivement écrit le fichier. Choisissez un disque avec assez d'espace — **D: sur ce poste**, où C: a déjà saturé. Utilisez l'option du navigateur demandant l'emplacement de téléchargement ou « Enregistrer sous » si nécessaire. L'avertissement de fermeture reste actif après une demande d'export : contrôlez votre fichier avant de quitter. Aucun autosave, stockage local ou envoi serveur.
3. Exportez souvent, avant de changer de poste et avant de fermer. Pour reprendre, choisissez **Importer un travail JSON**. Le fichier doit appartenir à ces 30 mêmes images : identité, dimensions et empreintes sont contrôlées. L'import ne remplace jamais les pixels.
4. Un seul original est affiché à la fois. Le navigateur gère ses caches ; l'outil ne prétend pas borner toute sa mémoire. Le sélecteur et les boutons précédent/suivant conservent les annotations en mémoire.

## Convention commune avant de commencer

L'équipe doit écrire sa règle commune dans le premier volet et l'enregistrer **avant toute soumission**. Fixez notamment si **Safety Vest** comprend uniquement un gilet haute visibilité couvrant le torse, ou aussi certains harnais/bandes réfléchissantes seuls. N'adoptez jamais automatiquement le sens choisi par YOLO. Documentez les cas limites et appliquez la même définition aux 30 images.

Le champ libre `annotation_policy` est initialement null. Il se verrouille dès qu'une image est soumise ou vérifiée. Changer la règle nécessite de remettre toutes les images signées en brouillon et de les réexaminer selon la nouvelle règle. La convention est conservée dans le JSON et exigée par la future évaluation.

Classes fixes : **0 Hardhat** (casque), **1 Person** (personne), **2 Safety Vest** (selon la convention humaine). Ne créez aucune classe « NoHelmet » ou « NoVest ».

## Dessiner et décrire chaque objet visible

1. Examinez l'original entier : premier plan, fond, bords, zones sombres, personnes de dos et objets au sol. Les raisons historiques de sélection des images sont conservées comme provenance dans le JSON ; elles ne sont pas des erreurs humaines confirmées et ne doivent pas guider vos boîtes.
2. Choisissez la classe, puis **Dessiner une boîte** : glissez d'un coin à l'autre. Vous pouvez dessiner dans une boîte existante (par exemple un casque dans une personne). Tracez une boîte serrée sur **l'étendue visible**, sans inventer les parties cachées. Le seuil technique minimum du dessin est un pixel original de largeur et de hauteur ; les coordonnées numériques peuvent être fractionnaires.
3. Pour ajuster : passez à **Sélectionner / déplacer**, choisissez la boîte dans la liste ou sur l'image, déplacez son centre ou un des quatre coins. Les champs x1/y1/x2/y2 permettent un ajustement numérique, avec **Appliquer les coordonnées**. Le zoom 150–400 % et le défilement aident les petits détails. Redimensionner la fenêtre ne change pas les coordonnées originales.
4. Renseignez les tags humains : occultation (inconnue / aucune vérifiée / partielle / forte), orientation de la personne, couleur du casque (sombre/noir, claire, autre, inconnue), troncature au bord (inconnue / oui / non vérifié). Les valeurs restent **unknown** tant que vous n'avez pas décidé ; l'outil ne déduit ni couleur claire, ni absence d'occultation ou de troncature.
5. Si la classe ou les limites restent indécidables, discutez le cas. À défaut de résolution, dessinez une zone de la classe envisagée avec **ignore=true**, et écrivez la justification dans la note de l'objet ou de l'image. Une zone ignorée reste un objet présent : elle ne rend pas une image vide. Ne cochez pas ignore pour cacher une détection difficile mais identifiable.
6. Supprimez une boîte via son bouton ou la touche Suppr hors des champs texte. **Annuler la dernière action** restaure jusqu'à 50 actions en mémoire. Vérifiez l'état affiché après une annulation.

Une faible visibilité signifie « non déterminable », pas une absence réelle d'EPI. Un casque au sol doit être annoté s'il est identifiable ; sa présence n'atteste pas le port par une personne. Les boîtes de détection ne suffisent pas à inférer une conformité réelle.

Les relations personne–EPI sont facultatives pour l'évaluation de détection. Leur volet commence à **non renseignées (null)**. Cochez-le seulement pour un travail humain explicite : liste vide si aucune relation humaine n'est retenue, ou liens entre identifiants existants, avec un seul propriétaire par EPI. Aucune attribution automatique. L'absence d'une relation n'est pas une preuve d'équipement non porté.

## Soumettre puis faire une seconde revue

1. Une image intacte conserve `objects=null` et reste **non annotée**. Le bouton **Commencer cette image sans boîte** ouvre seulement un brouillon `objects=[]` ; il ne crée pas un négatif confirmé.
2. Après le premier passage complet, renseignez le nom de l'annotateur et cochez la revue de tous les objets visibles. Si aucun objet des trois classes n'est présent, même ignoré, cochez explicitement la confirmation d'image vide. Sinon ce champ devient false à la soumission.
3. **Soumettre cette image** inscrit le nom et une date ISO avec fuseau. Les boîtes invalides, doublons exacts ou zones ignorées sans justification bloquent la soumission. Exportez et transmettez le fichier à un **second humain distinct**.
4. Le second relecteur importe ce travail et contrôle réellement chaque original, chaque boîte, la classe, les tags, les omissions et les zones ignorées selon la convention commune. Il renseigne son propre nom, coche l'attestation et clique **Valider la seconde revue** image par image.
5. Toute modification d'une image signée la remet en **draft**, retire ses signatures, et exige une nouvelle soumission puis une nouvelle seconde revue. Une correction découverte par le relecteur doit être reprise avec l'annotateur, puis resignée.
6. Exportez le JSON final quand les 30 images sont verified. Les noms et dates constituent une barrière de procédure, **pas une preuve informatique ou cryptographique de la qualité de la revue humaine**. Ne signez jamais pour une autre personne ni avant d'avoir effectué la revue.

## Limites et futur contrôle

Ce paquet contient 18 frames espacées et 12 frames ajoutées à partir de déclencheurs du modèle de référence. Les images sont corrélées à trois clips et sélectionnées pour le diagnostic/développement. **Ce n'est pas un jeu de test indépendant pour V4.** Il faut un autre ensemble indépendant pour annoncer une généralisation ou comparer des modèles après optimisation sur ces images.

Les métriques officielles seront refusées sur le template vierge, les brouillons, les soumissions non revues, les signatures identiques, les boîtes invalides ou une convention absente. Les champs null ne doivent jamais être transformés automatiquement en labels négatifs. Le contrat exact, notamment la gestion des zones ignorées, se trouve dans `V4_ANNOTATION_SCHEMA.md`.
