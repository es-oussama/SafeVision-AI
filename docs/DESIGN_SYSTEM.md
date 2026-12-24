# SafeVision AI V3 — Design system

## Direction produit

Une application d’inspection industrielle : les images et les actions guident la composition ; les résultats restent traçables. L’accueil utilise une photographie de domaine et trois modes visuels. Les espaces image, vidéo et direct donnent la priorité au contenu analysé, avec les résultats à côté. Les mesures scientifiques et la pédagogie ont leur espace propre. Le moteur reste indépendant de cette présentation.

## Tokens et typographie

Les couleurs partagées sont définies dans `src/ui/design.py`. Les styles consomment les variables sémantiques `--sv-bg`, `--sv-surface`, `--sv-raised`, `--sv-text`, `--sv-muted`, `--sv-border`, `--sv-blue`, `--sv-success-text` et `--sv-warning-text`.

| Rôle | Clair | Sombre |
|---|---|---|
| Fond | `#F8FAFC` | `#090F1C` |
| Surface | `#FFFFFF` | `#141D2D` |
| Surface secondaire | `#F1F5F9` | `#1B2940` |
| Texte | `#0F172A` | `#E8EFF9` |
| Texte secondaire | `#64748B` | `#A8B6CB` |
| Bordure | `#E2E8F0` | `#2B3C55` |
| Accent d’interface | `#2563EB` | `#60A5FA` |
| Texte succès | `#047857` | `#34D399` |
| Texte à vérifier | `#92400E` | `#FBBF24` |

Le bouton primaire reste bleu `#2563EB` avec texte blanc. La couleur accompagne un libellé explicite. Inter 4.1 variable est fournie localement, avec Segoe UI/sans-serif en secours. H1 : 30–36 px ; H2 : 22 px ; texte : 14–16 px ; métadonnées : 12–14 px ; chiffres KPI : 28–32 px. Les légendes natives conservent une opacité de 1 pour préserver leur contraste. Les valeurs utilisent les chiffres tabulaires et le séparateur décimal de la langue.

Rayons : boutons 8 px, cartes 10 px, photos 14 px. Espacements principaux : 8/12/16/24/32 px. Ombres discrètes ; aucun gradient décoratif ni animation de surveillance simulée. Les cartes donnent un retour au survol de 2 px et un léger agrandissement de photo. `prefers-reduced-motion` désactive ces transitions. Les actions mobiles atteignent au moins 44 px de hauteur.

## Composition et composants

- `home.py` : hero compact, modes image/vidéo/direct, huit références documentées du moteur, inspections récentes réelles. Aucun KPI de travailleurs avant analyse. Les détails de la dernière image restent secondaires.
- `workspace.py` : bandeau fichier/actions compact, grandes vues original/annotations, comparateur, zoom, panneau de sept résultats, tableau par personne et quatre exports. Le comparateur conserve sa position pendant les reruns ; ses aperçus sont limités à 1 600 px, sans réduire les images analysées ni les exports.
- `media.py` : lecteur principal, paramètres et statistiques latéraux, vraie progression, chronologie Plotly reliée au lecteur et trois exports. Les comptes restent par frame analysée.
- `pages.py` : helpers de résultats et vue WebRTC. L’indicateur LIVE exige une analyse réussie de moins de trois secondes. Le fragment écrit à chaque exécution dans ses emplacements réservés.
- `education.py` : évaluation, architecture/apprentissage et exécution CPU. Les artefacts absents sont annoncés ; aucune courbe artificielle n’est produite.
- `components.py` : marque, en-têtes, notes, statuts, tableau HTML sémantique et pipeline pédagogique. Le tri des colonnes conserve les valeurs réelles ; le défilement horizontal reste contenu dans le tableau.
- `state.py` : navigation et historique réels, restauration des inspections et cache borné. Au plus 50 entrées, huit images restaurables, 64 Mio au total et 32 Mio par résultat. La dernière vidéo peut être rouverte tant qu’elle reste disponible.

Les figures passent par `plot_theme(..., theme=None)` côté Streamlit ; les menus Plotly superflus sont masqués. Les photographies locales et prompts exacts sont dans `assets/v3/`. Les scènes sont clairement identifiées comme générées. Les cadres illustratifs du hero ne représentent pas des prédictions. La démonstration déclenche une vraie inférence sur cette illustration.

## Navigation, langues et accessibilité

La sidebar de 248 px conserve un contrôle radio natif, six destinations et la clé canonique `section`. Elle est rétractable. Les groupes distinguent inspection, intelligence et préférences. Langue et thème occupent une seule ligne ; le panneau natif de réglages contient les seuils et options avancées. Effacer les inspections est une action tertiaire.

La langue est résolue par le widget avant de construire tout composant traduit ; les emplacements réservés conservent l’ordre visuel. `src/locales/fr.json` et `en.json` centralisent les textes produit. `src/i18n.py` charge ces dictionnaires, conserve les clés des rapports existants et formate les décimales. Le changement de langue resynchronise navigation, thème et mode de comparaison sans modifier les résultats ni recharger le modèle.

`assets/native-locale.js`, chargé par `native.py`, adapte les contrôles de fichiers, le plein écran, les dialogues et le composant caméra sans API de langue. Il utilise les rôles, `data-testid`, classes publiques MUI et sélecteurs propres au projet. Ses observateurs sont remplacés à chaque rerun. Les erreurs caméra connues ont un message traduit ; les détails techniques bruts restent dans un volet. Les menus du lecteur vidéo fournis par le navigateur suivent la langue du navigateur.

Le CSS privilégie `sv-*`, `st-key-*`, rôles ARIA et `data-testid` ; aucun nom de classe généré n’est codé. Le comparateur utilise un vrai curseur accessible au clavier ; les actions restent des contrôles natifs ; les tableaux gardent leur sémantique et leurs boutons de tri. Les SVG Lucide locaux utilisent des masques CSS. Une mise à jour de Streamlit ou du composant WebRTC impose de revérifier les petits adaptateurs natifs.

## Responsive et états

La largeur principale est limitée à 1 680 px. Les compositions se réorganisent aux petites largeurs, avec repli des cartes, du panneau de résultats et de la sidebar. La validation couvre 1 920 × 1 080, 1 366 × 768, 768 × 1 024 et 390 × 844. Un tableau large conserve un défilement interne ; le document ne déborde pas horizontalement.

Avant analyse, les actions utiles remplacent les statistiques vides. En cours, la progression vidéo suit les frames réellement traitées puis l’encodage. Sans personne, le taux est indisponible, jamais 100 %. Les incertitudes restent « À vérifier ». Les options de rendu, thème et langue ne déclenchent pas d’inférence. PNG/PDF suivent la vue ; CSV/JSON conservent les détections. L’avertissement de vérification humaine reste visible sur les espaces d’analyse.

Les styles actifs sont `assets/v2.css` comme base native et `assets/v3.css` pour la composition produit. `assets/styles.css` est une archive inactive. L’audit et les preuves finales sont détaillés dans `UI_V3_AUDIT.md` et `UI_V3_VALIDATION.md`.
