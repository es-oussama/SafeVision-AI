# Audit produit V3

L’interface V2 a été examinée dans Chrome à 1366 × 768 avant modification. Les captures se trouvent dans `outputs/v3/before/`. Les sources de présentation V2 ont été archivées et les empreintes des modules IA, d’export et des 52 tests existants ont été enregistrées.

L’accueil V2 présente six cartes indisponibles puis un grand état vide. À cette résolution, les actions principales arrivent en bas de l’écran. Les textes de navigation et les légendes sont petits, les cartes d’action n’ont pas de visuel de domaine et les paramètres occupent la sidebar. L’écran image présente ses statistiques avant les photos. Les textes sont dispersés entre paires de chaînes Python et widgets natifs en anglais.

Le passage en anglais a donné des libellés corrects dans ce premier parcours Chrome ; le défaut signalé n’est donc pas déclaré reproduit systématiquement. Le code lit toutefois la langue avant d’enregistrer son widget, puis construit une autre partie de l’interface avec la valeur retournée par ce widget. La V3 résout la langue avant tout composant traduit, tout en conservant la position visuelle du sélecteur via des emplacements Streamlit.

La refonte est une recomposition complète des surfaces produit, avec conservation du moteur et de ses contrats. Direction retenue : inspection industrielle par la vision, marque existante bouclier/objectif, bleu du brief, trois illustrations de domaine originales, Inter locale. Variance 6/10, mouvement 3/10, densité 7/10. Le mouvement donne un retour aux actions et au comparateur ; aucune animation de surveillance fictive n’est ajoutée.

Streamlit est suffisant : contrôles natifs pour les actions, fichiers, réglages et WebRTC ; HTML/CSS sémantique pour la présentation ; JavaScript local limité au comparateur, au tri des tableaux, au lien chronologie/lecteur et à la localisation des contrôles sans API de langue. Aucune migration React/FastAPI n’est nécessaire. Ces petits adaptateurs devront être contrôlés lors d’une mise à jour de Streamlit.

L’accueil devient un point de départ avec un hero compact, trois modes visuels, les vrais scores de test, une référence CPU explicitement historique et les inspections réelles de session. L’écran image privilégie les photos, avec résultats à côté, comparateur et exports. Les espaces vidéo et direct privilégient le lecteur/flux et un panneau latéral. La page modèle sépare évaluation, architecture et exécution.

Le cache des résultats image est limité à huit inspections, 64 Mio au total et 32 Mio par inspection ; l’historique conserve au plus 50 entrées avec petites miniatures. Le dernier résultat vidéo peut être rouvert tant qu’il reste en session. Un résultat sorti du cache est identifié comme tel, sans bouton inactif ni historique inventé.

Les trois illustrations ont été produites avec l’outil intégré imagegen pour ce projet. Leurs prompts, originaux PNG et versions WebP locales sont dans `assets/v3/`. Elles sont signalées comme générées, sans représenter une caméra en cours ni une prédiction. Les règles PPE, checkpoint, données expérimentales et tests existants restent protégés.
