# Contrat d'annotation humaine V4, version 1

Format de travail : JSON `format="safevision_human_ground_truth_v1"`, `schema_version=1`, `classes={"0":"Hardhat","1":"Person","2":"Safety Vest"}`, liste `items`. Aucun objet initial ne provient des prédictions.

`annotation_policy` est une chaîne commune au lot, vide ou `null` initialement, à renseigner par les humains avant soumission et exigée non vide avant évaluation. Elle fixe notamment si « Safety Vest » couvre les seuls gilets ou aussi des harnais/bandes réfléchissantes : cette décision ne doit pas être déduite des prédictions. Une même convention s'applique aux 30 images ; une modification après soumission impose une nouvelle revue cohérente du lot.

Chaque item conserve les champs du paquet original : `image_id`, `image_file`, `file_sha256`, `width`, `height`, `rgb_sha256`, `source_id`, `source_video_sha256`, `frame_index`, `timestamp_seconds`, `selection_type`, `selection_reasons`.

Champs d'annotation :

- `annotation_status` : `unannotated`, `draft`, `submitted`, `verified`.
- `objects` : `null` tant que non annoté ; sinon liste d'objets humains. Une liste vide ne vaut négatif confirmé que si la vérification est complète et `confirmed_empty=true`.
- `confirmed_empty` et `all_visible_target_objects_reviewed` : `null` au départ. Pour une image vérifiée : `all_visible_target_objects_reviewed=true`, `confirmed_empty` doit correspondre à l'absence de tout objet (y compris ignoré).
- `annotator`, `annotated_at`, `reviewer`, `reviewed_at` : `null` au départ ; noms non vides et distincts et dates ISO 8601 avec fuseau pour une image `verified`. Le second humain contrôle réellement les boîtes ; aucun script ne certifie cette action à sa place.
- `person_equipment_relations` : `null` tant que l'association humaine n'est pas renseignée ; liste optionnelle `{person_id, equipment_id}` après revue. L'évaluation de détection par classe ne nécessite pas cette liste ; ne pas interpréter `null` comme absence de relation.
- `notes` : texte libre, sans prédictions préremplies.

Chaque objet : `{id, class_id, bbox, ignore, attributes}`. `id` est unique dans l'image ; `class_id` vaut 0, 1 ou 2 ; `bbox=[x1,y1,x2,y2]` en pixels de l'image originale avec `0<=x1<x2<=width`, `0<=y1<y2<=height` ; nombres finis. `ignore` est un booléen explicite (false par défaut lors d'un dessin humain).

`attributes` : `helmet_color` (`dark`, `light`, `other`, `unknown`, pour Hardhat), `orientation` (`front`, `back`, `side`, `unknown`, pour Person), `occlusion` (`none`, `partial`, `heavy`, `unknown`), `truncated` (booléen), `notes` (texte). Valeurs absentes = `unknown`, jamais « clair » ou « non occulté » déduits. Les strates de taille pourront être calculées à partir de la boîte, séparément des tags humains.

Politique : annoter l'étendue visible de chaque objet identifiable, sans inventer les parties occultées. Une zone dont la classe ou les limites restent indécidables doit être discutée ; si non résolue, créer une boîte `ignore=true` de la classe envisagée et expliquer l'incertitude. Une prédiction de la même classe recouvrant suffisamment une zone ignorée pourra être exclue du décompte FP ; une zone ignorée n'entre ni dans TP ni dans FN. Les métriques doivent compter et divulguer ces exclusions. Ne pas transformer une absence de visibilité en absence réelle d'EPI.

Avant métriques officielles : les **30 items** doivent être vérifiés ; les scripts refusent l'évaluation du modèle sur le template vierge, les drafts, les vérifications incomplètes et les boîtes invalides. La vérification des noms et dates est une barrière de procédure, pas une preuve informatique de la qualité de la revue humaine.
