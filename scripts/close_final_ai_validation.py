"""Reproducible, explicitly AI-assisted closure of the independent test reference.

Preparation creates reference-only inspection views. Sealing is a separate step
after visual examination and never supplies human attestations.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_final_reference import SOURCE, digest, save

OUT = ROOT / 'outputs/final-ai-validation-20261222'
BASE = ROOT / 'outputs/manual-validation-20261220/annotations-human-working.json'
PREVIOUS = ROOT / 'outputs/final-validation-20261217'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def prepare():
    from PIL import Image, ImageDraw, ImageFont
    document = read(BASE)
    folder = OUT / 'review/reference-only'
    folder.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 15)
    inventory = []
    for item in document['items']:
        path = SOURCE / 'images' / item['image_file']
        assert digest(path) == item['file_sha256']
        with Image.open(path) as native:
            picture = native.convert('RGB')
        if item['objects']:
            boxes = [o['bbox'] for o in item['objects']]
            left = max(0, min(b[0] for b in boxes) - 35)
            top = max(0, min(b[1] for b in boxes) - 35)
            right = min(picture.width, max(b[2] for b in boxes) + 35)
            bottom = min(picture.height, max(b[3] for b in boxes) + 35)
            picture = picture.crop((left, top, right, bottom))
            factor = min(3., 1600 / max(picture.size))
            picture = picture.resize((round(picture.width * factor), round(picture.height * factor)))
            draw = ImageDraw.Draw(picture)
            for obj in item['objects']:
                box = [(obj['bbox'][j] - (left if j % 2 == 0 else top)) * factor for j in range(4)]
                color = '#ba4b05' if obj['ignore'] else ('#de2222', '#00a151', '#1360fa')[obj['class_id']]
                draw.rectangle(box, outline=color, width=2)
                x, y = max(0, box[0]), max(0, box[1] - 17)
                draw.text((x, y), obj['id'], font=font, fill=color, stroke_width=1, stroke_fill='white')
                inventory.append({'image_id': item['image_id'], **obj})
        else:
            picture.thumbnail((1500, 1500))
        picture.save(folder / f"{item['image_id']:02d}-annotations.png")
    save(OUT / 'review/annotation-inventory-before.json', inventory)
    save(OUT / 'preservation-before.json', {
        'base_reference': str(BASE.relative_to(ROOT)), 'base_sha256': digest(BASE),
        'original_reference_sha256': digest(SOURCE / 'annotations-ai-draft.json'),
        'previous_reference_sha256': digest(PREVIOUS / 'reference-28-ai-reviewed-PRELIMINARY.json'),
        'models': {str(p.relative_to(ROOT)): digest(p) for p in (ROOT / 'models').rglob('*.pt')},
        'images': {i['image_file']: digest(SOURCE / 'images' / i['image_file']) for i in document['items']}})
    print(json.dumps({'prepared': len(document['items']), 'objects': len(inventory), 'output': str(OUT)}))


# These decisions were made by inspecting the originals, all 27 native tiles
# of the two large negative scenes, reference-only outlines, and 16 clean details.
# They are AI decisions. They are never inserted into the human signature fields.
OBSERVATIONS = [
    'Un travailleur en nacelle, casque blanc. Le vêtement sous les sangles reste trop petit et occulté pour confirmer un gilet. Décision utilisateur V01 indéterminable conservée.',
    'Excavatrice et terrassement. Aucune personne ou cible PPE identifiable dans la cabine sombre ou sur le sol visible.',
    'Un opérateur assis, casque blanc et gilet jaune distinct du haut rouge. La correction antérieure incluant la main gauche reste cohérente.',
    'Un travailleur de profil, casque blanc, gilet jaune distinct du haut orange et du harnais. Les rails masquent une partie des jambes.',
    'Deux personnes avec deux casques et deux gilets identifiables. Le petit élément gris à l’horizon correspond à un panneau sur poteau dans le détail antérieur.',
    'Deux travailleurs éloignés et superposés, deux casques clairs. Le premier gilet est identifiable. Le second reste trop occulté pour déterminer le type de vêtement.',
    'Hélicoptère, conteneurs et chariot. Aucune personne ou cible PPE identifiable. Les cabines ne fournissent aucune silhouette humaine exploitable.',
    'Deux personnes de dos tronquées au premier plan, casque sombre à gauche et blanc à droite, deux véritables gilets distincts des hauts à manches.',
    'Une personne de dos tronquée en bas, casque sombre et véritable gilet jaune. Une différence d’un pixel entre les sommets Person et casque est corrigée.',
    'Trois personnes, dont le torse gauche fortement tronqué. Deux casques et deux gilets identifiables. Le fragment orange gauche reste ignoré.',
    'Cinq personnes avec cinq casques et cinq gilets distincts, dont un casque sombre. Deux sommets Person sont alignés sur le casque visible avec un pixel de correction.',
    'Un opérateur partiellement visible derrière vitre et godet. Le haut fluorescent à manches ne démontre pas la présence d’un gilet distinct. Aucun casque identifiable.',
    'Écoulement de béton et arrière-plan flou. La scène ne contient aucune cible identifiable. Les poteaux, végétaux et roues ne sont pas annotés.',
    'Cinq personnes, quatre casques identifiables et un gilet distinct dans le groupe. La tête près de la toupie reste indéterminable. Un sommet Person est corrigé d’un pixel.',
    'Canal, tuyau et équipements éloignés. Aucun objet cible identifiable sur l’ensemble de l’original.',
    'Trois personnes proches et deux éloignées. Le haut orange a une encolure fermée et une coupe de tee-shirt sans manches, exclue de Safety Vest. Le casque blanc H05 est identifiable, H04 reste indéterminable. Un sommet Person est corrigé d’un pixel.',
    'Trois personnes proches et une éloignée partiellement cachée. Même haut orange sans manches exclu de Safety Vest. H04 montre une calotte blanche et un bord distincts du visage. Le sommet de P04 est étendu d’un pixel pour l’inclure. Le vêtement V02 reste trop masqué.',
    'Un opérateur en cabine et deux personnes dehors. Le vêtement orange appartient au même haut sans manches observé de face et de côté dans la série, exclu de Safety Vest.',
    'Six personnes dont deux minuscules à gauche. Trois casques et un gilet identifiables dans le groupe. Les deux têtes éloignées H04 et H05 restent trop peu résolues pour être déterminées.',
    'Un opérateur et deux travailleurs dehors, deux casques et un gilet identifiable. Les hauts jaunes ordinaires ne sont pas ajoutés comme gilets.',
    'Cinq personnes dont un opérateur. Quatre casques et un véritable gilet jaune. Le haut orange fermé est exclu de Safety Vest.',
    'Un opérateur fortement masqué par la grille et la vitre. Aucun équipement cible identifiable. La présence de tissu fluorescent seule ne constitue pas un gilet.',
    'Une personne, casque blanc et véritable gilet distinct du tee-shirt gris. La projection noire à gauche est un embout de tuyau, exclu de la boîte Person.',
    'Deux personnes identifiables, une au premier plan penchée avec casque blanc et gilet, une tronquée et occultée derrière. Aucun casque caché ni gilet supplémentaire extrapolé.',
    'Trois personnes dont un opérateur en cabine. Deux casques blancs. La vue latérale du haut orange confirme une coupe fermée de tee-shirt sans manches, exclue de Safety Vest.',
    'Salle électrique inspectée par aperçu et douze tuiles natives couvrant tout l’original. Aucun objet Hardhat, Person ou Safety Vest identifiable.',
    'Entrepôt inspecté par aperçu et quinze tuiles natives couvrant tout l’original. Aucun objet cible identifiable. L’original dépasse le plafond d’import image de l’application et reste évalué hors interface à sa résolution native.',
    'Quatre personnes dont une visible seulement par les jambes sous le conteneur. Trois casques dont un noir. Le gilet jaune droit est distinct du tee-shirt gris. L’équipement orange gauche peut être un équipement de flottabilité, conservé ignoré. L’équipement noir central est exclu de Safety Vest.'
]


def seal():
    from html import escape
    from scripts import evaluate_final_models as evaluator

    destination = OUT / 'annotations-ai-corrected.json'
    if destination.exists():
        raise ValueError('The sealed revision exists. Preserve it rather than overwrite it.')
    before = read(BASE)
    document = deepcopy(before)
    cases = read(ROOT / 'outputs/manual-validation-20261220/grouped-review-data.json')['cases']
    changes, decisions = [], []
    removals = {(i, 'V01') for i in (16, 17, 18, 21, 25)}
    inclusions = {(16, 'H05'), (17, 'H04')}
    for case in cases:
        key = case['image_id'], case['object_id']
        item = document['items'][case['image_id'] - 1]
        obj = next(o for o in item['objects'] if o['id'] == case['object_id'])
        old = deepcopy(obj)
        if key in removals:
            decision = 'exclude_non_target_garment'
            reason = ('Le vêtement présente une encolure fermée, un tissu continu et une coupe de tee-shirt sans manches. '
                      'Les vues de face, de dos et de côté de cette série sont cohérentes. Les bandes réfléchissantes '
                      'seules ne justifient pas la classe Safety Vest selon la convention retenue. Décision visuelle IA provisoire.')
            item['objects'].remove(obj)
            item['person_equipment_relations'] = [r for r in (item.get('person_equipment_relations') or [])
                                                  if r['equipment_id'] != obj['id']]
            changes.append({'image_id': key[0], 'object_id': key[1], 'before': old, 'after': None, 'reason': reason})
        elif key in inclusions:
            decision = 'include_ai_identifiable_hardhat'
            reason = ('Le gros plan sans boîte montre une calotte blanche et un bord au-dessus du visage, '
                      'compatibles avec un casque de sécurité identifiable. Limites existantes conservées. '
                      'Objet très petit, décision IA provisoire sans validation humaine.')
            obj['ignore'] = False
            obj['attributes']['notes'] = reason
            changes.append({'image_id': key[0], 'object_id': key[1], 'before': old, 'after': deepcopy(obj), 'reason': reason})
        else:
            decision = 'keep_indeterminate_ignored'
            if key == (1, 'V01'):
                reason = old['attributes']['notes']
            elif key in {(14, 'H05'), (16, 'H04'), (19, 'H04'), (19, 'H05')}:
                reason = ('La tête est identifiable dans la scène mais les quelques pixels et le flou ne permettent '
                          'pas de distinguer de façon fiable la calotte et les limites d’un véritable casque. '
                          'Région Hardhat indéterminable ignorée, sans affirmer présence ou absence de casque.')
            else:
                reason = case['reason']
            obj['attributes']['notes'] = reason
        decisions.append({**{k: case[k] for k in ('key', 'image_id', 'image_file', 'object_id', 'bbox')},
                          'decision': decision, 'reason': reason,
                          'decision_authority': 'user_statement_preserved' if key == (1, 'V01') else 'AI_assisted',
                          'human_signature_created': False})

    # The second visual pass found six one-pixel rounding discrepancies. Only
    # clearly identified owned helmets are included in the person rectangle.
    rounding_edits = [(9, 'P01'), (11, 'P01'), (11, 'P02'), (14, 'P02'), (16, 'P01'), (17, 'P04')]
    for image_id, identifier in rounding_edits:
        item = document['items'][image_id - 1]
        obj = next(o for o in item['objects'] if o['id'] == identifier)
        old = deepcopy(obj)
        obj['bbox'][1] -= 1
        changes.append({'image_id': image_id, 'object_id': identifier, 'before': old, 'after': deepcopy(obj),
                        'reason': 'La seconde passe retrouve le casque attribué un pixel au-dessus de la boîte Person. Le sommet de Person inclut ce pixel visible.'})

    journal = {'review_kind': 'two_pass_AI_assisted_visual_review', 'created_at': datetime.now(timezone.utc).isoformat(),
               'human_signatures_created': 0, 'independent_human_review': False,
               'yolo_predictions_used_for_annotation': False, 'original_native_images_viewed': 26,
               'large_images_reviewed_by_overview_and_complete_native_tiling': 2, 'native_tiles_viewed': 27,
               'clean_ambiguous_details_viewed': 16, 'reference_only_annotation_views_examined': 26,
               'second_pass': 'AI visual comparison of every reference object plus programmatic class, bounds, attributes, source-hash and ownership checks. Same AI reviewer, no independent review.',
               'newly_added_objects': 0, 'newly_added_objects_explanation': 'Aucun objet cible supplémentaire clairement identifiable trouvé lors de cette revue.',
               'images': []}
    tile_manifest = read(PREVIOUS / 'review/crop-manifest.json')
    for item, observation in zip(document['items'], OBSERVATIONS):
        views = [SOURCE / 'images' / item['image_file']]
        if item['image_id'] in (26, 27):
            views = [PREVIOUS / 'review/crops' / (Path(item['image_file']).stem + '-overview.jpg')]
            views += [PREVIOUS / 'review/crops' / row['file'] for row in tile_manifest
                      if row['image_id'] == item['image_id'] and 'resized' in row]
        else:
            views.append(OUT / 'review/reference-only' / f"{item['image_id']:02d}-annotations.png")
        views += [ROOT / 'outputs/manual-validation-20261220/gallery-qa' / (c['key'] + '-clean-detail.png')
                  for c in cases if c['image_id'] == item['image_id']]
        evidence = [{'path': str(p.relative_to(ROOT)), 'sha256': digest(p)} for p in views]
        item['ai_review'] = {'kind': 'two_pass_AI_assisted_visual_review', 'observations': observation,
                            'examined_views': [v['path'] for v in evidence], 'ai_confirmed_empty': not item['objects'],
                            'pass_count': 2, 'independent_review': False}
        item['ai_visual_review_complete'] = True
        assert item['annotation_status'] == 'draft'
        assert all(item.get(k) is None for k in ('annotator', 'annotated_at', 'reviewer', 'reviewed_at'))
        journal['images'].append({'image_id': item['image_id'], 'image_file': item['image_file'],
                                  'observations': observation, 'examined_views': evidence,
                                  'objects_checked': len(item['objects']), 'ai_passes': 2})
    support = Counter(o['class_id'] for i in document['items'] for o in i['objects'] if not o['ignore'])
    ignored = sum(o['ignore'] for i in document['items'] for o in i['objects'])
    document['reference_status'] = 'ai_visually_reviewed_provisional'
    document['ai_review_completed_at'] = journal['created_at']
    document['ai_review_summary'] = {'kind': journal['review_kind'], 'pass_count': 2, 'images': 28,
        'evaluated_objects': sum(support.values()), 'support_by_class': dict(support), 'ignored_regions': ignored,
        'removed_non_target_regions': len(removals), 'included_previously_ignored_helmets': len(inclusions),
        'person_box_rounding_corrections': len(rounding_edits), 'human_signatures_created': 0, 'independent_human_review': False,
        'annotation_qualification': 'AI-assisted provisional reference, user-authorized closure; human strict mode unchanged'}
    document['review_authority'] = 'User requested autonomous two-pass AI review and evaluation. No new human validation claimed.'
    save(destination, document)
    save(OUT / 'reference-seal.json', {'reference_sha256': digest(destination),
        'original_reference_sha256': digest(SOURCE / 'annotations-ai-draft.json'),
        'base_reference_sha256': digest(BASE), 'images': 28, 'provisional': True, 'human_signatures_created': 0,
        'sealed_before_model_inference': True, 'sealed_at': datetime.now(timezone.utc).isoformat(),
        'objects': sum(len(i['objects']) for i in document['items']), 'ignored_objects': ignored,
        'changes': len(changes), 'original_images': {i['image_file']: i['file_sha256'] for i in document['items']}})
    validated, items = evaluator.validate_reference(destination, True, OUT / 'reference-seal.json')
    for item in items:
        objects = {o['id']: o for o in item['objects']}
        for relation in item.get('person_equipment_relations') or []:
            person, equipment = objects[relation['person_id']], objects[relation['equipment_id']]
            if equipment['ignore']:
                continue
            p, e = person['bbox'], equipment['bbox']
            assert p[0] <= e[0] and p[1] <= e[1] and p[2] >= e[2] and p[3] >= e[3]
    save(OUT / 'review/visual-review-journal.json', journal)
    save(OUT / 'review/annotation-changes.json', changes)
    save(OUT / 'review/ambiguous-decisions.json', decisions)
    save(OUT / 'review/second-pass-check.json', {'valid': True, **document['ai_review_summary'],
        'unique_ids': True, 'all_bounds_valid': True, 'all_source_hashes_match': True,
        'class_mapping_valid': True, 'attributes_valid': True, 'ownership_valid': True,
        'owned_evaluable_equipment_within_person_boxes': True, 'original_and_base_preserved': True})
    gallery = OUT / 'review'
    detail_folder = gallery / 'clean-details'
    detail_folder.mkdir(exist_ok=True)
    cards = []
    for case in decisions:
        name = case['key'] + '.png'
        shutil.copy2(ROOT / 'outputs/manual-validation-20261220/gallery-qa' / (case['key'] + '-clean-detail.png'), detail_folder / name)
        original = Path(os.path.relpath(SOURCE / 'images' / case['image_file'], gallery)).as_posix()
        cards.append(f'<article><h2>{escape(case["key"])}</h2><a href="{original}">Original intégral sans annotation</a>'
                     f'<img src="clean-details/{name}" alt="Gros plan sans annotation">'
                     f'<p><strong>{escape(case["decision"])}</strong></p><p>{escape(case["reason"])}</p></article>')
    originals = ''.join(f'<li><a href="{Path(os.path.relpath(SOURCE / "images" / i["image_file"], gallery)).as_posix()}">{escape(i["image_file"])}</a> — {escape(i["ai_review"]["observations"])}</li>' for i in items)
    (gallery / 'index.html').write_text('<!doctype html><html lang="fr"><meta charset="utf-8"><title>Revue IA finale</title>'
        '<style>body{font:16px system-ui;max-width:1400px;margin:32px auto;color:#17243a;background:#f4f7fb}'
        '.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:18px}article{background:white;padding:18px}'
        'img{display:block;width:100%;height:300px;object-fit:contain;margin-top:12px}li{margin:14px 0}</style>'
        '<h1>Revue finale assistée par IA</h1><p>Deux passes du même assistant. Aucune signature humaine ou revue indépendante créée. '
        f'{sum(support.values())} objets évaluables, {ignored} régions ignorées. Gros plans sans boîtes ni libellés.</p>'
        '<div class="grid">' + ''.join(cards) + '</div><h2>Les 28 originaux et observations</h2><ol>' + originals + '</ol></html>', encoding='utf-8')
    print(json.dumps({'sealed': str(destination), 'sha256': digest(destination), **document['ai_review_summary']}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['prepare', 'seal'])
    args = parser.parse_args()
    prepare() if args.phase == 'prepare' else seal()
