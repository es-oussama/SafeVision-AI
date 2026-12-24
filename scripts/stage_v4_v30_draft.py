"""Stage reversible, visually assisted V30 drafts and a source-grouped candidate.

No annotations are certified, no inference/training is performed. All supplier
rows remain in the untouched extraction and in the original archive/backup.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import shutil

from PIL import Image,ImageOps

from prepare_v30_intake import BASE,PREVIOUS,ROOT,dump
from review_v30_sources import read,table
from stage_v4_dataset import parse_labels,relative_box,file_sha256
from finalize_v4_quality import attrs,read_csv
from present_v4_quality import clean_box,gallery,STYLE

NAMES={0:'Hardhat',1:'Person',2:'Safety Vest'}
POLICY=('Parties visibles des personnes identifiables, vrais casques de sécurité de toute couleur, '
        'et gilets de sécurité identifiables. Tee-shirts, vestes ordinaires et harnais seuls ne sont pas des gilets. '
        'Un vêtement fluorescent à manches dont la nature est incertaine reste ambigu, sans retrait automatique. '
        'Toutes les propositions sont des brouillons à vérifier humainement.')
GROUP='roboflow-css-historical-v1-v27-v30-common-collection'

def copy(src,dst,expected=None):
    src,dst=Path(src),Path(dst);dst.parent.mkdir(parents=True,exist_ok=True)
    assert BASE.resolve() in dst.resolve().parents
    if not dst.exists():shutil.copy2(src,dst)
    assert file_sha256(dst)==(expected or file_sha256(src))

def ids(prefix,text):return {prefix+f'{int(x):04d}' for x in text.split()}

# Explicit observations from the actually opened context/crop sheets and native
# followups. These are AI proposals, not human labels or measured error rates.
REMOVALS={}
def remove(prefix,text,reason):
    for key in ids(prefix,text):
        assert key not in REMOVALS;REMOVALS[key]=reason

remove('H','77 203 204 538','Cheveux ou couvre-chef ordinaire, sans casque de sécurité identifiable.')
remove('H','196 197 198 299 533','Casque de vélo ou de moto identifiable dans le contexte, hors classe Hardhat.')
remove('G','12 171 172 390 391','Chemise ou tee-shirt ordinaire, aucun gilet de sécurité distinct identifiable.')
remove('G','62 63 64 65 74 384 385 386','Haut de travail orange à manches, sans gilet distinct identifiable ; image conservée en revue.')
remove('G','187','Tee-shirt rouge à inscription au dos, sans gilet identifiable.')
remove('G','232 233 234','Veste de travail fluorescente à manches longues, et non gilet distinct ; chevauchements à reprendre.')
remove('G','261','Tee-shirt uni fluorescent, sans gilet distinct identifiable.')
remove('G','299 302','Région tronquée en haut de la vidéo (bas de personne/chaussures), pas un gilet identifiable.')
remove('G','330 331','Vue originale : combinaison/veste de travail bleue à empiècement rose et bandes aux manches ; pas de gilet distinct.')

AMBIGUOUS={}
def ambiguous(prefix,text,reason):
    for key in ids(prefix,text):
        assert key not in REMOVALS and key not in AMBIGUOUS;AMBIGUOUS[key]=reason

ambiguous('G','13 14 40 42 44 46 47 60 61 79 80 236 238 288 289 296 307 315 332 333 334 335 336 337 338 340 341 342 343 361 365 366 367 368 369 375 376 377 378 379 380 381 382 383 400 401 409 410 418 423 424',
          'Haut fluorescent à manches : arbitrer gilet spécifique, chemise, veste ou tee-shirt sur la vue originale. La couleur et les bandes ne suffisent pas.')
ambiguous('G','36 37 183 185 186 188 193','Gilet spécialisé à boucles, possiblement de flottabilité ; compatibilité avec la classe Safety Vest industrielle à vérifier.')
ambiguous('G','43 66 73 76 192 242 243 258 262 263 284 286 291 292 294 295 298 308 311 313 314 344 345 346 347 352 353 354 355 392 407 411 412',
          'Identité du vêtement, harnais, occultation ou étendue de la boîte insuffisamment claire ; revue humaine nécessaire.')
ambiguous('H','155 170 431 553 563','Identité ou limites du casque non résolues. H0563 vise l’échelle, le casque étant masqué ; ne pas inventer de boîte derrière l’occultation.')

IMAGE_FLAGS={}
def flag(text,reason):
    for key in ids('W',text):IMAGE_FLAGS.setdefault(key,[]).append(reason)

flag('24 83 84 87 88 89 91 444 445 456 578 607 608 610',
     'Composition, répétition/mirroir ou collage visible déjà présent dans le fichier fournisseur ; nature raw à préciser.')
flag('23 56 103 105 192 194 195 426 476 477 519 520 521 529 530 542 544 692',
     'Comptage, objet manquant, chevauchement ou limites visibles à reprendre intégralement ; aucune correction globale aveugle.')
flag('90 109 111 153 271 444 445 465 609 615 625 656 657',
     'Filigrane ou crédit tiers à clarifier avant réutilisation ; licence générale Roboflow insuffisante pour certifier ces droits individuels.')
flag('60','Vue originale examinée : chapeau de soleil/casque avec protection solaire à distinguer ; aucune addition de casque inventée.')
flag('65 95 395 478 561 684','Personne ou équipement potentiellement omis ; relecture native nécessaire, absence de label non négatif confirmé.')
flag('11','Protection de tête de personnel aéronautique : casque de sécurité industriel versus protection spécialisée à vérifier.')
flag('13','Vue originale : les boîtes Person couvrent des jambes humaines visibles, pas le chien ; aucune suppression proposée.')
flag('698','Casque largement masqué par l’échelle ; la boîte source H0563 ne délimite pas un casque visible identifiable.')

# Positive selection after the actual 717-image triage. Unselected images stay
# recoverable, not permanently rejected. Tiny/ambiguous objects still block an
# image even if it is listed here. No confidence threshold or detector is used.
PREFERRED=ids('W','''1 2 3 4 5 6 7 8 9 10 15 35 36 37 55 58 59 62 63 66 69 70 72 73 74 78 79 86 93 96 99 101 102 106 107 112 113 114 115 119 147 193 207 222 255 256 257 258 259 260 261 262 263 264 366 367 368 369 381 402 412 441 460 462 463 464 466 467 474 475 479 480 481 483 484 486 487 491 499 501 505 506 508 509 510 512 518 526 527 531 534 535 537 538 540 541 546 548 549 551 568 569 571 572 574 575 580 581 582 587 605 606 611 612 614 652 653 654 674 676 678 682 685 689 693 694 695 703 704 706 707 711 712''')

DARK={'H0007':'dark_blue','H0123':'dark_blue','H0141':'dark_red',
      'H0222':'dark_blue','H0223':'dark_blue','H0224':'black_or_dark_gray','H0225':'dark_blue',
      'H0226':'dark_blue','H0423':'black_or_dark_gray','H0493':'dark_gray','H0494':'dark_gray',
      'H0495':'dark_gray','H0574':'dark_gray'}

def item_for(r,objects,index,filename,source_id,reason):
    with Image.open(r['image_path']) as im:
        im=ImageOps.exif_transpose(im).convert('RGB');w,h=im.size;rgb=hashlib.sha256(im.tobytes()).hexdigest()
    result={'image_id':index,'image_file':filename,'file_sha256':r.get('sha256',r.get('image_sha256')),
      'width':w,'height':h,'rgb_sha256':rgb,'source_id':source_id,'source_video_sha256':None,
      'frame_index':None,'timestamp_seconds':None,'selection_type':reason,'selection_reasons':[reason],
      'annotation_status':'draft','objects':objects,'person_equipment_relations':None,
      'confirmed_empty':None,'all_visible_target_objects_reviewed':None,
      'annotator':None,'annotated_at':None,'reviewer':None,'reviewed_at':None,'human_verified':False,
      'notes':'Brouillon fournisseur/IA. Un fichier vide ne constitue pas une scène négative vérifiée. '+POLICY}
    for obj in objects:
        known_truncation=obj.get('attributes',{}).get('truncated')
        clean_box(obj,w,h)
        if isinstance(known_truncation,bool):obj['attributes']['truncated']=known_truncation
    if r.get('review_id')=='W0546':
        person=[o['id'] for o in objects if o['class_id']==1]
        if len(person)==1:
            result['person_equipment_relations']=[{'person_id':person[0],'equipment_id':o['id']}
                for o in objects if o['id'] in ['AI0001','AI0002']]
    return result

def pack(items,provenance):
    p=read(PREVIOUS/'full-annotation-pack/annotations-ai-draft.json')
    p['items']=items;p['annotation_policy']=POLICY
    p['classes']={str(k):v for k,v in NAMES.items()};p['provenance']=provenance
    return p

def tool(document,folder,prefix):
    original=ROOT/'outputs/v4-preparation-20261213/annotation-pack'
    folder.mkdir(parents=True,exist_ok=True)
    html=(original/'annotation.html').read_text(encoding='utf-8')
    html=re.sub(r'(<script id="annotationTemplate" type="application/json">).*?(</script>)',
       lambda m:m[1]+json.dumps(document,ensure_ascii=False).replace('</','<\\/')+m[2],html,flags=re.S)
    html=html.replace('30 images','images du lot')
    (folder/'annotation.html').write_text(html,encoding='utf-8')
    copy(original/'annotation.css',folder/'annotation.css')
    js=(original/'annotation.js').read_text(encoding='utf-8')
    assert 'images/${encodeURIComponent(item.image_file)}' in js
    js=js.replace('images/${encodeURIComponent(item.image_file)}',prefix+'${encodeURIComponent(item.image_file)}')
    js=js.replace('Les 30 images','Toutes les images du lot')
    (folder/'annotation.js').write_text(js,encoding='utf-8');dump(folder/'annotations-ai-draft.json',document)

def yolo(objects,w,h):
    lines=[]
    for obj in objects:
        assert not obj.get('ignore');x,y,x2,y2=obj['bbox']
        lines.append(f'{obj["class_id"]} {(x+x2)/2/w:.10f} {(y+y2)/2/h:.10f} {(x2-x)/w:.10f} {(y2-y)/h:.10f}')
    return '\n'.join(lines)+('\n' if lines else '')

def stage_v30():
    rows=read(BASE/'review/v30-images.json');equipment=read(BASE/'review/equipment-regions.json')
    by_eq={e['review_id']:e for e in equipment}
    assert all(k in by_eq for k in REMOVALS|AMBIGUOUS)
    decisions={};changes=[]
    for e in equipment:
        eid=e['review_id'];b=e['bbox'];note='Boîte fournisseur conservée en brouillon, sans certification sémantique ou exhaustive.'
        status='keep_supplier_draft'
        if eid in REMOVALS:status='proposed_remove_wrong_class';note=REMOVALS[eid]
        elif eid in ['H0171','H0172']:status='proposed_reclassify_to_person';note='Vue originale W0103 : la boîte couvre le corps d’une personne, pas seulement un casque. Relecture des doublons Person encore requise.'
        elif eid in AMBIGUOUS:status='ambiguous';note=AMBIGUOUS[eid]
        elif min(b[2]-b[0],b[3]-b[1])<10:
            status='ambiguous';note='Moins de 10 pixels sur un côté dans l’image native ; identité/limites à confirmer. Ce filtre de revue ne supprime pas un vrai objet éloigné.'
        decisions[eid]={**e,'decision':status,'note':note,'ai_visually_reviewed':True,'human_verified':False,
                        'review_granularity':'crop sheet; selected native followups',
                        'condition_tag_ai':DARK.get(eid,'not_assessed')}
    allitems=[];gallery_rows=[];selected=[];holding=[];backgrounds=[]
    for i,r in enumerate(rows,1):
        rid=r['review_id'];issues=list(IMAGE_FLAGS.get(rid,[]));objects=[];excluded=[];image_decisions=[]
        for raw in r['target_boxes']:
            obj=deepcopy(raw);obj['attributes']=attrs(obj['class_id']);eid=obj.get('equipment_review_id')
            d=decisions.get(eid)
            if d:
                image_decisions.append(d);obj['attributes']['notes']=d['note']
                if d['condition_tag_ai']!='not_assessed':
                    obj['ai_condition_tag']=d['condition_tag_ai']
                    obj['attributes']['helmet_color']='dark'
                    obj['attributes']['notes']+=' Teinte sombre observée par IA, à vérifier humainement.'
                if d['decision']=='proposed_remove_wrong_class':
                    excluded.append(obj);changes.append({'image_id':rid,'object_id':obj['id'],'equipment_id':eid,
                      'action':'remove_target_row_in_derived_draft_only','before_class':obj['class_id'],'after_class':'',
                      'before_bbox':json.dumps(obj['bbox']),'after_bbox':'','reason':d['note'],'human_verified':False});continue
                if d['decision']=='proposed_reclassify_to_person':
                    changes.append({'image_id':rid,'object_id':obj['id'],'equipment_id':eid,
                       'action':'reclassify_in_derived_draft','before_class':0,'after_class':1,
                       'before_bbox':json.dumps(obj['bbox']),'after_bbox':json.dumps(obj['bbox']),
                       'reason':d['note'],'human_verified':False})
                    obj['class_id']=1;obj['attributes']=attrs(1);obj['attributes']['notes']=d['note']
                elif d['decision']=='ambiguous':obj['ignore']=True;issues.append('Région ambiguë '+eid+' : '+d['note'])
            objects.append(obj)
        if rid=='W0546':
            obj={'id':'AI0001','class_id':2,'bbox':[499,194,694,421],'ignore':False,
                 'attributes':{'occlusion':'partial','truncated':False,
                   'notes':'Vue originale W0546 examinée : gilet fluorescent sans manches sous le harnais, sur tee-shirt gris ; proposition IA manquante chez le fournisseur.'}}
            objects.append(obj);changes.append({'image_id':rid,'object_id':'AI0001','equipment_id':'AI-VEST-W0546',
                'action':'add_missing_object_in_draft','before_class':'','after_class':2,'before_bbox':'',
                'after_bbox':json.dumps(obj['bbox']),'reason':obj['attributes']['notes'],'human_verified':False})
            helmet={'id':'AI0002','class_id':0,'bbox':[566,81,689,186],'ignore':False,
                    'attributes':{'helmet_color':'light','occlusion':'none','truncated':False,
                      'notes':'Casque blanc rigide visible sur la vue originale W0546, absent des labels cible. Limites préparées avec grille native ; proposition IA à vérifier.'}}
            objects.append(helmet);changes.append({'image_id':rid,'object_id':'AI0002','equipment_id':'AI-HARDHAT-W0546',
                'action':'add_missing_object_in_draft','before_class':'','after_class':0,'before_bbox':'',
                'after_bbox':json.dumps(helmet['bbox']),'reason':helmet['attributes']['notes'],'human_verified':False})
        if not objects:issues.append('Aucune annotation cible ; scène négative non confirmée.')
        if any(o['ignore'] for o in objects):issues.append('Image entière retenue en attente : YOLO ne représente pas les zones ignore.')
        if not any(o['class_id']==1 for o in objects) and any(o['class_id'] in [0,2] for o in objects):
            issues.append('Équipements sans Person : vérifier absence réelle, personne masquée ou omission.')
        if any(o['class_id']==1 and min(o['bbox'][2]-o['bbox'][0],o['bbox'][3]-o['bbox'][1])<12 for o in objects):
            issues.append('Personne très petite : contrôle natif exhaustif nécessaire.')
        if rid not in PREFERRED:issues.append('Réutilisation différée : contrôle intégral et provenance à compléter ; aucune exclusion définitive.')
        # A resolved suspicion on W0013 is explanatory, never a deletion reason;
        # it is outside the positive industrial selection in any case.
        eligible=rid in PREFERRED and not issues and bool(objects)
        status='train_candidate_draft' if eligible else 'hold_recoverable'
        r.update(proposed_objects=objects,ai_excluded_source_objects=excluded,review_issues=issues,
                 candidate_status=status,permanent_exclusion=False,human_verified=False,
                 ai_context_triage=True,ai_equipment_crop_review=True)
        doc=item_for(r,objects,i,rid+'.jpg',GROUP,'v30_supplier_labels_ai_reviewed_draft')
        doc['ai_excluded_source_objects']=excluded;doc['ai_review_issues']=issues
        doc['source_filename']=r['filename'];doc['source_annotation_sha256']=file_sha256(r['label_path'])
        allitems.append(doc);copy(r['image_path'],BASE/'v30-review/images'/(rid+'.jpg'),r['sha256'])
        copy(r['label_path'],BASE/'v30-review/source-labels-original'/(rid+'.txt'))
        # Export only for images without ignore zones, including held drafts;
        # these remain outside the active lists until selected/reviewed.
        labels=BASE/'v30-review/labels-draft';labels.mkdir(parents=True,exist_ok=True)
        if objects and not any(o['ignore'] for o in objects):
            (labels/(rid+'.txt')).write_text(yolo(objects,r['width'],r['height']),encoding='utf-8')
        row={'id':rid,'filename':r['filename'],'image':'../v30-review/images/'+rid+'.jpg',
           'width':r['width'],'height':r['height'],'split':'train' if eligible else 'hold',
           'source_objects':[{**o,'attributes':attrs(o['class_id'])} for o in r['target_boxes']],
           'proposed_objects':objects,'excluded_objects':excluded,
           'decisions':[{'review_id':d['review_id'],'decision':d['decision'],'note':d['note']} for d in image_decisions if d['decision']!='keep_supplier_draft'],
           'note':' ; '.join(issues) if issues else 'Candidat après tri IA, toutes classes et droits individuels restant à valider humainement.',
           'provenance':'Construction Site Safety V30, licence générale déclarée CC BY 4.0 ; collection commune V1/V27/V30, réservée au Train.'}
        gallery_rows.append(row)
        (selected if eligible else holding).append(r)
        if not r['target_boxes'] and ('construction' in r['filename'].lower() or 'youtube' in r['filename'].lower()):
            backgrounds.append({'image_id':rid,'source_image':r['filename'],'status':'industrial_background_review_candidate',
                'confirmed_negative':False,'human_verified':False,'note':'Vérifier cabines, travailleurs éloignés, casques/gilets accrochés avant de confirmer zéro objet cible.'})
    dump(BASE/'review/equipment-decisions.json',list(decisions.values()))
    table(BASE/'review/proposed-corrections.csv',changes)
    dump(BASE/'review/v30-proposed-images.json',rows)
    dump(BASE/'review/v30-gallery-data.json',gallery_rows)
    table(BASE/'review/industrial-background-review.csv',backgrounds)
    table(BASE/'review/holding-manifest.csv',({'image_id':r['review_id'],'filename':r['filename'],
        'reasons':' ; '.join(r['review_issues']),'permanent_exclusion':False,'human_verified':False} for r in holding))
    tool(pack(allitems,{'source':'Roboflow CSS V30','images':717,'human_signatures_created':0,
          'supplier_predictions_are_not_ground_truth':True,'ai_context_images_seen':717,
          'equipment_crop_regions_seen':998,'native_followups_seen':13}),BASE/'v30-annotation-pack','../v30-review/images/')
    gallery(BASE/'review/v30-gallery.html','V30 : 717 originaux, corrections proposées et cas en attente',gallery_rows,'vest',
      '<p><a href="../v30-annotation-pack/annotation.html">Corriger toutes les classes</a> · <a href="proposed-corrections.csv">Journal des propositions</a> · <a href="holding-manifest.csv">Images à revoir</a></p>')
    dump(BASE/'review/native-followup-observations.json',{'human_reviews_created':0,'ai_only':True,'observations':[
      {'image_id':'W0013','observation':'Les Person sont des jambes humaines ; le chien n’est pas étiqueté Person. Source inchangée.'},
      {'image_id':'W0060','observation':'Casquette rouge et chapeau/casque avec pare-soleil à distinguer. Pas de casque ajouté automatiquement.'},
      {'image_id':'W0103','observation':'Deux boîtes Hardhat couvrent les corps entiers de personnes ; classe Person proposée. Compter et reprendre les boîtes Person restantes.'},
      {'image_id':'W0414','observation':'Les petites boîtes correspondent à des travailleurs/cabines très éloignés ; ne pas conclure à des faux positifs à partir de la miniature. Image retenue pour revue.'},
      {'image_id':'W0488','observation':'Casque réellement tenu dans les mains ; nature du haut à manches non résolue. Aucun porteur supposé ajouté.'},
      {'image_id':'W0519','observation':'Parties d’autres travailleurs tronquées en haut ; garder la question Person ouverte, retirer seulement la proposition Vest non identifiable.'},
      {'image_id':'W0531','observation':'Casque noir/dark gray réel, harnais sur haut fluorescent à manches. Classe du vêtement à arbitrer ; pas de validation de toutes les Person tronquées.'},
      {'image_id':'W0546','observation':'Gilet sans manches distinct sur tee-shirt gris sous le harnais, et casque blanc rigide, omis du fournisseur. Deux boîtes ajoutées en brouillon après inspection de la grille native ; relations au seul porteur visibles, proposées sans signature.'},
      {'image_id':'W0548','observation':'La région rose appartient à la tenue bleue, pas à un gilet distinct ; G0330/G0331 retirés des seules propositions.'},
      {'image_id':'W0558','observation':'Vêtement fluorescent ouvert à manches : ne pas le supprimer comme tee-shirt sur la seule miniature ; arbitrage humain.'},
      {'image_id':'W0600','observation':'Haut fluorescent ouvert à manches, qui pourrait être un vêtement de sécurité spécifique ; conserver ambigu au lieu de le supprimer aveuglément.'},
      {'image_id':'W0683','observation':'Haut fluorescent à manches vu de dos ; ambigu, aucune vérité terrain inventée.'},
      {'image_id':'W0698','observation':'Le casque est masqué par l’échelle ; sa boîte source vise l’échelle. Zone ignorée et image en attente plutôt que reconstruction du casque invisible.'}]})
    print('V30 staged:',len(selected),'selected drafts,',len(holding),'recoverable holds,',len(changes),'object changes.',flush=True)
    return selected,rows,changes

def combine(selected):
    folder=BASE/'candidate';folder.mkdir(exist_ok=True)
    old_pack=read(PREVIOUS/'full-annotation-pack/annotations-ai-draft.json')
    old_items={r['image_file']:r for r in old_pack['items']}
    manifests=[];items=[];taken=set();counts=Counter()
    for source in read_csv(PREVIOUS/'candidate/split-manifest.csv'):
        r=dict(source);oldsplit=r['split'];r['previous_quality_partition']=oldsplit
        if r['split']=='development_reserve':r['split']='val'
        r['review_reasons']+=';source_capture_provenance_still_unverified'
        r['source_image_path']=str(PREVIOUS/'candidate'/r['image_relpath'])
        r['source_label_path']=str(PREVIOUS/'candidate'/r['label_relpath'])
        copy(r['source_image_path'],folder/r['image_relpath'],r['image_sha256'])
        copy(r['source_label_path'],folder/r['label_relpath'],r['label_sha256'])
        item=deepcopy(old_items[Path(r['image_relpath']).name]);item['image_id']=len(items)+1
        assert item['annotation_status']=='draft' and not item.get('human_verified')
        manifests.append(r);items.append(item);taken.add(r['image_sha256']);counts['prior_candidates']+=1
    for r in selected:
        # Exact V30-vs-prior candidate comparison was performed before staging.
        assert r['sha256'] not in taken;name='v30-'+r['review_id']+'-'+r['sha256'][:12]+'.jpg'
        ir='images/all/'+name;lr='labels/all/'+Path(name).with_suffix('.txt').name
        copy(r['image_path'],folder/ir,r['sha256']);lp=folder/lr;lp.parent.mkdir(parents=True,exist_ok=True)
        lp.write_text(yolo(r['proposed_objects'],r['width'],r['height']),encoding='utf-8')
        assert parse_labels(lp.read_text(),3)
        m={'image_relpath':ir,'label_relpath':lr,'split':'train','image_sha256':r['sha256'],
            'label_sha256':file_sha256(lp),'rgb_sha256':r['pixel_sha256'],'source_group':GROUP,'duplicate_group':GROUP,
            'source_group_verified':False,'reviewer':'','human_verified':False,
            'label_version':'supplier_plus_AI_proposals_v30_20261214','confirmed_negative':False,
            'source_dataset':'Roboflow Construction Site Safety V30','source_split':r['split'],
            'license':'CC-BY-4.0 declared by publisher; individual rights review pending','image_origin':'real_or_unspecified_supplier',
            'review_reasons':'AI contact/crop triage only; full native annotation and source rights review required',
            'previous_split':r['split'],'draft_boxes':len(r['proposed_objects']),'vest_rows_proposed_removed':len(r['ai_excluded_source_objects']),
            'ambiguous_vest_regions':0,'full_annotation_review_complete':False,'holding_reason':'',
            'source_label_sha256':file_sha256(r['label_path']),'source_image_path':r['image_path'],
            'source_label_path':r['label_path'],'v30_review_id':r['review_id'],'previous_quality_partition':'not_previously_active'}
        manifests.append(m);taken.add(r['sha256']);counts['v30_added']+=1
        items.append(item_for(r,deepcopy(r['proposed_objects']),len(items)+1,name,GROUP,'v30_train_only_ai_draft'))
    table(folder/'split-manifest.csv',manifests)
    for split in ['train','val']:
        (folder/(split+'.txt')).write_text(''.join('./'+r['image_relpath']+'\n' for r in manifests if r['split']==split),encoding='utf-8')
    (folder/'data.yaml').write_text('# DRAFT: no unreviewed test labels exposed as YOLO negatives.\npath: .\ntrain: train.txt\nval: val.txt\nnc: 3\nnames:\n  0: Hardhat\n  1: Person\n  2: Safety Vest\n',encoding='utf-8')
    copy(PREVIOUS/'candidate/diagnostic-exclusions.json',folder/'diagnostic-exclusions.json')
    receipt=deepcopy(read(PREVIOUS/'candidate/release-checklist.json'))
    for key,value in list(receipt.items()):
        if isinstance(value,bool):receipt[key]=False
    receipt.update(status='NOT_READY_FOR_TRAINING',approved_by=None,approved_at=None,
        dataset_yaml_sha256=file_sha256(folder/'data.yaml'),split_manifest_sha256=file_sha256(folder/'split-manifest.csv'),
        independent_test_images_reserved=25,independent_test_labels_complete=False,
        source_independence_evidence='three post-2023 USACE capture series; overlap scan and provenance report',
        note='No empty test label files created. Test images and annotation tool live outside candidate lists. Strict release remains blocked.')
    dump(folder/'release-checklist.json',receipt)
    copy(ROOT/'scripts/validate_v4_quality_release.py',BASE/'colab/validate_v4_quality_release.py')
    tool(pack(items,{'prior_candidate_images':861,'v30_candidate_images':len(selected),'all_draft':True,
      'human_signatures_created':0,'no_predictions_used_as_ground_truth':True}),BASE/'candidate-annotation-pack','../candidate/images/all/')
    dump(BASE/'candidate-summary.json',{'active_images':len(manifests),'source_counts':dict(counts),
        'splits':dict(Counter(r['split'] for r in manifests)),
        'previous_development_reserve_to_validation':95,'independent_test_reserved_images':25,
        'independent_test_groups':3,'test_annotation_status':'not_yet_annotated; not empty negatives',
        'training_ready':False,'human_reviews_created':0,'training_performed':False})
    print('Combined candidate',len(manifests),dict(Counter(r['split'] for r in manifests)),flush=True)

def prepare_test_editor():
    intake=read(BASE/'independent-test/intake.json');items=[];rows=[]
    for i,r in enumerate(intake,1):
        ir={'image_path':r['image_path'],'sha256':r['sha256']}
        items.append(item_for(ir,[],i,r['file'],r['source_group'],'independent_source_test_needs_complete_human_annotation'))
        items[-1]['notes']='Image réelle d’une série USACE 2025 réservée au test. Aucun modèle exécuté. Toutes les annotations restent à créer, objets=[] ne signifie pas confirmé vide.'
        rows.append({'id':r['id'],'filename':r['file'],'image':'../independent-test/images/'+r['file'],
            'width':r['width'],'height':r['height'],'status':'test réservé, annotations manquantes',
            'note':items[-1]['notes'],'provenance':r['creator']+' · '+r['description_page']+' · '+r['license']})
    tool(pack(items,{'real_photos':25,'fixed_source_groups':3,'detector_predictions_used':False,
                    'complete_annotation_required':True,'human_signatures_created':0}),BASE/'test-annotation-pack','../independent-test/images/')
    gallery(BASE/'review/independent-test-gallery.html','Réserve indépendante : 25 photos, 3 séries USACE de 2025',rows,'reserve',
        '<p><a href="../test-annotation-pack/annotation.html">Annoter les 25 images de test</a> · Aucune boîte vide exportée en YOLO ; annoter avant tout benchmark.</p>')
    table(BASE/'independent-test/reserved-manifest.csv',({'image_id':r['id'],'image_relpath':'images/'+r['file'],
        'source_group':r['source_group'],'image_sha256':r['sha256'],'role':'test_reserved',
        'labels_complete':False,'human_verified':False,'detector_inference_performed':False,
        'source_url':r['description_page'],'creator':r['creator'],'license':r['license']} for r in intake))

if __name__=='__main__':
    selected,rows,changes=stage_v30();combine(selected);prepare_test_editor()
