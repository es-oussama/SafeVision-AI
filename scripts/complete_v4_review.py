"""Build one reversible review workbench, never a certified training release.

Original datasets, application and weights are read-only. Run after the visual
recovery and test drafts have been written. Human fields are never generated.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil

BASE = Path(__file__).resolve().parents[1]
PREVIOUS = BASE / 'datasets/v4_20261214_v30'
ROOT = BASE / 'datasets/v4_final_review_20261214'
NAMES = {'0':'Hardhat', '1':'Person', '2':'Safety Vest'}

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p):
    with Path(p).open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))
def table(p, records):
    p.parent.mkdir(parents=True, exist_ok=True)
    fields=list(dict.fromkeys(k for r in records for k in r))
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f, fieldnames=fields);w.writeheader();w.writerows(records)
def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    assert ROOT.resolve() in dst.resolve().parents
    if not dst.exists(): shutil.copy2(src, dst)
    if sha(src)!=sha(dst): raise ValueError('Existing output differs: '+str(dst))
def labels(item):
    if any(o['ignore'] for o in item['objects']):
        raise ValueError('Never silently export ignored zones to YOLO.')
    out=[];w=item['width'];h=item['height']
    for obj in item['objects']:
        x,y,x2,y2=obj['bbox']
        out.append(f'{obj["class_id"]} {(x+x2)/2/w:.10f} {(y+y2)/2/h:.10f} {(x2-x)/w:.10f} {(y2-y)/h:.10f}')
    return '\n'.join(out)+('\n' if out else '')
def draft(item):
    item['annotation_status']='draft';item['human_verified']=False
    for k in ['annotator','annotated_at','reviewer','reviewed_at','confirmed_empty','all_visible_target_objects_reviewed']:
        item[k]=None

def build():
    # Input observations are actual AI visual drafts, never detector outputs.
    recovered=read(ROOT/'recovery/recovery-proposals.json')
    if isinstance(recovered, dict): recovered=recovered['recoveries']
    test=read(ROOT/'test/annotations-ai-draft.json')
    intake=read(ROOT/'test/intake.json')
    original=read(PREVIOUS/'candidate-annotation-pack/annotations-ai-draft.json')
    raw=read(PREVIOUS/'v30-annotation-pack/annotations-ai-draft.json')
    proposed=read(PREVIOUS/'review/v30-proposed-images.json')
    by_w={r['review_id']:r for r in proposed}
    raw_w={f'W{int(i["image_id"]):04d}':i for i in raw['items']}
    dispositions={r['review_id']:r for r in read(ROOT/'recovery/generic-235-dispositions.json')}
    manifest=rows(PREVIOUS/'candidate/split-manifest.csv')
    item_by_file={i['image_file']:i for i in original['items']}
    candidates=deepcopy(original)
    dark_file=ROOT/'provenance/public-dark-visual-observations.json'
    if dark_file.exists():
        observations=read(dark_file)
        if isinstance(observations,dict): observations=observations.get('examples',observations.get('observations',observations.get('objects',[])))
        by_name={i['image_file']:i for i in candidates['items']}
        for observation in observations:
            item=by_name.get(observation.get('image_file',''))
            if not item: continue
            for obj in item['objects']:
                if obj['id']==observation.get('object_id') and obj['class_id']==0:
                    obj.setdefault('attributes',{})['helmet_color']='dark'
                    obj['attributes']['notes']=obj['attributes'].get('notes','')+' AI native-crop observation, not human verification; dark helmet.'
    inventory=read(ROOT/'candidate-audit/inventory.json')
    audit_file={r['image_file']:r['audit_id'] for r in inventory}
    active_w={r['v30_review_id'] for r in manifest if r.get('v30_review_id')}
    added=[]
    for rec in recovered:
        wid=rec['review_id']
        if wid in active_w: raise ValueError('Recovery already active: '+wid)
        src=by_w[wid];item=deepcopy(raw_w[wid])
        item['image_id']=len(candidates['items'])+1
        item['image_file']='v30-'+wid+'-'+src['filename']
        item['objects']=deepcopy(rec.get('objects',src['proposed_objects']))
        item['person_equipment_relations']=deepcopy(rec.get('person_equipment_relations'))
        item['notes']='AI recovery proposal, not human verified. '+rec['reason']
        item['selection_type']='v30_recovered_visual_draft'
        item['selection_reasons']=[wid, rec['reason']]
        draft(item)
        if not item['objects']: raise ValueError('Unconfirmed negative cannot be auto-recovered.')
        labels(item)
        candidates['items'].append(item);audit_file[item['image_file']]=f'C{len(candidates["items"]):04d}'
        # All RF derivatives stay together in Validation; no V3 initialization.
        row=deepcopy(manifest[-1])
        row.update(image_relpath='images/all/'+item['image_file'], label_relpath='labels/all/'+Path(item['image_file']).with_suffix('.txt').name,
                   image_sha256=item['file_sha256'],source_group='roboflow-css-historical-v1-v27-v30-common-collection',
                   duplicate_group='roboflow-css-historical-v1-v27-v30-common-collection',source_dataset='Roboflow Construction Site Safety V30',
                   source_split=src['split'],source_image_path=src['image_path'],source_label_path=src['label_path'],v30_review_id=wid,
                   label_version='AI_recovered_draft_20261215',human_verified=False,full_annotation_review_complete=False,
                   source_group_verified=False,reviewer='',confirmed_negative=False,draft_boxes=len(item['objects']),
                   ambiguous_vest_regions=0,holding_reason='',review_reasons=rec['reason'],previous_quality_partition='',
                   vest_rows_proposed_removed=0,source_label_sha256=src['label_sha256'],image_origin='real_or_generated_unspecified',
                   license='CC-BY-4.0 (publisher declaration; underlying sources need review)')
        # Image-level RGB checksum with dimensions, per the release validator.
        row['rgb_sha256']=src['pixel_sha256']
        manifest.append(row);active_w.add(wid);added.append(wid)
    candidate_file={i['image_file']:i for i in candidates['items']}
    for row in manifest:
        item=candidate_file[Path(row['image_relpath']).name]
        row['previous_split']=row['split']
        row['previous_source_group']=row['source_group']
        row['source_group']=('roboflow-css-historical-v1-v27-v30-common-collection' if row.get('v30_review_id')
                             else 'public-ultralytics-nov2026-mixed-collection')
        row['split']='val' if row.get('v30_review_id') else 'train'
        row['split_rationale']='Entire publisher collection kept in one partition; COCO YOLOv8s seed required.'
        row['human_verified']=False;row['source_group_verified']=False;row['full_annotation_review_complete']=False
        if row.get('v30_review_id'):
            src=by_w[row['v30_review_id']]['image_path']
        else: src=PREVIOUS/'candidate'/row['image_relpath']
        copy(src, ROOT/'candidate'/row['image_relpath'])
        lp=ROOT/'candidate'/row['label_relpath'];lp.parent.mkdir(parents=True,exist_ok=True)
        lp.write_text(labels(item),encoding='utf-8');row['label_sha256']=sha(lp)
    candidate_path=ROOT/'candidate'
    table(candidate_path/'split-manifest.csv',manifest)
    for split in ['train','val']:
        (candidate_path/(split+'.txt')).write_text(''.join('./'+r['image_relpath']+'\n' for r in manifest if r['split']==split),encoding='utf-8')
    (candidate_path/'data.yaml').write_text('path: .\ntrain: train.txt\nval: val.txt\nnc: 3\nnames:\n  0: Hardhat\n  1: Person\n  2: Safety Vest\n',encoding='utf-8')
    copy(PREVIOUS/'candidate/diagnostic-exclusions.json',candidate_path/'diagnostic-exclusions.json')
    receipt=read(PREVIOUS/'candidate/release-checklist.json')
    receipt.update(dataset_version='v4_final_review_20261215',dataset_yaml_sha256=sha(candidate_path/'data.yaml'),
                   split_manifest_sha256=sha(candidate_path/'split-manifest.csv'),independent_test_images_reserved=len(test['items']),
                   historical_and_raw_v1_images_in_active_training=0,
                   independent_test_labels_complete=False,status='NOT_READY_FOR_TRAINING',
                   ai_test_preannotations_prepared=True,ai_recovered_additional_images=len(added),
                   required_initialization='official YOLOv8s COCO yolov8s.pt; never best_v3.pt',
                   note='Source-disjoint collection proposal. AI drafts only. No empty test labels. Human and source gates remain active.')
    dump(candidate_path/'release-checklist.json',receipt)
    # Exact original pack identities remain available for future strict exports.
    core=(PREVIOUS/'test-annotation-pack/annotation.js').read_text(encoding='utf-8').split('  function startUI()')[0]+"})(typeof globalThis !== 'undefined' ? globalThis : this);\n"
    for name,doc in [('candidate-annotation-pack',candidates),('test-annotation-pack',test),('v30-annotation-pack',raw)]:
        folder=ROOT/name;dump(folder/'annotations-ai-draft.json',doc)
        (folder/'annotation.js').write_text(core,encoding='utf-8')
    dump(ROOT/'independent-test/intake.json',intake)
    for entry in intake: copy(entry['image_path'],ROOT/'independent-test/images'/entry['file'])
    # One physical image and one editable item per candidate/raw/test photograph.
    unified=deepcopy(original);unified['items']=[]
    unified['provenance']={'kind':'unified_visual_review_draft','detector_predictions_used':False,
                           'human_signatures_created':0,'training_performed':False}
    mapping=[];by_raw={};queued_raw={};source_path={}
    for row in manifest:
        item=candidate_file[Path(row['image_relpath']).name]
        meta={'review_id':audit_file[item['image_file']], 'role':'candidate','split':row['split'],
              'issues':row.get('review_reasons',''),'v30_review_id':row.get('v30_review_id','')}
        idx=len(unified['items'])+1;u=deepcopy(item);u['image_id']=idx;unified['items'].append(u)
        mapping.append(dict(meta,unified_id=idx,candidate_image_id=item['image_id'],v30_image_id=None,test_image_id=None))
        source_path[idx]=ROOT/'candidate'/row['image_relpath']
        if row.get('v30_review_id'):
            mapping[-1]['v30_image_id']=raw_w[row['v30_review_id']]['image_id'];queued_raw[row['v30_review_id']]=idx
    for wid,item in raw_w.items():
        if wid in queued_raw: continue
        idx=len(unified['items'])+1;u=deepcopy(item);u['image_id']=idx;unified['items'].append(u)
        src=by_w[wid]
        disposition=dispositions.get(wid,{})
        issues='\n'.join(src['review_issues'])
        if disposition:issues+='\nRevue ciblée : '+disposition['reason']
        mapping.append(dict(unified_id=idx,review_id=wid,role='held',split='outside_dataset',issues='\n'.join(src['review_issues']),
                            v30_review_id=wid,candidate_image_id=None,v30_image_id=item['image_id'],test_image_id=None))
        mapping[-1].update(issues=issues,ai_disposition=disposition.get('category','held_for_specific_review'),
                           mandatory_before_training=False)
        source_path[idx]=Path(src['image_path'])
    origins={e['file']:e for e in intake}
    for item in test['items']:
        idx=len(unified['items'])+1;u=deepcopy(item);u['image_id']=idx;unified['items'].append(u)
        mapping.append(dict(unified_id=idx,review_id=f'T{int(item["image_id"]):04d}',role='test',split='test_reserved',
                            issues=item.get('notes',''),candidate_image_id=None,v30_image_id=None,test_image_id=item['image_id']))
        source_path[idx]=Path(origins[item['image_file']]['image_path'])
    if len(set(i['file_sha256'] for i in unified['items']))!=len(unified['items']):raise ValueError('Unexpected duplicate review image')
    for item in unified['items']:copy(source_path[item['image_id']],ROOT/'images'/item['image_file'])
    dump(ROOT/'review-index.json',mapping)
    # Rights evidence is provided as evidence, never as an approval or signature.
    sources=deepcopy(read(PREVIOUS/'review/source-review-template.json'))
    current_groups={r['source_group'] for r in manifest}|{e['source_group'] for e in intake}
    sources['groups']={k:v for k,v in sources['groups'].items() if k in current_groups}
    for group in current_groups:
        sources['groups'].setdefault(group,{'approved':False,'reviewer':None,'reviewed_at':None,'identity_evidence':None,'rights_evidence':None,'image_origin':None})
    for group in {e['source_group'] for e in intake}:
        sources['groups'].setdefault(group,{'approved':False,'reviewer':None,'reviewed_at':None,'identity_evidence':None,'rights_evidence':None,'image_origin':None})
    for group,entry in sources['groups'].items():
        if group.startswith('public-'):
            entry['suggested_identity_evidence']='Conservative whole Ultralytics collection in Train; exact per-photo capture not documented.'
            entry['suggested_rights_evidence']='https://docs.ultralytics.com/datasets/detect/construction-ppe/ ; dataset CC-BY-4.0; mixed collected/generated origin.'
            entry['suggested_image_origin']='mixed_documented'
        elif group.startswith('roboflow-'):
            entry['suggested_identity_evidence']='V1/V27/V30 common supplier collection, all in Validation. Not an independent comparison set for V1–V3.'
            entry['suggested_rights_evidence']='https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/30 ; publisher CC-BY-4.0, underlying watermarked sources unresolved.'
            entry['suggested_image_origin']='mixed_documented'
        else:
            group_origins=[e for e in intake if e['source_group']==group]
            entry['suggested_identity_evidence']=' ; '.join(sorted({e.get('description_page',e.get('source_url','')) for e in group_origins}))
            entry['suggested_rights_evidence']=' ; '.join(sorted({e.get('license','')+' '+e.get('license_url','') for e in group_origins}))
            entry['suggested_image_origin']='real'
    unified['source_review']=sources
    dump(ROOT/'source-review-template.json',sources)
    dump(ROOT/'annotations-unified-draft.json',unified)
    build_ui(unified,mapping)
    # Future strict compiler remains identical in its human and provenance gates.
    for fname in ['compile_verified_labels.py','validate_v4_quality_release.py']:
        src=(PREVIOUS/'colab'/fname).read_text(encoding='utf-8')
        if fname=='compile_verified_labels.py':
            src=src.replace("'source_dataset':'USACE independent project test'","'source_dataset':r.get('source_dataset','Documented independent real photographs')")
            src=src.replace("diagnostic_source_provenance_exclusion_verified=True,individual_source_rights_reviewed=True,", "diagnostic_source_provenance_exclusion_verified=True,diagnostic_30_exact_and_pixel_hashes_excluded=True,individual_source_rights_reviewed=True,")
            src=src.replace("validation=inspect(dst,structural=False);", "shutil.copy2(prepared/'ATTRIBUTION.md',output/'ATTRIBUTION.md')\n    shutil.copy2(prepared/'independent-test/intake.json',output/'test-source-intake.json')\n    validation=inspect(dst,structural=False);")
        dst=ROOT/'colab'/fname;dst.parent.mkdir(exist_ok=True);dst.write_text(src,encoding='utf-8')
    stats=[]
    for split in ['train','val']:
        selected=[r for r in manifest if r['split']==split];counts=Counter()
        for row in selected:counts.update(str(o['class_id']) for o in candidate_file[Path(row['image_relpath']).name]['objects'])
        stats.append(dict(split=split,images=len(selected),**{NAMES[k]:counts[k] for k in NAMES}))
    test_counts=Counter(str(o['class_id']) for i in test['items'] for o in i['objects'] if not o['ignore'])
    stats.append(dict(split='test_AI_draft_reserved',images=len(test['items']),**{NAMES[k]:test_counts[k] for k in NAMES}))
    table(ROOT/'statistics/partitions.csv',stats)
    result={'candidate_images':len(candidates['items']),'candidate_boxes':sum(len(i['objects']) for i in candidates['items']),
            'original_candidate_images':983,'recovered_additional':added,'held_remaining':717-len(active_w),
            'test_images':len(test['items']),'unified_queue_images':len(unified['items']),
            'partitions':stats,'human_signatures_created':0,'training_performed':False,
            'ready_for_training':False,'source_group_count':len(sources['groups'])}
    dump(ROOT/'build-summary.json',result)
    return result

def build_ui(doc,mapping):
    original=(PREVIOUS/'test-annotation-pack/annotation.html').read_text(encoding='utf-8')
    original=re.sub(r'<script id="annotationTemplate".*?</script>',
                    lambda _: '<script id="annotationTemplate" type="application/json">'+json.dumps(doc,ensure_ascii=False).replace('</','<\\/')+'</script>',
                    original,flags=re.S)
    original=original.replace('annotation.css','annotation.css').replace('<title>SafeVision — annotation humaine V4</title>','<title>SafeVision V4 — revue finale unique</title>')
    original=original.replace('Annoter les originaux','Revue finale du dataset V4')
    original=original.replace('images du lot sans prédictions.', 'Une file unique : candidats, cas V30 en attente et test indépendant. Les boîtes sont des brouillons fournisseur/IA, sans validation humaine.')
    original=original.replace('<h2>2. Objets humains</h2>','<h2>2. Objets proposés</h2>')
    extra='''<section class="review-queue"><h2>File de revue unique</h2><p id="queueSummary"></p>
<div class="actions"><label>Lot <select id="roleFilter"><option value="all">Tous</option><option value="candidate">Candidats Train/Validation</option><option value="held">V30 en attente (facultatif)</option><option value="test" selected>Test indépendant prioritaire</option></select></label>
<label>Priorité <select id="issueFilter"><option value="all">Toutes</option><option value="ignore">Zones ambiguës</option><option value="empty">Sans boîte, négatif non confirmé</option><option value="dark">Casques sombres renseignés</option><option value="tiny">Petits objets (&lt; 16 px à 640)</option><option value="draft">Sans soumission humaine</option><option value="submitted">Seconde revue attendue</option></select></label>
<label>Recherche <input id="queueSearch" placeholder="W0123, C0001, nom ou motif"></label><button id="queuePrev">Page précédente</button><button id="queueNext">Page suivante</button></div>
<p id="queuePage"></p><div id="queueGallery"></div><p id="queueDetail"></p>
<details><summary>Soumission par page après examen personnel des originaux</summary><p>La galerie est un index. Ouvrez chaque original pour vérifier toutes les boîtes avant d'attester. Aucun nom ni signature n'est prérempli. Cette action ne sélectionne pas les images V30 en attente pour l'entraînement.</p>
<label>Votre nom réel <input id="batchName" autocomplete="off"></label><label class="check"><input id="batchAttest" type="checkbox">J'ai personnellement examiné les originaux des images cochées, leurs classes, limites visibles et relations ; les images sans boîte sont réellement vides des trois classes.</label>
<button id="batchSubmit">Soumettre les images cochées</button><button id="batchVerify">Attester la seconde revue des images cochées</button></details>
<details><summary>Provenances et licences — décisions humaines séparées</summary><p>Les preuves suggérées ne sont pas des autorisations. Les cases sont initialement décochées. Ne confirmez pas des droits d'images tierces à partir de la seule licence fournisseur.</p><label>Groupe <select id="sourceGroup"></select></label><p id="sourceEvidence"></p>
<label>Preuve de la source / session <textarea id="identityEvidence"></textarea></label><label>Preuve des droits <textarea id="rightsEvidence"></textarea></label><label>Origine <select id="sourceOrigin"><option value="">À décider</option><option value="real">Photographie réelle</option><option value="synthetic">Synthétique documentée</option><option value="mixed_documented">Collection mixte documentée</option></select></label>
<label>Nom du responsable <input id="sourceReviewer"></label><label class="check"><input id="sourceAttest" type="checkbox">J'ai vérifié ces preuves et autorise ce groupe pour cet usage.</label><button id="approveSource">Enregistrer cette décision</button>
<hr><label>Responsable final <input id="releaseReviewer"></label><label class="check"><input id="diagnosticAttest" type="checkbox">Les sources des 30 images de diagnostic et leurs dérivés sont exclus.</label><label class="check"><input id="independenceAttest" type="checkbox">Les sources du test sont distinctes des entraînements connus des quatre modèles.</label><label class="check"><input id="frozenAttest" type="checkbox">La sélection du test est figée avant toute inférence et restera sans ajustement sur ses résultats.</label><button id="approveReleaseSources">Enregistrer ces attestations de provenance</button></details></section>'''
    original=original.replace('<main>', '<main>'+extra,1)
    original=original.replace('href="GUIDE_FR.md"','href="CHECKLIST_FINALE_FR.md"').replace('href="V4_ANNOTATION_SCHEMA.md"','href="REPORT_FR.md"')
    original=original.replace('<script src="annotation.js"></script>', '<script id="reviewIndex" type="application/json">'+json.dumps(mapping,ensure_ascii=False).replace('</','<\\/')+'</script><script src="annotation.js"></script><script src="workbench.js"></script>')
    (ROOT/'index.html').write_text(original,encoding='utf-8')
    css=(PREVIOUS/'test-annotation-pack/annotation.css').read_text(encoding='utf-8')
    css+='\n#queueGallery{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}#queueGallery article{border:1px solid #415267;padding:8px;border-radius:8px}#queueGallery svg{width:100%;height:200px;background:#121d2c}#queueGallery button{display:block;width:100%}.review-queue{padding:20px;background:#f6fafc;border-radius:12px;margin-bottom:20px}#queueDetail{white-space:pre-wrap}#sourceEvidence{white-space:pre-wrap;overflow-wrap:anywhere}@media(max-width:900px){#queueGallery{grid-template-columns:repeat(2,minmax(0,1fr))}}\n'
    (ROOT/'annotation.css').write_text(css,encoding='utf-8')
    js=(PREVIOUS/'test-annotation-pack/annotation.js').read_text(encoding='utf-8')
    js=js.replace("${item.timestamp_seconds.toFixed(3)} s", "${item.timestamp_seconds == null ? 'photo fixe' : item.timestamp_seconds.toFixed(3)+' s'}")
    js=js.replace('../independent-test/images/${encodeURIComponent(item.image_file)}', 'images/${encodeURIComponent(item.image_file)}')
    js=js.replace('boîtes humaines', 'boîtes proposées')
    js=js.replace('function render() { renderStatus(); renderBoxes(); renderObjectList(); renderInspector(); renderRelations(); }',
                  "function render() { renderStatus(); renderBoxes(); renderObjectList(); renderInspector(); renderRelations(); global.dispatchEvent(new Event('safevision:render')); }")
    js=js.replace('    chooseImage(0);', "    global.SafeVisionWorkbench = {get dataset(){return dataset;}, get index(){return currentIndex;}, chooseImage, render, markDirty, notify};\n    chooseImage(0);")
    js=js.replace("const imported = orderedDocument(JSON.parse(await file.text()),template);", """const imported = orderedDocument(JSON.parse(await file.text()),template);
        if (!imported.source_review || !imported.source_review.groups || JSON.stringify(Object.keys(imported.source_review.groups).sort()) !== JSON.stringify(Object.keys(template.source_review.groups).sort())) throw new Error('Provenances absentes ou groupes modifiés. Importez le JSON de cette interface unique.');""")
    js=js.replace("chooseImage(currentIndex); notify('JSON importé", "chooseImage(currentIndex); global.dispatchEvent(new Event('safevision:import')); notify('JSON importé")
    (ROOT/'annotation.js').write_text(js,encoding='utf-8')
    (ROOT/'workbench.js').write_text((BASE/'scripts/v4_review_workbench.js').read_text(encoding='utf-8'),encoding='utf-8')

if __name__=='__main__':
    if hasattr(__import__('sys').stdout,'reconfigure'): __import__('sys').stdout.reconfigure(encoding='utf-8')
    print(json.dumps(build(),ensure_ascii=False,indent=2))
