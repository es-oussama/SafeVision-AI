"""Build a reversible quality preparation pack. No detector import or training.

AI decisions are proposals. Every human and release gate stays false. Raw V1
images are a recovery pool: its sparse labels must not become training negatives.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil
import zipfile

from PIL import Image, ImageOps
from prepare_v4_quality_review import BASE, OLD, ROOT
from stage_v4_dataset import dump, parse_labels, relative_box, file_sha256, image_metrics

NAMES = {0: 'Hardhat', 1: 'Person', 2: 'Safety Vest'}
POLICY = ('Annoter les parties visibles des personnes identifiables, véritables casques de sécurité de toute couleur, '
          'et gilets de sécurité identifiables. Ne pas assimiler tee-shirts, vestes ordinaires, hauts réfléchissants '
          'à manches ou harnais seuls à un gilet. Toute incertitude reste en brouillon ; aucun objet prédit utilisé comme vérité terrain.')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def table(path, rows, fields=None):
    rows=list(rows)
    fields=fields or list(dict.fromkeys(k for r in rows for k in r))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)


def owned_copy(src, dst, expected=None):
    """Real copy, never a hard link that could mutate the preserved source."""
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    assert BASE.resolve() in dst.resolve().parents
    if not dst.exists():
        shutil.copy2(src, dst)
    assert file_sha256(dst) == (expected or file_sha256(src))


def consolidate():
    folder = BASE/'review/ai-decisions'
    decisions = {}
    for page in range(1, 39):
        record = read(folder/f'object-page-{page:03d}.json')
        assert record['viewed'] is True and record['human_review_created'] is False
        for r in record['items']:
            assert r['review_id'] not in decisions and r['human_verified'] is False
            decisions[r['review_id']] = {**r, 'page':page, 'page_note':record.get('page_note',record.get('notes',''))}
    assert set(decisions) == {f'V{i:04d}' for i in range(1,1811)}
    for r in read(folder/'ai-followup-overrides.json')['items']:
        old = decisions[r['review_id']]
        decisions[r['review_id']] = {**old, **r, 'prior_ai_decision':old['decision'],
                                    'human_verified':False, 'status':'AI_draft'}
    objects = read(BASE/'review/vest-objects.json')
    rows = [{**r, **decisions[r['review_id']]} for r in objects]
    assert len(rows) == 1810
    dump(BASE/'review/vest-decisions.json', rows)
    table(BASE/'review/vest-decisions.csv', ({**r, 'bbox_xyxy':json.dumps(r['bbox_xyxy'])} for r in rows))
    coverage = read(BASE/'review/coverage.json')
    expected = {'vest-context':20, 'legacy-triage':44, 'legacy-unaugmented':13}
    for kind, count in expected.items():
        for page in range(1,count+1):
            assert read(folder/f'{kind}-page-{page:03d}.json')['viewed'] is True
    coverage.update(ai_visual_review_completed=True,
        ai_review_scope='800 context thumbnails + 1810 garment crops; 2799 legacy 128px triage thumbnails, including 196 also seen at 280px; not pixel-level certification',
        vest_crop_decisions=dict(Counter(r['decision'] for r in rows)),
        human_review_completed=False, human_verified_images=0, training_performed=False)
    dump(BASE/'review/coverage.json', coverage)
    return rows


def attrs(cls):
    a = {'occlusion':'unknown',
         'notes':'Boîte fournisseur en brouillon ; troncature, occultation et limites visibles restent à vérifier.'}
    if cls == 0:a['helmet_color']='unknown'
    if cls == 1:a['orientation']='unknown'
    return a


def stage_public(decisions):
    original = read_csv(OLD/'candidate/split-manifest.csv')
    vest = read(BASE/'review/vest-images.json')
    image_by_name = {r['filename']:r for r in vest}
    by_file = defaultdict(dict)
    for r in decisions:by_file[r['filename']][r['source_line']] = r
    rows, correction_log, annotation_items, gallery = [], [], [], []
    c = BASE/'candidate'
    for index, src in enumerate(original,1):
        name = Path(src['image_relpath']).name
        ip, lp = OLD/'candidate'/src['image_relpath'], OLD/'candidate'/src['label_relpath']
        dest = c/'images/all'/name
        owned_copy(ip,dest,src['image_sha256'])
        assert file_sha256(lp) == src['label_sha256']
        boxes = parse_labels(lp.read_text(encoding='utf-8'),3)
        with Image.open(dest) as im:
            im=ImageOps.exif_transpose(im).convert('RGB');w,h=im.size
            rgb=hashlib.sha256(im.tobytes()).hexdigest()
        kept, originals, proposed, excluded, ambiguous = [], [], [], [], []
        for b in boxes:
            box = relative_box(b,w,h)
            cls = b['class_id']; decision = by_file[name].get(b['line'])
            assert (cls == 2) == (decision is not None)
            obj = {'id':f'O{b["line"]:04d}','class_id':cls,'bbox':box,'ignore':False,'attributes':attrs(cls)}
            originals.append(obj)
            if decision and decision['decision'].startswith('exclude_'):
                excluded.append({**obj,'review_id':decision['review_id'],'ai_decision':decision['decision']})
                correction_log.append({'image':name,'review_id':decision['review_id'], 'source_line':b['line'],
                    'original_row':b['original_row'],'action':'propose_remove_out_of_target_vest_in_derived_copy',
                    'reason':decision['decision'],'page_note':decision['page_note'],
                    'original_retained':True,'human_verified':False})
                continue
            kept.append(b['original_row'])
            if decision and decision['decision'].startswith('ambiguous_'):
                ambiguous.append(decision['review_id']);obj={**obj,'ignore':True}
                obj['attributes']={**obj['attributes'],'notes':decision['note']+' '+decision['page_note']}
            proposed.append(obj)
        # Unknown boxes or empty target labels do not become certain negatives.
        holding = bool(ambiguous) or not kept
        split = 'hold' if holding else {'train':'train','val':'val','test':'development_reserve'}[src['split']]
        label = c/'labels/all'/Path(name).with_suffix('.txt')
        label.parent.mkdir(parents=True,exist_ok=True)
        label.write_text('\n'.join(kept)+('\n' if kept else ''),encoding='utf-8')
        owned_copy(lp, c/'publisher-labels-original'/Path(name).with_suffix('.txt'),src['label_sha256'])
        parse_labels(label.read_text(),3)
        r={**src,'image_relpath':dest.relative_to(c).as_posix(),'label_relpath':label.relative_to(c).as_posix(),
           'previous_split':src['split'],'split':split,'label_sha256':file_sha256(label),
           'draft_boxes':len(kept),'vest_rows_proposed_removed':len(excluded),'ambiguous_vest_regions':len(ambiguous),
           'source_group_verified':False,'human_verified':False,'reviewer':'','label_version':'AI_semantic_correction_draft_20261214',
           'confirmed_negative':False,'full_annotation_review_complete':False,
           'holding_reason':'ambiguous_vest_or_unconfirmed_empty' if holding else '',
           'source_label_sha256':src['label_sha256']}
        rows.append(r)
        if name in image_by_name:
            v=image_by_name[name];rid=v['review_id']
            item={'image_id':int(rid[1:]),'image_file':name,'file_sha256':src['image_sha256'],
                'width':w,'height':h,'rgb_sha256':rgb,'source_id':src['source_group'],
                'source_video_sha256':None,'frame_index':None,'timestamp_seconds':None,
                'selection_type':'supplier_vest_semantic_review',
                'selection_reasons':['all_800_images_with_supplier_vest', 'AI_visual_draft_not_reference_truth'],
                'annotation_status':'draft','objects':proposed,'person_equipment_relations':None,
                'confirmed_empty':None,'all_visible_target_objects_reviewed':None,
                'annotator':None,'annotated_at':None,'reviewer':None,'reviewed_at':None,
                'notes':'Annotations fournisseur corrigées en brouillon IA ; toutes les classes et objets manquants restent à vérifier.',
                'ai_excluded_source_objects':excluded,'human_verified':False}
            annotation_items.append(item)
            gallery.append({'id':rid,'filename':name,'image':'../candidate/'+r['image_relpath'],'width':w,'height':h,
                'source_objects':originals,'proposed_objects':proposed,'excluded_objects':excluded,
                'decisions':list(by_file[name].values()),'split':split,'human_verified':False})
    annotation_items.sort(key=lambda r:r['image_id']);gallery.sort(key=lambda r:r['id'])
    assert len(annotation_items)==800
    pack={'schema_version':1,'format':'safevision_human_ground_truth_v1','classes':{str(k):v for k,v in NAMES.items()},
        'annotation_status':'draft','annotation_policy':POLICY,
        'bbox_format':'XYXY absolute original-image pixels, visible extent only',
        'objects_null_means':'unknown/unannotated; never a confirmed negative',
        'provenance':{'source':'supplier labels + AI visual semantic proposals, no YOLO predictions',
                      'human_signatures_created':0,'images':800,'all_objects_still_need_human_review':True},
        'items':annotation_items}
    dump(BASE/'annotation-pack/annotations-ai-draft.json',pack)
    table(BASE/'review/proposed-corrections.csv',correction_log)
    dump(BASE/'review/vest-gallery-data.json',gallery)
    return rows,gallery


def recovery_register():
    legacy=read(BASE/'review/legacy-images.json');raw=read(BASE/'recovery-parent-draft/inventory.json')
    links=read_csv(BASE/'recovery-parent-draft/historical-parent-links.csv')
    by_old=defaultdict(list)
    for r in links:by_old[r['historical_review_id']].append(r)
    flags=defaultdict(list)
    for r in read(BASE/'review/ai-decisions/legacy-additional-watchlist.json')['items']:
        flags[r['review_id']].append(r['issue'])
    for r in legacy:
        original=BASE/'legacy-recovery/originals'/r['original_image']
        owned_copy(r['image_path'],original,r['image_sha256'])
        label_dest=original.parent.parent/'labels'/original.with_suffix('.txt').name
        owned_copy(r['label_path'],label_dest,r['label_sha256'])
        support=[a for a in by_old[r['review_id']] if a['feature_evidence'].startswith('supported')]
        r.update(visual_triage='AI_thumbnail_triage_completed_not_full_annotation_certification',
            closer_context_seen=r['old_split']!='train', human_verified=False,permanent_exclusion=False,
            historical_parent_hints=len(by_old[r['review_id']]),feature_supported_parent_links=len(support),
            proposed_raw_parent_ids=','.join(a['parent_review_id'] for a in support),
            additional_review_flags=';'.join(flags[r['review_id']]),
            eligible_for_independent_test=False,
            recovery_action='prefer_raw_parent_pending_full_reannotation' if support else r['recovery_action'],
            portable_image=original.relative_to(BASE).as_posix())
    dump(BASE/'legacy-recovery/register.json',legacy)
    table(BASE/'legacy-recovery/register.csv',({**r,'classes':json.dumps(r['classes'])} for r in legacy))
    for r in raw:
        r.update(status='reannotation_required_labels_incomplete',eligible_for_training=False,
                 confirmed_empty=False,eligible_for_final_test=False,human_verified=False)
    dump(BASE/'recovery-parent-draft/reuse-status.json',raw)
    oldcases=read(OLD/'review/ai-visual-review.json')
    dump(BASE/'legacy-recovery/prior-156-error-reviews-AI-only.json',oldcases)
    owned_copy(OLD/'review/manifest.json',BASE/'legacy-recovery/prior-156-error-manifest.json')
    dump(BASE/'legacy-recovery/README_STATUS.json',{
        'historical_images_preserved':len(legacy),'permanently_excluded':0,
        'declared_license':'CC-BY-4.0 supported by NOTICE, original notebook and public v27',
        'individual_stock_rights_still_to_verify':True,
        'raw_v1_images_recovered':len(raw),'raw_v1_target_labels_empty':sum(r['draft_label_rows']==0 for r in raw),
        'warning':'Sparse source V1 labels omit visible people and vests. No raw image becomes a confirmed negative. None is a training or final-test member.',
        'fully_reconstructed_historical_mosaics':0,'human_verified_images':0})
    return legacy,raw


def reserve_intake():
    rows=[]
    for folder in ['background-intake','dark-helmet-intake']:
        for r in read(OLD/'supplemental'/folder/'sources.json'):
            src=OLD/'supplemental'/folder/r['file']
            if not src.exists():continue
            dest=BASE/'independent-reserve/images'/r['file'];owned_copy(src,dest,r['sha256'])
            w,h,pix,dh=image_metrics(dest.read_bytes(),True,True)
            # The museum-only object is an enrichment example, not a deployment test.
            role='enrichment_object_only' if r['id'].endswith('steel') else 'independent_reserve_candidate'
            rows.append({**r,'image_path':str(dest),'image_relpath':dest.relative_to(BASE).as_posix(),
                'width':w,'height':h,'image_sha256':r['sha256'],'pixel_sha256':pix,'dhash64':dh,
                'role':role,'human_verified':False,'confirmed_negative':False,
                'source_group_verified':False,'independence_certified':False,'labels_available':False,
                'status':'pending_annotation_rights_and_independence_review'})
    assert len(rows)==4
    dump(BASE/'independent-reserve/intake.json',rows)
    table(BASE/'independent-reserve/intake.csv',rows)
    return rows


def audit_duplicates(public,legacy,raw,reserve):
    entries=[]
    for r in public:
        w,h,pix,dh=image_metrics((BASE/'candidate'/r['image_relpath']).read_bytes(),True,True)
        entries.append({'id':Path(r['image_relpath']).stem,'collection':'public','split':r['split'],
            'source_group':r['source_group'],'sha256':r['image_sha256'],'pixel_sha256':pix,'dhash64':dh})
    for r in legacy:
        _,_,pix,dh=image_metrics(Path(r['image_path']).read_bytes(),True,True)
        entries.append({'id':r['review_id'],'collection':'legacy','split':'recovery_only',
            'source_group':'historical_collection_all_parents_unresolved','sha256':r['image_sha256'],'pixel_sha256':pix,'dhash64':dh})
    for r in raw:
        entries.append({'id':r['review_id'],'collection':'raw_v1','split':'recovery_only',
            'source_group':'historical_collection_all_parents_unresolved','sha256':r['image_sha256'],
            'pixel_sha256':r['pixel_sha256'],'dhash64':r['dhash64']})
    for r in reserve:
        entries.append({'id':r['id'],'collection':'reserve','split':r['role'],
            'source_group':r['source_group'],'sha256':r['image_sha256'],
            'pixel_sha256':r['pixel_sha256'],'dhash64':r['dhash64']})
    exact=[];near=[]
    for field in ['sha256','pixel_sha256']:
        grouped=defaultdict(list)
        for r in entries:grouped[r[field]].append(r)
        for key,items in grouped.items():
            if len(items)>1:exact.append({'method':field,'hash':key,'ids':[r['id'] for r in items],
                'collections':sorted({r['collection'] for r in items}),'action':'preserve_and_review_lineage'})
    for i,a in enumerate(entries):
        for b in entries[i+1:]:
            d=(int(a['dhash64'])^int(b['dhash64'])).bit_count()
            if d<=2 and a['pixel_sha256']!=b['pixel_sha256']:
                near.append({'first':a['id'],'second':b['id'],'first_collection':a['collection'],
                    'second_collection':b['collection'],'distance':d,
                    'same_conservative_group':a['source_group']==b['source_group'],
                    'action':'AI_similarity_candidate_only_do_not_delete_or_claim_duplicate'})
    diag=read(OLD/'candidate/diagnostic-exclusions.json')
    diagnostic=[]
    for r in entries:
        for d in diag['images']:
            if r['sha256']==d['file_sha256'] or r['pixel_sha256']==d['pixel_sha256_audit']:
                diagnostic.append({'id':r['id'],'diagnostic_image':d['image_file'],'collection':r['collection']})
    active={r['source_group']:set() for r in public if r['split']!='hold'}
    for r in public:
        if r['split']!='hold':active[r['source_group']].add(r['split'])
    group_conflicts={k:sorted(v) for k,v in active.items() if len(v)>1}
    assert not group_conflicts and not diagnostic
    dump(BASE/'leakage/exact-duplicates.json',exact)
    table(BASE/'leakage/near-duplicates.csv',near,fields=['first','second','first_collection','second_collection','distance','same_conservative_group','action'])
    dump(BASE/'leakage/image-fingerprints.json',entries)
    dump(BASE/'leakage/summary.json',{'images_compared':len(entries),'exact_duplicate_groups_by_method':dict(Counter(r['method'] for r in exact)),
        'near_duplicate_candidates_hamming_le_2':len(near),'diagnostic_exact_or_pixel_matches':diagnostic,
        'source_group_cross_partition_conflicts':group_conflicts,
        'group_independence_certified':False,'all_mosaic_parents_known':False,
        'limitations':'Hashes cannot rule out transformed crops, unknown video parents, or shared anonymous source sessions. Independent reserve is unsealed.'})
    owned_copy(OLD/'candidate/diagnostic-exclusions.json',BASE/'candidate/diagnostic-exclusions.json')
    return entries,exact,near


def main():
    decisions=consolidate()
    public,gallery=stage_public(decisions)
    legacy,raw=recovery_register()
    reserve=reserve_intake()
    audit_duplicates(public,legacy,raw,reserve)
    table(BASE/'candidate/all-images-register.csv',public)
    table(BASE/'candidate/split-manifest.csv',[r for r in public if r['split']!='hold'])
    table(BASE/'review/hold-manifest.csv',[r for r in public if r['split']=='hold'])
    for split in ['train','val','development_reserve']:
        (BASE/'candidate'/f'{split}.txt').write_text(''.join('./'+r['image_relpath']+'\n' for r in public if r['split']==split),encoding='utf-8')
    (BASE/'candidate/data.yaml').write_text('path: .\ntrain: train.txt\nval: val.txt\n# development_reserve.txt is NOT an independent final test.\n# test is deliberately absent until the independent reserve is annotated and sealed.\nnames:\n  0: Hardhat\n  1: Person\n  2: Safety Vest\n',encoding='utf-8')
    for name in ['LICENSE-source-CC-BY-4.0.txt','ATTRIBUTION.md']:
        owned_copy(OLD/'candidate'/name,BASE/'candidate'/name)
    counts=defaultdict(Counter)
    for r in public:
        for b in parse_labels((BASE/'candidate'/r['label_relpath']).read_text(),3):
            counts[r['split']][NAMES[b['class_id']]]+=1
    summary={'dataset_version':'v4_quality_preparation_20261214','status':'NOT_READY_FOR_TRAINING',
        'public_images':len(public),'partition_images':dict(Counter(r['split'] for r in public)),
        'partition_draft_boxes':{k:dict(v) for k,v in counts.items()},
        'vest_regions_reviewed':len(decisions),'vest_decisions':dict(Counter(r['decision'] for r in decisions)),
        'proposed_vest_row_removals':sum(r['decision'].startswith('exclude_') for r in decisions),
        'ambiguous_vest_regions':sum(r['decision'].startswith('ambiguous_') for r in decisions),
        'historical_images_preserved':len(legacy),'raw_parent_images_recovered':len(raw),
        'raw_parent_images_eligible_for_training':0,'new_human_reviews':0,
        'independent_reserve_candidates':sum(r['role']=='independent_reserve_candidate' for r in reserve),
        'curated_object_only_enrichment':sum(r['role']=='enrichment_object_only' for r in reserve),
        'independent_test_sealed':False,'training_performed':False,'model_inference_performed':False,
        'target_split':'70/15/15 only if actual source groups allow; no random per-image rebalancing',
        'created_at_utc':datetime.now(timezone.utc).isoformat()}
    dump(BASE/'quality-summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
