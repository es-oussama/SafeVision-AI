"""Prepare source-label review, provenance links and cross-version fingerprints.

No learned model is used. Image similarity is evidence of a common scene,
never a certified annotation or an automatic reason to delete a changed frame.
"""
from __future__ import annotations
from collections import Counter,defaultdict
import csv
from functools import lru_cache
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image,ImageDraw

from prepare_v30_intake import BASE,PREVIOUS,ROOT,dump
from prepare_v4_quality_review import boards,fit
from stage_v4_dataset import parse_labels,relative_box
from recover_v4_parent_lineage import canonical,features,compare


def table(path,rows,fields=None):
    rows=list(rows);fields=fields or list(dict.fromkeys(k for r in rows for k in r))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def inventory():
    report=read(BASE/'audit/v30-rebased/report.json')
    rows=[];equipment=[];mapping=[]
    target={2:0,8:1,11:2}
    for i,rec in enumerate(sorted(report['records'],key=lambda r:r['image']),1):
        rid=f'W{i:04d}';ip=BASE/'raw-extracted'/rec['image'];lp=BASE/'raw-extracted'/rec['label']
        allboxes=parse_labels(lp.read_text(encoding='utf-8'),25)
        boxes=[];seen=set();issues=[]
        for b in allboxes:
            cls=target.get(b['class_id'])
            mapping.append({'image_id':rid,'source_line':b['line'],'source_class_id':b['class_id'],
                'source_class':report['class_names'][str(b['class_id'])],'target_class':cls,
                'action':'copy_to_draft_by_class_name' if cls is not None else 'outside_target_original_retained'})
            if cls is None:continue
            xy=relative_box(b,rec['width'],rec['height'])
            fingerprint=(cls,*b['xywh'])
            if fingerprint in seen:issues.append('duplicate_target_row')
            seen.add(fingerprint)
            obj={'id':f'O{b["line"]:04d}','class_id':cls,'bbox':xy,'ignore':False,
                'source_line':b['line'],'source_row':b['original_row'],'source_class_id':b['class_id']}
            boxes.append(obj)
            if cls in [0,2]:
                eid=('H' if cls==0 else 'G')+f'{sum(r["class_id"]==cls for r in equipment)+1:04d}'
                equipment.append({'review_id':eid,'image_id':rid,'class_id':cls,'object_id':obj['id'],
                    'image_path':str(ip),'filename':ip.name,'width':rec['width'],'height':rec['height'],
                    'bbox':xy,'human_verified':False,'ai_decision':None})
                obj['equipment_review_id']=eid
        counts=Counter(b['class_id'] for b in boxes)
        if not boxes:issues.append('no_target_labels_not_a_confirmed_negative')
        if not counts[1] and (counts[0] or counts[2]):issues.append('equipment_without_person_needs_visible_context')
        rows.append({**rec,'review_id':rid,'filename':ip.name,'image_path':str(ip),'label_path':str(lp),
            'canonical_parent_hint':canonical(ip.name),'target_boxes':boxes,'target_classes':dict(counts),
            'automated_review_flags':issues,'human_verified':False,'eligible_for_independent_test':False,
            'source_collection':'roboflow_css_v1_v27_v30_common_collection'})
    dump(BASE/'review/v30-images.json',rows);dump(BASE/'review/equipment-regions.json',equipment)
    table(BASE/'review/mapping-decisions.csv',mapping)
    def context(r,tw,th):
        with Image.open(r['image_path']) as im:im=im.convert('RGB')
        draw=ImageDraw.Draw(im)
        for b in r['target_boxes']:
            draw.rectangle(b['bbox'],outline={0:'#e9ae27',1:'#1da4d8',2:'#ee65c0'}[b['class_id']],width=max(1,int(max(im.size)/450)))
        desc=' '.join(str(r['target_classes'].get(k,0))+c for k,c in [(0,'H'),(1,'P'),(2,'V')])
        return fit(im,(tw,th)),r['review_id']+' '+desc
    boards(rows,BASE/'review/context',6,4,(280,240),context)
    def crop(r,tw,th):
        x,y,x2,y2=r['bbox'];w=x2-x;h=y2-y
        left=max(0,math.floor(x-.35*w));top=max(0,math.floor(y-.25*h))
        right=min(r['width'],math.ceil(x2+.35*w));bottom=min(r['height'],math.ceil(y2+.25*h))
        with Image.open(r['image_path']) as im:im=im.convert('RGB').crop((left,top,right,bottom))
        ImageDraw.Draw(im).rectangle((x-left,y-top,x2-left,y2-top),outline='#28a6cc',width=max(1,int(max(w,h)/200)))
        return fit(im,(tw,th)),f'{r["review_id"]}/{r["image_id"]} {w:.0f}x{h:.0f}'
    for cls,kind in [(0,'helmets'),(2,'vests')]:
        items=[r for r in equipment if r['class_id']==cls]
        boards(items,BASE/'review'/kind,6,8,(184,184),crop)
    dump(BASE/'review/equipment-regions.json',equipment)
    dump(BASE/'review/v30-images.json',rows)
    print('Review sheets ready:',len(rows),'images;',dict(Counter(r['class_id'] for r in equipment)),'equipment regions',flush=True)
    return rows


def similarity(first,second):
    """Conservative full-frame evidence; not an image-quality/accuracy score."""
    a=cv2.imread(str(first),cv2.IMREAD_COLOR);b=cv2.imread(str(second),cv2.IMREAD_COLOR)
    a=cv2.resize(a,(192,192)).astype(np.float32);b=cv2.resize(b,(192,192)).astype(np.float32)
    mae=float(np.abs(a-b).mean())
    a=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY);b=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
    ma=cv2.GaussianBlur(a,(11,11),1.5);mb=cv2.GaussianBlur(b,(11,11),1.5)
    va=cv2.GaussianBlur(a*a,(11,11),1.5)-ma*ma
    vb=cv2.GaussianBlur(b*b,(11,11),1.5)-mb*mb
    cov=cv2.GaussianBlur(a*b,(11,11),1.5)-ma*mb
    ssim=float((((2*ma*mb+6.5025)*(2*cov+58.5225))/((ma*ma+mb*mb+6.5025)*(va+vb+58.5225))).mean())
    return {'full_frame_rgb_mae_192':round(mae,4),'full_frame_ssim_192':round(ssim,5),
        'full_frame_equivalence_supported':ssim>=.95 and mae<=8}


def links(rows):
    cv2.setNumThreads(4)
    legacy=read(PREVIOUS/'legacy-recovery/register.json')
    recovered=read(PREVIOUS/'recovery-parent-draft/inventory.json')
    prior=read(PREVIOUS/'leakage/image-fingerprints.json')
    by_id={r['id']:r for r in prior}
    raw_by=defaultdict(list);old_by=defaultdict(list)
    for r in recovered:raw_by[canonical(r['filename'])].append(r)
    for r in legacy:old_by[canonical(r['filename'])].append(r)
    results=[]
    @lru_cache(maxsize=256)
    def feat(path):return features(path)
    for n,r in enumerate(rows,1):
        can=r['canonical_parent_hint'];pairs={}
        for collection,matches in [('legacy',old_by[can]),('raw_v1',raw_by[can])]:
            for m in matches:pairs[(collection,m['review_id'])]=(m,'same_canonical_filename_hint')
        # Perceptual candidates can reveal resized parents whose names changed.
        nearest=[]
        for old in prior:
            d=(int(r['dhash64'])^int(old['dhash64'])).bit_count()
            if d<=3:nearest.append((old,d))
        legacy_id={m['review_id']:m for m in legacy}
        raw_id={m['review_id']:m for m in recovered}
        for old,d in nearest:
            if old['collection'] in ['legacy','raw_v1']:
                m=(legacy_id if old['collection']=='legacy' else raw_id)[old['id']]
                pairs.setdefault((old['collection'],old['id']),(m,'perceptual_hamming_le_3'))
        for (kind,oid),(m,reason) in pairs.items():
            evidence=compare(feat(r['image_path']),feat(m['image_path']))
            sim=similarity(r['image_path'],m['image_path']) if kind=='raw_v1' or evidence['feature_evidence'].startswith('supported') else {}
            fp=by_id.get(oid,{})
            results.append({'v30_id':r['review_id'],'other_id':oid,'collection':kind,'candidate_reason':reason,
                'same_file_sha256':r['sha256']==m['image_sha256'],
                'same_pixels':r['pixel_sha256']==fp.get('pixel_sha256'),
                **evidence,**sim,'human_verified':False,'all_mosaic_parents_reconstructed':False})
        if n%100==0:
            table(BASE/'comparison/parent-links.partial.csv',results)
            print(f'Compared parents for {n}/717 V30 images',flush=True)
    table(BASE/'comparison/parent-links.csv',results)
    # Cross collection exact and near hashes include 999 previous images, the
    # historical 2799, raw 398, and four externally sourced reserve photos.
    hashes=[];near=[]
    for r in rows:
        for old in prior:
            d=(int(r['dhash64'])^int(old['dhash64'])).bit_count()
            if r['sha256']==old['sha256'] or r['pixel_sha256']==old['pixel_sha256']:
                hashes.append({'v30_id':r['review_id'],'other_id':old['id'],'collection':old['collection'],
                    'same_bytes':r['sha256']==old['sha256'],'same_pixels':r['pixel_sha256']==old['pixel_sha256']})
            if d<=3:near.append({'v30_id':r['review_id'],'other_id':old['id'],'collection':old['collection'],'dhash_distance':d})
    table(BASE/'comparison/exact-matches.csv',hashes,fields=['v30_id','other_id','collection','same_bytes','same_pixels'])
    table(BASE/'comparison/near-matches.csv',near,fields=['v30_id','other_id','collection','dhash_distance'])
    dump(BASE/'comparison/summary.json',{'v30_images':len(rows),'previous_images':len(prior),
        'exact_matches_by_collection':dict(Counter(x['collection'] for x in hashes)),
        'near_hamming_le_3_by_collection':dict(Counter(x['collection'] for x in near)),
        'filename_or_hash_parent_links':len(results),
        'feature_supported_links':sum(x['feature_evidence'].startswith('supported') for x in results),
        'full_frame_equivalence_links':sum(x.get('full_frame_equivalence_supported',False) for x in results),
        'v30_parents_with_supported_legacy_links':len({x['v30_id'] for x in results if x['collection']=='legacy' and x['feature_evidence'].startswith('supported')}),
        'raw_v1_images_with_equivalent_v30':len({x['other_id'] for x in results if x['collection']=='raw_v1' and x.get('full_frame_equivalence_supported')}),
        'historical_mosaics_fully_reconstructed':0,'model_inference_performed':False,
        'v30_eligible_for_independent_final_test':False})
    print('Cross-version comparison complete.',flush=True)


if __name__=='__main__':
    import sys
    if '--links-only' in sys.argv:links(read(BASE/'review/v30-images.json'))
    else:
        items=inventory()
        if '--review-only' not in sys.argv:links(items)
