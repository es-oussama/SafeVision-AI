"""Link public raw V1 parents to historical files without inventing provenance."""
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image

from prepare_v4_quality_review import BASE,OLD,ROOT,boards,fit
from stage_v4_dataset import dump,table,image_metrics


def canonical(name):
    s=Path(name).name.lower();s=re.split(r'\.rf\.',s)[0]
    s=re.sub(r'\.(jpg|jpeg|png)$','',s)
    return re.sub(r'_(jpg|jpeg|png)$','',s)


def features(path):
    im=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    scale=min(1,960/max(im.shape))
    if scale<1:im=cv2.resize(im,None,fx=scale,fy=scale)
    points,descriptors=cv2.ORB_create(nfeatures=900).detectAndCompute(im,None)
    return points,descriptors,im.shape


def compare(first,second):
    kp1,d1,_=first;kp2,d2,_=second
    if d1 is None or d2 is None:return {'good_matches':0,'inliers':0,'feature_evidence':'insufficient'}
    pairs=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1,d2,k=2)
    good=[m for p in pairs if len(p)==2 for m,n in [p] if m.distance<.75*n.distance and m.distance<64]
    result={'good_matches':len(good),'inliers':0,'feature_evidence':'not_supported'}
    if len(good)>=12:
        a=np.float32([kp1[m.queryIdx].pt for m in good]);b=np.float32([kp2[m.trainIdx].pt for m in good])
        h,mask=cv2.findHomography(a,b,cv2.RANSAC,3.0)
        inliers=int(mask.sum()) if mask is not None else 0
        result['inliers']=inliers
        result['feature_evidence']='supported_parent_or_common_scene_not_human_certified' if inliers>=10 and inliers/len(good)>=.45 else 'not_supported'
    return result


def main():
    cv2.setNumThreads(4)
    source=BASE/'legacy-parent-v1-public'
    old=json.loads((BASE/'review/legacy-images.json').read_text())
    old_by=defaultdict(list)
    for r in old:old_by[canonical(r['filename'])].append(r)
    rows=[];links=[];mapping=[];sampling=[];cache={}
    out=BASE/'recovery-parent-draft';out.mkdir(exist_ok=False)
    target_names={4:0,9:1,12:2}
    for split in ['train','valid','test']:
        coco=json.loads((source/split/'_annotations.coco.json').read_text())
        names={r['id']:r['name'] for r in coco['categories']}
        assert {k:names[k] for k in target_names}=={4:'hardhat',9:'person',12:'safety vest'}
        ann=defaultdict(list)
        for a in coco['annotations']:ann[a['image_id']].append(a)
        for item in sorted(coco['images'],key=lambda x:x['file_name']):
            ip=source/split/item['file_name'];content=ip.read_bytes()
            w,h,pixel,dhash=image_metrics(content,True,True)
            assert (w,h)==(item['width'],item['height'])
            rid=f'R{len(rows)+1:04d}';labels=[];issues=[];counts=Counter()
            for a in ann[item['id']]:
                target=target_names.get(a['category_id']);x,y,bw,bh=a['bbox']
                reason='outside_target_original_retained' if target is None else 'mapped_by_verified_category_name'
                if target is not None:
                    if not all(math.isfinite(v) for v in [x,y,bw,bh]) or bw<=0 or bh<=0 or min(x,y)<0 or x+bw>w+1e-6 or y+bh>h+1e-6:
                        issues.append({'annotation_id':a['id'],'reason':'invalid_source_box'});reason='whole_image_needs_box_review'
                    else:
                        labels.append(f'{target} {(x+bw/2)/w:.10f} {(y+bh/2)/h:.10f} {bw/w:.10f} {bh/h:.10f}')
                        counts[target]+=1
                        if target==0 and min(bw,bh)>=15:
                            with Image.open(ip) as image:
                                crop=image.crop((x,y,x+bw,y+bh)).convert('L').resize((16,16))
                                brightness=sum(crop.tobytes())/256
                            sampling.append({'parent_review_id':rid,'image_path':str(ip),'annotation_id':a['id'],
                                'bbox_xyxy':[x,y,x+bw,y+bh],'mean_luminance':brightness,
                                'not_a_verified_dark_helmet':True})
                mapping.append({'parent_review_id':rid,'annotation_id':a['id'],'source_class':names[a['category_id']],
                    'target_class':target,'reason':reason,'source_bbox_xywh':a['bbox']})
            lp=out/'labels'/(rid+'.txt');lp.parent.mkdir(parents=True,exist_ok=True)
            # This is a draft copy only; a bad original box quarantines the
            # image instead of turning its filtered file into a true negative.
            lp.write_text('\n'.join(labels)+('\n' if labels else ''),encoding='utf-8')
            oldmatches=old_by.get(canonical(item['file_name']),[])
            rawfeat=features(ip) if oldmatches else None
            for legacy in oldmatches:
                key=legacy['image_path']
                if key not in cache:cache[key]=features(key)
                evidence=compare(rawfeat,cache[key])
                links.append({'parent_review_id':rid,'parent_file':item['file_name'],'historical_review_id':legacy['review_id'],
                    'historical_image':legacy['original_image'],'relation':'filename_parent_hint_with_feature_check',
                    **evidence,'all_mosaic_parents_reconstructed':False,'human_verified':False})
            rows.append({'review_id':rid,'filename':item['file_name'],'image_path':str(ip),'label_path':str(lp),
                'width':w,'height':h,'image_sha256':hashlib.sha256(content).hexdigest(),'pixel_sha256':pixel,'dhash64':dhash,
                'source':'Roboflow construction-site-safety V1 via pinned public HF mirror','license':'CC-BY-4.0',
                'original_split':split,'matched_historical_parent_hints':len(oldmatches),'boxes_by_class':dict(counts),
                'draft_label_rows':len(labels),'source_box_issues':issues,'source_rows_preserved':True,
                'source_generation_date_is_not_capture_date':True,'human_verified':False,
                'eligible_for_final_test':False,'status':'raw_recovered_pending_full_annotation_review'})
            if len(rows)%100==0:print(f'Processed {len(rows)}/398 recovered raw parents',flush=True)
    assert len(rows)==398
    dump(out/'inventory.json',rows)
    table(out/'inventory.csv',({**r,'boxes_by_class':json.dumps(r['boxes_by_class']),'source_box_issues':json.dumps(r['source_box_issues'])} for r in rows))
    table(out/'historical-parent-links.csv',links)
    dump(out/'annotation-mapping-decisions.json',mapping)
    sampling.sort(key=lambda r:r['mean_luminance']);chosen=[];seen=set()
    for r in sampling:
        if r['parent_review_id'] not in seen:
            chosen.append({**r,'review_id':r['parent_review_id']});seen.add(r['parent_review_id'])
        if len(chosen)==16:break
    def draw(r,tw,th):
        with Image.open(r['image_path']) as im:
            return fit(im.convert('RGB'),(tw,th)),r['parent_review_id']+' dark candidate'
    boards(chosen,BASE/'review/recovered-dark-sampling',4,4,(280,240),draw)
    dump(BASE/'review/recovered-dark-sampling/items.json',chosen)
    stats={'raw_v1_parents_downloaded':len(rows),'is_v30':False,
        'raw_parents_with_historical_filename_hints':sum(r['matched_historical_parent_hints']>0 for r in rows),
        'historical_filename_links':len(links),'feature_supported_links':sum(r['feature_evidence'].startswith('supported') for r in links),
        'feature_check_failed_or_insufficient':sum(not r['feature_evidence'].startswith('supported') for r in links),
        'historical_mosaics_fully_reconstructed':0,'new_human_reviews_created':0,
        'originals_deleted':0,'all_parents_kept_out_of_final_test':True}
    dump(out/'recovery-statistics.json',stats)
    print(json.dumps(stats,indent=2))


def finish_existing():
    """Finish preview/statistics from recorded results, without rerunning ORB."""
    import csv
    out=BASE/'recovery-parent-draft'
    rows=json.loads((out/'inventory.json').read_text())
    with (out/'historical-parent-links.csv').open(encoding='utf-8',newline='') as f:
        links=list(csv.DictReader(f))
    mapping=json.loads((out/'annotation-mapping-decisions.json').read_text())
    by_id={r['review_id']:r for r in rows}
    sampling=[]
    for a in mapping:
        if a['target_class'] != 0:continue
        x,y,w,h=a['source_bbox_xywh']
        if min(w,h)<15:continue
        r=by_id[a['parent_review_id']]
        with Image.open(r['image_path']) as image:
            crop=image.crop((x,y,x+w,y+h)).convert('L').resize((16,16))
            brightness=sum(crop.tobytes())/256
        sampling.append({'review_id':r['review_id'],'parent_review_id':r['review_id'],
            'image_path':r['image_path'],'annotation_id':a['annotation_id'],
            'bbox_xyxy':[x,y,x+w,y+h],'mean_luminance':brightness,
            'not_a_verified_dark_helmet':True})
    chosen=[];seen=set()
    for r in sorted(sampling,key=lambda r:r['mean_luminance']):
        if r['review_id'] not in seen:
            chosen.append(r);seen.add(r['review_id'])
        if len(chosen)==16:break
    def draw(r,tw,th):
        with Image.open(r['image_path']) as im:
            return fit(im.convert('RGB'),(tw,th)),r['review_id']+' dark candidate'
    boards(chosen,BASE/'review/recovered-dark-sampling',4,4,(280,240),draw)
    dump(BASE/'review/recovered-dark-sampling/items.json',chosen)
    stats={'raw_v1_parents_downloaded':len(rows),'is_v30':False,
        'raw_parents_with_historical_filename_hints':sum(r['matched_historical_parent_hints']>0 for r in rows),
        'historical_filename_links':len(links),
        'feature_supported_links':sum(r['feature_evidence'].startswith('supported') for r in links),
        'feature_check_failed_or_insufficient':sum(not r['feature_evidence'].startswith('supported') for r in links),
        'historical_mosaics_fully_reconstructed':0,'new_human_reviews_created':0,
        'originals_deleted':0,'all_parents_kept_out_of_final_test':True}
    dump(out/'recovery-statistics.json',stats)
    print(json.dumps(stats,indent=2))


if __name__=='__main__':
    import sys
    if '--finish-existing' in sys.argv:finish_existing()
    else:main()
