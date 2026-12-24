"""Prepare complete visual review inventories without training or inferred truth."""
from __future__ import annotations
from collections import Counter
import csv
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageOps,ImageDraw,ImageFont

from stage_v4_dataset import parse_labels,relative_box,table,dump,file_sha256

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'datasets/v4_20261213'
BASE=ROOT/'datasets/v4_20261214_quality'


def fit(image,size):
    im=image.copy();im.thumbnail(size,Image.Resampling.LANCZOS)
    tile=Image.new('RGB',size,'#e9edf2');tile.paste(im,((size[0]-im.width)//2,(size[1]-im.height)//2))
    return tile


def boards(rows,folder,cols,nrows,tile_size,draw_item):
    folder.mkdir(parents=True,exist_ok=True)
    tw,th=tile_size;per=cols*nrows;font=ImageFont.load_default(13)
    pages=[]
    for start in range(0,len(rows),per):
        canvas=Image.new('RGB',(tw*cols,(th+30)*nrows),'#ffffff');draw=ImageDraw.Draw(canvas)
        items=rows[start:start+per]
        for j,r in enumerate(items):
            x=j%cols*tw;y=j//cols*(th+30)
            im,caption=draw_item(r,tw,th)
            canvas.paste(im,(x,y+30));draw.text((x+3,y+2),caption,fill='black',font=font)
            r['contact_sheet']=f'{start//per+1:03d}.jpg'
            r['sheet_position']=j+1
        name=f'{start//per+1:03d}.jpg';canvas.save(folder/name,quality=92)
        pages.append({'page':name,'ids':[r['review_id'] for r in items],
                      'visually_examined':False,'human_verified':False})
    dump(folder/'pages.json',pages)


def main():
    assert not BASE.exists(),'Use a new version; never overwrite a prior review.'
    BASE.mkdir()
    preflight=json.loads((OLD/'original-backup/manifest.json').read_text())
    assert all(file_sha256(ROOT/p)==sha for k in ['application_sha256','weights_sha256'] for p,sha in preflight[k].items())
    dump(BASE/'preflight.json',{'started_at_utc':datetime.now(timezone.utc).isoformat(),
        'application_sha256':preflight['application_sha256'],'weights_sha256':preflight['weights_sha256'],
        'original_archive_sha256':preflight['sha256'],
        'previous_candidate_bundle_sha256':file_sha256(OLD/'v4-candidate-20261213.zip'),
        'previous_candidate_manifest_sha256':file_sha256(OLD/'candidate/split-manifest.csv'),
        'notice_sha256':file_sha256(ROOT/'NOTICE.md'),'training_performed':False})
    source_evidence={'dataset':'Construction Site Safety','workspace':'roboflow-universe-projects',
        'project':'construction-site-safety','version':27,'generated':'2023-01-10',
        'declared_license':'CC-BY-4.0','declared_source_images':2801,
        'declared_split_images':{'train':2605,'valid':114,'test':82},
        'source_url':'https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/27',
        'local_evidence':'NOTICE.md and Roboflow project/version calls in the original training notebook',
        'verified_on':'2026-12-14','local_images':2799,'local_source_count_difference':2,
        'augmentations':['mosaic','cutout','crop','rotation','shear','grayscale','color_adjustments'],
        'per_image_underlying_rights_not_independently_certified':True,
        'automatic_permanent_exclusions':0}
    dump(BASE/'legacy-source-evidence.json',source_evidence)
    with (OLD/'candidate/split-manifest.csv').open(encoding='utf-8-sig') as f:
        candidate=list(csv.DictReader(f))
    images=[];objects=[]
    for r in sorted(candidate,key=lambda r:Path(r['image_relpath']).name):
        label=OLD/'candidate'/r['label_relpath'];boxes=parse_labels(label.read_text(),3)
        vest=[b for b in boxes if b['class_id']==2]
        if not vest:continue
        ip=OLD/'candidate'/r['image_relpath']
        with Image.open(ip) as im:w,h=im.size
        iid=f'P{len(images)+1:04d}'
        row={'review_id':iid,'filename':ip.name,'image_path':str(ip),'label_path':str(label),
            'width':w,'height':h,'image_sha256':r['image_sha256'],'label_sha256':r['label_sha256'],
            'previous_split':r['split'],'source_group':r['source_group'],'human_verified':False,
            'vest_objects':len(vest),'all_target_objects_reviewed':False}
        images.append(row)
        for b in vest:
            xy=relative_box(b,w,h)
            objects.append({'review_id':f'V{len(objects)+1:04d}','image_review_id':iid,
                'filename':ip.name,'image_path':str(ip),'label_path':str(label),'source_line':b['line'],
                'class_id':2,'bbox_xyxy':xy,'bbox_width':xy[2]-xy[0],'bbox_height':xy[3]-xy[1],
                'image_width':w,'image_height':h,'human_verified':False,'decision':None,
                'native_detail_warning':min(xy[2]-xy[0],xy[3]-xy[1])<14})
    assert len(images)==800 and len(objects)==1810
    def full_item(r,tw,th):
        with Image.open(r['image_path']) as im:
            return fit(im.convert('RGB'),(tw,th)),f'{r["review_id"]} | {r["vest_objects"]} vest'
    boards(images,BASE/'review/vest-context',8,5,(224,210),full_item)
    def crop_item(r,tw,th):
        x1,y1,x2,y2=r['bbox_xyxy'];bw=x2-x1;bh=y2-y1
        # Context reveals armholes and sleeves: do not classify a tight green
        # rectangle without seeing the garment around it.
        cx1=max(0,math.floor(x1-.25*bw));cy1=max(0,math.floor(y1-.22*bh))
        cx2=min(r['image_width'],math.ceil(x2+.25*bw));cy2=min(r['image_height'],math.ceil(y2+.18*bh))
        with Image.open(r['image_path']) as im:
            crop=im.convert('RGB').crop((cx1,cy1,cx2,cy2))
        draw=ImageDraw.Draw(crop);draw.rectangle((x1-cx1,y1-cy1,x2-cx1,y2-cy1),outline='#1da4d8',width=max(1,int(max(bw,bh)/220)))
        return fit(crop,(tw,th)),f'{r["review_id"]}/{r["image_review_id"]} {bw:.0f}x{bh:.0f}'+(' ?' if r['native_detail_warning'] else '')
    boards(objects,BASE/'review/vest-objects',6,8,(184,184),crop_item)
    dump(BASE/'review/vest-images.json',images);dump(BASE/'review/vest-objects.json',objects)
    table(BASE/'review/vest-images.csv',images)
    table(BASE/'review/vest-objects.csv',({**r,'bbox_xyxy':json.dumps(r['bbox_xyxy'])} for r in objects))
    legacy=json.loads((ROOT/'outputs/v4-preparation-20261213/dataset-audit/report.json').read_text())
    rows=[]
    for idx,r in enumerate(sorted(legacy['records'],key=lambda r:(r['split'],r['image'])),1):
        ip=OLD/'legacy-working'/r['image'];lp=OLD/'legacy-working'/r['label']
        assert file_sha256(ip)==r['sha256'] and file_sha256(lp)==r['label_sha256']
        im=cv2.imread(str(ip));assert im is not None
        black=cv2.inRange(im,np.zeros(3,np.uint8),np.zeros(3,np.uint8))
        cnts,_=cv2.findContours(black,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        squares=sum(1 for contour in cnts for x,y,w,h in [cv2.boundingRect(contour)]
                    if 4<=w<=20 and 4<=h<=20 and .8<=w/h<=1.25 and cv2.contourArea(contour)>=(w-1)*(h-1)*.9)
        rows.append({'review_id':f'L{idx:04d}','filename':ip.name,'image_path':str(ip),'label_path':str(lp),
            'original_image':r['image'],'old_split':r['split'],'image_sha256':r['sha256'],
            'label_sha256':r['label_sha256'],'boxes':r['valid_boxes'],'classes':r['classes'],
            'empty_label':r['valid_boxes']==0,'black_square_components':squares,
            'provider_declared_preaugmentation':r['split']=='train',
            'license_evidence':'CC-BY-4.0 public dataset v27 + project NOTICE; per-file lineage to verify',
            'source_version':'construction-site-safety-v27','permanent_exclusion':False,
            'visual_triage':None,'human_verified':False,
            'recovery_action':'seek_unaugmented_parent' if r['split']=='train' else 'unaugmented_copy_candidate_pending_annotation_and_lineage_review'})
        if idx%500==0:print(f'Indexed {idx}/2799 historical images',flush=True)
    def legacy_item(r,tw,th):
        with Image.open(r['image_path']) as im:
            return fit(im.convert('RGB'),(tw,th)),f'{r["review_id"]} {r["old_split"][:1]} b{r["boxes"]} q{r["black_square_components"]}'
    boards(rows,BASE/'review/legacy-triage',8,8,(128,128),legacy_item)
    original_candidates=[r for r in rows if r['old_split']!='train']
    boards(original_candidates,BASE/'review/legacy-unaugmented',4,4,(280,280),legacy_item)
    dump(BASE/'review/legacy-images.json',rows)
    table(BASE/'review/legacy-recovery-register.csv',({**r,'classes':json.dumps(r['classes'])} for r in rows))
    dump(BASE/'review/coverage.json',{'vest_images_total':len(images),'vest_boxes_total':len(objects),
        'legacy_images_total':len(rows),'legacy_nontraining_unaugmented_candidates':len(original_candidates),
        'vest_context_pages':math.ceil(len(images)/40),'vest_object_pages':math.ceil(len(objects)/48),
        'legacy_triage_pages':math.ceil(len(rows)/64),'legacy_nontraining_pages':math.ceil(len(original_candidates)/16),
        'ai_visual_review_completed':False,'human_review_completed':False,'training_performed':False})
    print(json.dumps(json.loads((BASE/'review/coverage.json').read_text()),indent=2),flush=True)


if __name__=='__main__':main()
