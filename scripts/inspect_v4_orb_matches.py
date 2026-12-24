"""Render every supported holdout/public ORB candidate for actual inspection."""
from pathlib import Path
import csv
import json
import cv2
from PIL import Image,ImageDraw
from prepare_v30_intake import BASE,PREVIOUS,dump
from review_v30_sources import read
from prepare_v4_quality_review import fit
from recover_v4_parent_lineage import features

def main():
    with (BASE/'leakage/test-public-orb-supported.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    tests={r['id']:r for r in read(BASE/'independent-test/intake.json')}
    folder=BASE/'review/orb-followups';folder.mkdir(parents=True,exist_ok=True)
    for i,r in enumerate(rows,1):
        a=Path(tests[r['test_id']]['image_path']);b=PREVIOUS/'candidate/images/all'/(r['other_id']+'.jpg')
        canvas=Image.new('RGB',(1280,520),'#f4f6fa');d=ImageDraw.Draw(canvas)
        for x,p,title in [(0,a,r['test_id']),(640,b,r['other_id'])]:
            with Image.open(p) as im:tile=fit(im.convert('RGB'),(630,470))
            canvas.paste(tile,(x,30));d.text((x+5,8),title,fill='#182535')
        d.text((6,505),f'PAIR {i}: {r["good_matches"]} matches / {r["inliers"]} RANSAC inliers ; visual review required',fill='#182535')
        canvas.save(folder/f'{i:02d}.jpg',quality=94)
        # Recompute correspondence topology, without changing any detector.
        ka,da,_=features(a);kb,db,_=features(b)
        pairs=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da,db,k=2)
        good=[m for p in pairs if len(p)==2 for m,n in [p] if m.distance<.75*n.distance and m.distance<64]
        r['distinct_query_points']=len({(round(ka[m.queryIdx].pt[0],1),round(ka[m.queryIdx].pt[1],1)) for m in good})
        r['distinct_train_descriptors']=len({m.trainIdx for m in good})
        r['many_to_one_descriptor_matches']=len(good)-r['distinct_train_descriptors']
        used=set();unique=[]
        for m in sorted(good,key=lambda v:v.distance):
            if m.trainIdx not in used:used.add(m.trainIdx);unique.append(m)
        r['unique_matches']=len(unique)
        r['unique_match_minimum_12_pass']=len(unique)>=12
    dump(folder/'correspondence-diagnostics.json',rows)
    print('Prepared',len(rows),'full paired inspection sheets.')

if __name__=='__main__':main()
