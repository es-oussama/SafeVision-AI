"""Source-level recovery, label-density comparisons and leakage screens.

Image similarity and label-density changes are not Precision/Recall or proof
of human annotation correctness. No learned detector or training is invoked.
"""
from __future__ import annotations
from collections import Counter,defaultdict
import csv
from datetime import datetime,timezone
import itertools
import json
from pathlib import Path
import re

import cv2
from PIL import Image

from prepare_v30_intake import BASE,PREVIOUS,ROOT,dump
from review_v30_sources import read,table
from finalize_v4_quality import read_csv
from stage_v4_dataset import parse_labels,relative_box,image_metrics
from recover_v4_parent_lineage import features,compare
from prepare_v4_quality_review import boards,fit

def density_and_recovery():
    raw=read(PREVIOUS/'recovery-parent-draft/inventory.json');rawby={r['review_id']:r for r in raw}
    v30=read(BASE/'review/v30-proposed-images.json');newby={r['review_id']:r for r in v30}
    links=read_csv(BASE/'comparison/parent-links.csv');exact=read_csv(BASE/'comparison/exact-matches.csv')
    exacts=[p for p in exact if p['collection']=='raw_v1']
    comparisons=[];before=Counter();after=Counter()
    for p in exacts:
        a=rawby[p['other_id']];b=newby[p['v30_id']]
        ca=Counter({int(k):v for k,v in a['boxes_by_class'].items()});cb=Counter(int(o['class_id']) for o in b['target_boxes'])
        before.update(ca);after.update(cb)
        comparisons.append({'raw_v1_id':a['review_id'],'v30_id':b['review_id'],'same_image_bytes':True,
            'v1_hardhat':ca[0],'v30_hardhat':cb[0],'v1_person':ca[1],'v30_person':cb[1],
            'v1_vest':ca[2],'v30_vest':cb[2],
            'v1_empty_filtered_target':sum(ca.values())==0,'v30_empty_filtered_target':sum(cb.values())==0,
            'not_an_accuracy_comparison':True,'human_verified':False})
    table(BASE/'comparison/identical-image-label-density.csv',comparisons)
    supported=defaultdict(list);rawmatches=defaultdict(list)
    for p in links:
        if p['collection']=='legacy' and p['feature_evidence'].startswith('supported'):supported[p['other_id']].append(p['v30_id'])
        if p['collection']=='raw_v1' and p.get('full_frame_equivalence_supported')=='True':rawmatches[p['other_id']].append(p['v30_id'])
    available={r['review_id'] for r in v30 if r['candidate_status']=='train_candidate_draft'}
    legacy=[]
    for r in read(PREVIOUS/'legacy-recovery/register.json'):
        new=sorted(set(supported[r['review_id']]));active=sorted(set(new)&available)
        legacy.append({'legacy_id':r['review_id'],'original_file':r['original_image'],'original_split':r['old_split'],
          'source_sha256':r['image_sha256'],'original_empty_label':r['empty_label'],
          'previous_review_flags':r['additional_review_flags'],'v30_feature_supported_common_scene_ids':';'.join(new),
          'v30_candidate_raw_replacements':';'.join(active),'all_mosaic_parents_reconstructed':False,
          'permanent_exclusion':False,'human_verified':False,
          'action':'prefer_native_v30_draft_after_human_review' if active else 'preserved_recovery_pool_requires_review'})
    table(BASE/'comparison/legacy-reuse-v30.csv',legacy)
    recovery=[]
    for r in raw:
        new=sorted(set(rawmatches[r['review_id']]))
        recovery.append({'raw_v1_id':r['review_id'],'filename':r['filename'],'sha256':r['image_sha256'],
            'equivalent_v30_ids':';'.join(new),'active_v30_replacements':';'.join(sorted(set(new)&available)),
            'action':'do_not_append_duplicate_prefer_v30_label_review' if new else 'retain_unique_recovery_pool_reannotation_required',
            'human_verified':False,'permanent_exclusion':False})
    table(BASE/'comparison/raw-v1-reuse-v30.csv',recovery)
    coincidences=[]
    for r in v30:
        for a,b in itertools.combinations(r['target_boxes'],2):
            if a['class_id']!=b['class_id'] and all(abs(x-y)<.01 for x,y in zip(a['bbox'],b['bbox'])):
                coincidences.append({'v30_id':r['review_id'],'object_a':a['id'],'class_a':a['class_id'],
                    'object_b':b['id'],'class_b':b['class_id'],'bbox':json.dumps(a['bbox']),
                    'action':'manual_class_and_extent_review; no blind removal','human_verified':False})
    table(BASE/'comparison/v30-cross-class-coincidences.csv',coincidences,
        fields=['v30_id','object_a','class_a','object_b','class_b','bbox','action','human_verified'])
    dump(BASE/'comparison/recovery-summary.json',{
        'exact_identical_v1_v30_pairs':len(comparisons),'source_boxes_on_identical_images_v1':dict(before),
        'source_boxes_on_identical_images_v30':dict(after),'not_accuracy_metrics':True,
        'raw_v1_equivalent_to_v30':sum(bool(r['equivalent_v30_ids']) for r in recovery),
        'raw_v1_without_confirmed_v30_equivalence':sum(not r['equivalent_v30_ids'] for r in recovery),
        'legacy_images_with_feature_supported_v30_common_scene':sum(bool(r['v30_feature_supported_common_scene_ids']) for r in legacy),
        'legacy_images_with_candidate_raw_replacements':sum(bool(r['v30_candidate_raw_replacements']) for r in legacy),
        'legacy_empty_files_with_candidate_raw_replacements':sum(bool(r['v30_candidate_raw_replacements']) and r['original_empty_label'] for r in legacy),
        'v30_cross_class_coincident_pairs':len(coincidences),
        'no_historical_augmented_image_appended':True,'mosaic_lineage_fully_reconstructed':0})

def fingerprint_and_screen():
    v30=read(BASE/'review/v30-images.json');prior=read(PREVIOUS/'leakage/image-fingerprints.json')
    active=read_csv(BASE/'candidate/split-manifest.csv');fps=[]
    for r in active:
        ip=BASE/'candidate'/r['image_relpath'];w,h,p,d=image_metrics(ip.read_bytes(),True,True)
        fps.append({'id':r.get('v30_review_id') or Path(r['image_relpath']).stem,'collection':'candidate',
            'split':r['split'],'source_group':r['source_group'],'path':str(ip),
            'sha256':r['image_sha256'],'pixel_sha256':p,'dhash64':d,'width':w,'height':h})
    test=[]
    for r in read(BASE/'independent-test/intake.json'):
        w,h,p,d=image_metrics(Path(r['image_path']).read_bytes(),True,True)
        test.append({'id':r['id'],'collection':'independent_test','split':'test_reserved','source_group':r['source_group'],
           'path':r['image_path'],'sha256':r['sha256'],'pixel_sha256':p,'dhash64':d,'width':w,'height':h})
    near=[];duplicates=[]
    for a,b in itertools.combinations(fps+test,2):
        if a['sha256']==b['sha256'] or a['pixel_sha256']==b['pixel_sha256']:
            duplicates.append({'first':a['id'],'second':b['id'],'first_split':a['split'],'second_split':b['split']})
        d=(int(a['dhash64'])^int(b['dhash64'])).bit_count()
        if d<=3:near.append({'first':a['id'],'second':b['id'],'distance':d,'first_split':a['split'],
            'second_split':b['split'],'same_source_group':a['source_group']==b['source_group'],
            'same_partition':a['split']==b['split'],'note':'similarity candidate, not certified duplicate'})
    table(BASE/'leakage/active-and-test-near-pairs.csv',near,
        fields=['first','second','distance','first_split','second_split','same_source_group','same_partition','note'])
    table(BASE/'leakage/active-and-test-exact-pairs.csv',duplicates,fields=['first','second','first_split','second_split'])
    original_ledger=prior+[{'id':r['review_id'],'collection':'v30_all','sha256':r['sha256'],
        'pixel_sha256':r['pixel_sha256'],'dhash64':r['dhash64']} for r in v30]
    testexact=[];testnear=[]
    diagnostics=read(BASE/'candidate/diagnostic-exclusions.json')['images']
    for a in test:
        for b in original_ledger:
            d=(int(a['dhash64'])^int(b['dhash64'])).bit_count()
            if a['sha256']==b['sha256'] or a['pixel_sha256']==b['pixel_sha256']:
                testexact.append({'test':a['id'],'other':b['id'],'collection':b['collection']})
            if d<=3:testnear.append({'test':a['id'],'other':b['id'],'collection':b['collection'],'distance':d})
        assert a['sha256'] not in {d['file_sha256'] for d in diagnostics}
        assert a['pixel_sha256'] not in {d['pixel_sha256_audit'] for d in diagnostics}
    table(BASE/'leakage/test-versus-all-originals-exact.csv',testexact,fields=['test','other','collection'])
    table(BASE/'leakage/test-versus-all-originals-near.csv',testnear,fields=['test','other','collection','distance'])
    assert not duplicates and not testexact
    dump(BASE/'leakage/active-fingerprints.json',fps);dump(BASE/'leakage/test-fingerprints.json',test)
    dump(BASE/'leakage/screen-summary.json',{'active_images':len(fps),'external_test_reserved_images':len(test),
        'active_plus_test_exact_duplicates':len(duplicates),'active_plus_test_near_candidates_le_3':len(near),
        'cross_partition_near_candidates':sum(not r['same_partition'] for r in near),
        'test_versus_original_images':len(original_ledger),'test_versus_original_pairs':len(test)*len(original_ledger),
        'test_original_exact_matches':len(testexact),'test_original_near_candidates_le_3':len(testnear),
        'diagnostic_original_images_excluded':30,'no_similarity_is_a_human_validation':True})
    print('Fingerprint screen:',len(fps),'candidates;',len(test),'test photos;',len(near),'near pairs;',
        sum(not r['same_partition'] for r in near),'cross partitions.',flush=True)
    # Local visual sheets; no object labels or detector-based selection for test.
    reviewrows=[{**r,'review_id':r['id'],'image_path':r['path']} for r in test]
    def draw(r,tw,th):
        with Image.open(r['path']) as im:tile=fit(im.convert('RGB'),(tw,th))
        return tile,r['review_id']
    boards(reviewrows,BASE/'review/test-context',4,3,(320,290),draw)

def test_orb_screen():
    """Exhaustive 25 x 999 ORB common-scene screen against the 2026 source.

    Older Roboflow/V1 originals predate these 2025 photo series. Exact/perceptual
    hashes nevertheless screen all 4917 originals; ORB here checks the source
    whose per-image dates are unknown. This cannot prove undisclosed provenance.
    """
    cv2.setNumThreads(4)
    public=[r for r in read(PREVIOUS/'leakage/image-fingerprints.json') if r['collection']=='public']
    candidate=PREVIOUS/'candidate/images/all'
    tests=read(BASE/'leakage/test-fingerprints.json');testfeatures={r['id']:features(r['path']) for r in tests}
    supported=[];weak=[];total=0
    for i,r in enumerate(public,1):
        ip=candidate/(r['id']+'.jpg');f=features(ip)
        for t in tests:
            evidence=compare(testfeatures[t['id']],f);total+=1
            if evidence['feature_evidence'].startswith('supported'):
                supported.append({'test_id':t['id'],'other_id':r['id'],**evidence,'human_verified':False})
            elif evidence['inliers']>=5:weak.append({'test_id':t['id'],'other_id':r['id'],**evidence})
        if i%100==0:print('Test ORB screen',i,'/999;',total,'pairs',flush=True)
    fields=['test_id','other_id','good_matches','inliers','feature_evidence','human_verified']
    table(BASE/'leakage/test-public-orb-supported.csv',supported,fields)
    table(BASE/'leakage/test-public-orb-weak.csv',weak,fields[:-1])
    dump(BASE/'leakage/test-public-orb-summary.json',{'test_images':len(tests),'public_source_images':len(public),
        'pairs_compared':total,'feature_supported_common_scene_candidates':len(supported),
        'weak_candidates_at_least_5_inliers':len(weak),'method':'ORB 900 keypoints, long side <=960; Hamming KNN .75 ratio, distance<64, homography RANSAC 3px; support >=12 matches and >=10 inliers and ratio >=.45',
        'limitations':'No match is not proof against all possible crops/transformations or undisclosed training sets. Three documented 2025 projects are outside the 2023 Roboflow export and COCO 2017.',
        'model_inference_performed':False})
    print('Test ORB screen complete:',total,'pairs;',len(supported),'supported candidates.',flush=True)

if __name__=='__main__':
    import sys
    if '--orb-only' in sys.argv:test_orb_screen()
    else:density_and_recovery();fingerprint_and_screen()
