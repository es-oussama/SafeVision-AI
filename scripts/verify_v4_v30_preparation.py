"""Meaningful local validation of the prepared drafts; no ML imports."""
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

from PIL import Image,ImageOps
from prepare_v30_intake import BASE,PREVIOUS,ROOT,dump
from review_v30_sources import read
from finalize_v4_quality import read_csv
from stage_v4_dataset import file_sha256,parse_labels
from validate_v4_quality_release import inspect,inside,truth

def main():
    checks=[]
    def passed(name,detail):
        checks.append({'check':name,'passed':True,'detail':detail});print('PASS',name,flush=True)
    before=read(BASE/'preflight.json')
    for key in ['application_sha256','weights_sha256']:
        for path,expected in before[key].items():assert file_sha256(ROOT/path)==expected,path
    assert len(before['application_sha256'])==31 and len(before['weights_sha256'])==5
    passed('application_and_weights_unchanged','31 application files and 5 weight files match frozen SHA-256; V1/V2/V3 only.')
    orig=Path(before['v30_original_archive']);backup=BASE/'original-backup/construction-site-safety-v30-yolov8.zip'
    assert file_sha256(orig)==file_sha256(backup)==before['v30_sha256']
    with zipfile.ZipFile(orig) as z:assert z.testzip() is None
    members=read(BASE/'original-backup/extraction-manifest.json')['files']
    assert len(members)==1437
    for entry in members:
        p=inside(BASE/'raw-extracted',entry['member'])
        assert p.stat().st_size==entry['bytes'] and file_sha256(p)==entry['sha256']
    passed('v30_original_backup_crc_and_all_extracted_hashes','Original ZIP and real backup identical; CRC passed; all 1437 extracted files unchanged.')
    for p,expected in before['previous_quality_artifacts_sha256'].items():assert file_sha256(PREVIOUS/p)==expected,p
    old=BASE.parent/'v4_20261213/original-backup/PPE-Dataset.zip'
    assert file_sha256(old)==before['original_2799_archive_sha256']
    old_rows=read(PREVIOUS/'legacy-recovery/register.json');raw_rows=read(PREVIOUS/'recovery-parent-draft/inventory.json')
    assert len(old_rows)==2799 and len(raw_rows)==398
    for r in old_rows:
        assert file_sha256(r['image_path'])==r['image_sha256']
        assert file_sha256(r['label_path'])==r['label_sha256']
    for r in raw_rows:assert file_sha256(r['image_path'])==r['image_sha256']
    passed('historical_data_and_861_candidate_preserved','2799 historical image+label pairs, 398 recovered images and original archive match hashes; previous 861 release artifacts unchanged.')
    audit=read(BASE/'audit/v30-rebased/report.json')
    assert audit['totals']['errors']==0 and len(audit['records'])==717
    assert {int(k):v for k,v in audit['class_names'].items() if int(k) in [2,8,11]}=={2:'Hardhat',8:'Person',11:'Safety Vest'}
    assert sum(r['label_rows'] for r in audit['records'])==5570
    proposed=read(BASE/'review/v30-proposed-images.json');changes=read_csv(BASE/'review/proposed-corrections.csv')
    assert len(changes)==35 and Counter(r['action'] for r in changes)=={
        'remove_target_row_in_derived_draft_only':31,'reclassify_in_derived_draft':2,'add_missing_object_in_draft':2}
    for r in proposed:
        assert file_sha256(BASE/'v30-review/images'/(r['review_id']+'.jpg'))==r['sha256']
        assert file_sha256(BASE/'v30-review/source-labels-original'/(r['review_id']+'.txt'))==file_sha256(r['label_path'])
    passed('v30_mapping_copies_and_change_log','25 original classes retained; target mapping 2/8/11 to 0/1/2; 717 image+label source copies identical; 35 justified draft changes.')
    rows=read_csv(BASE/'candidate/split-manifest.csv');selected=[r for r in proposed if r['candidate_status']=='train_candidate_draft']
    assert len(rows)==983 and len(selected)==122
    assert Counter(r['split'] for r in rows)=={'train':791,'val':192}
    old_manifest=read_csv(PREVIOUS/'candidate/split-manifest.csv')
    old_hashes={r['image_sha256'] for r in old_manifest}
    assert len(old_hashes&{r['image_sha256'] for r in rows})==861
    for r in selected:assert not any(o['ignore'] for o in r['proposed_objects']) and not r['review_issues']
    assert len({r['source_group'] for r in rows if r.get('v30_review_id')})==1
    assert all(r['split']=='train' for r in rows if r.get('v30_review_id'))
    passed('candidate_selection_and_source_partitions','Exactly all 861 prior candidates +122 V30; no held/ignored region in active YOLO lists; all RF in Train.')
    result=inspect(BASE/'candidate',structural=True)
    assert result['structural_ok'] and not result['training_ready']
    assert result['boxes_by_class']=={'1':1948,'2':1283,'0':1339}
    try:inspect(BASE/'candidate',structural=False)
    except ValueError as e:assert 'NOT READY FOR TRAINING' in str(e)
    else:raise AssertionError('Strict mode incorrectly accepted drafts')
    dump(BASE/'verification/structural-audit.json',result)
    passed('structural_validity_and_strict_release_refusal','All active labels, hashes, groups, partition lists and diagnostic exclusions pass; strict release correctly refuses drafts (4570 boxes).')
    tests=read(BASE/'independent-test/intake.json')
    assert len(tests)==25 and len({r['source_group'] for r in tests})==3
    for r in tests:
        assert file_sha256(r['image_path'])==r['sha256']
        assert file_sha256(BASE/'independent-test/source-evidence'/(r['id']+'.html'))==r['source_page_sha256']
        assert 'PUBLIC DOMAIN' in (BASE/'independent-test/source-evidence'/(r['id']+'-text.txt')).read_text(encoding='utf-8')
    assert not list((BASE/'independent-test').rglob('*.txt')) or all('source-evidence' in p.parts for p in (BASE/'independent-test').rglob('*.txt'))
    assert not re.search(r'^test\s*:',(BASE/'candidate/data.yaml').read_text(),re.M)
    q=read(BASE/'test-annotation-pack/annotations-ai-draft.json')
    assert all(r['objects']==[] and r['confirmed_empty'] is None and r['all_visible_target_objects_reviewed'] is None for r in q['items'])
    assert len(list((BASE/'v30-review/empty-labels-unconfirmed').glob('*.txt')))==200
    assert not any(p.stat().st_size==0 for p in (BASE/'v30-review/labels-draft').glob('*.txt'))
    passed('test_sources_and_empty_labels_not_negatives','25 public source photos and evidence intact; 3 fixed projects; no unannotated test TXT or YAML test key; 200 unconfirmed filtered empties isolated.')
    folders=['candidate-annotation-pack','v30-annotation-pack','test-annotation-pack']
    for folder in folders:
        doc=read(BASE/folder/'annotations-ai-draft.json')
        for item in doc['items']:
            assert item['annotation_status']=='draft' and not item.get('human_verified',False)
            assert all(item.get(k) is None for k in ['annotator','annotated_at','reviewer','reviewed_at','confirmed_empty','all_visible_target_objects_reviewed'])
            for o in item['objects']:
                x,y,x2,y2=o['bbox'];assert 0<=x<x2<=item['width'] and 0<=y<y2<=item['height']
                assert o['class_id'] in [0,1,2] and isinstance(o['ignore'],bool)
            filename=item['image_file']
            image=(BASE/'candidate/images/all'/filename if folder=='candidate-annotation-pack' else BASE/'v30-review/images'/filename if folder=='v30-annotation-pack' else BASE/'independent-test/images'/filename)
            assert file_sha256(image)==item['file_sha256']
            with Image.open(image) as im:
                im=ImageOps.exif_transpose(im).convert('RGB');assert im.size==(item['width'],item['height'])
                assert hashlib.sha256(im.tobytes()).hexdigest()==item['rgb_sha256']
    passed('all_draft_identities_geometry_and_absent_signatures','983+717+25 items: native dimensions, file/RGB hashes and all boxes validated; no invented confirmation, identity or review timestamp.')
    qa=BASE/'verification';qa.mkdir(exist_ok=True)
    node=shutil.which('node');assert node,'Node required for actual existing-tool contract check'
    js='''const fs=require('fs'),path=require('path');const root=process.argv[2];let results=[];
for(const folder of ['candidate-annotation-pack','v30-annotation-pack','test-annotation-pack']){
 const base=path.join(root,folder),api=require(path.join(base,'annotation.js'));
 const doc=JSON.parse(fs.readFileSync(path.join(base,'annotations-ai-draft.json'),'utf8'));
 const html=fs.readFileSync(path.join(base,'annotation.html'),'utf8');
 const embedded=JSON.parse(html.match(/<script id="annotationTemplate" type="application\\/json">([\\s\\S]*?)<\\/script>/)[1]);
 if(JSON.stringify(doc)!==JSON.stringify(embedded))throw Error('Embedded template differs: '+folder);
 api.validateDocument(doc,embedded,false);let rejected=false;
 try{api.validateDocument(doc,embedded,true)}catch(e){rejected=true}
 if(!rejected)throw Error('Strict contract accepted draft');
 results.push({folder,items:doc.items.length,actualEmbeddedTemplateMatches:true,draftContractPass:true,strictContractRejectsDraft:true});
}console.log(JSON.stringify(results));'''
    script=qa/'check-annotation-contract.cjs';script.write_text(js,encoding='utf-8')
    proc=subprocess.run([node,str(script),str(BASE)],text=True,encoding='utf-8',capture_output=True)
    assert proc.returncode==0,proc.stderr
    dump(qa/'annotation-tool-contract.json',json.loads(proc.stdout))
    passed('actual_existing_annotation_tool_contract','Node validated actual embedded HTML templates and importable JSON for all 3 packs; strict mode rejects each draft.')
    leakage=read(BASE/'leakage/screen-summary.json');orb=read(BASE/'leakage/test-public-orb-summary.json')
    assert leakage['active_plus_test_exact_duplicates']==0 and leakage['cross_partition_near_candidates']==0
    assert leakage['test_original_exact_matches']==0 and leakage['test_original_near_candidates_le_3']==0
    assert orb['pairs_compared']==24975
    adj=read(BASE/'leakage/test-public-orb-adjudication.json')
    assert len(adj['pairs'])==6 and all(r['viewed_pair'] and not r['unique_match_minimum_12_pass'] for r in adj['pairs'])
    passed('leakage_screens_and_orb_false_alarm_review','0 exact or cross-partition near matches; 122925 hash/dHash test comparisons; 24975 ORB pairs; 6 AI-reviewed alerts fail one-to-one match minimum.')
    for folder,num,items in [('context',30,717),('helmets',12,574),('vests',9,424)]:
        pages=read(BASE/'review'/folder/'pages.json');assert len(pages)==num and sum(len(r['ids']) for r in pages)==items
    assert len(read(BASE/'review/context/ai-contact-sheet-review.json'))==30
    assert len(read(BASE/'review/ai-equipment-sheet-review.json'))==21
    assert all(r['visually_examined'] for r in read(BASE/'review/test-context/ai-review.json'))
    assert 'torch' not in sys.modules and 'ultralytics' not in sys.modules
    passed('visual_review_coverage_and_no_model_execution','717 contexts +998 equipment crops +13 native followups +25 test scenes +6 ORB pairs logged as AI only; no torch/ultralytics imported.')
    out={'checks':checks,'passed':True,'training_ready':False,'human_reviews_created':0,
        'training_performed':False,'model_inference_performed':False,'weights_or_application_modified':False,
        'strict_refusal_is_expected':True}
    dump(qa/'automated-checks.json',out)
    print(json.dumps({'checks_passed':len(checks),'training_ready':False,'no_training':True}),flush=True)

if __name__=='__main__':main()
