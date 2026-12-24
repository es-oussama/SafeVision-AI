"""Verify the finite V4 review deliverable without inference or human signing."""
from collections import Counter,defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from PIL import Image,ImageOps

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE/'datasets/v4_final_review_20261214'
OLD=BASE/'datasets/v4_20261214_v30'
sys.path.insert(0,str(BASE/'scripts'))
from validate_v4_quality_release import inspect
from export_v4_unified_review import split

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def table(p,records):
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def command(cmd):
    p=subprocess.run(cmd,cwd=BASE,capture_output=True,text=True,encoding='utf-8')
    return p.returncode,p.stdout,p.stderr

def main():
    checks=[]
    def check(name,result,evidence):
        checks.append({'check':name,'passed':bool(result),'evidence':evidence})
        if not result:raise ValueError(name+': '+str(evidence))
    structural=inspect(ROOT/'candidate',structural=True)
    check('candidate_structural_gate',structural['structural_ok'] and not structural['training_ready'],structural)
    u=read(ROOT/'annotations-unified-draft.json');m=read(ROOT/'review-index.json');meta={r['unified_id']:r for r in m}
    check('one_unique_review_per_photo',len(u['items'])==1606 and len({i['file_sha256'] for i in u['items']})==1606,dict(Counter(r['role'] for r in m)))
    check('no_human_signatures_or_confirmations',all(i['annotation_status']=='draft' and i.get('human_verified') is False and
        all(i[k] is None for k in ['annotator','annotated_at','reviewer','reviewed_at','confirmed_empty','all_visible_target_objects_reviewed']) for i in u['items']),
        {'images':len(u['items']),'signatures':0})
    check('source_approvals_absent',len(u['source_review']['groups'])==8 and all(g['approved'] is False and g['reviewer'] is None for g in u['source_review']['groups'].values()),'8 documented conservative groups, none signed')
    code="""const fs=require('fs'),path=require('path'),root=path.resolve(process.argv[1]);
const api=require(path.join(root,'candidate-annotation-pack/annotation.js'));
for(const name of ['annotations-unified-draft.json','candidate-annotation-pack/annotations-ai-draft.json','test-annotation-pack/annotations-ai-draft.json','v30-annotation-pack/annotations-ai-draft.json']){
const doc=JSON.parse(fs.readFileSync(path.join(root,name),'utf8'));api.validateDocument(doc,doc,false);
let refused=false;try{api.validateDocument(doc,doc,true)}catch(e){refused=true}if(!refused)throw new Error('Strict draft accepted: '+name);}
console.log('4 actual contracts accepted as draft, refused in strict mode');"""
    rc,out,err=command(['node','-e',code,str(ROOT)])
    check('actual_json_contracts',rc==0,out or err)
    candidates=read(ROOT/'candidate-annotation-pack/annotations-ai-draft.json')
    tests=read(ROOT/'test-annotation-pack/annotations-ai-draft.json')
    check('common_annotation_policy',candidates['annotation_policy']==tests['annotation_policy'],'Strict genuine vest convention, not fluorescent-shirt class')
    rows=[];seenbytes={};seenpixels={};metrics=[]
    for item in u['items']:
        ip=ROOT/'images'/item['image_file']
        if sha(ip)!=item['file_sha256']:raise ValueError('Image hash mismatch: '+item['image_file'])
        if meta[item['image_id']]['role']=='held':continue
        with Image.open(ip) as image:image=ImageOps.exif_transpose(image).convert('RGB')
        if image.size!=(item['width'],item['height']) or hashlib.sha256(image.tobytes()).hexdigest()!=item['rgb_sha256']:
            raise ValueError('Native image identity mismatch: '+item['image_file'])
        pixel=hashlib.sha256(struct.pack('>II',*image.size)+image.tobytes()).hexdigest()
        if pixel in seenpixels:raise ValueError('Duplicate decoded image: '+item['image_file'])
        seenpixels[pixel]=item['image_file'];seenbytes[item['file_sha256']]=item['image_file']
        tiny=image.convert('L').resize((9,8));values=list(tiny.getdata())
        dh=0
        for y in range(8):
            for x in range(8):dh=(dh<<1)|int(values[y*9+x]>values[y*9+x+1])
        md=meta[item['image_id']];metrics.append({'image_file':item['image_file'],'split':md['split'],'dhash':dh})
        for obj in item['objects']:
            x,y,x2,y2=obj['bbox'];a=obj.get('attributes',{})
            rows.append({'review_id':md['review_id'],'image_file':item['image_file'],'split':md['split'],'class_id':obj['class_id'],
                         'object_id':obj['id'],'ignore':obj['ignore'],'width_native':x2-x,'height_native':y2-y,
                         'minimum_side_at_640':min(x2-x,y2-y)*640/max(item['width'],item['height']),
                         'person_height_at_640':(y2-y)*640/max(item['width'],item['height']) if obj['class_id']==1 else '',
                         'helmet_color':a.get('helmet_color','unknown'),'orientation':a.get('orientation','unknown'),
                         'occlusion':a.get('occlusion','unknown'),'truncated':a.get('truncated','unknown')})
    check('all_review_images_byte_integrity',True,{'images':len(u['items']),'active_native_pixel_identities':len(metrics)})
    near=[]
    for j,a in enumerate(metrics):
        for b in metrics[j+1:]:
            d=(a['dhash']^b['dhash']).bit_count()
            if d<=3:near.append({'first':a['image_file'],'second':b['image_file'],'distance':d,'first_split':a['split'],'second_split':b['split']})
    cross=[r for r in near if r['first_split']!=r['second_split']]
    check('dhash_candidate_cross_partition_screen',not cross,{'pairs_screened':len(metrics)*(len(metrics)-1)//2,'near_pairs':len(near),'cross_partition':len(cross),'not_exhaustive_proof':True})
    if near:table(ROOT/'verification/active-near-hash-pairs.csv',near)
    table(ROOT/'statistics/objects.csv',rows)
    coverage=[]
    for split_name in ['train','val','test_reserved']:
        subset=[r for r in rows if r['split']==split_name]
        coverage.append({'split':split_name,'boxes_including_ambiguous':len(subset),
            'ignored_ambiguous_boxes':sum(r['ignore'] for r in subset),
            'dark_helmet_tags_AI':sum(r['class_id']==0 and r['helmet_color']=='dark' for r in subset),
            'back_facing_person_tags_AI':sum(r['class_id']==1 and r['orientation']=='back' for r in subset),
            'partial_or_heavy_occlusion_tags_AI':sum(r['occlusion'] in ['partial','heavy'] for r in subset),
            'occlusion_unknown':sum(r['occlusion']=='unknown' for r in subset),
            'person_height_below_64_at_640_proxy':sum(r['class_id']==1 and r['person_height_at_640']<64 for r in subset),
            'objects_minimum_side_below_16_at_640':sum(r['minimum_side_at_640']<16 for r in subset)})
    table(ROOT/'statistics/coverage.csv',coverage)
    # Verify frozen originals and application/weights using prior immutable hashes.
    frozen=read(OLD/'preflight.json');verified={}
    for key in ['application_sha256','weights_sha256']:
        paths=frozen[key];bad=[name for name,expected in paths.items() if sha(BASE/name)!=expected]
        check('frozen_'+key,not bad,{'files':len(paths),'changed':bad});verified[key]=len(paths)
    extraction=read(OLD/'original-backup/extraction-manifest.json')
    if isinstance(extraction,dict):extraction=extraction.get('files',extraction.get('members',[]))
    # Exact extraction member manifest is retained from the original ZIP intake.
    if isinstance(extraction,list) and extraction and isinstance(extraction[0],dict) and 'member' in extraction[0]:
        bad=[e['member'] for e in extraction if sha(OLD/'raw-extracted'/e['member'])!=e['sha256']]
        check('all_original_v30_extracted_members_unchanged',not bad,{'members':len(extraction),'changed':bad})
    else:raise ValueError('Unexpected immutable extraction manifest schema')
    source_hash='8c625bac61da55a81e89262f9518d5f82cacf058e18b37231c4e4f244e4370b8'
    archives=[BASE/'datasets/v30-raw/Construction Site Safety.v30-raw-images_latestversion.yolov8.zip',OLD/'original-backup/construction-site-safety-v30-yolov8.zip']
    check('original_v30_zip_and_intact_backup',all(sha(p)==source_hash for p in archives),[str(p) for p in archives])
    exportdir=ROOT/'verification/scoped-draft-export'
    if not exportdir.exists():split(ROOT,ROOT/'annotations-unified-draft.json',exportdir)
    check('scoped_exports_preserve_draft_and_identity',all(read(exportdir/(name+'-human-export.json'))['items']==read(ROOT/(name+'-annotation-pack')/'annotations-ai-draft.json')['items'] for name in ['candidate','test']), 'No identity/signature synthesis in split round-trip')
    rc,out,err=command([sys.executable,str(ROOT/'colab/validate_v4_quality_release.py'),'--data-root',str(ROOT/'candidate')])
    check('strict_training_gate_refuses_draft',rc!=0 and 'NOT READY FOR TRAINING' in out,out)
    forbidden=ROOT.parent/'v4-qa-must-not-exist'
    check('strict_release_compiler_refuses_before_output',not forbidden.exists(),'Target absent before test')
    rc,out,err=command([sys.executable,str(ROOT/'colab/compile_verified_labels.py'),'--prepared-root',str(ROOT),
                       '--candidate-json',str(exportdir/'candidate-human-export.json'),'--test-json',str(exportdir/'test-human-export.json'),
                       '--source-review-json',str(exportdir/'source-review-human-export.json'),'--output',str(forbidden)])
    check('strict_release_compiler_refusal',rc!=0 and not forbidden.exists() and 'Strict human annotation contract refused' in out,out or err)
    forbidden_zip=ROOT/'verification/must-not-create-verified.zip'
    rc,out,err=command([sys.executable,str(BASE/'scripts/build_v4_verified_archive.py'),'--release',str(ROOT),'--output',str(forbidden_zip)])
    check('verified_archive_builder_refuses_draft',rc!=0 and not forbidden_zip.exists(),out or err)
    notebook=read(ROOT/'colab/SafeVision_V4_YOLOv8s_640_REVIEW_REQUIRED.ipynb')
    sources=[]
    for idx,cell in enumerate(notebook['cells']):
        if cell['cell_type']=='code':
            s=''.join(cell['source']);compile(s,f'cell-{idx}','exec');sources.append(s)
            if cell.get('execution_count') is not None or cell.get('outputs'):raise ValueError('Notebook contains executed cells')
    combined='\n'.join(sources)
    check('notebook_unexecuted_and_all_five_actions_disabled',all(f'{flag} = False' in combined for flag in ['RUN_INSTALL','RUN_EXTRACT','RUN_VERIFY','RUN_TRAIN','RUN_TEST']), 'All code cells parsed; none executed')
    check('notebook_enforces_coco_initialization',"if INITIALIZATION!='yolov8s.pt':raise" in combined and 'best_v3.pt' not in combined,'COCO YOLOv8s is the only permitted initialization in this notebook')
    browser=read(ROOT/'verification/browser-smoke.json')
    check('actual_edge_browser_smoke',browser['passed'] and not browser['javascript_errors'] and browser['signatures_generated']==0,browser)
    summary={'passed':True,'checks':checks,'coverage':coverage,'human_signatures_created':0,
             'model_inference_performed':False,'training_performed':False,'dataset_ready_for_training':False}
    dump(ROOT/'verification/final-checks.json',summary)
    print(json.dumps({'passed':True,'checks':len(checks),'coverage':coverage,'training_ready':False},ensure_ascii=False,indent=2))

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    main()
