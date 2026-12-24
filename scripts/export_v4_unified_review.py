"""Split an actual user's unified JSON without creating human attestations.

This validates the unchanged annotation contract and restores each scoped pack's
frozen image identity. Draft exports are allowed here but remain refused by the
strict release compiler. There is no model import or training operation.
"""
from __future__ import annotations
from copy import deepcopy
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]/'datasets/v4_final_review_20261214'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def split(root,source,dest):
    root=Path(root).resolve();dest=Path(dest).resolve()
    if dest.exists():raise ValueError('Choose a new export directory; existing work is never overwritten.')
    if root not in dest.parents:raise ValueError('Keep review exports under this preparation root on D:.')
    node=shutil.which('node')
    if not node:raise ValueError('Node is required for actual annotation contract validation.')
    validation="""const fs=require('fs'),path=require('path');const r=process.argv[1];
const api=require(path.join(r,'candidate-annotation-pack/annotation.js'));
api.validateDocument(JSON.parse(fs.readFileSync(process.argv[2],'utf8')),JSON.parse(fs.readFileSync(path.join(r,'annotations-unified-draft.json'),'utf8')),false);"""
    done=subprocess.run([node,'-e',validation,str(root),str(Path(source).resolve())],capture_output=True,text=True,encoding='utf-8')
    if done.returncode:raise ValueError('Import refused: '+done.stderr[-1600:])
    doc=read(source);mapping=read(root/'review-index.json');by_id={i['image_id']:i for i in doc['items']}
    outputs={}
    # Frozen identities come from our templates, never from an exported mapping.
    fields=['objects','person_equipment_relations','annotation_status','confirmed_empty',
            'all_visible_target_objects_reviewed','annotator','annotated_at','reviewer','reviewed_at','human_verified','notes']
    for name,key in [('candidate','candidate_image_id'),('test','test_image_id'),('v30','v30_image_id')]:
        template=read(root/(name+'-annotation-pack')/'annotations-ai-draft.json');result=deepcopy(template)
        matches={m[key]:by_id[m['unified_id']] for m in mapping if m.get(key) is not None}
        for item in result['items']:
            source_item=matches[item['image_id']]
            for f in fields:item[f]=deepcopy(source_item.get(f))
        result['annotation_policy']=doc['annotation_policy']
        result['annotation_status']='verified' if all(i['annotation_status']=='verified' for i in result['items']) else 'draft'
        outputs[name+'-human-export.json']=result
    sources=doc.get('source_review')
    expected=read(root/'source-review-template.json')
    if not isinstance(sources,dict) or set(sources.get('groups',{}))!=set(expected['groups']):
        raise ValueError('Missing or changed source review group identities.')
    outputs['source-review-human-export.json']=sources
    # Validate all proposed documents in memory before creating output files.
    validation2="""const fs=require('fs'),path=require('path');const root=process.argv[1],all=JSON.parse(fs.readFileSync(0,'utf8'));
for(const name of ['candidate','test','v30']){
const folder=path.join(root,name+'-annotation-pack'),api=require(path.join(folder,'annotation.js'));
api.validateDocument(all[name+'-human-export.json'],JSON.parse(fs.readFileSync(path.join(folder,'annotations-ai-draft.json'),'utf8')),false);}"""
    done=subprocess.run([node,'-e',validation2,str(root)],input=json.dumps(outputs),capture_output=True,text=True,encoding='utf-8')
    if done.returncode:raise ValueError('Scoped export refused: '+done.stderr[-1500:])
    dest.mkdir(parents=True)
    for name,value in outputs.items():dump(dest/name,value)
    return {'output':str(dest),'files':list(outputs),'signatures_generated':0,'training_performed':False,
            'note':'Actual annotations/signatures copied verbatim. Strict release is a separate mandatory check.'}

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepared-root',type=Path,default=ROOT)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    try:print(json.dumps(split(a.prepared_root,a.input,a.output),ensure_ascii=False,indent=2))
    except (ValueError,KeyError,FileNotFoundError) as error:
        print(json.dumps({'exported':False,'error':str(error),'signatures_generated':0},ensure_ascii=False));raise SystemExit(2)
