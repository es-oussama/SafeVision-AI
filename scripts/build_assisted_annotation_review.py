"""Package visually prepared AI draft boxes; never infer, train or sign as a human.

Input parts are handwritten from visual review of original PNGs, not detector
outputs. The source pack/template and all production files remain read-only.
"""
from __future__ import annotations
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import csv
import hashlib
from html import escape
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICY = ('Person : toute personne identifiable. Hardhat : véritable casque de sécurité identifiable, '
    'quelle que soit sa couleur. Safety Vest : gilet de sécurité identifiable ; ne pas inclure '
    'automatiquement les harnais ou bandes réfléchissantes seuls. Boîtes XYXY serrées sur les '
    'parties visibles, sans reconstituer les parties cachées. Une zone dont la classe demeure '
    'indécidable est signalée avec ignore=true et une note ; une simple difficulté de visibilité '
    'ne suffit pas à ignorer un objet identifiable.')
CLASSES = {'0': 'Hardhat', '1': 'Person', '2': 'Safety Vest'}
COLORS = {0: '#c47b00', 1: '#126cb0', 2: '#00816c'}
SOURCE_FIELDS = ('image_id','image_file','file_sha256','width','height','rgb_sha256',
    'source_id','source_video_sha256','frame_index','timestamp_seconds','selection_type','selection_reasons')
SIGNATURE_FIELDS = ('annotator','annotated_at','reviewer','reviewed_at',
    'confirmed_empty','all_visible_target_objects_reviewed')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def link(path, destination):
    return Path(os.path.relpath(path,destination)).as_posix()


def validate_item(item, reference):
    assert all(item[k] == reference[k] for k in SOURCE_FIELDS), item['image_file']
    assert item['annotation_status']=='draft', 'Every proposal must stay draft'
    assert all(item.get(k) is None for k in SIGNATURE_FIELDS), 'Human review/signatures must remain null'
    assert isinstance(item['objects'],list), 'Visually inspected draft needs an explicit proposal list'
    ids={}
    for obj in item['objects']:
        assert isinstance(obj['id'],str) and obj['id'].strip() and obj['id'] not in ids
        assert type(obj['class_id']) is int and obj['class_id'] in (0,1,2)
        assert type(obj['ignore']) is bool
        box=obj['bbox'];assert len(box)==4 and all(type(x) in (int,float) and math.isfinite(x) for x in box)
        assert 0<=box[0]<box[2]<=item['width'] and 0<=box[1]<box[3]<=item['height'],(item['image_file'],obj)
        attrs=obj.get('attributes',{})
        for key, choices in [('helmet_color',('dark','light','other','unknown')),
            ('orientation',('front','back','side','unknown')),
            ('occlusion',('none','partial','heavy','unknown'))]:
            assert attrs.get(key,'unknown') in choices
        assert obj['class_id']==0 or attrs.get('helmet_color','unknown')=='unknown'
        assert obj['class_id']==1 or attrs.get('orientation','unknown')=='unknown'
        if 'truncated' in attrs:assert type(attrs['truncated']) is bool
        if obj['ignore']:assert str(attrs.get('notes','')).strip() or str(item.get('notes','')).strip()
        ids[obj['id']]=obj
    owners=set()
    relations=item['person_equipment_relations']
    assert relations is None or isinstance(relations,list)
    for r in relations or []:
        assert ids[r['person_id']]['class_id']==1 and ids[r['equipment_id']]['class_id'] in (0,2)
        assert r['equipment_id'] not in owners
        owners.add(r['equipment_id'])


def svg(item,image_href,annotation=True):
    width,height=item['width'],item['height']
    bits=[f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{escape(item["image_file"])} — brouillon IA">',
        f'<image href="{escape(image_href)}" x="0" y="0" width="{width}" height="{height}"/>']
    if annotation:
        font= max(13,round(width/68))
        for obj in item['objects']:
            x1,y1,x2,y2=obj['bbox'];col=COLORS[obj['class_id']]
            dash='stroke-dasharray="9 5"' if obj['ignore'] else ''
            label=f'{obj["id"]} · {CLASSES[str(obj["class_id"])]}'+(' ?' if obj['ignore'] else '')
            attrs=obj.get('attributes',{})
            title=f'{label}; XYXY {obj["bbox"]}; {attrs}'
            bits.append(f'<g class="annotation class-{obj["class_id"]}"><title>{escape(title)}</title>'
                f'<rect x="{x1}" y="{y1}" width="{x2-x1}" height="{y2-y1}" fill="none" stroke="{col}" stroke-width="2" vector-effect="non-scaling-stroke" {dash}/>'
                f'<text x="{x1+3}" y="{max(font+3,y1-4)}" fill="{col}" stroke="white" stroke-width="{font/5}" paint-order="stroke" font-size="{font}">{escape(label)}</text></g>')
    bits.append('</svg>')
    return ''.join(bits)


CSS='''
:root{font:15px/1.5 system-ui,sans-serif;color:#18313b;background:#f1f4f5}*{box-sizing:border-box}
body{margin:0}header,main{max-width:1550px;margin:auto;padding:22px}h1{font-size:1.8rem;margin:8px 0}h2{font-size:1.05rem;margin:8px 0;overflow-wrap:anywhere}p{margin:8px 0}a{color:#086a8b}
.warning{background:#fff3d6;border-left:4px solid #a87000;padding:12px 16px}.controls{display:flex;flex-wrap:wrap;gap:14px;align-items:center;background:white;padding:14px;margin:16px 0}select,button{font:inherit;padding:7px 11px;border:1px solid #aab9bd;border-radius:4px;background:white;color:inherit;cursor:pointer}.stats{font-size:.9rem;color:#47616b}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}.card{background:white;border:1px solid #ccd7da;padding:16px;border-radius:6px;min-width:0}.card svg{display:block;width:100%;height:auto;background:#dae1e3}.card .open{padding:0;border:0;display:block;width:100%;text-align:left}.notes{font-size:.9rem;margin-top:10px}.relations{font-size:.85rem;color:#3f5964}.badge{display:inline-block;background:#fff3d6;color:#76510c;padding:3px 8px;border-radius:4px;font-size:.8rem}.objects{font-size:.83rem;width:100%;border-collapse:collapse;margin-top:10px}.objects td,.objects th{text-align:left;padding:5px;border-bottom:1px solid #e0e6e8;vertical-align:top;overflow-wrap:anywhere}.objects .ambiguous{background:#fff4dc}.objects th{font-weight:600}details{margin-top:10px}.muted{color:#4e6872;font-size:.88rem}
dialog{width:min(1500px,96vw);max-height:96vh;border:1px solid #9aafb6;padding:16px;background:#fff}dialog::backdrop{background:#102c38c9}.dialogbar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;margin-bottom:10px}.fullview{overflow:auto;max-height:75vh;background:#e7ecee}.fullview svg{width:100%;height:auto;display:block;min-width:0}.fullview.zoom svg{width:160%;max-width:none}.hidden,[hidden]{display:none!important}.no-boxes .annotation{display:none}.no-0 .class-0,.no-1 .class-1,.no-2 .class-2{display:none}button:focus-visible,select:focus-visible,a:focus-visible{outline:3px solid #2aa5b3;outline-offset:2px}@media(max-width:850px){.grid{grid-template-columns:1fr}header,main{padding:12px}.card{padding:11px}h1{font-size:1.45rem}.objects{font-size:.8rem}}
'''


JS='''
const items=JSON.parse(document.getElementById('galleryData').textContent);
const cards=[...document.querySelectorAll('.card')];let active=null;
const dlg=document.getElementById('viewer'), full=document.getElementById('fullview');
function filters(){const source=document.getElementById('source').value,uncertain=document.getElementById('uncertain').checked;let n=0;for(const card of cards){const item=items.find(i=>i.image_id===Number(card.dataset.id));card.hidden=(source!=='all'&&item.source_id!==source)||(uncertain&&!item.objects.some(o=>o.ignore));if(!card.hidden)n++;}document.getElementById('visibleCount').textContent=n+' / 30 images affichées';}
function openImage(id){const item=items.find(i=>i.image_id===id);active=id;document.getElementById('viewerTitle').textContent=item.image_file+' — brouillon IA';full.innerHTML=document.getElementById('full-'+id).innerHTML;dlg.showModal();}
for(const card of cards)card.querySelector('.open').addEventListener('click',()=>openImage(Number(card.dataset.id)));
document.getElementById('close').addEventListener('click',()=>dlg.close());dlg.addEventListener('close',()=>{full.innerHTML='';full.classList.remove('zoom');active=null;});
document.getElementById('zoom').addEventListener('click',()=>full.classList.toggle('zoom'));
for(const [id,delta] of [['previous',-1],['next',1]])document.getElementById(id).addEventListener('click',()=>{const list=cards.filter(c=>!c.hidden).map(c=>Number(c.dataset.id));const index=list.indexOf(active);const target=list[(index+delta+list.length)%list.length];if(target){dlg.close();openImage(target);}});
for(const id of ['source','uncertain'])document.getElementById(id).addEventListener('change',filters);
document.getElementById('annotations').addEventListener('change',e=>document.body.classList.toggle('no-boxes',!e.target.checked));
for(const id of [0,1,2])document.getElementById('class-'+id).addEventListener('change',e=>document.body.classList.toggle('no-'+id,!e.target.checked));
filters();
'''


def build(pack, parts, output):
    pack=pack.resolve();parts=parts.resolve();output=output.resolve()
    assert not output.exists(),'Choose a new output directory; never overwrite a reviewed draft'
    template=read(pack/'annotations.json')
    sources={item['image_id']:item for item in template['items']}
    assembled={};part_provenance={}
    for name in ('istock','video2','video3'):
        path=parts/(name+'.json');data=read(path)
        items=data if isinstance(data,list) else data['items']
        assert len(items)==10 and all(i['source_id']==name for i in items)
        for item in items:
            validate_item(item,sources[item['image_id']])
            assert item['image_id'] not in assembled
            assembled[item['image_id']]=deepcopy(item)
        part_provenance[name]={'path':str(path),'sha256':sha(path)}
    assert set(assembled)==set(sources) and len(assembled)==30
    result=deepcopy(template);result['annotation_status']='draft';result['annotation_policy']=POLICY
    result['annotation_origin']='ai_visual_assistance_not_human_ground_truth'
    result['generated_at']=datetime.now(timezone.utc).isoformat()
    result['visual_assistance']={'models_v1_v2_v3_used':False,'neural_inference_run':False,
        'human_signatures_created':False,'parts':part_provenance,
        'scope':'Visual proposals only. All30 images require independent human review; no accuracy metrics.'}
    result['items']=[assembled[i['image_id']] for i in template['items']]
    for item in result['items']:
        item['annotation_origin']='ai_visual_assistance'
        item['notes']='BROUILLON IA — original examiné visuellement ; aucune revue ni signature humaine. '+item.get('notes','')
        assert sha(pack/'images'/item['image_file'])==item['file_sha256']
    output.mkdir(parents=True)
    (output/'previews').mkdir();(output/'overlays').mkdir()
    (output/'annotations-ai-draft.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    from PIL import Image
    cards=[];templates=[];obj_rows=[];image_rows=[]
    for item in sorted(result['items'],key=lambda i:(i['source_id'],i['frame_index'])):
        iid=item['image_id'];stem=Path(item['image_file']).stem
        source=pack/'images'/item['image_file'];preview=output/'previews'/(stem+'.jpg')
        with Image.open(source) as image:
            rgb=image.convert('RGB');rgb.thumbnail((960,960),Image.Resampling.LANCZOS);rgb.save(preview,quality=91)
        original_href=link(source,output);preview_href=link(preview,output)
        overlay=svg(item,link(source,output/'overlays'))
        (output/'overlays'/(stem+'.svg')).write_text(overlay,encoding='utf-8')
        templates.append(f'<template id="full-{iid}">{svg(item,original_href)}</template>')
        counts=Counter(o['class_id'] for o in item['objects']);ambiguous=sum(o['ignore'] for o in item['objects'])
        relations=item['person_equipment_relations']
        relation_text='Non renseignées' if relations is None else (' ; '.join(r['person_id']+' → '+r['equipment_id'] for r in relations) or 'Aucun lien proposé')
        rows=[]
        for obj in item['objects']:
            attrs=obj.get('attributes',{});tags=', '.join(f'{k}={v}' for k,v in attrs.items() if k!='notes')
            rows.append(f'<tr class="{"ambiguous" if obj["ignore"] else ""}"><td>{escape(obj["id"])}<br>{CLASSES[str(obj["class_id"])]}{" ?" if obj["ignore"] else ""}</td><td>{escape(str(obj["bbox"]))}<br>{escape(tags)}</td><td>{escape(attrs.get("notes",""))}</td></tr>')
            obj_rows.append({'image_id':iid,'image_file':item['image_file'],'source_id':item['source_id'],
                'object_id':obj['id'],'class_id':obj['class_id'],'class_name':CLASSES[str(obj['class_id'])],
                'x1':obj['bbox'][0],'y1':obj['bbox'][1],'x2':obj['bbox'][2],'y2':obj['bbox'][3],
                'ignore':obj['ignore'],**attrs})
        cards.append(f'<article class="card" data-id="{iid}"><span class="badge">Brouillon IA · revue humaine requise</span><h2>{escape(item["image_file"])}</h2>'
            f'<p class="stats">{item["width"]}×{item["height"]} · Person {counts[1]} · Hardhat {counts[0]} · Safety Vest {counts[2]} · zones ambiguës {ambiguous}</p>'
            f'<button type="button" class="open" title="Ouvrir l’original annoté en grand">{svg(item,preview_href)}</button>'
            f'<p class="notes">{escape(item["notes"])}</p><p class="relations">Relations proposées : {escape(relation_text)}</p>'
            f'<details><summary>Boîtes, attributs et incertitudes</summary><table class="objects"><thead><tr><th>Objet</th><th>XYXY et tags</th><th>Note</th></tr></thead><tbody>{"".join(rows)}</tbody></table></details></article>')
        image_rows.append({'image_id':iid,'image_file':item['image_file'],'source_id':item['source_id'],
            'annotation_status':'draft','people_proposed':counts[1],'hardhats_proposed':counts[0],
            'vests_proposed':counts[2],'ignored_uncertain_boxes':ambiguous,
            'relations_proposed':None if relations is None else len(relations),'notes':item['notes']})
    for filename,rows in [('objects-proposed.csv',obj_rows),('image-review.csv',image_rows)]:
        fields=list(dict.fromkeys(k for row in rows for k in row))
        with (output/filename).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    safe_data=json.dumps(result['items'],ensure_ascii=False).replace('<','\\u003c')
    html='<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SafeVision — 30 brouillons visuels IA</title><style>'+CSS+'</style><body>'
    html+='<header><p>SafeVision AI · préparation d’évaluation</p><h1>30 images — propositions visuelles à vérifier</h1><div class="warning"><strong>Annotations IA en brouillon.</strong> Aucune signature ni seconde revue humaine. Les boîtes ne proviennent pas des modèles V1/V2/V3. Vérifiez objets, contours, classes et relations avant toute soumission.</div>'
    html+='<p>Convention : personnes identifiables, vrais casques de sécurité de toute couleur, vrais gilets ; harnais ou bandes seuls exclus. Un pointillé indique une zone de classe incertaine, proposée avec ignore=true.</p>'
    html+=f'<p>Pour corriger : ouvrir <a href="{escape(link(pack/"annotation.html",output))}">l’outil d’annotation existant</a>, puis importer le fichier local <code>annotations-ai-draft.json</code> de ce dossier. Le template vierge original est conservé. Le JSON existe déjà sur D:.</p></header><main>'
    html+='<div class="controls"><label>Source <select id="source"><option value="all">Toutes</option><option value="istock">iStock</option><option value="video2">video2</option><option value="video3">video3</option></select></label><label><input type="checkbox" id="uncertain"> Avec zone ambiguë uniquement</label><label><input type="checkbox" id="annotations" checked> Annotations</label>'
    html+=''.join(f'<label><input type="checkbox" id="class-{k}" checked> {v}</label>' for k,v in CLASSES.items())
    html+='<span id="visibleCount"></span></div><p class="muted">Cliquer une image pour charger son original en grand. Les aperçus JPEG facilitent la navigation ; les boîtes restent dans les coordonnées du PNG original. Les fichiers source ne sont pas modifiés.</p><div class="grid">'+''.join(cards)+'</div></main>'
    html+='<dialog id="viewer"><div class="dialogbar"><strong id="viewerTitle"></strong><div><button id="previous">Précédent</button> <button id="next">Suivant</button> <button id="zoom">Zoom</button> <button id="close">Fermer</button></div></div><div class="fullview" id="fullview"></div></dialog>'+''.join(templates)
    html+='<script type="application/json" id="galleryData">'+safe_data+'</script><script>'+JS+'</script></body></html>'
    (output/'gallery.html').write_text(html,encoding='utf-8')
    totals=Counter(o['class_id'] for item in result['items'] for o in item['objects'])
    summary={'status':'ai_visual_draft_not_human_verified','images':30,
        'proposed_boxes_by_class':{CLASSES[str(k)]:totals[k] for k in (0,1,2)},
        'ignored_ambiguous_boxes':sum(o['ignore'] for i in result['items'] for o in i['objects']),
        'proposed_relations':sum(len(i['person_equipment_relations'] or []) for i in result['items']),
        'human_signatures':0,'verified_items':0,'models_used':False,'training_performed':False,
        'json_sha256':sha(output/'annotations-ai-draft.json'),'input_parts':part_provenance,
        'source_annotations_sha256_unchanged':sha(pack/'annotations.json')}
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pack',type=Path,default=ROOT/'outputs/v4-preparation-20261213/annotation-pack')
    ap.add_argument('--parts',type=Path,default=ROOT/'outputs/assisted-annotation-20261213/parts')
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();build(args.pack,args.parts,args.output)
