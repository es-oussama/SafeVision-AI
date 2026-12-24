"""Local review galleries, editable draft packs and plots; no application changes."""
from collections import Counter
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shutil

from PIL import Image, ImageOps
from finalize_v4_quality import BASE, OLD, ROOT, NAMES, POLICY, read, read_csv, dump, owned_copy, attrs
from stage_v4_dataset import parse_labels, relative_box


def clean_box(obj,w,h):
    """Only remove numerical rounding overshoots in an editable draft copy."""
    box=obj['bbox'];bounded=[max(0,min(w,box[0])),max(0,min(h,box[1])),max(0,min(w,box[2])),max(0,min(h,box[3]))]
    assert max(abs(a-b) for a,b in zip(box,bounded))<.01
    obj['bbox']=bounded
    # Unknown is omitted, as required by the existing annotation contract.
    obj['attributes'].pop('truncated',None)
    if box!=bounded:obj['attributes']['notes']+=' Arrondi décimal de bord ramené aux limites (moins de 0,01 pixel).'
    return obj


def tool(pack,folder,prefix):
    source=ROOT/'outputs/v4-preparation-20261213/annotation-pack'
    folder.mkdir(parents=True,exist_ok=True)
    content=(source/'annotation.html').read_text(encoding='utf-8')
    content=re.sub(r'(<script id="annotationTemplate" type="application/json">).*?(</script>)',
        lambda m:m[1]+json.dumps(pack,ensure_ascii=False).replace('</','<\\/')+m[2],content,flags=re.S)
    content=content.replace('30 images','images du lot').replace('30 images','images du lot')
    (folder/'annotation.html').write_text(content,encoding='utf-8')
    owned_copy(source/'annotation.css',folder/'annotation.css')
    js=(source/'annotation.js').read_text(encoding='utf-8')
    assert 'images/${encodeURIComponent(item.image_file)}' in js
    js=js.replace('images/${encodeURIComponent(item.image_file)}',prefix+'${encodeURIComponent(item.image_file)}')
    js=js.replace('Les 30 images','Toutes les images du lot')
    (folder/'annotation.js').write_text(js,encoding='utf-8')
    dump(folder/'annotations-ai-draft.json',pack)


STYLE='''body{font:16px system-ui,sans-serif;margin:0;background:#f2f5fa;color:#142235}header,main{max-width:1450px;margin:auto;padding:24px}header{background:white;border-bottom:1px solid #ccd4df}h1{margin:0 0 12px}p{line-height:1.5}.warn{padding:14px;background:#fff3d3;border:1px solid #e6c36f;border-radius:8px}a{color:#175bb3}button,select,input{font:inherit;padding:8px;border:1px solid #adb9ca;border-radius:6px;background:white}button{cursor:pointer}nav{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:16px 0}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:20px}.card{background:white;border:1px solid #ccd4df;border-radius:8px;overflow:hidden}.card h2{font-size:17px;padding:0 12px}.picture{display:block;background:#18212d;max-height:400px;aspect-ratio:1.5;position:relative}.picture svg{width:100%;height:100%;object-fit:contain}.picture img{width:100%;height:100%;object-fit:contain}.caption{padding:12px;overflow-wrap:anywhere;font-size:14px}.muted{color:#53657d}details{margin:8px 0}li{margin:4px 0}footer{margin:24px 0}'''


def gallery(path,title,rows,kind,links=''):
    data=json.dumps(rows,ensure_ascii=False).replace('</','<\\/')
    document='''<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title><style>__STYLE__</style><header><h1>__TITLE__</h1><p class="warn">Brouillons IA et annotations fournisseur. Aucune validation humaine créée. Une couleur ou une détection ne constitue pas une vérité terrain. Les miniatures servent au tri ; contrôler les pixels originaux et toutes les classes avant de valider.</p>__LINKS__<nav><input id="query" placeholder="Identifiant, fichier ou motif"><select id="filter"><option value="all">Toutes les images</option><option value="exclude">Correction de classe proposée</option><option value="ambiguous">Cas ambigus</option><option value="hold">En attente</option></select><label><input type="checkbox" id="source"> Afficher les boîtes fournisseur</label><button id="prev">Précédent</button><span id="count"></span><button id="next">Suivant</button></nav></header><main><div class="grid" id="cards"></div><footer>Hardhat : jaune · Person : cyan · Safety Vest : rose · Zone ambiguë : pointillés. Une relation personne-équipement non renseignée reste inconnue.</footer></main><script>const rows=__DATA__,kind=__KIND__;let page=0;const size=24;const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const colors=['#f5bd42','#35c6db','#e581c9'];
function render(){const q=document.querySelector('#query').value.toLowerCase(),filter=document.querySelector('#filter').value,source=document.querySelector('#source').checked;let selected=rows.filter(r=>JSON.stringify(r).toLowerCase().includes(q));if(filter==='exclude')selected=selected.filter(r=>(r.excluded_objects||[]).length);if(filter==='ambiguous')selected=selected.filter(r=>(r.proposed_objects||[]).some(o=>o.ignore));if(filter==='hold')selected=selected.filter(r=>r.split==='hold'||kind!=='vest');page=Math.max(0,Math.min(page,Math.ceil(selected.length/size)-1));document.querySelector('#count').textContent=`${selected.length} images · page ${page+1}/${Math.max(1,Math.ceil(selected.length/size))}`;document.querySelector('#cards').innerHTML=selected.slice(page*size,(page+1)*size).map(r=>{const objects=source?r.source_objects:r.proposed_objects;const boxes=(objects||[]).map(o=>{const [x,y,x2,y2]=o.bbox;return `<rect x="${x}" y="${y}" width="${x2-x}" height="${y2-y}" fill="none" stroke="${colors[o.class_id]}" stroke-width="${Math.max(r.width/400,1.2)}" ${o.ignore?'stroke-dasharray="8 6"':''}><title>${esc(o.id)} · ${['Hardhat','Person','Safety Vest'][o.class_id]}${o.ignore?' · ambigu':''}</title></rect>`}).join('');const visual=objects?`<svg viewBox="0 0 ${r.width} ${r.height}"><image href="${esc(r.image)}" width="${r.width}" height="${r.height}"/>${boxes}</svg>`:`<img loading="lazy" src="${esc(r.image)}" alt="${esc(r.id)} original">`;return `<article class="card"><h2>${esc(r.id)} · ${esc(r.split||r.status||'réserve')}</h2><a class="picture" href="${esc(r.image)}" target="_blank">${visual}</a><div class="caption"><span class="muted">${esc(r.filename)}</span><p>${esc(r.note||'Toutes les classes et toutes les limites restent à vérifier humainement.')}</p><p>${(r.excluded_objects||[]).length} retrait(s) de classe proposé(s), ${(r.proposed_objects||[]).filter(o=>o.ignore).length} ambigu(s).</p><details><summary>Motifs et provenance</summary><ul>${(r.decisions||[]).map(d=>`<li>${esc(d.review_id)} : ${esc(d.decision)} — ${esc(d.note)} ${esc(d.page_note||'')}</li>`).join('')}</ul><pre>${esc(r.provenance||'')}</pre></details></div></article>`}).join('')}
document.querySelector('#query').oninput=()=>{page=0;render()};document.querySelector('#filter').onchange=()=>{page=0;render()};document.querySelector('#source').onchange=render;document.querySelector('#prev').onclick=()=>{page--;render();scrollTo(0,0)};document.querySelector('#next').onclick=()=>{page++;render();scrollTo(0,0)};render();</script></html>'''
    for a,b in [('__TITLE__',html.escape(title)),('__STYLE__',STYLE),('__LINKS__',links),('__DATA__',data),('__KIND__',json.dumps(kind))]:document=document.replace(a,b)
    path.write_text(document,encoding='utf-8')


def main():
    pack=read(BASE/'annotation-pack/annotations-ai-draft.json')
    for item in pack['items']:
        for obj in item['objects']:clean_box(obj,item['width'],item['height'])
        for obj in item['ai_excluded_source_objects']:clean_box(obj,item['width'],item['height'])
    tool(pack,BASE/'annotation-pack','../candidate/images/all/')
    rows=read(BASE/'review/vest-gallery-data.json')
    for r in rows:
        for key in ['source_objects','proposed_objects','excluded_objects']:
            for obj in r[key]:clean_box(obj,r['width'],r['height'])
    dump(BASE/'review/vest-gallery-data.json',rows)
    gallery(BASE/'review/vest-gallery.html','Revue des 800 images — classe Vest',rows,'vest',
        '<p><a href="../annotation-pack/annotation.html">Corriger les boîtes des 800 images</a> · <a href="../annotation-pack/annotations-ai-draft.json" download>JSON des brouillons</a> · <a href="proposed-corrections.csv">Corrections proposées (CSV)</a> · <a href="../full-annotation-pack/annotation.html">Revoir les 999 images, toutes classes</a></p>')
    full=json.loads(json.dumps(pack));lookup={r['image_file'] for r in full['items']}
    for r in read_csv(BASE/'candidate/all-images-register.csv'):
        name=Path(r['image_relpath']).name
        if name in lookup:continue
        with Image.open(BASE/'candidate'/r['image_relpath']) as im:
            im=ImageOps.exif_transpose(im).convert('RGB');w,h=im.size;rgb=hashlib.sha256(im.tobytes()).hexdigest()
        objects=[clean_box({'id':f'O{b["line"]:04d}','class_id':b['class_id'],'bbox':relative_box(b,w,h),
            'ignore':False,'attributes':attrs(b['class_id'])},w,h) for b in parse_labels((BASE/'candidate'/r['label_relpath']).read_text(),3)]
        full['items'].append({'image_id':len(full['items'])+1,'image_file':name,'file_sha256':r['image_sha256'],
            'width':w,'height':h,'rgb_sha256':rgb,'source_id':r['source_group'],'source_video_sha256':None,
            'frame_index':None,'timestamp_seconds':None,'selection_type':'other_supplier_images_not_vest_visual_review',
            'selection_reasons':['remaining_199_images_all_classes_need_human_review'],'annotation_status':'draft',
            'objects':objects,'person_equipment_relations':None,'confirmed_empty':None,'all_visible_target_objects_reviewed':None,
            'annotator':None,'annotated_at':None,'reviewer':None,'reviewed_at':None,'human_verified':False,
            'notes':'Annotations fournisseur, sans revue sémantique complète des trois classes. Vide ne signifie pas négatif confirmé.'})
    assert len(full['items'])==999
    full['provenance'].update(images=999,vest_images_visually_reviewed=800,other_supplier_images=199)
    tool(full,BASE/'full-annotation-pack','../candidate/images/all/')
    rawpack=json.loads(json.dumps(pack));rawpack['items']=[]
    raw=read(BASE/'recovery-parent-draft/reuse-status.json')
    for i,r in enumerate(raw,1):
        name=r['review_id']+'.jpg';dest=BASE/'recovery-annotation-pack/images'/name
        owned_copy(r['image_path'],dest,r['image_sha256'])
        with Image.open(dest) as im:rgb=hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
        objects=[clean_box({'id':f'S{b["line"]:04d}','class_id':b['class_id'],'bbox':relative_box(b,r['width'],r['height']),
            'ignore':False,'attributes':attrs(b['class_id'])},r['width'],r['height']) for b in parse_labels(Path(r['label_path']).read_text(),3)]
        rawpack['items'].append({'image_id':i,'image_file':name,'file_sha256':r['image_sha256'],'width':r['width'],'height':r['height'],
            'rgb_sha256':rgb,'source_id':'historical_collection_raw_v1','source_video_sha256':None,'frame_index':None,'timestamp_seconds':None,
            'selection_type':'recovered_raw_image_requires_full_reannotation','selection_reasons':['sparse_supplier_labels_not_complete_ground_truth'],
            'annotation_status':'draft','objects':objects,'person_equipment_relations':None,'confirmed_empty':None,
            'all_visible_target_objects_reviewed':None,'annotator':None,'annotated_at':None,'reviewer':None,'reviewed_at':None,
            'notes':'Source originale '+r['filename']+' ; labels V1 incomplets : ajouter toutes les personnes et tous les gilets visibles, vérifier tous les casques. Aucun négatif confirmé.'})
    rawpack['provenance']={'source':'raw Roboflow V1 mirror, NOT V30','images':398,'human_signatures_created':0,'all_images_reannotation_required':True}
    tool(rawpack,BASE/'recovery-annotation-pack','images/')
    legacy=read(BASE/'legacy-recovery/register.json')
    legacy_rows=[{'id':r['review_id'],'filename':r['filename'],'image':'../'+r['portable_image'],'status':'récupération en attente',
        'note':r['additional_review_flags'] or r['recovery_action'],
        'provenance':f"Licence déclarée CC BY 4.0, source v27. Hints parents : {r['historical_parent_hints']}, étayés par points visuels : {r['feature_supported_parent_links']}. Jamais validé humainement."} for r in legacy]
    gallery(BASE/'review/legacy-gallery.html','Récupération des 2 799 images historiques',legacy_rows,'legacy',
        '<p><a href="../legacy-recovery/register.csv">Registre de récupération</a> · <a href="../recovery-annotation-pack/annotation.html">Réannoter les 398 images brutes récupérées</a></p>')
    reserve=read(BASE/'independent-reserve/intake.json')
    reserve_rows=[{'id':r['id'],'filename':r['file'],'image':'../'+r['image_relpath'],'status':r['role'],
        'note':'Annotations manquantes ; indépendance non certifiée. '+r.get('reuse_note','Conserver crédit, licence et droits de l’image.'),
        'provenance':r['creator']+' · '+r['license']+' · '+r['description_page']} for r in reserve]
    gallery(BASE/'review/reserve-gallery.html','Photos réelles à annoter — réserve non scellée',reserve_rows,'reserve')
    os.environ['MPLCONFIGDIR']=str(BASE/'.matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    s=read(BASE/'quality-summary.json');plots=BASE/'plots';plots.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'figure.dpi':140})
    fig,ax=plt.subplots(figsize=(10,4));splits=['train','val','development_reserve','hold'];x=list(range(len(splits)));bottom=[0]*len(x)
    for cls,col in zip(NAMES.values(),['#cf931d','#1298b0','#c6589f']):
        v=[s['partition_draft_boxes'].get(k,{}).get(cls,0) for k in splits]
        ax.bar(x,v,bottom=bottom,label=cls,color=col);bottom=[a+b for a,b in zip(bottom,v)]
    ax.set_xticks(x,splits);ax.set_ylabel('Boîtes en brouillon');ax.set_title('Répartition après propositions de correction — aucune vérité terrain validée');ax.legend();fig.tight_layout();fig.savefig(plots/'classes-by-partition.png');plt.close(fig)
    cats=['Gilet proposé conservé','Hors classe proposé','Ambigu / limites à revoir'];v=[s['vest_decisions']['keep_vest_draft'],s['proposed_vest_row_removals'],s['ambiguous_vest_regions']]
    fig,ax=plt.subplots(figsize=(9,3));ax.barh(cats,v,color=['#237b56','#b44b38','#b18c24']);ax.invert_yaxis();ax.set_xlabel('Régions fournisseur, décisions IA');ax.set_title('1 810 régions Vest examinées ; corrections à valider humainement');
    for i,n in enumerate(v):ax.text(n+8,i,str(n),va='center')
    ax.set_xlim(0,max(v)*1.12);fig.tight_layout();fig.savefig(plots/'vest-semantic-review.png');plt.close(fig)
    (BASE/'index.html').write_text('<!doctype html><html lang="fr"><meta charset="utf-8"><title>SafeVision V4 — qualité</title><style>'+STYLE+'</style><main><h1>SafeVision V4 — préparation qualité du 14 décembre 2026</h1><p class="warn">Entraînement non autorisé par ce paquet : annotations et provenance encore à vérifier. Aucun entraînement exécuté.</p><ul><li><a href="QUALITY_REPORT_FR.md">Rapport détaillé</a></li><li><a href="review/vest-gallery.html">800 images et corrections Vest</a></li><li><a href="full-annotation-pack/annotation.html">Outil de revue des 999 images, toutes classes</a></li><li><a href="review/legacy-gallery.html">2 799 images historiques conservées</a></li><li><a href="recovery-annotation-pack/annotation.html">398 bruts V1 : réannotation obligatoire</a></li><li><a href="review/reserve-gallery.html">Photos réelles, réserve en attente</a></li><li><a href="legacy-raw-parent/V30_MANUAL_DOWNLOAD_FR.md">Téléchargement manuel de la V30</a></li></ul><img width="900" src="plots/vest-semantic-review.png" alt="Résultats de la revue IA"><img width="1000" src="plots/classes-by-partition.png" alt="Boîtes en brouillon"></main></html>',encoding='utf-8')
    print('Galleries, editable packs (800 / 999 / 398), and plots created. Human reviews created: 0.')


if __name__=='__main__':main()
