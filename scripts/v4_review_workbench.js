/* Local review queue around the unchanged strict annotation contract.
 * No network, no machine prediction, no implicit approval or signature. */
(function (global) {
  'use strict';
  const $ = id => document.getElementById(id);
  const clone = value => JSON.parse(JSON.stringify(value));
  function start() {
    const W=global.SafeVisionWorkbench, API=global.SafeVisionAnnotation;
    if (!W) throw new Error('Annotation editor did not initialize.');
    const mapping=JSON.parse($('reviewIndex').textContent), meta=new Map(mapping.map(m=>[m.unified_id,m]));
    let page=0, filtered=[], dirty=false;
    const chosen=new Set(), pageSize=8, NS='http://www.w3.org/2000/svg';
    const mark=()=>{dirty=true;W.markDirty();};
    const safe=fn=>{try{fn();}catch(e){W.notify(e.message,true);}};
    function svgNode(type, attrs={}) {
      const n=document.createElementNS(NS,type);
      for(const [k,v] of Object.entries(attrs)) n.setAttribute(k,String(v));
      return n;
    }
    function small(item) {
      return (item.objects||[]).some(o=>Math.min(o.bbox[2]-o.bbox[0],o.bbox[3]-o.bbox[1])*640/Math.max(item.width,item.height)<16);
    }
    function matches(item) {
      const m=meta.get(item.image_id), role=$('roleFilter').value, issue=$('issueFilter').value;
      if(role!=='all' && m.role!==role)return false;
      const q=$('queueSearch').value.toLocaleLowerCase('fr').trim();
      if(q && ![m.review_id,item.image_file,m.issues,item.source_id].join(' ').toLocaleLowerCase('fr').includes(q))return false;
      const objects=item.objects||[];
      return issue==='all'||(issue==='ignore'&&objects.some(o=>o.ignore))||(issue==='empty'&&!objects.length)
        ||(issue==='dark'&&objects.some(o=>o.class_id===0&&o.attributes?.helmet_color==='dark'))
        ||(issue==='tiny'&&small(item))||(issue==='draft'&&['draft','unannotated'].includes(item.annotation_status))
        ||(issue==='submitted'&&item.annotation_status==='submitted');
    }
    function updateDetail() {
      const item=W.dataset.items[W.index],m=meta.get(item.image_id);
      $('queueDetail').textContent=`Image ouverte : ${m.review_id} · ${m.role} · ${m.split}\n${m.issues||'Aucun motif supplémentaire enregistré.'}`;
      const d=W.dataset.items;
      $('queueSummary').textContent=`${d.filter(i=>meta.get(i.image_id).role==='candidate').length} candidats, ${d.filter(i=>meta.get(i.image_id).role==='held').length} V30 en attente, ${d.filter(i=>meta.get(i.image_id).role==='test').length} images de test réservées. ${d.filter(i=>i.annotation_status==='verified').length} vérifiées par deux humains. Les brouillons ne permettent pas l'entraînement.`;
    }
    function renderGallery() {
      filtered=W.dataset.items.map((item,index)=>({item,index})).filter(({item})=>matches(item));
      page=Math.min(page,Math.max(0,Math.ceil(filtered.length/pageSize)-1));
      $('queueGallery').replaceChildren();
      for(const {item,index} of filtered.slice(page*pageSize,(page+1)*pageSize)) {
        const m=meta.get(item.image_id), card=document.createElement('article');
        const label=document.createElement('label'),check=document.createElement('input');check.type='checkbox';
        check.checked=chosen.has(item.image_id);check.addEventListener('change',()=>{if(check.checked)chosen.add(item.image_id);else chosen.delete(item.image_id);});
        label.append(check,document.createTextNode(`${m.review_id} · ${m.role} · ${item.annotation_status}`));card.append(label);
        const s=svgNode('svg',{viewBox:`0 0 ${item.width} ${item.height}`,'aria-label':item.image_file});
        s.append(svgNode('image',{href:`images/${encodeURIComponent(item.image_file)}`,width:item.width,height:item.height}));
        for(const o of item.objects||[]) {
          const [x,y,x2,y2]=o.bbox;
          s.append(svgNode('rect',{x,y,width:x2-x,height:y2-y,fill:'none',stroke:['#f5bd42','#35c6db','#e581c9'][o.class_id],
            'stroke-width':Math.max(item.width,item.height)/250,'stroke-dasharray':o.ignore?'8 5':'none'}));
        }
        card.append(s);
        const p=document.createElement('p');p.textContent=`${(item.objects||[]).length} boîtes · ${(item.objects||[]).filter(o=>o.ignore).length} ambiguës`;card.append(p);
        const b=document.createElement('button');b.textContent='Ouvrir et corriger cet original';b.addEventListener('click',()=>{
          W.chooseImage(index);document.querySelector('.workspace').scrollIntoView({behavior:'smooth',block:'start'});
        });card.append(b);
        $('queueGallery').append(card);
      }
      $('queuePage').textContent=`${filtered.length} images filtrées · page ${filtered.length?page+1:0}/${Math.ceil(filtered.length/pageSize)} · cases de soumission jamais cochées automatiquement`;
      $('queuePrev').disabled=page===0;$('queueNext').disabled=(page+1)*pageSize>=filtered.length;
      updateDetail();
    }
    function batch(second) {
      const items=filtered.slice(page*pageSize,(page+1)*pageSize).filter(({item})=>chosen.has(item.image_id));
      if(!items.length)throw new Error('Cochez explicitement les images de cette page après leur examen.');
      if(!$('batchAttest').checked)throw new Error('Votre attestation personnelle de revue est nécessaire.');
      const name=$('batchName').value.trim();if(!name)throw new Error('Renseignez votre nom réel.');
      const doc=clone(W.dataset), now=new Date().toISOString();
      for(const {index} of items) {
        if(second) API.verifyItem(doc,doc.items[index],name,true,now);
        else {
          if(doc.items[index].annotation_status==='verified')throw new Error('Une image vérifiée doit être rouverte explicitement avant toute nouvelle soumission.');
          API.submitItem(doc,doc.items[index],name,true,doc.items[index].objects.length===0,now);
        }
      }
      API.validateDocument(doc,W.dataset);
      // Commit only after every item passed; a failed batch creates no signatures.
      for(const {index,item} of items){ W.dataset.items[index]=doc.items[index];chosen.delete(item.image_id); }
      $('batchAttest').checked=false;mark();W.render();renderGallery();
      W.notify(`${items.length} attestations enregistrées à votre demande explicite. Exportez le JSON sur D: pour les conserver.`);
    }
    for(const id of ['roleFilter','issueFilter'])$(id).addEventListener('change',()=>{page=0;chosen.clear();$('batchAttest').checked=false;renderGallery();});
    $('queueSearch').addEventListener('input',()=>{page=0;chosen.clear();$('batchAttest').checked=false;renderGallery();});
    $('queuePrev').addEventListener('click',()=>{page--;chosen.clear();$('batchAttest').checked=false;renderGallery();});
    $('queueNext').addEventListener('click',()=>{page++;chosen.clear();$('batchAttest').checked=false;renderGallery();});
    $('batchSubmit').addEventListener('click',()=>safe(()=>batch(false)));
    $('batchVerify').addEventListener('click',()=>safe(()=>batch(true)));
    function showSource() {
      const id=$('sourceGroup').value,e=W.dataset.source_review.groups[id];
      if(!e)return;
      $('sourceEvidence').textContent=`Preuve suggérée (pas une validation) :\n${e.suggested_identity_evidence||''}\n${e.suggested_rights_evidence||''}\nÉtat : ${e.approved?'approuvé explicitement par '+e.reviewer:'NON approuvé'}`;
      $('identityEvidence').value=e.identity_evidence||'';$('rightsEvidence').value=e.rights_evidence||'';
      $('sourceOrigin').value=e.image_origin||'';$('sourceReviewer').value='';$('sourceAttest').checked=false;
    }
    for(const group of Object.keys(W.dataset.source_review.groups)) {
      const op=document.createElement('option');op.value=group;op.textContent=group;$('sourceGroup').append(op);
    }
    $('sourceGroup').addEventListener('change',showSource);
    $('approveSource').addEventListener('click',()=>safe(()=>{
      const name=$('sourceReviewer').value.trim(),identity=$('identityEvidence').value.trim(),rights=$('rightsEvidence').value.trim(),origin=$('sourceOrigin').value;
      if(!name||!identity||!rights||!origin||!$('sourceAttest').checked)throw new Error('Nom, preuves, origine et attestation personnelle sont tous requis.');
      Object.assign(W.dataset.source_review.groups[$('sourceGroup').value],{approved:true,reviewer:name,reviewed_at:new Date().toISOString(),identity_evidence:identity,rights_evidence:rights,image_origin:origin});
      mark();showSource();W.notify('Décision de provenance enregistrée à votre demande. Exportez le JSON.');
    }));
    $('approveReleaseSources').addEventListener('click',()=>safe(()=>{
      const name=$('releaseReviewer').value.trim();
      if(!name||!['diagnosticAttest','independenceAttest','frozenAttest'].every(id=>$(id).checked))throw new Error('Nom et trois vérifications personnelles nécessaires.');
      Object.assign(W.dataset.source_review,{approved_by:name,approved_at:new Date().toISOString(),diagnostic_sources_excluded:true,test_sources_independent_of_known_training:true,test_selection_frozen:true});
      mark();W.notify('Attestations de provenance enregistrées à votre demande. Les annotations et droits restent contrôlés séparément.');
    }));
    global.addEventListener('safevision:render',()=>{renderGallery();});
    // Refresh only after the actual asynchronous import has succeeded.
    global.addEventListener('safevision:import',()=>{chosen.clear();$('batchAttest').checked=false;showSource();renderGallery();});
    global.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue='';}});
    showSource();renderGallery();
    const back=document.createElement('button');back.textContent='Retour à la galerie filtrée';
    back.addEventListener('click',()=>document.querySelector('.review-queue').scrollIntoView({behavior:'smooth',block:'start'}));
    document.querySelector('.image-heading').append(back);
    if(filtered.length)W.chooseImage(filtered[0].index);
  }
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',start);else start();
})(globalThis);
