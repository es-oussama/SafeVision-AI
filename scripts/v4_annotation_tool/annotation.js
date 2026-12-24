/* Offline human annotation. No network, prediction, storage or server API. */
(function (global) {
  'use strict';
  const VERSION = 'safevision_blind_annotation_tool_v1';
  const CLASSES = {'0': 'Hardhat', '1': 'Person', '2': 'Safety Vest'};
  const COLORS = ['#f5bd42', '#35c6db', '#e581c9'];
  const STATUSES = ['unannotated', 'draft', 'submitted', 'verified'];
  const IDENTITY = ['image_id', 'image_file', 'file_sha256', 'width', 'height', 'rgb_sha256',
    'source_id', 'source_video_sha256', 'frame_index', 'timestamp_seconds', 'selection_type', 'selection_reasons'];
  const clone = value => JSON.parse(JSON.stringify(value));
  const fail = message => { throw new Error(message); };
  const text = value => typeof value === 'string' ? value.trim() : '';
  const foldName = value => text(value).replace(/\s+/gu,' ').normalize('NFKC').toLowerCase().replace(/ß/g, 'ss').replace(/ς/g, 'σ');
  function validDate(value) {
    if (typeof value !== 'string') return false;
    const parts = /^(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)(?:\.\d+)?(Z|[+-](\d\d):(\d\d))$/.exec(value);
    if (!parts) return false;
    const [,year,month,day,hour,minute,second,,offsetHour='0',offsetMinute='0'] = parts.map((part,index) => index && index !== 7 && part !== undefined ? Number(part) : part);
    return year >= 1 && month >= 1 && month <= 12 && day >= 1 && day <= new Date(Date.UTC(year,month,0)).getUTCDate()
      && hour < 24 && minute < 60 && second < 60 && offsetHour < 24 && offsetMinute < 60 && Number.isFinite(Date.parse(value));
  }
  const round = value => Math.round(value * 1000) / 1000;
  const clamp = (value, maximum) => Math.max(0, Math.min(maximum, value));

  function pointFromClient(x, y, inverse, width, height) {
    if (![x, y, width, height, ...['a','b','c','d','e','f'].map(key => inverse[key])].every(Number.isFinite)) fail('Transformation de coordonnées invalide.');
    return {x: round(clamp(inverse.a*x + inverse.c*y + inverse.e, width)),
      y: round(clamp(inverse.b*x + inverse.d*y + inverse.f, height))};
  }
  function bboxFromPoints(first, second) {
    return [Math.min(first.x, second.x), Math.min(first.y, second.y), Math.max(first.x, second.x), Math.max(first.y, second.y)].map(round);
  }
  function movedBox(box, dx, dy, width, height) {
    dx = Math.max(-box[0], Math.min(width-box[2], dx));
    dy = Math.max(-box[1], Math.min(height-box[3], dy));
    return [box[0]+dx, box[1]+dy, box[2]+dx, box[3]+dy].map(round);
  }
  function resizedBox(box, corner, point) {
    const opposite = {nw:{x:box[2],y:box[3]}, ne:{x:box[0],y:box[3]},
      sw:{x:box[2],y:box[1]}, se:{x:box[0],y:box[1]}}[corner];
    if (!opposite) fail('Coin inconnu.');
    return bboxFromPoints(opposite, point);
  }
  function validateBox(box, item) {
    if (!Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite)
      || !(0 <= box[0] && box[0] < box[2] && box[2] <= item.width)
      || !(0 <= box[1] && box[1] < box[3] && box[3] <= item.height)) fail('Boîte invalide : x1<x2, y1<y2 et limites de l’original requises.');
  }
  function validateItem(item) {
    if (!STATUSES.includes(item.annotation_status)) fail('Statut d’annotation inconnu.');
    if (item.notes !== undefined && typeof item.notes !== 'string') fail('Les notes doivent être du texte.');
    if (item.annotation_status === 'unannotated') {
      if (item.objects !== null || item.confirmed_empty !== null || item.all_visible_target_objects_reviewed !== null
        || item.person_equipment_relations !== null || ['annotator','annotated_at','reviewer','reviewed_at'].some(key => item[key] !== null)) fail('Une image non annotée conserve objets, relations et signatures à null.');
      return;
    }
    if (!Array.isArray(item.objects)) fail('Une annotation commencée doit contenir une liste d’objets, éventuellement vide.');
    const signed = ['submitted','verified'].includes(item.annotation_status);
    const objects = new Map(), boxes = new Set();
    for (const object of item.objects) {
      if (!text(object.id) || objects.has(object.id)) fail('Chaque objet doit avoir un identifiant texte unique.');
      if (!Number.isInteger(object.class_id) || ![0,1,2].includes(object.class_id)) fail('Classes autorisées : 0, 1, 2.');
      if (typeof object.ignore !== 'boolean') fail('Le champ ignore doit être un booléen explicite.');
      validateBox(object.bbox, item);
      const attributes = object.attributes === undefined ? {} : object.attributes;
      if (attributes === null || typeof attributes !== 'object' || Array.isArray(attributes)) fail('Attributs invalides.');
      for (const [key, choices] of Object.entries({helmet_color:['dark','light','other','unknown'],
        orientation:['front','back','side','unknown'], occlusion:['none','partial','heavy','unknown']})) {
        if (attributes[key] !== undefined && !choices.includes(attributes[key])) fail(`Attribut ${key} inconnu.`);
      }
      if (object.class_id !== 0 && attributes.helmet_color !== undefined && attributes.helmet_color !== 'unknown') fail('La couleur du casque décrit uniquement Hardhat.');
      if (object.class_id !== 1 && attributes.orientation !== undefined && attributes.orientation !== 'unknown') fail('L’orientation décrit uniquement Person.');
      if (attributes.truncated !== undefined && typeof attributes.truncated !== 'boolean') fail('Truncated doit être vrai ou faux ; omettre la clé si inconnu.');
      if (attributes.notes !== undefined && typeof attributes.notes !== 'string') fail('La note de l’objet doit être du texte.');
      if (signed && object.ignore && !text(attributes.notes) && !text(item.notes)) fail('Toute zone ignorée exige une justification écrite.');
      const fingerprint = `${object.class_id}:${object.bbox.join(',')}`;
      if (signed && boxes.has(fingerprint)) fail('Deux boîtes strictement identiques de la même classe sont interdites.');
      boxes.add(fingerprint); objects.set(object.id, object);
    }
    if (item.person_equipment_relations !== null) {
      if (!Array.isArray(item.person_equipment_relations)) fail('Relations : null ou liste requise.');
      const assigned = new Set();
      for (const relation of item.person_equipment_relations) {
        if (objects.get(relation.person_id)?.class_id !== 1 || ![0,2].includes(objects.get(relation.equipment_id)?.class_id)
          || assigned.has(relation.equipment_id)) fail('Relation invalide : personne → EPI existants, un seul propriétaire par EPI.');
        assigned.add(relation.equipment_id);
      }
    }
    if (signed) {
      if (item.all_visible_target_objects_reviewed !== true || typeof item.confirmed_empty !== 'boolean'
        || item.confirmed_empty !== (item.objects.length === 0)) fail('Confirmez la revue complète et le caractère vide ou non de l’image.');
      if (!text(item.annotator) || !validDate(item.annotated_at)) fail('Une soumission exige un annotateur et une date ISO avec fuseau.');
      if (item.annotation_status === 'verified') {
        if (!text(item.reviewer) || foldName(item.reviewer) === foldName(item.annotator)
          || !validDate(item.reviewed_at) || Date.parse(item.reviewed_at) < Date.parse(item.annotated_at)) fail('Second relecteur distinct et date de revue postérieure requis.');
      } else if (item.reviewer !== null || item.reviewed_at !== null) fail('Une soumission non vérifiée ne possède pas de signature de second relecteur.');
    }
  }
  function validateDocument(document, template, requireVerified = false) {
    if (!document || document.format !== 'safevision_human_ground_truth_v1' || document.schema_version !== 1
      || JSON.stringify(document.classes) !== JSON.stringify(CLASSES) || !Array.isArray(document.items)
      || document.items.length !== template.items.length) fail('Format, classes ou nombre d’images incompatibles avec ce pack.');
    const expected = new Map(template.items.map(item => [String(item.image_id), item]));
    const seen = new Set();
    for (const item of document.items) {
      const reference = expected.get(String(item.image_id));
      if (!reference || seen.has(String(item.image_id))) fail('Image inconnue ou dupliquée.');
      for (const field of IDENTITY) if (JSON.stringify(item[field]) !== JSON.stringify(reference[field])) fail(`Provenance modifiée pour ${item.image_file} : ${field}.`);
      validateItem(item);
      if (requireVerified && item.annotation_status !== 'verified') fail('Les 30 images doivent être vérifiées avant les métriques.');
      seen.add(String(item.image_id));
    }
    if ((requireVerified || document.items.some(item => ['submitted','verified'].includes(item.annotation_status)))
      && !text(document.annotation_policy)) fail('Déclarez la convention commune d’annotation avant la soumission.');
    return true;
  }
  function draftItem(item) {
    if (item.objects === null) item.objects = [];
    item.annotation_status = 'draft';
    for (const field of ['confirmed_empty','all_visible_target_objects_reviewed','annotator','annotated_at','reviewer','reviewed_at']) item[field] = null;
    return item;
  }
  function orderedDocument(document, template) {
    validateDocument(document,template);
    const indexed = new Map(document.items.map(item => [String(item.image_id),item]));
    return {...document, items:template.items.map(item => indexed.get(String(item.image_id)))};
  }
  function submitItem(document, item, annotator, reviewed, confirmedEmpty, now = new Date().toISOString()) {
    if (!text(document.annotation_policy)) fail('Enregistrez d’abord la convention commune des classes.');
    if (!Array.isArray(item.objects)) fail('Commencez explicitement l’annotation de cette image.');
    if (!text(annotator) || reviewed !== true || (item.objects.length === 0 && confirmedEmpty !== true)) fail('Nom, revue complète et confirmation explicite si l’image est vide requis.');
    const proposed = {...clone(item), annotation_status:'submitted', annotator:text(annotator), annotated_at:now,
      all_visible_target_objects_reviewed:true, confirmed_empty:item.objects.length === 0, reviewer:null, reviewed_at:null};
    validateItem(proposed); Object.assign(item, proposed); return item;
  }
  function verifyItem(document, item, reviewer, confirmed, now = new Date().toISOString()) {
    if (!text(document.annotation_policy) || !['submitted','verified'].includes(item.annotation_status) || confirmed !== true) fail('Une soumission signée et une seconde revue humaine explicite sont requises.');
    const proposed = {...clone(item), annotation_status:'verified', reviewer:text(reviewer), reviewed_at:now};
    validateItem(proposed); Object.assign(item, proposed); return item;
  }
  function setPolicy(document, value) {
    value = text(value);
    if (!value) fail('La convention commune ne peut pas être vide.');
    if (document.items.some(item => ['submitted','verified'].includes(item.annotation_status)) && value !== text(document.annotation_policy)) fail('Convention verrouillée : repassez toutes les images signées en brouillon avant de la changer.');
    document.annotation_policy = value;
  }
  function newObject(item, classId, bbox) {
    validateBox(bbox, item);
    const identifiers = new Set((item.objects ?? []).map(object => object.id));
    let index = 1; while (identifiers.has(`o${String(index).padStart(3,'0')}`)) index++;
    const attributes = {occlusion:'unknown', notes:''};
    if (classId === 0) attributes.helmet_color = 'unknown';
    if (classId === 1) attributes.orientation = 'unknown';
    return {id:`o${String(index).padStart(3,'0')}`, class_id:classId, bbox:clone(bbox), ignore:false, attributes};
  }
  function removeObject(item, id) {
    draftItem(item); item.objects = item.objects.filter(object => object.id !== id);
    if (Array.isArray(item.person_equipment_relations)) item.person_equipment_relations = item.person_equipment_relations.filter(relation => relation.person_id !== id && relation.equipment_id !== id);
  }
  const API = {VERSION, CLASSES, IDENTITY, clone, pointFromClient, bboxFromPoints, movedBox, resizedBox,
    validateBox, validateItem, validateDocument, orderedDocument, draftItem, submitItem, verifyItem, setPolicy, newObject, removeObject};
  if (typeof module !== 'undefined' && module.exports) module.exports = API;
  global.SafeVisionAnnotation = API;

  function startUI() {
    const $ = id => document.getElementById(id);
    const template = JSON.parse($('annotationTemplate').textContent);
    let dataset = clone(template), currentIndex = 0, selectedId = null, dirty = false, drag = null, loaded = false;
    const undo = [], svg = $('canvas'), layer = $('boxesLayer'), NS = 'http://www.w3.org/2000/svg';
    const current = () => dataset.items[currentIndex];
    const selected = () => (current().objects ?? []).find(object => object.id === selectedId);
    const attributes = () => (selected().attributes ??= {});
    const notify = (value = '', error = false) => { $('message').textContent = value; $('message').className = error ? 'error' : 'success'; };
    const safely = callback => { try { callback(); } catch (error) { notify(error.message, true); } };
    function checkpoint() { undo.push({index:currentIndex, item:clone(current())}); if (undo.length > 50) undo.shift(); }
    function markDirty() { dirty = true; $('saveState').textContent = 'Modifications en mémoire seulement — exportez le JSON pour les conserver.'; }
    function edit(callback, fullRender = true) {
      checkpoint(); draftItem(current()); callback(current()); markDirty();
      $('allReviewed').checked = $('confirmedEmpty').checked = $('reviewConfirmed').checked = false;
      if (fullRender) render(); else { renderStatus(); renderBoxes(); renderObjectList(); }
    }
    function node(name, attributes = {}) {
      const element = document.createElementNS(NS, name);
      for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
      return element;
    }
    function renderStatus() {
      const item = current();
      const labels = {unannotated:'Non annotée · inconnue', draft:'Brouillon', submitted:'Soumise · à relire', verified:'Vérifiée par deux humains'};
      $('imageStatus').textContent = labels[item.annotation_status]; $('imageStatus').className = `status ${item.annotation_status}`;
      $('progress').textContent = `${currentIndex+1}/${dataset.items.length} · ${dataset.items.filter(value => value.annotation_status === 'verified').length} vérifiées`;
      $('signatures').textContent = `Annotateur : ${item.annotator ?? 'non signé'} ${item.annotated_at ?? ''} · Second relecteur : ${item.reviewer ?? 'non signé'} ${item.reviewed_at ?? ''}`;
      const locked = dataset.items.some(value => ['submitted','verified'].includes(value.annotation_status));
      $('annotationPolicy').readOnly = locked; $('applyPolicy').disabled = locked;
      $('policyState').textContent = locked ? 'Convention verrouillée par les soumissions.' : (text(dataset.annotation_policy) ? 'Convention enregistrée en mémoire ; exporter le JSON.' : 'Aucune convention humaine déclarée.');
      $('undoButton').disabled = undo.length === 0;
      $('confirmedEmpty').disabled = (item.objects ?? []).length > 0;
      $('beginButton').disabled = item.objects !== null;
      $('reopenButton').disabled = !['submitted','verified'].includes(item.annotation_status);
      $('submitButton').disabled = item.annotation_status === 'verified';
      $('verifyButton').disabled = !['submitted','verified'].includes(item.annotation_status);
    }
    function renderBoxes() {
      layer.replaceChildren(); const item = current();
      const ordered = [...(item.objects ?? [])].sort((a,b) => Number(a.id === selectedId)-Number(b.id === selectedId));
      const labelSize = Math.max(12, Math.min(item.width,item.height)/50);
      for (const object of ordered) {
        const [x1,y1,x2,y2] = drag?.id === object.id ? drag.preview : object.bbox;
        const group = node('g', {'data-objectid':object.id});
        const rectangle = node('rect', {x:x1,y:y1,width:x2-x1,height:y2-y1,stroke:COLORS[object.class_id],fill:COLORS[object.class_id],class:'box'});
        if (object.ignore) rectangle.setAttribute('stroke-dasharray','6 4');
        group.appendChild(rectangle);
        const label = node('text', {x:x1+3,y:Math.max(labelSize,y1-4),'font-size':labelSize});
        label.textContent = `${object.id} · ${CLASSES[object.class_id]}${object.ignore ? ' · ignore' : ''}`; group.appendChild(label);
        if (object.id === selectedId && $('interactionMode').value === 'select') {
          const matrix = svg.getScreenCTM(), handle = 9 / (matrix ? Math.hypot(matrix.a,matrix.b) : 1);
          for (const [corner,x,y] of [['nw',x1,y1],['ne',x2,y1],['sw',x1,y2],['se',x2,y2]]) group.appendChild(node('rect', {x:x-handle/2,y:y-handle/2,width:handle,height:handle,class:'handle','data-corner':corner}));
        }
        layer.appendChild(group);
      }
    }
    function renderObjectList() {
      const item = current(); $('objectList').replaceChildren();
      for (const object of item.objects ?? []) {
        const button = document.createElement('button'); button.textContent = `${object.id} · ${CLASSES[object.class_id]}${object.ignore ? ' · ignoré' : ''}`;
        button.className = object.id === selectedId ? 'selected' : '';
        button.addEventListener('click', () => { selectedId = object.id; $('interactionMode').value = 'select'; renderBoxes(); renderObjectList(); renderInspector(); });
        $('objectList').appendChild(button);
      }
      $('emptyObjects').textContent = item.objects === null ? 'Inconnue : annotation non commencée (objects=null).' : item.objects.length ? '' : 'Brouillon sans boîte ; aucun négatif n’est automatiquement confirmé.';
      $('objectCount').textContent = item.objects === null ? 'Objets : inconnus (null).' : `${item.objects.length} boîtes humaines · ${item.objects.filter(object => object.ignore).length} zones ignorées.`;
    }
    function renderInspector() {
      const object = selected(); $('objectEditor').disabled = !object;
      $('selectedTitle').textContent = object ? `${object.id} · boîte en pixels originaux` : 'Sélectionnez un objet';
      if (!object) return;
      $('objectClass').value = object.class_id;
      ['x1','y1','x2','y2'].forEach((id,index) => { $(id).value = object.bbox[index]; });
      $('occlusion').value = object.attributes?.occlusion ?? 'unknown';
      $('helmetColor').value = object.attributes?.helmet_color ?? 'unknown';
      $('orientation').value = object.attributes?.orientation ?? 'unknown';
      $('truncated').value = typeof object.attributes?.truncated === 'boolean' ? String(object.attributes.truncated) : 'unknown';
      $('ignore').checked = object.ignore; $('objectNotes').value = object.attributes?.notes ?? '';
      $('helmetColorLabel').hidden = object.class_id !== 0; $('orientationLabel').hidden = object.class_id !== 1;
    }
    function renderRelations() {
      const item = current(), relations = item.person_equipment_relations;
      $('relationsReviewed').checked = Array.isArray(relations); $('relationsEditor').hidden = !Array.isArray(relations);
      for (const [id, predicate] of [['relationPerson',object => object.class_id === 1],['relationEquipment',object => [0,2].includes(object.class_id)]]) {
        $(id).replaceChildren();
        for (const object of (item.objects ?? []).filter(predicate)) { const option = document.createElement('option'); option.value = object.id; option.textContent = `${object.id} · ${CLASSES[object.class_id]}`; $(id).appendChild(option); }
      }
      $('relationList').replaceChildren();
      for (const [index,relation] of (relations ?? []).entries()) {
        const row = document.createElement('p'); row.textContent = `${relation.person_id} → ${relation.equipment_id}`;
        const button = document.createElement('button'); button.textContent = 'Supprimer';
        button.addEventListener('click', () => edit(item => item.person_equipment_relations.splice(index,1)));
        row.appendChild(button); $('relationList').appendChild(row);
      }
    }
    function render() { renderStatus(); renderBoxes(); renderObjectList(); renderInspector(); renderRelations(); }
    function chooseImage(index) {
      currentIndex = index; selectedId = null; drag = null; loaded = false; $('previewBox').setAttribute('hidden','');
      const item = current(); $('imageSelect').value = String(index); $('imageTitle').textContent = item.image_file;
      const metadata = [`${item.width} × ${item.height} pixels originaux`, item.source_id];
      if (Number.isInteger(item.frame_index)) metadata.push(`frame ${item.frame_index}`);
      if (Number.isFinite(item.timestamp_seconds)) metadata.push(`${item.timestamp_seconds.toFixed(3)} s`);
      $('imageMetadata').textContent = metadata.join(' · ');
      svg.setAttribute('viewBox',`0 0 ${item.width} ${item.height}`); svg.setAttribute('width',item.width); svg.setAttribute('height',item.height);
      $('originalImage').setAttribute('width',item.width); $('originalImage').setAttribute('height',item.height);
      $('originalImage').setAttribute('href',`images/${encodeURIComponent(item.image_file)}`);
      $('imageNotes').value = item.notes ?? ''; $('annotationPolicy').value = dataset.annotation_policy ?? '';
      $('allReviewed').checked = $('confirmedEmpty').checked = $('reviewConfirmed').checked = false;
      if (item.annotator) $('annotatorName').value = item.annotator;
      if (item.reviewer) $('reviewerName').value = item.reviewer;
      $('previousImage').disabled = index === 0; $('nextImage').disabled = index === dataset.items.length-1;
      render();
    }
    function point(event) {
      const matrix = svg.getScreenCTM(); if (!matrix) fail('Image non prête pour le dessin.');
      return pointFromClient(event.clientX,event.clientY,matrix.inverse(),current().width,current().height);
    }
    svg.addEventListener('pointerdown', event => safely(() => {
      if (event.button !== 0 || !loaded) return;
      const start = point(event), target = event.target.closest('[data-objectid]');
      if ($('interactionMode').value === 'draw') drag = {type:'draw',start,preview:[start.x,start.y,start.x,start.y]};
      else if (target) {
        selectedId = target.getAttribute('data-objectid'); const object = selected();
        drag = {type:event.target.hasAttribute('data-corner') ? 'resize' : 'move',id:object.id,
          corner:event.target.getAttribute('data-corner'),start,box:clone(object.bbox),preview:clone(object.bbox)};
        renderBoxes(); renderInspector(); renderObjectList();
      } else { selectedId = null; render(); return; }
      svg.setPointerCapture(event.pointerId); event.preventDefault();
    }));
    svg.addEventListener('pointermove', event => safely(() => {
      if (!drag) return; const position = point(event);
      if (drag.type === 'draw') {
        drag.preview = bboxFromPoints(drag.start,position);
        const [x1,y1,x2,y2] = drag.preview; const preview = $('previewBox');
        preview.setAttribute('x',x1); preview.setAttribute('y',y1); preview.setAttribute('width',x2-x1); preview.setAttribute('height',y2-y1); preview.removeAttribute('hidden');
      } else { drag.preview = drag.type === 'move' ? movedBox(drag.box,position.x-drag.start.x,position.y-drag.start.y,current().width,current().height) : resizedBox(drag.box,drag.corner,position); renderBoxes(); }
    }));
    svg.addEventListener('pointerup', event => safely(() => {
      if (!drag) return; const action = drag, position = point(event);
      action.preview = action.type === 'draw' ? bboxFromPoints(action.start,position) : action.type === 'move'
        ? movedBox(action.box,position.x-action.start.x,position.y-action.start.y,current().width,current().height) : resizedBox(action.box,action.corner,position);
      drag = null; $('previewBox').setAttribute('hidden','');
      if (svg.hasPointerCapture(event.pointerId)) svg.releasePointerCapture(event.pointerId);
      if (action.preview[2]-action.preview[0] < 1 || action.preview[3]-action.preview[1] < 1) { render(); return; }
      if (action.type === 'draw') edit(item => { const object = newObject(item,Number($('drawClass').value),action.preview); item.objects.push(object); selectedId = object.id; });
      else if (JSON.stringify(action.box) !== JSON.stringify(action.preview)) edit(() => { selected().bbox = action.preview; });
      else render();
    }));
    svg.addEventListener('pointercancel', () => { drag = null; $('previewBox').setAttribute('hidden',''); render(); });
    $('originalImage').addEventListener('load', () => { loaded = true; });
    $('originalImage').addEventListener('error', () => notify('Original introuvable : conservez le dossier images à côté de annotation.html.',true));
    $('interactionMode').addEventListener('change', renderBoxes);
    $('zoom').addEventListener('change', () => { svg.style.width = `${Number($('zoom').value)*100}%`; renderBoxes(); });
    $('imageSelect').addEventListener('change', () => chooseImage(Number($('imageSelect').value)));
    $('previousImage').addEventListener('click', () => chooseImage(currentIndex-1));
    $('nextImage').addEventListener('click', () => chooseImage(currentIndex+1));
    $('beginButton').addEventListener('click', () => edit(() => {}));
    $('reopenButton').addEventListener('click', () => edit(() => {}));
    $('imageNotes').addEventListener('input', () => edit(item => { item.notes = $('imageNotes').value; },false));
    $('undoButton').addEventListener('click', () => {
      const previous = undo.pop(); if (!previous) return;
      dataset.items[previous.index] = previous.item; markDirty(); chooseImage(previous.index);
    });
    $('applyCoordinates').addEventListener('click', () => safely(() => {
      const bbox = ['x1','y1','x2','y2'].map(id => Number($(id).value));
      validateBox(bbox,current()); edit(() => { selected().bbox = bbox; });
    }));
    $('objectClass').addEventListener('change', () => safely(() => edit(item => {
      const object = selected(); object.class_id = Number($('objectClass').value);
      const tags = attributes(); delete tags.helmet_color; delete tags.orientation;
      if (object.class_id === 0) tags.helmet_color = 'unknown';
      if (object.class_id === 1) tags.orientation = 'unknown';
      if (Array.isArray(item.person_equipment_relations)) item.person_equipment_relations = item.person_equipment_relations.filter(relation => relation.person_id !== object.id && relation.equipment_id !== object.id);
    })));
    for (const [id,key] of [['occlusion','occlusion'],['helmetColor','helmet_color'],['orientation','orientation']]) $(id).addEventListener('change', () => safely(() => edit(() => { attributes()[key] = $(id).value; })));
    $('truncated').addEventListener('change', () => safely(() => edit(() => {
      if ($('truncated').value === 'unknown') delete attributes().truncated;
      else attributes().truncated = $('truncated').value === 'true';
    })));
    $('ignore').addEventListener('change', () => safely(() => edit(() => { selected().ignore = $('ignore').checked; })));
    $('objectNotes').addEventListener('input', () => edit(() => { attributes().notes = $('objectNotes').value; },false));
    function deleteSelected() { if (selected()) edit(item => { removeObject(item,selectedId); selectedId = null; }); }
    $('deleteObject').addEventListener('click', deleteSelected);
    document.addEventListener('keydown', event => {
      if (['INPUT','TEXTAREA','SELECT'].includes(event.target.tagName)) return;
      if (event.key === 'Delete') { event.preventDefault(); deleteSelected(); }
    });
    $('relationsReviewed').addEventListener('change', () => edit(item => { item.person_equipment_relations = $('relationsReviewed').checked ? [] : null; }));
    $('addRelation').addEventListener('click', () => safely(() => {
      const person_id = $('relationPerson').value, equipment_id = $('relationEquipment').value;
      if (!person_id || !equipment_id || current().person_equipment_relations.some(relation => relation.equipment_id === equipment_id)) fail('Sélectionnez une personne et un EPI sans propriétaire existant.');
      edit(item => item.person_equipment_relations.push({person_id,equipment_id}));
    }));
    $('applyPolicy').addEventListener('click', () => safely(() => {
      setPolicy(dataset,$('annotationPolicy').value); undo.length = 0; markDirty(); renderStatus(); notify('Convention humaine enregistrée en mémoire.');
    }));
    $('submitButton').addEventListener('click', () => safely(() => {
      const proposed = clone(current()); submitItem(dataset,proposed,$('annotatorName').value,$('allReviewed').checked,$('confirmedEmpty').checked);
      checkpoint(); dataset.items[currentIndex] = proposed; markDirty(); render(); notify('Image soumise. Un second humain distinct doit maintenant relire l’original et toutes les annotations.');
    }));
    $('verifyButton').addEventListener('click', () => safely(() => {
      const proposed = clone(current()); verifyItem(dataset,proposed,$('reviewerName').value,$('reviewConfirmed').checked);
      checkpoint(); dataset.items[currentIndex] = proposed; markDirty(); render(); $('reviewConfirmed').checked = false; notify('Seconde revue attestée pour cette image. Exportez le JSON pour conserver ce travail.');
    }));
    $('importFile').addEventListener('change', async () => {
      const file = $('importFile').files[0]; if (!file) return;
      try {
        const imported = orderedDocument(JSON.parse(await file.text()),template);
        if (dirty && !global.confirm('Remplacer les modifications en mémoire par ce fichier ? Exportez d’abord le travail actuel pour le conserver.')) return;
        dataset = imported; undo.length = 0; dirty = false; $('saveState').textContent = `Travail importé : ${file.name}. Toute nouvelle modification nécessitera un nouvel export.`;
        chooseImage(currentIndex); notify('JSON importé ; identités, provenance, boîtes et signatures contrôlées. Aucun pixel ou objet n’a été prérempli.');
      } catch (error) { notify(`Import refusé : ${error.message}`,true); }
      finally { $('importFile').value = ''; }
    });
    $('exportButton').addEventListener('click', () => safely(() => {
      validateDocument(dataset,template);
      const exported = clone(dataset), states = exported.items.map(item => item.annotation_status);
      exported.annotation_status = states.every(status => status === 'verified') ? 'verified' : states.every(status => ['submitted','verified'].includes(status)) ? 'submitted' : states.some(status => status !== 'unannotated') ? 'draft' : 'unannotated';
      exported.exported_at = new Date().toISOString(); exported.annotation_tool = VERSION;
      const blob = new Blob([JSON.stringify(exported,null,2)+'\n'],{type:'application/json'});
      const objectURL = URL.createObjectURL(blob), anchor = document.createElement('a');
      anchor.href = objectURL; anchor.download = `safevision-v4-human-${exported.exported_at.replace(/[:.]/g,'-')}.json`;
      document.body.appendChild(anchor); anchor.click(); anchor.remove(); setTimeout(() => URL.revokeObjectURL(objectURL),60000);
      dirty = true; $('saveState').textContent = 'Export demandé seulement. Vérifiez le fichier JSON réellement écrit, choisissez un disque avec de la place (D: sur ce poste). L’avertissement de fermeture reste actif ; aucune sauvegarde serveur.';
      notify('Le téléchargement JSON contient aussi les images non annotées avec objects=null. Un brouillon exporté reste impropre aux métriques officielles.');
    }));
    global.addEventListener('beforeunload', event => { if (dirty) { event.preventDefault(); event.returnValue = ''; } });
    global.addEventListener('resize', renderBoxes);
    for (const [index,item] of dataset.items.entries()) { const option = document.createElement('option'); option.value = String(index); option.textContent = `${String(index+1).padStart(2,'0')} · ${item.image_file}`; $('imageSelect').appendChild(option); }
    chooseImage(0);
  }
  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded',startUI);
    else startUI();
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
