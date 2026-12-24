const test = require('node:test');
const assert = require('node:assert/strict');
const A = require('../scripts/v4_annotation_tool/annotation.js');
const stamp = '2026-12-13T20:00:00.000Z';
function template() {
  return {schema_version:1, format:'safevision_human_ground_truth_v1', classes:A.CLASSES, annotation_policy:null,
    items:[{image_id:1,image_file:'one.png',file_sha256:'a'.repeat(64),rgb_sha256:'b'.repeat(64),width:640,height:480,
      source_id:'source',source_video_sha256:'c'.repeat(64),frame_index:0,timestamp_seconds:0,selection_type:'sample',selection_reasons:['sample'],
      annotation_status:'unannotated',objects:null,person_equipment_relations:null,confirmed_empty:null,
      all_visible_target_objects_reviewed:null,annotator:null,annotated_at:null,reviewer:null,reviewed_at:null,notes:''}]};
}
function annotated() {
  const doc = template(), item = doc.items[0]; A.setPolicy(doc,'Human policy for vest versus harness.');
  A.draftItem(item); item.objects.push(A.newObject(item,0,[10,20,30,40])); return [doc,item];
}
test('untouched images remain unknown and cannot pass the final gate', () => {
  const doc = template(); assert.equal(A.validateDocument(doc,template()),true);
  assert.equal(doc.items[0].objects,null); assert.throws(()=>A.validateDocument(doc,template(),true));
  assert.throws(()=>A.submitItem(doc,doc.items[0],'Alice',true,true,stamp));
});
test('empty draft is never automatically a confirmed negative', () => {
  const doc=template(), item=doc.items[0]; A.setPolicy(doc,'Human policy.'); A.draftItem(item);
  assert.deepEqual(item.objects,[]); assert.equal(item.confirmed_empty,null);
  assert.throws(()=>A.submitItem(doc,item,'Alice',true,false,stamp));
  A.submitItem(doc,item,'Alice',true,true,stamp); assert.equal(item.confirmed_empty,true);
});
test('responsive inverse transforms preserve original coordinates at fit, zoom and letterboxing', () => {
  assert.deepEqual(A.pointFromClient(110,70,{a:2,b:0,c:0,d:2,e:-20,f:-40},640,480),{x:200,y:100});
  assert.deepEqual(A.pointFromClient(410,220,{a:.5,b:0,c:0,d:.5,e:-5,f:-10},640,480),{x:200,y:100});
  assert.deepEqual(A.pointFromClient(5,900,{a:2,b:0,c:0,d:2,e:-20,f:-40},640,480),{x:0,y:480});
});
test('reverse drawing, dragging at borders and corner flipping stay valid', () => {
  assert.deepEqual(A.bboxFromPoints({x:30,y:40},{x:10,y:20}),[10,20,30,40]);
  assert.deepEqual(A.movedBox([10,20,30,40],-100,1000,640,480),[0,460,20,480]);
  assert.deepEqual(A.resizedBox([10,20,30,40],'nw',{x:50,y:60}),[30,40,50,60]);
});
test('new tags are unknown, never assumed light or unoccluded or untruncated', () => {
  const [doc,item]=annotated(), object=item.objects[0];
  assert.equal(object.attributes.helmet_color,'unknown'); assert.equal(object.attributes.occlusion,'unknown');
  assert.equal('truncated' in object.attributes,false); assert.equal(object.ignore,false);
  assert.equal(A.newObject(item,1,[40,50,60,100]).attributes.orientation,'unknown');
});
test('two distinct human attestations are required and editing revokes both', () => {
  const [doc,item]=annotated(); A.submitItem(doc,item,'Alice  Smith',true,false,stamp);
  assert.throws(()=>A.verifyItem(doc,item,' alice smith ',true,stamp));
  assert.throws(()=>A.verifyItem(doc,item,'Bob',false,stamp));
  assert.throws(()=>A.verifyItem(doc,item,'Bob',true,'2026-12-12T00:00:00Z'));
  A.verifyItem(doc,item,'Bob',true,stamp); assert.equal(A.validateDocument(doc,template(),true),true);
  A.draftItem(item); assert.equal(item.annotation_status,'draft');
  for(const key of ['annotator','annotated_at','reviewer','reviewed_at','confirmed_empty','all_visible_target_objects_reviewed']) assert.equal(item[key],null);
});
test('ignore requires a note and does not mean empty', () => {
  const [doc,item]=annotated(); item.objects[0].ignore=true;
  assert.throws(()=>A.submitItem(doc,item,'Alice',true,false,stamp));
  item.objects[0].attributes.notes='Indeterminate visible boundary.';
  A.submitItem(doc,item,'Alice',true,false,stamp); assert.equal(item.confirmed_empty,false);
});
test('duplicate exact class boxes, nonfinite boxes and false signatures are rejected', () => {
  const [doc,item]=annotated(); item.objects.push({...A.clone(item.objects[0]),id:'other'});
  assert.throws(()=>A.submitItem(doc,item,'Alice',true,false,stamp));
  assert.throws(()=>A.validateBox([0,0,Infinity,30],item));
  assert.throws(()=>A.validateBox([0,0,0,30],item));
  item.objects.pop(); assert.throws(()=>A.submitItem(doc,item,'Alice',true,false,'2026-12-13T20:00:00'));
  assert.throws(()=>A.submitItem(doc,item,'Alice',true,false,'2026-02-31T20:00:00Z'));
  assert.throws(()=>A.submitItem(doc,item,'Alice',true,false,'2026-12-13T24:00:00Z'));
});
test('provenance tampering, missing images, invalid attributes and same-person Unicode alias are refused', () => {
  const [doc,item]=annotated(); const wrong=A.clone(doc); wrong.items[0].image_file='../outside.png';
  assert.throws(()=>A.validateDocument(wrong,template()));
  const missing=A.clone(doc); missing.items=[]; assert.throws(()=>A.validateDocument(missing,template()));
  item.objects[0].attributes.truncated=null; assert.throws(()=>A.validateDocument(doc,template()));
  delete item.objects[0].attributes.truncated;
  A.submitItem(doc,item,'Straße',true,false,stamp); assert.throws(()=>A.verifyItem(doc,item,'STRASSE',true,stamp));
});
test('relations stay null until a human action and only one owner is allowed', () => {
  const [doc,item]=annotated(); assert.equal(item.person_equipment_relations,null);
  item.objects.push(A.newObject(item,1,[10,10,100,200]));
  item.person_equipment_relations=[{person_id:'o002',equipment_id:'o001'}];
  A.validateDocument(doc,template()); item.person_equipment_relations.push({person_id:'o002',equipment_id:'o001'});
  assert.throws(()=>A.validateDocument(doc,template())); item.person_equipment_relations.pop();
  A.removeObject(item,'o002'); assert.deepEqual(item.person_equipment_relations,[]);
});
test('policy cannot change under signed images', () => {
  const [doc,item]=annotated(); A.submitItem(doc,item,'Alice',true,false,stamp);
  assert.throws(()=>A.setPolicy(doc,'A different definition.'));
  A.draftItem(item); A.setPolicy(doc,'A different definition.'); assert.equal(doc.annotation_policy,'A different definition.');
});
test('import preserves the source selector order even if JSON items were reordered', () => {
  const base=template(); base.items.push({...A.clone(base.items[0]),image_id:2,image_file:'two.png',frame_index:1});
  const reordered=A.clone(base); reordered.items.reverse();
  const normalized=A.orderedDocument(reordered,base);
  assert.deepEqual(normalized.items.map(item=>item.image_file),['one.png','two.png']);
  assert.equal(normalized.items[0].objects,null);
});
