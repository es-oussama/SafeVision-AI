"""Seal review artifacts and record final native followups; never train or sign."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE/'datasets/v4_final_review_20261214'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def dump(p,v):p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    inventory=read(ROOT/'candidate-audit/inventory.json')
    by_id={r['audit_id']:r for r in inventory}
    observations=[]
    notes={
        'C0330':('back','Personne vue de dos avec tête de profil, vrai gilet distinct. Casque blanc. Vue native entière effectivement affichée. L’origine réelle ou générée n’est pas déduite de son apparence.'),
        'C0462':('back','Personne vue de dos avec vrai gilet et casque vert, pieds visibles. Vue native entière effectivement affichée.'),
        'C0616':('front','Une personne au premier plan, avec une partie du torse masquée par le plan papier. Le second casque bleu est posé sur le tas de matériaux à droite : ne pas ajouter une personne pour lui inventer un porteur.'),
        'C0744':('side','Conducteur au casque noir au premier plan, jambes partiellement masquées par la structure du chariot. Petit casque blanc et tête réellement visibles derrière la caisse en haut à gauche : le second Person est conservé, avec seulement sa partie visible. Aucun reflet transformé en personne.')}
    for key,(orientation,note) in notes.items():
        row=by_id[key]
        observations.append({'review_id':key,'image_file':row['image_file'],'image_sha256':row['image_sha256'],
                             'native_full_image_actually_displayed':True,'ai_visual_person_orientation':orientation,
                             'note':note,'human_verified':False,'annotation_geometry_changed':False})
    dump(ROOT/'candidate-audit/native-final-followups.json',{
        'method':'Four original native images actually displayed after contact-sheet triage',
        'observations':observations,'human_signatures_created':0,'model_inference_performed':False})
    log=read(ROOT/'candidate-audit/ai-contact-review-log.json')
    log['separate_final_native_followups']='native-final-followups.json'
    log['native_followup_distinct_images_here']=4
    dump(ROOT/'candidate-audit/ai-contact-review-log.json',log)
    report=ROOT/'REPORT_FR.md';text=report.read_text('utf-8')
    addition='''
Une [revue native finale ciblée](candidate-audit/native-final-followups.json) confirme deux exemples Train de personnes de dos (C0330/C0462) et deux cas d’occultation (C0616/C0744). Ces observations sont consignées séparément ; elles ne remplissent pas automatiquement tous les tags du fournisseur, d’où les zéros de tags et valeurs inconnues du tableau. C0616 contient un vrai casque posé sans porteur ; C0744 contient une seconde tête partiellement visible dans le fond. Leurs boîtes sont conservées avec une justification visuelle, sans ajout automatique de personne à partir d’un équipement.
'''
    marker='## Provenance, licences et fuite'
    if 'revue native finale ciblée' not in text:text=text.replace(marker,addition+'\n'+marker)
    text=text.replace('[JSON importable](test/annotations-ai-draft.json)','[JSON des propositions](test/annotations-ai-draft.json)')
    report.write_text(text,encoding='utf-8')
    # A finite, explicit priority table for the independent test.
    test=read(ROOT/'test/annotations-ai-draft.json');priority=[]
    for item in test['items']:
        for obj in item['objects']:
            if obj['ignore']:
                priority.append({'image_file':item['image_file'],'priority':'resolve_ambiguous_object',
                    'object_id':obj['id'],'class_id':obj['class_id'],'bbox_xyxy':json.dumps(obj['bbox']),
                    'reason':obj.get('attributes',{}).get('notes',''),'human_verified':False})
        if not item['objects']:
            priority.append({'image_file':item['image_file'],'priority':'confirm_negative_or_add_missing_objects',
                'object_id':'','class_id':'','bbox_xyxy':'','reason':item['notes'],'human_verified':False})
    p=ROOT/'test/human-priorities.csv'
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(priority[0]));writer.writeheader();writer.writerows(priority)
    assert len(priority)==23
    # All relative document links must point to actual files, never stale names.
    missing=[]
    for p in [ROOT/'REPORT_FR.md',ROOT/'CHECKLIST_FINALE_FR.md',ROOT/'ATTRIBUTION.md']:
        for target in re.findall(r'\]\(([^\n)]+)\)',p.read_text('utf-8')):
            if '://' in target or target.startswith('#'):continue
            if not (p.parent/target).exists():missing.append((p.name,target))
    if missing:raise ValueError('Broken document links: '+str(missing))
    # No new pictures or altered labels were introduced by reporting.
    for name in ['scripts/complete_v4_review.py','scripts/export_v4_unified_review.py','scripts/verify_v4_final_review.py',
                 'scripts/prepare_v4_final_colab.py','scripts/build_v4_verified_archive.py','scripts/report_v4_final_review.py',
                 'datasets/v4_final_review_20261214/colab/compile_verified_labels.py']:
        compile((BASE/name).read_text('utf-8'),name,'exec')
    n=read(ROOT/'colab/SafeVision_V4_YOLOv8s_640_REVIEW_REQUIRED.ipynb')
    for i,cell in enumerate(n['cells']):
        if cell['cell_type']=='code':
            compile(''.join(cell['source']),f'colab-cell-{i}','exec')
            if cell.get('execution_count') is not None or cell.get('outputs'):raise ValueError('Executed notebook')
    rc=subprocess.run(['node','--check',str(ROOT/'annotation.js')],capture_output=True,text=True)
    if rc.returncode:raise ValueError(rc.stderr)
    rc=subprocess.run(['node','--check',str(ROOT/'workbench.js')],capture_output=True,text=True)
    if rc.returncode:raise ValueError(rc.stderr)
    browser=read(ROOT/'verification/browser-smoke.json')
    assert browser['passed'] and not browser['javascript_errors']
    checks=read(ROOT/'verification/final-checks.json')
    for item in checks['checks']:
        if item['check']=='actual_edge_browser_smoke':item['evidence']=browser
    checks['post_report_checks']={'relative_document_links_valid':True,'all_helper_and_notebook_code_parses':True,
        'final_browser_repeated_after_contrast_and_navigation_fix':True,'native_followup_observations_only_no_box_changes':True,
        'test_priority_entries':len(priority),'signatures_generated':0,'training_performed':False}
    dump(ROOT/'verification/final-checks.json',checks)
    # A small content receipt covers the actual working deliverables, not browser caches.
    files=[]
    for rel in ['index.html','annotation.js','workbench.js','annotation.css','annotations-unified-draft.json','review-index.json',
                'source-review-template.json','V4_ANNOTATION_SCHEMA.md','REPORT_FR.md','CHECKLIST_FINALE_FR.md','ATTRIBUTION.md',
                'build-summary.json','candidate/split-manifest.csv','candidate/data.yaml','candidate/release-checklist.json',
                'candidate-annotation-pack/annotations-ai-draft.json','test-annotation-pack/annotations-ai-draft.json',
                'test/annotations-ai-draft.json','test/human-priorities.csv','test/intake.json','test/visual-review-journal.json',
                'recovery/recovery-proposals.json','provenance/audit-consolidated-summary.json',
                'statistics/partitions.csv','statistics/coverage.csv','statistics/class-distribution.png','statistics/held-595-reasons.png',
                'colab/compile_verified_labels.py','colab/validate_v4_quality_release.py','colab/SafeVision_V4_YOLOv8s_640_REVIEW_REQUIRED.ipynb',
                'verification/final-checks.json','verification/browser-smoke.json']:
        p=ROOT/rel;files.append({'path':rel,'bytes':p.stat().st_size,'sha256':sha(p)})
    dump(ROOT/'DELIVERY_RECEIPT.json',{'status':'AUTOMATED_PREPARATION_COMPLETE_HUMAN_REVIEW_REQUIRED',
        'candidate_images':988,'test_reserved':28,'optional_held':590,'automated_checks_passed':20,
        'training_ready':False,'training_performed':False,'human_signatures_generated':0,'files':files})
    print(json.dumps({'complete':True,'entrypoint':str(ROOT/'index.html'),'automated_checks':20,
                      'candidate_images':988,'reserved_test':28,'test_priority_cases':23,'training_ready':False},ensure_ascii=False,indent=2))

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    main()
