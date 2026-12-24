"""Explicit preliminary evaluation of user-accepted provisional visual drafts.

This CLI never submits/verifies annotations or invents signatures. Strict human
evaluation remains the default of evaluate_human_annotations.py. No training.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts import evaluate_human_annotations as core

CONFIDENCES=(.25,)
STATUS='preliminary_provisional_reference'
USER_CONTEXT=('The user states in this conversation that they imported and visually checked all30 '
    'annotations and authorizes preliminary scoring without per-image submission. This statement '
    'does not create names, signatures or a second independent human review in the annotation file.')
LIMITS=[
    'PRELIMINARY: AI-assisted boxes accepted provisionally after the user-declared visual check; no signed independent second review.',
    'Thirty correlated frames from only three clips, partly selected on earlier model behavior; no independent deployment test.',
    'Fixed confidence0.25, NMS IoU0.45 and class-matching IoU0.50; not AP/mAP or calibrated probabilities.',
    'Native profiles compare deployed combinations: V1/Fast416, V2/Balanced640, V3/Detailed640. Architecture, training and input size vary together.',
    'Class detection scores do not validate person-equipment ownership, tracking identity or actual PPE compliance.',
    'GT-tag strata expose recall/support; unmatched predictions cannot inherit a real helmet color or person orientation.',
    'A reference-box or class-policy error can change TP/FP/FN and model ranking. No statistical significance or generalization claim.',
]


def reference_audit(items,document):
    rows=[]
    for item in items:
        objects={o['id']:o for o in item['objects']}
        for rel in item['person_equipment_relations'] or []:
            p,e=objects[rel['person_id']],objects[rel['equipment_id']]
            a,b=p['bbox'],e['bbox']
            intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
            fraction=intersection/((b[2]-b[0])*(b[3]-b[1]))
            cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
            rows.append({'image_id':item['image_id'],'image_file':item['image_file'],
                'person_id':p['id'],'equipment_id':e['id'],'equipment_class_id':e['class_id'],
                'equipment_fraction_inside_person_box':fraction,
                'equipment_center_inside_person_box':a[0]<=cx<=a[2] and a[1]<=cy<=a[3],
                'geometric_review_flag':fraction<.5,
                'scope':'Reference geometry check only; not proof of ownership or worn PPE.'})
    counts=Counter(o['class_id'] for i in items for o in i['objects'])
    audit={'evaluation_status':STATUS,'images':len(items),
        'objects_by_class':{core.CLASSES[str(k)]:counts[k] for k in (0,1,2)},
        'relations':len(rows),'relations_below_half_containment':sum(r['geometric_review_flag'] for r in rows),
        'annotation_status_counts':dict(Counter(i['annotation_status'] for i in items)),
        'named_annotators_in_file':sum(bool(i.get('annotator')) for i in items),
        'named_reviewers_in_file':sum(bool(i.get('reviewer')) for i in items),
        'signed_verified_items_in_file':sum(i['annotation_status']=='verified' for i in items),
        'user_declared_visual_check':True,'user_context':USER_CONTEXT,
        'original_reference_not_modified':True,'annotation_origin':document.get('annotation_origin'),
        'checks':'All30 source file/pixel/video/frame identities; class IDs; finite in-bounds positive XYXY; unique objects; relation class/ID/ownership integrity.'}
    return audit,rows


def aggregate_metrics(class_rows):
    """Micro scores from summed counts; macro scores from class scores, named."""
    groups=defaultdict(list)
    for r in class_rows:groups[(r['mode'],r['confidence'])].append(r)
    result=[]
    for (mode,confidence),rows in groups.items():
        counts={k:sum(r[k] for r in rows) for k in ('tp','fp','fn','ignored_predictions','ignored_gt')}
        row={'evaluation_status':STATUS,'mode':mode,'checkpoint':rows[0]['checkpoint'],
            'input_size':rows[0]['input_size'],'confidence':confidence,'nms_iou':core.NMS_IOU,
            'evaluation_iou':core.EVALUATION_IOU,**core.metric_counts(**counts)}
        for metric in ('precision','recall','f1'):
            defined=[r[metric] for r in rows if r[metric] is not None]
            row['macro_'+metric]=statistics.fmean(defined) if defined else None
            row['macro_'+metric+'_defined_classes']=len(defined)
        row['global_score_policy']='micro pooled counts; macro unweighted defined-class means'
        result.append(row)
    return result


def image_source_metrics(items,predictions,models):
    per_image=[];by_source=defaultdict(lambda:{k:0 for k in ('tp','fp','fn','ignored_predictions','ignored_gt')})
    for mode in core.PROFILES:
        for item in items:
            metrics,_=core.match_image(item['objects'],predictions[(item['image_id'],mode,.25)]['detections'])
            for class_id,m in metrics.items():
                per_image.append({'evaluation_status':STATUS,'mode':mode,'input_size':models[mode]['input_size'],
                    'image_id':item['image_id'],'image_file':item['image_file'],'source_id':item['source_id'],
                    'frame_index':item['frame_index'],'class_id':class_id,'class_name':core.CLASSES[str(class_id)],**m})
                acc=by_source[(mode,item['source_id'],class_id)]
                for k in acc:acc[k]+=m[k]
    source_class=[{'evaluation_status':STATUS,'mode':mode,'input_size':models[mode]['input_size'],
        'source_id':source,'class_id':cls,'class_name':core.CLASSES[str(cls)],**core.metric_counts(**m)}
        for (mode,source,cls),m in sorted(by_source.items())]
    global_sources=[]
    for mode in core.PROFILES:
        for source in sorted({i['source_id'] for i in items}):
            rows=[r for r in source_class if r['mode']==mode and r['source_id']==source]
            m={k:sum(r[k] for r in rows) for k in ('tp','fp','fn','ignored_predictions','ignored_gt')}
            global_sources.append({'evaluation_status':STATUS,'mode':mode,'source_id':source,**core.metric_counts(**m)})
    return per_image,source_class,global_sources


def error_diagnostics(records,items,predictions):
    by_image={i['image_id']:i for i in items};rows=[]
    for r in records:
        if r['outcome'] not in ('fp','fn'):continue
        item=by_image[r['image_id']]
        if r['outcome']=='fp':
            box=r['prediction']['bbox'];candidates=[o for o in item['objects'] if o['class_id']==r['class_id'] and not o['ignore']]
        else:
            box=r['gt']['bbox'];candidates=[o for o in predictions[(r['image_id'],r['mode'],.25)]['detections'] if o['class_id']==r['class_id']]
        best=max(((core.iou(box,c['bbox']),c['id']) for c in candidates),default=(0.,None))
        rows.append({'evaluation_status':STATUS,'mode':r['mode'],'image_id':r['image_id'],
            'image_file':r['image_file'],'source_id':r['source_id'],'class_id':r['class_id'],
            'class_name':core.CLASSES[str(r['class_id'])],'outcome':r['outcome'],'reason':r['reason'],
            'reference_object_id':r['gt']['id'] if r['gt'] else None,
            'prediction_object_id':r['prediction']['id'] if r['prediction'] else None,
            'best_same_class_iou':best[0],'best_same_class_candidate_id':best[1],
            'partial_overlap_below_matching_threshold':.1<=best[0]<core.EVALUATION_IOU,
            'scope':'Descriptive matching diagnostic; partial overlap is not a visually proven localization cause.'})
    return rows


def run(args):
    core.require(args.preliminary is True,'Explicit --preliminary acknowledgement is required')
    raw=args.annotations.read_bytes();document=json.loads(raw);before=deepcopy(document)
    items=core.validate_annotations(document,args.pack,reference_mode='preliminary')
    core.require(document==before,'Reference validation must not mutate the document')
    ref_sha=hashlib.sha256(raw).hexdigest();pack_sha=core.sha256(args.pack/'manifest.json')
    audit,relations=reference_audit(items,document)
    if args.validate_only:
        print(json.dumps({'status':'preliminary_reference_integrity_passed','reference_sha256':ref_sha,
            'reference_audit':audit,'inference_executed':False,'metrics_computed':False},ensure_ascii=False,indent=2))
        return 0
    core.require(bool(args.infer)!=bool(args.predictions),'Select exactly one of --infer or --predictions')
    core.require(args.output is not None and not args.output.exists(),'A new --output directory is required; no overwrite')
    models=core.expected_models('native');code_sha=core.prediction_code_sha()
    archive=None;archive_sha=None
    if args.predictions:
        archive=json.loads(args.predictions.read_bytes());archive_sha=core.sha256(args.predictions)
        prediction_rows=core.validate_predictions(archive,items,pack_sha,models,'native',code_sha,confidences=CONFIDENCES)
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    # This is a byte-identical provenance snapshot; never a submitted/signed copy.
    (output/'reference-provisional-snapshot.json').write_bytes(raw)
    manifest={'schema_version':1,'status':'running','evaluation_status':STATUS,'created_at':core.now(),
        'reference':{'path':str(args.annotations.resolve()),'sha256':ref_sha,'signed_verified_images':0,
            'kind':'provisional_ai_visual_draft_user_visually_checked','user_context':USER_CONTEXT},
        'pack':{'path':str(args.pack.resolve()),'manifest_sha256':pack_sha},'models':models,
        'resolution_policy':'native','parameters':core.prediction_parameters(CONFIDENCES),
        'evaluation_iou':core.EVALUATION_IOU,'matching_rule':core.MATCHING_RULE,
        'code_sha256':{'scripts/evaluate_preliminary_annotations.py':core.sha256(__file__),
            'scripts/evaluate_human_annotations.py':core.sha256(core.__file__),**code_sha},
        'prediction_archive_source':{'path':str(args.predictions.resolve()),'sha256':archive_sha} if args.predictions else None,
        'limitations':LIMITS}
    core.atomic_json(output/'manifest.json',manifest)
    try:
        core.atomic_json(output/'reference_integrity.json',{'reference_sha256':ref_sha,**audit})
        if relations:core.write_csv(output/'reference_relations_preliminary.csv',relations)
        if args.infer:
            archive=core.infer_after_gt_gate(items,models,'native',output,pack_sha,confidences=CONFIDENCES,
                reference_kind='provisional_ai_draft_user_checked',progress=lambda s:print(s,flush=True))
            prediction_rows=core.validate_predictions(archive,items,pack_sha,models,'native',code_sha,confidences=CONFIDENCES)
        core.require(core.sha256(args.annotations)==ref_sha and core.sha256(args.pack/'manifest.json')==pack_sha,
            'Provisional reference or source manifest changed during evaluation')
        core.require(not args.predictions or core.sha256(args.predictions)==archive_sha,'Prediction archive changed')
        core.validate_annotations(document,args.pack,reference_mode='preliminary')
        core.require(core.expected_models('native')==models and core.prediction_code_sha()==code_sha,'Model weights or prediction code changed')
        result=core.evaluate(items,prediction_rows,models,'native',confidences=CONFIDENCES)
        for key in ('class_metrics','gt_tag_strata','false_positive_predicted_size'):
            for row in result[key]:row['evaluation_status']=STATUS
        global_rows=aggregate_metrics(result['class_metrics'])
        per_image,source_class,source_global=image_source_metrics(items,prediction_rows,models)
        diagnostics=error_diagnostics(result['per_object_records'],items,prediction_rows)
        tables={'class_metrics_preliminary.csv':result['class_metrics'],
            'global_metrics_preliminary.csv':global_rows,'per_image_class_preliminary.csv':per_image,
            'source_class_preliminary.csv':source_class,'source_global_preliminary.csv':source_global,
            'gt_tag_strata_preliminary.csv':result['gt_tag_strata'],
            'false_positive_predicted_size_preliminary.csv':result['false_positive_predicted_size'],
            'error_diagnostics_preliminary.csv':diagnostics}
        for name,rows in tables.items():
            if rows:core.write_csv(output/name,rows)
        core.atomic_json(output/'per_object_errors_preliminary.json',{'evaluation_status':STATUS,
            'reference_sha256':ref_sha,'matching_rule':core.MATCHING_RULE,'evaluation_iou':core.EVALUATION_IOU,
            'records':result.pop('per_object_records')})
        summary={'schema_version':1,'status':'completed','evaluation_status':STATUS,'completed_at':core.now(),
            'reference_sha256':ref_sha,'reference_images':30,'signed_verified_images':0,
            'prediction_cases':len(prediction_rows),'models':models,'confidence':.25,'nms_iou':.45,'evaluation_iou':.50,
            'global_metrics':global_rows,'source_global_metrics':source_global,**result,
            'ranking_criterion':'descending global micro F1; macro F1 and per-class tradeoffs disclosed',
            'preliminary_ranking':[r['mode'] for r in sorted(global_rows,key=lambda r:r['f1'] if r['f1'] is not None else -1,reverse=True)],
            'limitations':LIMITS}
        core.atomic_json(output/'summary.json',summary)
        manifest.update(status='completed',completed_at=core.now(),prediction_cases=len(prediction_rows),
            reference_unchanged=True,result_sha256={p.name:core.sha256(p) for p in output.iterdir() if p.is_file() and p.name!='manifest.json'})
        core.atomic_json(output/'manifest.json',manifest)
        print(json.dumps({'status':'completed','evaluation_status':STATUS,'prediction_cases':len(prediction_rows),
            'global_metrics':global_rows,'output':str(output)},ensure_ascii=False,indent=2))
        return 0
    except BaseException as exc:
        manifest.update(status='failed',failed_at=core.now(),error=f'{type(exc).__name__}: {exc}')
        core.atomic_json(output/'manifest.json',manifest);raise


def parser():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--preliminary',action='store_true',required=True,help='Explicit provisional scoring; no signatures are created')
    ap.add_argument('--annotations',type=Path,required=True)
    ap.add_argument('--pack',type=Path,default=ROOT/'outputs/v4-preparation-20261213/annotation-pack')
    ap.add_argument('--validate-only',action='store_true')
    group=ap.add_mutually_exclusive_group();group.add_argument('--infer',action='store_true');group.add_argument('--predictions',type=Path)
    ap.add_argument('--output',type=Path)
    return ap


if __name__=='__main__':
    try:raise SystemExit(run(parser().parse_args()))
    except (core.AnnotationValidationError,FileNotFoundError,json.JSONDecodeError) as exc:
        print(f'Preliminary evaluation refused: {exc}',file=sys.stderr);raise SystemExit(2)
