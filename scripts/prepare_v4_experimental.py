"""Create a provisional dataset package; keep strict gates and all originals intact.

No models are loaded, no inference/training is run, and no human field is signed.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile
from PIL import Image,ImageOps
from v4_experiment_support import CLASSES,MODE,DATA_YAML,audit,dump,read,sha

BASE=Path(__file__).resolve().parents[1]
SOURCE=BASE/'datasets/v4_final_review_20261214'
ROOT=BASE/'datasets/v4_experimental_20261215'
DATA=ROOT/'dataset'

def csv_rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def table(p,records,fields=None):
    p.parent.mkdir(parents=True,exist_ok=True)
    fields=fields or list(dict.fromkeys(k for row in records for k in row))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(records)
def snapshot():
    original=read(BASE/'datasets/v4_20261214_v30/preflight.json')
    paths=[BASE/name for key in ['application_sha256','weights_sha256'] for name in original[key]]
    paths += [SOURCE/name for name in ['candidate/release-checklist.json','candidate/data.yaml','candidate/split-manifest.csv',
        'source-review-template.json','candidate-annotation-pack/annotations-ai-draft.json','test/annotations-ai-draft.json',
        'test/intake.json','annotations-unified-draft.json','colab/compile_verified_labels.py','colab/validate_v4_quality_release.py',
        'colab/SafeVision_V4_YOLOv8s_640_REVIEW_REQUIRED.ipynb','DELIVERY_RECEIPT.json']]
    paths += [BASE/'scripts/validate_v4_quality_release.py',BASE/'scripts/build_v4_verified_archive.py']
    return {p.relative_to(BASE).as_posix():sha(p) for p in paths}

def item_labels(item):
    seen=set();rows=[]
    if item['objects'] is None or not item['objects']:raise ValueError('missing_or_unconfirmed_empty_labels')
    for obj in item['objects']:
        if obj['ignore']:raise ValueError('unresolved_ignore_region')
        cls=obj['class_id'];box=obj['bbox']
        if not isinstance(cls,int) or isinstance(cls,bool) or str(cls) not in CLASSES:raise ValueError('unknown_class')
        if len(box)!=4:raise ValueError('malformed_box')
        import math
        if not all(isinstance(v,(float,int)) and math.isfinite(v) for v in box):raise ValueError('nonfinite_box')
        x,y,x2,y2=box;w=item['width'];h=item['height']
        if not 0<=x<x2<=w or not 0<=y<y2<=h:raise ValueError('out_of_bounds_or_empty_box')
        fp=(cls,*[round(v,6) for v in box])
        if fp in seen:raise ValueError('duplicate_box')
        seen.add(fp)
        rows.append(f'{cls} {(x+x2)/2/w:.10f} {(y+y2)/2/h:.10f} {(x2-x)/w:.10f} {(y2-y)/h:.10f}')
    return '\n'.join(rows)+'\n'

def build():
    ROOT.mkdir(parents=True,exist_ok=True)
    frozen=snapshot();dump(ROOT/'preservation-before.json',frozen)
    document=read(SOURCE/'candidate-annotation-pack/annotations-ai-draft.json')
    items={i['image_file']:i for i in document['items']}
    source_rows=csv_rows(SOURCE/'candidate/split-manifest.csv')
    if len(items)!=988 or len(source_rows)!=988:raise ValueError('Expected exactly the 988 identified candidates, no automatic pool expansion')
    references=read(SOURCE/'DELIVERY_RECEIPT.json')
    source_bindings={r['path']:r['sha256'] for r in references['files']}
    unchanged_annotations=sha(SOURCE/'candidate-annotation-pack/annotations-ai-draft.json')==source_bindings['candidate-annotation-pack/annotations-ai-draft.json']
    proposed=read(BASE/'datasets/v4_20261214_v30/review/v30-proposed-images.json')
    v30={r['review_id']:r for r in proposed}
    held_flags={r['image_id']:r for r in csv_rows(SOURCE/'provenance/held-595-classified.csv')}
    tests=read(SOURCE/'test/annotations-ai-draft.json')
    diagnostic=read(SOURCE/'candidate/diagnostic-exclusions.json')
    reserved={'test_count':len(tests['items']),'test_byte_sha256':[r['file_sha256'] for r in tests['items']],
        'test_rgb_sha256':[r['rgb_sha256'] for r in tests['items']],'test_source_groups':sorted({r['source_id'] for r in tests['items']}),
        'diagnostic_byte_sha256':[r['file_sha256'] for r in diagnostic['images']],
        'diagnostic_rgb_sha256':[r['rgb_sha256'] for r in diagnostic['images']],
        'diagnostic_source_video_sha256':diagnostic['source_clips'],
        'test_annotations_and_photos_included':False,'note':'Fingerprints only. Never used for checkpoint selection or evaluation here.'}
    forbidden=set(reserved['test_byte_sha256']+reserved['diagnostic_byte_sha256'])
    forbidden_rgb=set(reserved['test_rgb_sha256']+reserved['diagnostic_rgb_sha256'])
    rows=[];excluded=[];warnings=[];byte_seen=set();pixel_seen=set();groups=defaultdict(set)
    metadata=DATA/'metadata';metadata.mkdir(parents=True,exist_ok=True)
    for number,source_row in enumerate(source_rows,1):
        item=items[Path(source_row['image_relpath']).name];ip=SOURCE/'candidate'/source_row['image_relpath']
        reasons=[];key=source_row.get('v30_review_id','')
        if source_row['split'] not in ['train','val']:reasons.append('unexpected_split')
        if source_row.get('holding_reason'):reasons.append('source_holding_reason_not_resolved')
        if int(source_row.get('ambiguous_vest_regions',0))>0:reasons.append('known_unresolved_vest_regions')
        if key in held_flags:
            flags=held_flags[key]['all_reasons']
            if 'third_party_rights_conflict_possible' in flags:reasons.append('documented_third_party_rights_conflict_unresolved')
            # Generic whitelist absence has been explicitly resolved for the five recovered drafts.
            if any(x in flags for x in ['composite_or_mirror_suspected','ambiguous_equipment_identity_or_extent','possible_missing_person_or_ppe','counting_or_complete_annotation_review']):
                reasons.append('known_specific_visual_defect_unresolved')
        if source_row['license'].split()[0]!='CC-BY-4.0':reasons.append('unsupported_or_missing_publisher_license')
        if item.get('source_video_sha256') in reserved['diagnostic_source_video_sha256']:reasons.append('diagnostic_source_video')
        try:
            content=item_labels(item)
            ih=sha(ip)
            if ih!=item['file_sha256'] or ih!=source_row['image_sha256']:reasons.append('image_identity_mismatch')
            if ih in forbidden:reasons.append('reserved_test_or_diagnostic_image')
            with Image.open(ip) as image:
                if image.getexif().get(274,1) not in [None,1]:reasons.append('exif_orientation_unresolved')
                image=ImageOps.exif_transpose(image).convert('RGB')
                if image.size!=(item['width'],item['height']):reasons.append('native_dimension_mismatch')
                rgb=hashlib.sha256(image.tobytes()).hexdigest()
            if rgb!=item['rgb_sha256']:reasons.append('decoded_image_identity_mismatch')
            if rgb in forbidden_rgb:reasons.append('reserved_decoded_image')
            if ih in byte_seen or rgb in pixel_seen:reasons.append('exact_duplicate_image')
            # JSON and existing YOLO must agree; no import/export is requested.
            label_source=SOURCE/'candidate'/source_row['label_relpath']
            if label_source.read_text(encoding='utf-8-sig')!=content:reasons.append('current_json_yolo_disagreement_requires_resolution')
        except (ValueError,KeyError,FileNotFoundError,OSError) as error:reasons.append(str(error))
        if reasons:
            excluded.append({'image_file':item['image_file'],'original_split':source_row['split'],'reasons':'; '.join(reasons),
                'original_preserved':True,'human_verified':False});continue
        byte_seen.add(ih);pixel_seen.add(rgb);split=source_row['split'];groups[source_row['source_group']].add(split)
        ir=f'images/{split}/{item["image_file"]}';lr=f'labels/{split}/{Path(item["image_file"]).stem}.txt'
        target=DATA/ir;target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copy2(ip,target)
        if sha(target)!=ih:raise ValueError('Existing experimental image differs from source: '+ir)
        target_label=DATA/lr;target_label.parent.mkdir(parents=True,exist_ok=True);target_label.write_text(content,encoding='utf-8')
        rows.append({'image':ir,'label':lr,'split':split,'image_sha256':ih,'label_sha256':sha(target_label),'rgb_sha256':rgb,
            'width':item['width'],'height':item['height'],'source_group':source_row['source_group'],
            'source_image_file':item['image_file'],'source_annotation_image_id':item['image_id'],'license':source_row['license'],
            'human_verified':False,'annotations_status':'provisional','box_count':len(item['objects']),
            'source_label_sha256':sha(label_source)})
        if number%200==0:print(f'Checked {number}/988 candidate images.',flush=True)
    if any(len(v)>1 for v in groups.values()):raise ValueError('A source collection crosses Train and Validation')
    if not any(r['split']=='val' for r in rows):raise ValueError('No usable Validation left; will not invent or reuse test images')
    dump(metadata/'reserved-exclusions.json',reserved)
    # Source JSON is retained byte-for-byte, without promoting its human status.
    shutil.copy2(SOURCE/'candidate-annotation-pack/annotations-ai-draft.json',metadata/'source-annotations-PROVISIONAL.json')
    license_proofs=read(SOURCE/'provenance/source-license-evidence.json')
    license_proofs['sources']=[r for r in license_proofs['sources'] if r['name'] in ['Roboflow V30','Ultralytics Construction-PPE November 2026']]
    dump(metadata/'publisher-license-evidence.json',license_proofs)
    table(metadata/'selection-manifest.csv',rows)
    table(metadata/'excluded-images.csv',excluded,['image_file','original_split','reasons','original_preserved','human_verified'])
    partitions=dict(Counter(r['split'] for r in rows));class_counts=Counter()
    for row in rows:class_counts.update(str(o['class_id']) for o in items[row['source_image_file']]['objects'])
    warnings=['Annotations remain provisional, without complete human review or independent second signatures.',
        'Publisher CC-BY-4.0 documented; underlying individual rights/capture origin are not human-certified.',
        'Train includes documented collected/generated imagery; per-image real/synthetic metadata is incomplete.',
        'Strict Safety Vest semantics differ from supplier high-visibility shirt/jacket classes; AI harmonization is provisional.',
        'RF Validation has known exposure to V1/V2/V3 and possible unknown pretraining overlap; not a final independent benchmark.',
        'No inference, parameter tuning or checkpoint selection on the 28 independent reserved test photos.',
        'Exact/hash leakage controls do not prove exclusion of every unknown derivative or undisclosed training corpus.']
    receipt={'mode':MODE,'dataset_version':'SafeVision-V4-experimental-20261215','annotations_status':'provisional',
        'experimental_structural_ready':True,'strict_training_ready':False,'human_approved_by':None,'human_reviews_generated':0,
        'class_names':CLASSES,'input_candidate_images':988,'source_annotations_unchanged_since_preparation':unchanged_annotations,
        'input_annotation_sha256':sha(SOURCE/'candidate-annotation-pack/annotations-ai-draft.json'),
        'partition_images':partitions,'boxes_by_class':dict(class_counts),'images':rows,'excluded_images':excluded,
        'reserved_test_count':len(tests['items']),'reserved_test_photos_included':False,'reserved_test_labels_included':False,
        'initialization':'standard official yolov8s.pt COCO, not V1/V2/V3','warnings':warnings,'training_performed':False}
    dump(DATA/'EXPERIMENTAL_MANIFEST.json',receipt)
    (DATA/'data.yaml').write_text(DATA_YAML,encoding='utf-8')
    (DATA/'ATTRIBUTION.md').write_text('''# Sources du lot expérimental — annotations provisoires

Images originales conservées ; annotations remappées/corrigées en brouillon, sans certification humaine.

- Ultralytics, Construction-PPE, novembre 2026, collection collectée/générée : https://docs.ultralytics.com/datasets/detect/construction-ppe/ — licence déclarée CC BY 4.0 : https://creativecommons.org/licenses/by/4.0/.
- Roboflow Universe Projects, Construction Site Safety, V30 raw-images_latestversion : https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/30 — licence fournisseur CC BY 4.0. Les variantes V1/V27/V30 partagent la même collection connue ; les crédits d'origine restent visibles.

La licence collective publiée autorise un usage sous ses conditions, mais ne certifie pas tous les droits des sources tierces. Les conflits de droits explicitement répertoriés entraînent une exclusion de ce paquet. Les autres incertitudes sont conservées dans le manifeste ; aucune approbation humaine n'est fabriquée. Pas de photos ni annotations du test indépendant dans ce lot.
''',encoding='utf-8')
    tools=DATA/'tools';tools.mkdir(exist_ok=True)
    shutil.copy2(BASE/'scripts/v4_experiment_support.py',tools/'v4_experiment_support.py')
    files={p.relative_to(DATA).as_posix():sha(p) for p in sorted(DATA.rglob('*')) if p.is_file() and p.name!='FILES_SHA256.json' and p.suffix!='.pyc'}
    dump(DATA/'FILES_SHA256.json',{'mode':MODE,'files':files})
    audited=audit(DATA,sha(DATA/'FILES_SHA256.json'),verify_pixels=False)
    dump(ROOT/'data-integrity-check.json',audited)
    archive=ROOT/f'safevision-v4-experimental-{len(rows)}.zip'
    if archive.exists():raise ValueError('Archive already exists; existing deliverables are never silently replaced')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for name in sorted(files):z.write(DATA/name,name)
        z.write(DATA/'FILES_SHA256.json','FILES_SHA256.json')
    with zipfile.ZipFile(archive) as z:
        bad=z.testzip()
        if bad:raise ValueError('ZIP CRC failed: '+bad)
        for name,expected in files.items():
            if hashlib.sha256(z.read(name)).hexdigest()!=expected:raise ValueError('ZIP member SHA failed: '+name)
        if any(Path(name).name in {i['image_file'] for i in tests['items']} for name in z.namelist()):raise ValueError('Reserved test photo appeared in ZIP')
    after=snapshot();changed=[p for p,digest in frozen.items() if after.get(p)!=digest]
    if changed:raise ValueError('A protected file changed: '+str(changed))
    result={'mode':MODE,'archive':str(archive),'archive_sha256':sha(archive),'archive_bytes':archive.stat().st_size,
        'files_manifest_sha256':sha(DATA/'FILES_SHA256.json'),'images':len(rows),'partitions':partitions,'boxes_by_class':dict(class_counts),
        'excluded_count':len(excluded),'excluded_images':excluded,'source_annotations_unchanged':unchanged_annotations,
        'strict_controls_and_existing_application_weights_unchanged':True,'protected_files_checked':len(frozen),
        'zip_crc_and_every_member_sha256_passed':True,'reserved_test_photos_included':0,
        'strict_training_ready':False,'experimental_data_usable':True,'human_signatures_generated':0,'local_training_performed':False}
    dump(ROOT/'BUILD_RECEIPT.json',result)
    # Standalone copy supplied for inspection; the notebook uses the YAML in the bound ZIP.
    shutil.copy2(DATA/'data.yaml',ROOT/'data.yaml')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    build()
