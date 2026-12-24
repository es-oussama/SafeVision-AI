"""Validate complete, user-owned V4 downloads and install an experimental copy.

No old checkpoint is replaced; no checkpoint is re-saved or trained. The full
results archive, input files, actual architecture and class mapping are audited.
"""
from pathlib import Path,PurePosixPath
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
import os
import shutil
import stat
import sys
import zipfile

BASE=Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:sys.path.insert(0,str(BASE))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def dump(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def validate_checkpoint(path):
    from src.detector import validate_class_names,validate_architecture
    from ultralytics import YOLO,settings
    settings.update({'sync':False})
    model=YOLO(str(path.resolve()),task='detect');model.to('cpu')
    validate_class_names(model.names);architecture=validate_architecture(model,'YOLOv8s')
    checkpoint={'version':model.ckpt.get('version'),'epoch':model.ckpt.get('epoch'),
        'train_args':model.ckpt.get('train_args'),'train_metrics':model.ckpt.get('train_metrics')}
    del model
    return architecture,checkpoint

def extract(archive,destination):
    destination=destination.resolve();seen=set()
    with zipfile.ZipFile(archive) as z:
        bad=z.testzip()
        if bad:raise ValueError('Results archive CRC failed: '+bad)
        for entry in z.infolist():
            p=PurePosixPath(entry.filename);canonical=p.as_posix().casefold()
            if p.is_absolute() or '..' in p.parts or ':' in entry.filename or chr(92) in entry.filename:raise ValueError('Unsafe results archive path')
            if stat.S_ISLNK(entry.external_attr>>16) or canonical in seen:raise ValueError('Symlink/collision in results archive')
            seen.add(canonical)
        destination.mkdir(parents=True,exist_ok=True);manifest=[]
        for entry in z.infolist():
            if entry.is_dir():continue
            target=destination.joinpath(*PurePosixPath(entry.filename).parts).resolve()
            if destination not in target.parents:raise ValueError('Results extraction escaped D: destination')
            target.parent.mkdir(parents=True,exist_ok=True)
            expected=hashlib.sha256()
            if target.exists():
                with z.open(entry) as source:
                    for data in iter(lambda:source.read(1024*1024),b''):expected.update(data)
                if sha(target)!=expected.hexdigest():raise ValueError('Existing extraction differs: '+entry.filename)
            else:
                with z.open(entry) as source,target.open('xb') as output:
                    for data in iter(lambda:source.read(1024*1024),b''):expected.update(data);output.write(data)
                if sha(target)!=expected.hexdigest():raise ValueError('Extracted member SHA mismatch')
            manifest.append({'member':entry.filename,'bytes':entry.file_size,'sha256':expected.hexdigest()})
    return manifest

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',required=True,type=Path)
    parser.add_argument('--results',type=Path)
    parser.add_argument('--checkpoint-only',action='store_true',help='Validate the complete checkpoint while the separate results ZIP is downloading')
    parser.add_argument('--output',type=Path,default=BASE/'outputs/v4-comparison-20261215/intake-complete')
    args=parser.parse_args();out=args.output.resolve()
    if BASE.resolve() not in out.parents:raise ValueError('Keep all extracted results in D:/SafeVision-AI')
    from src.utils import configure_runtime
    from scripts.evaluate_human_annotations import configure_local_inference_cache
    configure_local_inference_cache();configure_runtime()
    originals={str(p.relative_to(BASE)):sha(p) for p in (BASE/'models').rglob('*.pt')}
    if args.model.suffix.lower()!='.pt' or (not args.checkpoint_only and (args.results is None or args.results.suffix.lower()!='.zip')):raise ValueError('Complete .pt and .zip files required, not .crdownload')
    for path in [args.model]+([] if args.checkpoint_only else [args.results]):
        if not path.is_file():raise FileNotFoundError(path)
        with zipfile.ZipFile(path) as z:
            bad=z.testzip()
            if bad:raise ValueError('Archive member CRC failed: '+bad)
    if args.checkpoint_only:
        architecture,checkpoint=validate_checkpoint(args.model);model_sha=sha(args.model);target=BASE/'models/best_v4.pt'
        if target.exists() and sha(target)!=model_sha:raise ValueError('An older V4 will not be overwritten')
        if not target.exists():shutil.copy2(args.model,target)
        if sha(target)!=model_sha:raise ValueError('Installed checkpoint SHA mismatch')
        if any(sha(BASE/name)!=digest for name,digest in originals.items()):raise ValueError('An old checkpoint changed')
        receipt={'status':'checkpoint_validated_results_archive_pending','model_sha256':model_sha,
            'model_source':str(args.model.resolve()),'installed_checkpoint':str(target),'model_bytes':target.stat().st_size,
            'architecture_validation':architecture,'checkpoint_metadata':checkpoint,
            'torch_zip_crc_passed':True,'results_archive_validation_pending':True,
            'old_models_unchanged':True,'experimental':True,'annotations_status':'provisional','training_performed':False}
        dump(out/'checkpoint-receipt.json',receipt)
        print(json.dumps({k:v for k,v in receipt.items() if k!='checkpoint_metadata'},ensure_ascii=False,indent=2))
        return 0
    member_manifest=extract(args.results,out/'results')
    results_csv=list((out/'results').rglob('results.csv'))
    if len(results_csv)!=1:raise ValueError('Exactly one training results.csv is required')
    with results_csv[0].open(encoding='utf-8-sig',newline='') as f:
        rows=[{k.strip():v for k,v in row.items()} for row in csv.DictReader(f)]
    if [int(float(r['epoch'])) for r in rows]!=list(range(1,51)):raise ValueError('Run does not contain 50 ordered epochs')
    model_sha=sha(args.model)
    archived_best=[p for p in (out/'results').rglob('*.pt') if p.name in ['best.pt','best_v4.pt']]
    match=[p for p in archived_best if sha(p)==model_sha]
    if not match:raise ValueError('Downloaded best_v4 checkpoint does not exactly match a best checkpoint in the complete results archive')
    architecture,checkpoint=validate_checkpoint(args.model)
    target=BASE/'models/best_v4.pt'
    if target.exists() and sha(target)!=model_sha:raise ValueError('An older V4 already exists; it will not be overwritten')
    if not target.exists():shutil.copy2(args.model,target)
    if sha(target)!=model_sha:raise ValueError('Installed experimental checkpoint SHA mismatch')
    changed=[name for name,digest in originals.items() if sha(BASE/name)!=digest]
    if changed:raise ValueError('An old checkpoint changed: '+str(changed))
    receipt={'status':'validated_and_installed_experimental','model_source':str(args.model.resolve()),
        'results_source':str(args.results.resolve()),'results_sha256':sha(args.results),'model_sha256':model_sha,
        'model_bytes':target.stat().st_size,'installed_checkpoint':str(target),'matching_archived_best':[str(p) for p in match],
        'architecture_validation':architecture,'classes':{'0':'Hardhat','1':'Person','2':'Safety Vest'},
        'checkpoint_metadata':checkpoint,'training_epochs_in_csv':len(rows),'results_csv':str(results_csv[0]),
        'archive_crc_and_member_sha_passed':True,'archive_members':member_manifest,
        'old_models_unchanged':True,'old_model_fingerprints':originals,'experimental':True,
        'annotations_status':'provisional','training_performed':False,'validated_at':datetime.now(timezone.utc).isoformat()}
    dump(out/'intake-receipt.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k not in ['archive_members','checkpoint_metadata']},ensure_ascii=False,indent=2))
    return 0

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    raise SystemExit(main())
