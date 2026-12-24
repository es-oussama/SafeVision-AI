"""Portable tools for the explicitly provisional V4 experiment.

Separate from the strict human release gate. No training/model imports here.
Image/label integrity, source separation and reserved-test exclusion still apply.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path,PurePosixPath
import shutil
import stat
import uuid
import zipfile

CLASSES={'0':'Hardhat','1':'Person','2':'Safety Vest'}
MODE='experimental_provisional'
DATA_YAML='# SafeVision V4 EXPERIMENTAL — annotations provisoires\ntrain: images/train\nval: images/val\nnc: 3\nnames:\n  0: Hardhat\n  1: Person\n  2: Safety Vest\n'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def inside(root,name):
    rel=PurePosixPath(str(name))
    if rel.is_absolute() or '..' in rel.parts or ':' in str(name) or '\\' in str(name):raise ValueError('Unsafe relative path: '+str(name))
    root=Path(root).resolve();out=root.joinpath(*rel.parts).resolve()
    if root not in out.parents:raise ValueError('Path escaped experiment root')
    return out

def parse_labels(path):
    rows=[]
    for number,line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(),1):
        if not line.strip():continue
        parts=line.split()
        if len(parts)!=5 or parts[0] not in CLASSES:raise ValueError(f'Bad class/YOLO row {path}:{number}')
        cls=int(parts[0]);x,y,w,h=map(float,parts[1:])
        if not all(math.isfinite(v) for v in [x,y,w,h]) or min(w,h)<=0:raise ValueError('Nonfinite or empty box')
        if min(x-w/2,y-h/2)<-1e-7 or max(x+w/2,y+h/2)>1+1e-7:raise ValueError('Bounding box outside image')
        rows.append((cls,x,y,w,h))
    if len(rows)!=len(set(rows)):raise ValueError('Exact duplicate annotation rows')
    return rows

def audit(root,expected_files_manifest_sha=None,verify_pixels=True):
    root=Path(root).resolve();manifest_path=root/'FILES_SHA256.json'
    if expected_files_manifest_sha and sha(manifest_path)!=expected_files_manifest_sha:raise ValueError('File manifest does not match the notebook receipt')
    manifest=read(manifest_path)
    expected=set(manifest['files'])|{'FILES_SHA256.json'}
    allowed_cache={'labels/train.cache','labels/val.cache'}
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    if actual-expected-allowed_cache or expected-actual:raise ValueError('Unlisted or missing dataset files')
    for name,digest in manifest['files'].items():
        path=inside(root,name)
        if path.is_symlink() or sha(path)!=digest:raise ValueError('Changed/symlinked package member: '+name)
    receipt=read(root/'EXPERIMENTAL_MANIFEST.json')
    if receipt['mode']!=MODE or receipt['class_names']!=CLASSES:raise ValueError('Wrong mode or classes')
    if receipt['annotations_status']!='provisional' or receipt['strict_training_ready'] is not False:raise ValueError('Experiment must never claim strict approval')
    # This package deliberately uses one fixed, portable YAML without a path,
    # test or download key. Validation needs no mutable external YAML dependency.
    if (root/'data.yaml').read_text(encoding='utf-8')!=DATA_YAML:raise ValueError('Unexpected experimental YAML or classes')
    reserved=read(root/'metadata/reserved-exclusions.json')
    forbidden_bytes=set(reserved['test_byte_sha256'])|set(reserved['diagnostic_byte_sha256'])
    forbidden_pixels=set(reserved['test_rgb_sha256'])|set(reserved['diagnostic_rgb_sha256'])
    forbidden_groups=set(reserved['test_source_groups'])
    seen_bytes=set();seen_pixels=set();groups=defaultdict(set);counts=Counter();splits=Counter()
    for row in receipt['images']:
        split=row['split'];groups[row['source_group']].add(split)
        if split not in ['train','val'] or row['source_group'] in forbidden_groups:raise ValueError('Reserved source or invalid partition')
        if row['human_verified'] is not False:raise ValueError('No human certification may be invented by this experimental pack')
        ip=inside(root,row['image']);lp=inside(root,row['label'])
        ih=sha(ip)
        if ih!=row['image_sha256'] or sha(lp)!=row['label_sha256']:raise ValueError('Image/label binding changed')
        if ih in seen_bytes or ih in forbidden_bytes:raise ValueError('Duplicate or reserved image')
        seen_bytes.add(ih)
        labels=parse_labels(lp)
        if not labels:raise ValueError('Unconfirmed negative image is not eligible for this experiment')
        counts.update(str(v[0]) for v in labels);splits[split]+=1
        if verify_pixels:
            from PIL import Image,ImageOps
            with Image.open(ip) as image:
                if image.getexif().get(274,1) not in [None,1]:raise ValueError('EXIF normalization unresolved')
                image=ImageOps.exif_transpose(image).convert('RGB')
                if list(image.size)!=[row['width'],row['height']]:raise ValueError('Native dimensions changed')
                pixel=hashlib.sha256(image.tobytes()).hexdigest()
            if pixel!=row['rgb_sha256'] or pixel in forbidden_pixels or pixel in seen_pixels:raise ValueError('Duplicate/reserved/changed decoded image')
            seen_pixels.add(pixel)
    if any(len(values)>1 for values in groups.values()):raise ValueError('A source collection crosses partitions')
    if dict(splits)!=receipt['partition_images']:raise ValueError('Partition counts changed')
    expected_images={row['image'] for row in receipt['images']}
    expected_labels={row['label'] for row in receipt['images']}
    if {p.relative_to(root).as_posix() for p in (root/'images').rglob('*') if p.is_file()}!=expected_images:raise ValueError('Image tree differs from declared partitions')
    if {p.relative_to(root).as_posix() for p in (root/'labels').rglob('*.txt')}!=expected_labels:raise ValueError('Label tree differs from declared partitions')
    return {'mode':MODE,'structural_ok':True,'experimental_data_usable':True,'strict_training_ready':False,
            'images':dict(splits),'boxes_by_class':dict(counts),'source_groups':len(groups),
            'reserved_test_images_in_package':0,'annotations_status':'provisional','signatures_generated':0,
            'quality_or_licensing_certified_by_human':False,'training_performed':False}

def extract_verified(archive,destination,expected_archive_sha,expected_manifest_sha):
    archive=Path(archive);destination=Path(destination)
    if sha(archive)!=expected_archive_sha:raise ValueError('Wrong/corrupt ZIP; notebook and dataset must come from the same delivery')
    if destination.exists():
        return audit(destination,expected_manifest_sha)
    with zipfile.ZipFile(archive) as z:
        data=z.read('FILES_SHA256.json')
        if hashlib.sha256(data).hexdigest()!=expected_manifest_sha:raise ValueError('Untrusted ZIP file manifest')
        expected=json.loads(data)['files'];seen=set()
        for info in z.infolist():
            name=info.filename;fold=name.casefold()
            inside(destination,name)
            if info.is_dir() or fold in seen or stat.S_ISLNK(info.external_attr>>16):raise ValueError('Unsafe archive member/collision')
            if name not in expected and name!='FILES_SHA256.json':raise ValueError('Unlisted archive member')
            seen.add(fold)
        if {i.filename for i in z.infolist()}!=set(expected)|{'FILES_SHA256.json'}:raise ValueError('Archive is incomplete')
        # Preflight all names before creating a new destination; existing data are never overwritten.
        destination.mkdir(parents=True,exist_ok=False)
        for info in z.infolist():
            target=inside(destination,info.filename);target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(info) as source,target.open('xb') as output:shutil.copyfileobj(source,output,1024*1024)
    return audit(destination,expected_manifest_sha)

class DriveBackup:
    """Copy changed run outputs after saved epochs; never silently ignore I/O errors."""
    def __init__(self,local_run,drive_run):
        self.local=Path(local_run).resolve();self.remote=Path(drive_run).resolve();self.fingerprints={};self.hashes={};self.last_epoch=None
        if self.local==self.remote or self.local in self.remote.parents or self.remote in self.local.parents:raise ValueError('Local and remote run directories must be separate')
        self.remote.mkdir(parents=True,exist_ok=True)

    def _copy(self,source,relative):
        target=inside(self.remote,relative);target.parent.mkdir(parents=True,exist_ok=True)
        temporary=target.with_name(target.name+'.uploading-'+uuid.uuid4().hex)
        expected=sha(source)
        shutil.copyfile(source,temporary)
        if sha(temporary)!=expected:raise IOError('Drive copy checksum mismatch: '+relative)
        os.replace(temporary,target)
        self.hashes[relative]=expected

    def sync(self,event='manual',epoch=None):
        if not self.local.exists():return
        copied=[]
        try:
            for source in sorted(self.local.rglob('*')):
                if not source.is_file():continue
                if source.is_symlink():raise IOError('Unexpected run symlink')
                relative=source.relative_to(self.local).as_posix()
                fingerprint=(source.stat().st_size,source.stat().st_mtime_ns)
                if self.fingerprints.get(relative)==fingerprint:continue
                self._copy(source,relative);self.fingerprints[relative]=fingerprint;copied.append(relative)
            if epoch is not None:self.last_epoch=int(epoch)
            receipt={'event':event,'epoch_zero_based':self.last_epoch,'copied_at_utc':datetime.now(timezone.utc).isoformat(),
                     'mode':MODE,'annotation_status':'provisional','files_sha256':self.hashes,'copied_this_event':copied}
            temp=self.remote/('BACKUP_RECEIPT.json.uploading-'+uuid.uuid4().hex)
            dump(temp,receipt);os.replace(temp,self.remote/'BACKUP_RECEIPT.json')
        except Exception as error:
            raise RuntimeError('Automatic Drive backup failed. Training stops rather than claim a saved checkpoint: '+str(error)) from error

    def on_saved_epoch(self,trainer):
        self.local=Path(trainer.save_dir).resolve()
        self.sync('on_model_save',int(trainer.epoch))

    def on_epoch_end(self,trainer):
        self.local=Path(trainer.save_dir).resolve()
        optimizer=getattr(trainer,'optimizer',None)
        dump(self.local/'experiment-metadata/effective-epoch-settings.json',{
            'epoch_one_based':int(trainer.epoch)+1,
            'effective_batch_size':getattr(trainer,'batch_size',None),
            'argument_batch':getattr(getattr(trainer,'args',None),'batch',None),
            'loader_batch_size':getattr(getattr(trainer,'train_loader',None),'batch_size',None),
            'gradient_accumulation':getattr(trainer,'accumulate',None),
            'optimizer':type(optimizer).__name__ if optimizer is not None else None,
            'group_learning_rates':[float(g['lr']) for g in getattr(optimizer,'param_groups',[])]})
        self.sync('on_fit_epoch_end',int(trainer.epoch))

    def on_end(self,trainer):
        self.local=Path(trainer.save_dir).resolve()
        self.sync('on_train_end',int(trainer.epoch))

def iou(a,b):
    width=max(0,min(a[2],b[2])-max(a[0],b[0]));height=max(0,min(a[3],b[3])-max(a[1],b[1]))
    intersection=width*height
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union>0 else 0.0

def match_counts(predictions,references,threshold=.5):
    """Class-aware maximum-cardinality matching, deterministic IoU-ordered edges.

    predictions/references are (class_id, XYXY) pairs already confidence-filtered.
    Counts at this fixed threshold are separate from Ultralytics AP curves.
    """
    output={str(cls):{'TP':0,'FP':0,'FN':0} for cls in range(3)}
    for cls in range(3):
        pred=[b for c,b in predictions if c==cls];gt=[b for c,b in references if c==cls]
        edges=[sorted([j for j,b in enumerate(gt) if iou(a,b)>=threshold],key=lambda j:(-iou(a,gt[j]),j)) for a in pred]
        assigned={}
        def augment(p,visited):
            for g in edges[p]:
                if g in visited:continue
                visited.add(g)
                if g not in assigned or augment(assigned[g],visited):assigned[g]=p;return True
            return False
        for p in range(len(pred)):augment(p,set())
        tp=len(assigned);output[str(cls)]={'TP':tp,'FP':len(pred)-tp,'FN':len(gt)-tp}
    return output

def score_counts(counts):
    tp,fp,fn=(counts[k] for k in ['TP','FP','FN'])
    return {**counts,'Precision':tp/(tp+fp) if tp+fp else None,'Recall':tp/(tp+fn) if tp+fn else None,
            'F1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}

def fixed_validation(model,root,output,device=0):
    """Run only when explicitly called in Colab; uses provisional Validation only."""
    import csv
    root=Path(root);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest=read(root/'EXPERIMENTAL_MANIFEST.json');rows=[r for r in manifest['images'] if r['split']=='val']
    by_name={Path(r['image']).name:r for r in rows};seen=set();counts={str(k):Counter(TP=0,FP=0,FN=0) for k in range(3)}
    per_image=[]
    for result in model.predict(source=[str(root/r['image']) for r in rows],stream=True,imgsz=640,
                                conf=.25,iou=.45,device=device,verbose=False,save=False):
        name=Path(result.path).name
        if name not in by_name or name in seen:raise ValueError('Unexpected/repeated validation result')
        row=by_name[name];seen.add(name);w=row['width'];h=row['height']
        gt=[]
        for cls,x,y,bw,bh in parse_labels(root/row['label']):gt.append((cls,[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]))
        predictions=[]
        if result.boxes is not None:
            predictions=[(int(c),list(map(float,b))) for c,b in zip(result.boxes.cls.cpu().tolist(),result.boxes.xyxy.cpu().tolist())]
        measured=match_counts(predictions,gt,.5)
        for cls,values in measured.items():counts[cls].update(values)
        per_image.append({'image':name,**{f'{CLASSES[c]}_{k}':v for c,s in measured.items() for k,v in s.items()}})
    if seen!=set(by_name):raise ValueError('Some validation images were not evaluated')
    metrics=[{'class':CLASSES[k],**score_counts(dict(values))} for k,values in counts.items()]
    total={k:sum(v[k] for v in counts.values()) for k in ['TP','FP','FN']}
    metrics.append({'class':'global_micro',**score_counts(total)})
    report={'mode':MODE,'reference_status':'provisional_not_human_certified','split':'val','images':len(rows),
            'confidence':.25,'nms_iou':.45,'matching_iou':.50,'matching':'class-aware maximum-cardinality; IoU-ordered edges',
            'metrics':metrics,'final_independent_test_used':False}
    dump(output/'validation-fixed-threshold-PRELIMINARY.json',report)
    for name,data in [('validation-fixed-threshold-PRELIMINARY.csv',metrics),('validation-per-image-PRELIMINARY.csv',per_image)]:
        with (output/name).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    return report
