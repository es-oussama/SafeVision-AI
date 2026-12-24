"""Standalone release gate. Structural validity never certifies human labels.

No ML import or training. Run --structural to inspect the draft. Without that
flag, incomplete review/provenance/test receipts cause a nonzero exit status.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def truth(value):
    return value is True or (isinstance(value,str) and value.strip().lower()=='true')


def inside(root,relative):
    p=PurePosixPath(str(relative).replace('\\','/'))
    if p.is_absolute() or ':' in str(p) or '..' in p.parts:
        raise ValueError('Unsafe dataset path: '+str(relative))
    out=root.joinpath(*p.parts).resolve()
    if root.resolve() not in out.parents:raise ValueError('Path escaped dataset root')
    return out


def boxes(path):
    result=[]
    for number,line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(),1):
        if not line.strip():continue
        v=line.split()
        if len(v)!=5 or v[0] not in ['0','1','2']:raise ValueError(f'Bad class/row {path}:{number}')
        x,y,w,h=map(float,v[1:])
        if not all(math.isfinite(a) for a in [x,y,w,h]) or min(w,h)<=0:
            raise ValueError('Nonfinite/nonpositive box')
        if min(x-w/2,y-h/2)<-1e-6 or max(x+w/2,y+h/2)>1+1e-6:
            raise ValueError('Box outside image')
        result.append((int(v[0]),x,y,w,h))
    if len(set(result))!=len(result):raise ValueError('Exact duplicate annotation rows')
    return result


def inspect(root,structural=False):
    root=Path(root).resolve()
    receipt=json.loads((root/'release-checklist.json').read_text(encoding='utf-8'))
    with (root/'split-manifest.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    blockers=[];grouped=defaultdict(set);seen=set();counts=Counter();images=Counter()
    if not rows:raise ValueError('Empty split manifest')
    if sha(root/'data.yaml')!=receipt['dataset_yaml_sha256'] or sha(root/'split-manifest.csv')!=receipt['split_manifest_sha256']:
        raise ValueError('Dataset configuration/manifest receipt hash mismatch')
    exclusions=json.loads((root/'diagnostic-exclusions.json').read_text(encoding='utf-8'))
    diagnostic_hashes={r['file_sha256'] for r in exclusions['images']}
    diagnostic_pixels={r['pixel_sha256_audit'] for r in exclusions['images']}
    clips=set(exclusions['source_clips'])
    paths_by_split=defaultdict(set)
    for r in rows:
        if r['split'] not in ['train','val','development_reserve','test']:
            raise ValueError('Held/unknown image appeared in active manifest')
        ip,lp=inside(root,r['image_relpath']),inside(root,r['label_relpath'])
        ih=sha(ip)
        if ih!=r['image_sha256'] or sha(lp)!=r['label_sha256']:raise ValueError('Image or label hash mismatch')
        if ih in seen:raise ValueError('Duplicate image bytes across active data')
        seen.add(ih)
        if ih in diagnostic_hashes or r.get('rgb_sha256') in diagnostic_pixels or r.get('source_video_sha256') in clips:
            raise ValueError('Diagnostic image or source video present')
        b=boxes(lp)
        counts.update(str(x[0]) for x in b);images[r['split']]+=1
        paths_by_split[r['split']].add(r['image_relpath'])
        grouped[r['source_group']].add(r['split'])
        if not all(truth(r.get(k)) for k in ['human_verified','full_annotation_review_complete','source_group_verified']):
            blockers.append('incomplete_human_or_source_review')
        if not str(r.get('reviewer','')).strip():blockers.append('reviewer_missing')
        if not b and not truth(r.get('confirmed_negative')):blockers.append('unconfirmed_empty_label')
        if int(r.get('ambiguous_vest_regions',0))>0:blockers.append('unresolved_ambiguous_objects')
        if r['split']=='test' and r.get('image_origin')!='real':blockers.append('final_test_not_verified_real')
    if any(len(v)>1 for v in grouped.values()):raise ValueError('Source group crosses partitions')
    for split in ['train','val','development_reserve']:
        p=root/(split+'.txt')
        if not p.exists() and not paths_by_split[split]:continue
        listed={str(PurePosixPath(x.strip().removeprefix('./'))) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()}
        if listed!=paths_by_split[split]:raise ValueError('Partition list differs from manifest: '+split)
    required=['source_groups_reviewed','annotation_review_complete','vest_semantics_review_complete',
        'missing_labels_resolved_or_confirmed_negative','independent_test_sealed','test_real_only_verified',
        'diagnostic_source_provenance_exclusion_verified','individual_source_rights_reviewed',
        'audit_has_no_unresolved_blocking_issues']
    blockers.extend(k for k in required if not truth(receipt.get(k)))
    if receipt.get('status')!='ready':blockers.append('release_receipt_not_ready')
    if not receipt.get('approved_by') or not receipt.get('approved_at'):blockers.append('release_approval_missing')
    if not images['test']:blockers.append('independent_test_has_no_verified_members')
    blockers=sorted(set(blockers))
    result={'structural_ok':True,'images':dict(images),'boxes_by_class':dict(counts),
        'training_ready':not blockers,'blocking_issues':blockers,'training_performed':False}
    if blockers and not structural:raise ValueError('NOT READY FOR TRAINING: '+', '.join(blockers))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--structural',action='store_true')
    args=parser.parse_args()
    try:print(json.dumps(inspect(args.data_root,args.structural),indent=2))
    except (ValueError,KeyError,FileNotFoundError) as e:
        print(json.dumps({'training_ready':False,'error':str(e)},indent=2));raise SystemExit(2)


if __name__=='__main__':main()
