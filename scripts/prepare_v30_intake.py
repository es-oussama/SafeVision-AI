"""Preserve, extract and audit the user-provided V30 without any model import."""
from __future__ import annotations
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

from audit_detection_dataset import Source,audit_dataset,save_audit,file_sha256
from stage_v4_dataset import safe_extract

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'datasets/v4_20261214_v30'
PREVIOUS=ROOT/'datasets/v4_20261214_quality'
ARCHIVE=ROOT/'datasets/v30-raw/Construction Site Safety.v30-raw-images_latestversion.yolov8.zip'
EXPECTED='8c625bac61da55a81e89262f9518d5f82cacf058e18b37231c4e4f244e4370b8'


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def main():
    BASE.mkdir(exist_ok=True)
    before=json.loads((PREVIOUS/'preflight.json').read_text(encoding='utf-8'))
    for key in ['application_sha256','weights_sha256']:
        assert all(file_sha256(ROOT/p)==sha for p,sha in before[key].items())
    assert file_sha256(ARCHIVE)==EXPECTED
    retained=['quality-summary.json','candidate/split-manifest.csv','review/vest-decisions.json',
        'bundles/v4-quality-candidate-861-DRAFT-20261214.zip']
    dump(BASE/'preflight.json',{'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'application_sha256':before['application_sha256'],'weights_sha256':before['weights_sha256'],
        'v30_original_archive':str(ARCHIVE),'v30_sha256':EXPECTED,
        'previous_quality_artifacts_sha256':{name:file_sha256(PREVIOUS/name) for name in retained},
        'original_2799_archive_sha256':before['original_archive_sha256'],
        'model_versions_present':['V1','V2','V3'],'V4_not_trained':True,
        'training_performed':False,'model_inference_performed':False})
    backup=BASE/'original-backup/construction-site-safety-v30-yolov8.zip'
    backup.parent.mkdir(exist_ok=True)
    with ARCHIVE.open('rb') as src,backup.open('xb') as dest:shutil.copyfileobj(src,dest)
    assert file_sha256(backup)==EXPECTED
    raw=BASE/'raw-extracted'
    with zipfile.ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
        safe_extract(z,raw)
        members=[{'member':i.filename,'bytes':i.file_size,'sha256':file_sha256(raw/i.filename)}
                 for i in z.infolist() if not i.is_dir()]
    dump(BASE/'original-backup/extraction-manifest.json',{'archive_sha256':EXPECTED,'crc_ok':True,
        'files':members,'source_archive_modified':False,'extracted_originals_modified':False})
    source=Source(ARCHIVE)
    try:
        declared=json.loads(json.dumps(source.config))
        # Roboflow writes ../train/images although these folders are at the ZIP
        # root. Rebase only the in-memory audit configuration, never raw YAML.
        for name,folder in [('train','train'),('val','valid'),('test','test')]:
            assert source.config[name]==f'../{folder}/images'
            source.config[name]=f'{folder}/images'
        report=audit_dataset(source,pixel_hash=True,near_hamming=3,max_near_pairs=10000)
        report['source']['original_declared_config']=declared
        report['source']['effective_path_adjustment']='Roboflow ../split/images rebased at archive root only in memory'
    finally:
        if source.archive:source.archive.close()
    assert report['totals']['images']==717
    names={int(k):v for k,v in report['class_names'].items()}
    assert names[2]=='Hardhat' and names[8]=='Person' and names[11]=='Safety Vest'
    save_audit(report,BASE/'audit/v30-rebased')
    dump(BASE/'source-summary.json',{'archive_sha256':EXPECTED,'crc_ok':True,'images':717,
        'source_classes':names,'target_mapping':{'2':0,'8':1,'11':2},
        'declared_license':'CC-BY-4.0','source_url':'https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/30',
        'no_augmentation_declared':True,'split_images':{k:v['images'] for k,v in report['splits'].items()},
        'totals':report['totals'],'originals_untouched':True,'human_reviews_created':0})
    print(json.dumps({'splits':report['splits'],'totals':report['totals'],
        'duplicate_groups':len(report['duplicate_groups']),'near_pairs':report['near_duplicate_review']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
