"""Recover a public unaugmented V1 subset, explicitly not Roboflow V30.

Download data ZIP/README files only. Never execute remote dataset Python code.
"""
from datetime import datetime,timezone
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

from prepare_v4_quality_review import BASE
from stage_v4_dataset import safe_extract

REPO='keremberke/construction-safety-object-detection'

if __name__=='__main__':
 dest=BASE/'legacy-parent-v1-public';dest.mkdir(parents=True,exist_ok=True)
 opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 def get(url):
  return opener.open(urllib.request.Request(url,headers={'User-Agent':'SafeVision-AI academic data-quality preparation/1.0'}),timeout=60)
 with get('https://huggingface.co/api/datasets/'+REPO) as r:meta=json.load(r)
 rev=meta['sha'];records=[]
 for name in ['README.md','README.dataset.txt','README.roboflow.txt','data/train.zip','data/valid.zip','data/test.zip']:
  p=dest/Path(name).name;assert not p.exists()
  url=f'https://huggingface.co/datasets/{REPO}/resolve/{rev}/{name}'
  with get(url) as response,p.open('xb') as f:
   total=0;h=hashlib.sha256()
   for chunk in iter(lambda:response.read(1024*1024),b''):
    total+=len(chunk);assert total<500*1024**2;f.write(chunk);h.update(chunk)
  record={'repo_member':name,'local_file':p.name,'sha256':h.hexdigest(),'bytes':total}
  if p.suffix=='.zip':
   with zipfile.ZipFile(p) as z:
    assert z.testzip() is None;record['members']=len(z.namelist());safe_extract(z,dest/p.stem)
  records.append(record);print(json.dumps(record),flush=True)
 record={'source_url':'https://huggingface.co/datasets/'+REPO,'revision':rev,
  'original_source':'https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/1',
  'license_declared':'CC-BY-4.0','source_images_expected':398,'augmentation':'none according to source README',
  'is_v30':False,'training_performed':False,'downloaded_at_utc':datetime.now(timezone.utc).isoformat(),'files':records}
 (dest/'provenance.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
