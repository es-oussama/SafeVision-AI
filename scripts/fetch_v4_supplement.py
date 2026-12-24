"""Fetch an official public supplemental archive to D:, without extraction/training."""
from datetime import datetime,timezone
import hashlib,json,urllib.request,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'datasets/v4_20261213/supplemental';out.mkdir(parents=True,exist_ok=True)
url='https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip'
target=out/'construction-ppe-official.zip';assert not target.exists()
temporary=out/'construction-ppe-official.zip.partial'
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
started=datetime.now(timezone.utc).isoformat();count=0;h=hashlib.sha256()
with opener.open(urllib.request.Request(url,headers={'User-Agent':'SafeVision-Dataset-Preparation/1.0'}),timeout=45) as response,temporary.open('xb') as f:
    total=response.headers.get('Content-Length');print(json.dumps({'download_started':True,'content_length':total,'destination':str(target)}),flush=True)
    while True:
        data=response.read(1024*1024)
        if not data:break
        f.write(data);h.update(data);count+=len(data)
        assert count<1600*1024*1024,'Unexpectedly large archive; preserve partial file for inspection'
        if count%(64*1024*1024)<1024*1024:print(f'Downloaded {count//(1024*1024)} MiB',flush=True)
with zipfile.ZipFile(temporary) as z:
    assert z.testzip() is None
    files=[i.filename for i in z.infolist() if not i.is_dir()]
    metadata=[n for n in files if any(s in n.lower() for s in ['license','readme','metadata','attribution','data.yaml'])]
temporary.rename(target)
manifest={'source_url':url,'documentation':'https://docs.ultralytics.com/datasets/detect/construction-ppe/',
    'publisher_declared_license':'CC BY 4.0 (verify the actual downloaded release metadata)',
    'started_at_utc':started,'completed_at_utc':datetime.now(timezone.utc).isoformat(),
    'bytes':count,'sha256':h.hexdigest(),'archive_files':len(files),'metadata_members':metadata,'training_performed':False}
(out/'download.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(manifest,ensure_ascii=False),flush=True)
