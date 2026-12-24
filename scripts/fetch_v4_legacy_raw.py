"""Retrieve the existing public, unaugmented parent dataset, never create a run.

Only a Roboflow API key already in the user's named training notebook may be
used, for that same service. Credentials/signed URLs are never printed or saved.
"""
import ast
from datetime import datetime,timezone
import hashlib
import json
import sys
from pathlib import Path
import urllib.parse
import urllib.request
import urllib.error
import zipfile

from prepare_v4_quality_review import BASE

PUBLIC='https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/30'
API='https://api.roboflow.com/roboflow-universe-projects/construction-site-safety/30/yolov8'
NOTEBOOK=Path('D:/ETUDES/EMSI/3 EME ANNEE IIR/vision ordinateur/SafeVision_AI_Training_ipynb.ipynb')

def existing_key():
    nb=json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    for c in nb['cells']:
        if c.get('cell_type')!='code':continue
        try:tree=ast.parse(''.join(c['source']))
        except SyntaxError:continue
        for node in ast.walk(tree):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='Roboflow':
                for kw in node.keywords:
                    if kw.arg=='api_key' and isinstance(kw.value,ast.Constant) and isinstance(kw.value.value,str):
                        return kw.value.value
    return None


def main():
    destination=BASE/'legacy-raw-parent';destination.mkdir(parents=True,exist_ok=True)
    output=destination/'construction-site-safety-v30-yolov8.zip'
    assert not output.exists()
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    record={'source_page':PUBLIC,'requested_existing_version':30,'format':'yolov8',
            'training_performed':False,'new_dataset_version_created':False,'started_at_utc':datetime.now(timezone.utc).isoformat()}
    payload=None
    # Anonymous access first. Existing account authentication is opt-in only.
    for auth in ([False,True] if '--allow-stored-key' in sys.argv else [False]):
        key=existing_key() if auth else None
        if auth and not key:record['credential_available_in_named_notebook']=False;break
        url=API+('?' + urllib.parse.urlencode({'api_key':key}) if key else '')
        req=urllib.request.Request(url,headers={'User-Agent':'SafeVision-AI academic dataset recovery/1.0'})
        try:
            with opener.open(req,timeout=45) as response:payload=json.load(response)
            record['authenticated_existing_key_used']=bool(key)
            break
        except urllib.error.HTTPError as e:
            record['api_http_status_authenticated' if auth else 'api_http_status_public']=e.code
        except Exception as e:
            record['api_error_type']=type(e).__name__
    if not payload:
        record['status']='raw_export_unavailable_no_data_modified'
    else:
        export=payload.get('export',{})
        link=export.get('link') or export.get('url')
        if not isinstance(link,str):
            record['status']='no_existing_export_link_returned'
        else:
            parsed=urllib.parse.urlparse(link)
            allowed=('roboflow.com','googleapis.com','cloudfront.net','roboflow.io')
            assert parsed.scheme=='https' and any(parsed.hostname==d or parsed.hostname.endswith('.'+d) for d in allowed)
            record['download_host']=parsed.hostname
            part=output.with_suffix('.zip.partial')
            total=0;digest=hashlib.sha256()
            try:
                with opener.open(urllib.request.Request(link,headers={'User-Agent':'SafeVision-AI academic dataset recovery/1.0'}),timeout=90) as response,part.open('xb') as f:
                    for chunk in iter(lambda:response.read(1024*1024),b''):
                        total+=len(chunk);assert total<2*1024**3
                        f.write(chunk);digest.update(chunk)
                        if total%(32*1024**2)==0:print(f'Downloaded {total//(1024**2)} MiB of the parent export',flush=True)
                with zipfile.ZipFile(part) as z:
                    assert z.testzip() is None
                    record['archive_files']=len(z.namelist())
                    record['metadata_members']=[n for n in z.namelist() if Path(n).name.lower().startswith(('readme','data.yaml'))]
                part.rename(output)
                record.update(status='downloaded_verified_zip',bytes=total,sha256=digest.hexdigest())
            except Exception as e:
                record['status']='download_not_completed';record['error_type']=type(e).__name__
                if isinstance(e,urllib.error.HTTPError):record['download_http_status']=e.code
    (destination/'fetch-provenance.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':main()
