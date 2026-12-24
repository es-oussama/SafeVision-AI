"""Package only an already compiled, strictly verified V4 release.

Never approves sources, manufactures signatures or trains. The preparation
folder cannot be packaged as a certified release by this program.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

WORKSPACE=Path(__file__).resolve().parents[1]
PREPARED=WORKSPACE/'datasets/v4_final_review_20261214'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def build(release,output):
    release=Path(release).resolve();output=Path(output).resolve()
    if WORKSPACE not in release.parents or WORKSPACE not in output.parents:
        raise ValueError('Use paths under D:/SafeVision-AI.')
    if output.exists():raise ValueError('Output archive already exists; use a new name.')
    gate=PREPARED/'colab/validate_v4_quality_release.py'
    checked=subprocess.run([sys.executable,str(gate),'--data-root',str(release/'candidate')],capture_output=True,text=True,encoding='utf-8')
    if checked.returncode:raise ValueError('Mandatory strict gate refused: '+checked.stdout.strip())
    for name in ['candidate-human-export.json','test-human-export.json','source-review-human-export.json','release-validation.json']:
        if not (release/name).is_file():raise ValueError('Only a compiled verified release may be packaged; missing '+name)
    files={str(p.relative_to(release)).replace('\\','/'):p for p in sorted(release.rglob('*')) if p.is_file()}
    files['colab/validate_v4_quality_release.py']=gate
    manifest={'dataset':'SafeVision V4 human-verified release','training_performed':False,'files':{k:sha(p) for k,p in files.items()}}
    manifest_bytes=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for name,p in files.items():z.write(p,name)
        z.writestr('DELIVERY_FILES_SHA256.json',manifest_bytes)
    with zipfile.ZipFile(output) as z:
        bad=z.testzip()
        if bad:raise ValueError('Archive CRC failed: '+bad)
        for name,expected in manifest['files'].items():
            if hashlib.sha256(z.read(name)).hexdigest()!=expected:raise ValueError('Archive member mismatch: '+name)
    receipt={'archive':str(output),'bytes':output.stat().st_size,'archive_sha256':sha(output),
             'manifest_sha256':hashlib.sha256(manifest_bytes).hexdigest(),'members':len(files)+1,
             'strict_gate_passed':True,'crc_and_every_member_sha256_passed':True,'signatures_generated':0,'training_performed':False}
    output.with_suffix('.receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return receipt

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--release',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    try:print(json.dumps(build(a.release,a.output),ensure_ascii=False,indent=2))
    except (ValueError,FileNotFoundError) as e:
        print(json.dumps({'packaged':False,'error':str(e),'signatures_generated':0,'training_performed':False},ensure_ascii=False));raise SystemExit(2)
