"""Fetch two documented, licensed object-only photos for local validation."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    {'file':'unworn-vest.jpg', 'title':'Warnweste gelb-2.jpg',
     'page':'https://commons.wikimedia.org/wiki/File:Warnweste_gelb-2.jpg',
     'url':'https://upload.wikimedia.org/wikipedia/commons/0/02/Warnweste_gelb-2.jpg',
     'author':'Magnus Mertens (User:Magmer); reworked by Otto Schraubinger',
     'license':'CC BY-SA 2.0 DE', 'license_url':'https://creativecommons.org/licenses/by-sa/2.0/de/',
     'role':'object-only vest control; visual inspection required; not benchmark ground truth'},
    {'file':'unworn-hardhat.jpg', 'title':'Occupational Safety Equipment.jpg',
     'page':'https://commons.wikimedia.org/wiki/File:Occupational_Safety_Equipment.jpg',
     'url':'https://upload.wikimedia.org/wikipedia/commons/f/f3/Occupational_Safety_Equipment.jpg',
     'author':'Atlantic Training LLC (Commons credits)',
     'license':'CC BY-SA 3.0', 'license_url':'https://creativecommons.org/licenses/by-sa/3.0/',
     'role':'object-only helmet/gloves/goggles control; visual inspection required; not benchmark ground truth'},
]

def main():
    from PIL import Image
    folder = ROOT/'assets/validation-controls'
    folder.mkdir(exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError('Control folder must be empty; existing evidence is never overwritten.')
    for source in SOURCES:
        request = Request(source['url'], headers={'User-Agent':'SafeVisionAI-University-Validation/1.0 (local reproducible object controls)'})
        with urlopen(request,timeout=20) as response:
            data=response.read(2*1024*1024+1)
        if len(data)>2*1024*1024:
            raise ValueError('Unexpected image size')
        path=folder/source['file']
        path.write_bytes(data)
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            source.update(width=image.width,height=image.height)
        source.update(sha256=hashlib.sha256(data).hexdigest(),size_bytes=len(data),
                      retrieved_at_utc=datetime.now(timezone.utc).isoformat(),modifications='none; original bytes retained')
        print(source['file'],len(data),flush=True)
    (folder/'sources.json').write_text(json.dumps(SOURCES,indent=2),encoding='utf-8')
    credits=['# Validation control photographs','',
        'Original photographs used as object-only controls. No model training uses these files.']
    for source in SOURCES:
        credits.extend(['',f"- **{source['file']}**: [{source['title']}]({source['page']}). {source['author']}. [{source['license']}]({source['license_url']}). Original bytes unchanged."])
    credits.extend(['','Prediction overlays are derived from these photographs; retain these credits and the applicable share-alike license when redistributing them.'])
    (folder/'README.md').write_text('\n'.join(credits)+'\n',encoding='utf-8')

if __name__=='__main__':main()
