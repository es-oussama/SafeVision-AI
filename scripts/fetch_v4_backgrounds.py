"""Download two explicitly licensed public industrial background candidates.

They remain outside all dataset partitions until negative-image review. No human
verification, training, or inference is performed by this script.
"""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import urllib.request
import urllib.parse

BASE=Path(__file__).resolve().parents[1]/'datasets/v4_20261213/supplemental/background-intake'
SOURCES=[
 {'id':'commons-switch-room','title':'Schakelruimte.jpg','creator':'Ger Hagens',
  'license':'CC-BY-4.0','license_url':'https://creativecommons.org/licenses/by/4.0/',
  'description_page':'https://commons.wikimedia.org/wiki/File:Schakelruimte.jpg',
  'source_group':'commons-ger-hagens-c-mine-genk-2025-12-09'},
 {'id':'commons-warehouse','title':'Warehouse_interior_showcasing_organized_shelving_and_packages.jpg',
  'creator':'Shixart1985 / Nenad Stojković','license':'CC-BY-2.0',
  'license_url':'https://creativecommons.org/licenses/by/2.0/',
  'description_page':'https://commons.wikimedia.org/wiki/File:Warehouse_interior_showcasing_organized_shelving_and_packages.jpg',
  'source_group':'commons-nenad-stojkovic-warehouse-2023-07-23'}]


def fetch_sources(sources,destination):
 destination.mkdir(parents=True,exist_ok=True)
 opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 rows=[]
 for r in sources:
  name=r['title'];digest=hashlib.md5(name.encode()).hexdigest()
  url=f'https://upload.wikimedia.org/wikipedia/commons/{digest[0]}/{digest[:2]}/{urllib.parse.quote(name)}'
  request=urllib.request.Request(url,headers={'User-Agent':'SafeVision-AI educational dataset preparation /1.0'})
  path=destination/(r['id']+'.jpg')
  assert not path.exists(), 'Never overwrite existing intake images.'
  with opener.open(request,timeout=90) as response, path.open('xb') as out:
   content=response.read(40*1024*1024+1)
   assert len(content)<40*1024*1024 and response.headers.get_content_type()=='image/jpeg'
   out.write(content)
  rows.append({**r,'download_url':url,'file':path.name,'bytes':len(content),
      'sha256':hashlib.sha256(content).hexdigest(),'downloaded_at_utc':datetime.now(timezone.utc).isoformat(),
      'human_verified':False,'negative_confirmed':False,'split':'quarantine',
      'status':'background_candidate_pending_visual_and_human_review','pixels_modified':False})
  (destination/'sources.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
  print(json.dumps({'downloaded':path.name,'bytes':len(content),'license':r['license']}),flush=True)


if __name__=='__main__':fetch_sources(SOURCES,BASE)
