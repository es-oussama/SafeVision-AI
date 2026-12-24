"""Small, attributed public-photo intake for targeted dataset quality review.

Category membership is a sampling aid, not an annotation. No image is inserted
into training or called a confirmed negative by this downloader.
"""
from datetime import datetime,timezone
import hashlib
import html
import json
from pathlib import Path
import re
import time
import urllib.request
import urllib.parse
import urllib.error

from prepare_v4_quality_review import BASE

API='https://commons.wikimedia.org/w/api.php'
CATEGORIES=[('Women wearing black hard hats',2,'black_helmet'),('Blue hard hats',6,'dark_helmet_candidate'),
            ('Construction workers',6,'worker_back_occlusion_candidate'),
            ('Interiors of warehouses',7,'industrial_background_candidate'),
            ('Interiors of factories',5,'industrial_background_candidate')]

if __name__=='__main__':
 dest=BASE/'enrichment/commons-intake';dest.mkdir(parents=True,exist_ok=True)
 opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 def request(url):
  return opener.open(urllib.request.Request(url,headers={'User-Agent':'SafeVisionAI-University-DataAudit/1.0 (public image license research)'}),timeout=60)
 def query(params):
  with request(API+'?'+urllib.parse.urlencode({'action':'query','format':'json',**params})) as r:return json.load(r)
 def plain(value):return html.unescape(re.sub('<[^>]+>',' ',str(value))).strip()
 rows=[];events=[];seen=set()
 for cat,limit,purpose in CATEGORIES:
  try:
   data=query({'list':'categorymembers','cmtitle':'Category:'+cat,'cmtype':'file','cmlimit':50})
   titles=[x['title'] for x in data.get('query',{}).get('categorymembers',[])]
   selected=0
   for title in titles:
    if selected>=limit:break
    if title in seen:continue
    seen.add(title)
    try:
     data=query({'prop':'imageinfo','titles':title,'iiprop':'url|size|sha1|extmetadata','iiextmetadatalanguage':'en'})
     info=next(iter(data['query']['pages'].values())).get('imageinfo',[{}])[0]
     ext={k:plain(v.get('value','')) for k,v in info.get('extmetadata',{}).items()}
     license=ext.get('LicenseShortName','')
     if not re.match(r'^(CC0|CC BY(?:-SA)? [1234]\.|Public domain)',license):continue
     if info.get('size',10**10)>15*1024**2 or min(info.get('width',0),info.get('height',0))<400:continue
     if not info.get('url','').lower().endswith(('.jpg','.jpeg','.png')):continue
     if re.search(r'(?i)(AI.generated|AI generated|midjourney|stable.diffusion)',ext.get('Categories','')+' '+ext.get('ImageDescription','')):continue
     iid=f'C{len(rows)+1:03d}';suffix=Path(urllib.parse.urlparse(info['url']).path).suffix.lower()
     p=dest/(iid+suffix)
     assert not p.exists()
     with request(info['url']) as r:
      content=r.read(15*1024**2+1);assert len(content)<=15*1024**2
     assert hashlib.sha1(content).hexdigest()==info['sha1']
     p.write_bytes(content)
     rows.append({'id':iid,'file':p.name,'title':title,'source_page':info['descriptionurl'],
       'download_url':info['url'],'creator':ext.get('Artist',''),'credit':ext.get('Credit',''),
       'license':license,'license_url':ext.get('LicenseUrl',''),'description':ext.get('ImageDescription',''),
       'source_date_description':ext.get('DateTimeOriginal',''),'categories':ext.get('Categories',''),
       'width':info['width'],'height':info['height'],'sha256':hashlib.sha256(content).hexdigest(),
       'downloaded_at_utc':datetime.now(timezone.utc).isoformat(),'sampling_category':cat,'sampling_purpose':purpose,
       'human_verified':False,'objects_verified':False,'negative_confirmed':False,'partition':'intake_pending_review'})
     selected+=1
     (dest/'manifest.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
     print(json.dumps({'downloaded':iid,'category':cat,'license':license}),flush=True)
     time.sleep(.5)
    except Exception as e:
     events.append({'title':title,'error_type':type(e).__name__,'http_status':e.code if isinstance(e,urllib.error.HTTPError) else None})
     if isinstance(e,urllib.error.HTTPError) and e.code in (403,429):break
   events.append({'category':cat,'files_listed':len(titles),'downloaded':selected})
  except Exception as e:
   events.append({'category':cat,'error_type':type(e).__name__,'http_status':e.code if isinstance(e,urllib.error.HTTPError) else None})
   if isinstance(e,urllib.error.HTTPError) and e.code in (403,429):break
 (dest/'fetch-log.json').write_text(json.dumps({'downloaded':len(rows),'events':events,'training_performed':False},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps({'downloaded_total':len(rows),'events':events},ensure_ascii=False),flush=True)
