"""Read public primary-source pages for a new source-separated holdout.

No detector, training, upload, login, access-control bypass or original edit.
"""
from __future__ import annotations
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
import urllib.request
from urllib.parse import urljoin

from PIL import Image

from prepare_v30_intake import BASE,dump

SOURCES=[
 ('swope','https://www.nwk.usace.army.mil/Media/News-Stories/Article/4246642/seeing-is-believing-project-site-visits-provide-valuable-knowledge-sharing-oppo/'),
 ('natomas','https://www.dvidshub.net/image/9052666/natomas-basin-levee-work'),
 ('copyright','https://www.dvidshub.net/about/copyright'),
]

class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[];self.text=[]
    def handle_starttag(self,tag,attrs):
        at=dict(attrs)
        if tag in ['a','img','meta']:
            self.links.append({'tag':tag,**{k:v for k,v in at.items() if k in ['src','href','alt','property','content']}})
    def handle_data(self,data):
        if data.strip():self.text.append(data.strip())

def fetch(key,url):
    folder=BASE/'independent-test/source-evidence';folder.mkdir(parents=True,exist_ok=True)
    dest=folder/(key+'.html')
    if dest.exists():content=dest.read_bytes()
    else:
        request=urllib.request.Request(url,headers={'User-Agent':'SafeVisionDatasetPreparation/1.0 (academic source attribution)'})
        with urllib.request.urlopen(request,timeout=25) as response:
            assert response.status==200;content=response.read()
        dest.write_bytes(content)
    page=Links();page.feed(content.decode('utf-8'))
    dump(folder/(key+'-links.json'),page.links)
    (folder/(key+'-text.txt')).write_text('\n'.join(page.text),encoding='utf-8')
    print(key,len(content),hashlib.sha256(content).hexdigest(),flush=True)
    for link in page.links:
        value=link.get('href',link.get('src',link.get('content','')))
        if any(x in value.lower() for x in ['media.defense.gov','d1ldvf68ux039x','cloudfront','igphoto','photodetails','copyright','image/90526']):
            print(json.dumps(link,ensure_ascii=False),flush=True)
    return page

def download_test_sources():
    """Take every member of three fixed public photo series, without inference.

    A public page representation is used, never the login-protected original.
    All members of a capture series are reserved together, never split.
    """
    series=[
      ('natomas-20250506','https://www.dvidshub.net/image/9052666/natomas-basin-levee-work','Joseph Bruton',6),
      ('louisville-va-20250920','https://www.dvidshub.net/image/9349743/helicopter-lift-louisville-va-medical-center','Michael Maddox',5),
      ('pittsburgh-saw-mill-20251006','https://www.dvidshub.net/image/9409216/rebuilding-resilience-us-army-corps-engineers-restores-flood-protection-project-pittsburghs-west-end','Andrew Byrne',14),
    ]
    out=BASE/'independent-test/images';out.mkdir(parents=True,exist_ok=True)
    intake=[]
    for group,url,creator,expected in series:
        seed=fetch('series-'+group,url)
        members={}
        for link in seed.links:
            value=link.get('href','')
            if re.match(r'/image/\d+/',value):
                absolute=urljoin(url,value)
                # The page's series strip contains the same title slug.
                if absolute.rsplit('/',1)[-1]==url.rsplit('/',1)[-1]:members[int(value.split('/')[2])]=absolute
        members[int(url.split('/')[4])]=url
        assert len(members)==expected,(group,len(members),expected)
        for photoid,page_url in sorted(members.items()):
            key='dvids-'+str(photoid);page=fetch(key,page_url)
            txt='\n'.join(page.text)
            assert 'PUBLIC DOMAIN' in txt and creator in txt
            urls=[l.get('content','') for l in page.links if l.get('property')=='og:image']
            assert len(urls)==1 and urls[0].startswith('https://d1ldvf68ux039x.cloudfront.net/')
            image_url=urls[0];dest=out/(key+'.jpg')
            if not dest.exists():
                req=urllib.request.Request(image_url,headers={'User-Agent':'SafeVisionDatasetPreparation/1.0 (academic source attribution)'})
                with urllib.request.urlopen(req,timeout=25) as response:
                    assert response.status==200 and 'image/' in response.headers.get('Content-Type','')
                    content=response.read(25_000_001)
                assert 1000<len(content)<=25_000_000
                with dest.open('xb') as f:f.write(content)
            content=dest.read_bytes()
            with Image.open(dest) as im:im.verify()
            with Image.open(dest) as im:width,height=im.size
            item={'id':key,'file':dest.name,'image_path':str(dest),'image_relpath':'images/'+dest.name,
                  'source_group':'usace-'+group,'description_page':page_url,'download_url':image_url,
                  'creator':creator,'license':'Public domain status declared by DVIDS; public use notice applies',
                  'license_url':'https://www.dvidshub.net/about/copyright','sha256':hashlib.sha256(content).hexdigest(),
                  'bytes':len(content),'width':width,'height':height,'representation':'unaltered public og:image representation, not the login-protected camera original',
                  'selection':'complete fixed photographic series, selected by subject/provenance without any detector output',
                  'role':'independent_source_test_reserve','human_verified':False,'labels_complete':False,
                  'human_signatures_created':0,'model_inference_performed':False,
                  'source_page_sha256':hashlib.sha256((BASE/'independent-test/source-evidence'/(key+'.html')).read_bytes()).hexdigest()}
            intake.append(item);dump(BASE/'independent-test/intake.json',intake)
            print('DOWNLOADED',key,width,height,len(content),flush=True)
    assert len(intake)==25
    print('All 25 public images acquired in 3 isolated source groups; no detector used.',flush=True)

if __name__=='__main__':
    if '--download' in sys.argv:download_test_sources()
    else:
        for key,url in SOURCES:
            try:fetch(key,url)
            except Exception as error:print(key,type(error).__name__,str(error),flush=True)
