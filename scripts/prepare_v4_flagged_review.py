"""Prepare original bytes and existing-label overlays for all156 audit cases."""
from collections import Counter
from datetime import datetime,timezone
import hashlib,json,math,stat,zipfile
from pathlib import Path,PurePosixPath
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'datasets/v4_20261213'
report=json.loads((ROOT/'outputs/v4-preparation-20261213/dataset-audit/report.json').read_text(encoding='utf-8'))
archive=OUT/'original-backup/PPE-Dataset.zip'
records={r['label']:r for r in report['records']}
review=OUT/'review';review.mkdir(exist_ok=False)
for directory in ['images','labels-original','overlays','contact-sheets']:(review/directory).mkdir()
working=OUT/'legacy-working';working.mkdir(exist_ok=False)
def sha(data):return hashlib.sha256(data).hexdigest()
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',13)
items=[]
with zipfile.ZipFile(archive) as z:
    for info in z.infolist():
        if info.is_dir():continue
        member=PurePosixPath(info.filename.replace('\\','/'))
        assert not member.is_absolute() and '..' not in member.parts and not stat.S_ISLNK(info.external_attr>>16)
        target=(working/str(member)).resolve()
        assert target.is_relative_to(working.resolve()) and not target.exists()
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(info))
    for code,prefix in [('empty_label_unreviewed','E'),('same_box_multiple_classes','M')]:
        flags=sorted((f for f in report['flags'] if f['code']==code),key=lambda f:(f['split'],f['path']))
        assert len(flags)==(146 if prefix=='E' else 10)
        for index,flag in enumerate(flags,1):
            row=records[flag['path']];case=f'{prefix}{index:03d}'
            image=z.read(row['image']);label=z.read(row['label'])
            assert sha(image)==row['sha256'] and sha(label)==row['label_sha256']
            (review/'images'/f'{case}.jpg').write_bytes(image)
            (review/'labels-original'/f'{case}.txt').write_bytes(label)
            boxes=[]
            for line in label.decode('utf-8-sig').splitlines():
                if not line.strip():continue
                c,x,y,w,h=map(float,line.split());boxes.append({'class_id':int(c),'bbox':[(x-w/2)*640,(y-h/2)*640,(x+w/2)*640,(y+h/2)*640]})
            rects=[];colors={0:'#d99800',1:'#0879b4',2:'#009269'}
            for number,b in enumerate(boxes,1):
                x1,y1,x2,y2=b['bbox'];col=colors[b['class_id']]
                rects.append(f'<rect x="{x1}" y="{y1}" width="{x2-x1}" height="{y2-y1}" fill="none" stroke="{col}" stroke-width="2"/><text x="{max(0,x1)}" y="{max(14,y1-3)}" fill="{col}" stroke="white" stroke-width=".5" paint-order="stroke" font-size="14">{number}:class{b["class_id"]}</text>')
            svg=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 640"><image href="../images/{case}.jpg" width="640" height="640"/>'+''.join(rects)+'</svg>'
            (review/'overlays'/f'{case}.svg').write_text(svg,encoding='utf-8')
            items.append({'case_id':case,'reason':code,'original_image':row['image'],'original_label':row['label'],
                'old_split':row['split'],'image_sha256':row['sha256'],'label_sha256':row['label_sha256'],
                'boxes_existing':boxes,'review_status':'not_reviewed','human_verified':False})
    for prefix in ['E','M']:
        selected=[i for i in items if i['case_id'].startswith(prefix)]
        for page,start in enumerate(range(0,len(selected),6),1):
            subset=selected[start:start+6];canvas=Image.new('RGB',(1280,2052),'#f5f5f5');pen=ImageDraw.Draw(canvas)
            for index,item in enumerate(subset):
                with Image.open(review/'images'/f'{item["case_id"]}.jpg') as source:im=source.convert('RGB')
                if prefix=='M':
                    d=ImageDraw.Draw(im)
                    for n,b in enumerate(item['boxes_existing'],1):
                        box=b['bbox'];color=colors[b['class_id']]
                        d.rectangle(box,outline=color,width=2);d.text((max(0,box[0]),max(0,box[1]-18)),f'{n}:class{b["class_id"]}',font=small,fill=color,stroke_width=1,stroke_fill='white')
                x=(index%2)*640;y=(index//2)*684
                pen.text((x+5,y+2),item['case_id']+' · '+item['old_split']+' · '+prefix,font=font,fill='black')
                pen.text((x+5,y+25),Path(item['original_image']).name[:72],font=small,fill='black')
                canvas.paste(im,(x,y+44));item['contact_sheet']=f'{prefix}-{page:02d}.jpg'
            canvas.save(review/'contact-sheets'/f'{prefix}-{page:02d}.jpg',quality=95)
(review/'manifest.json').write_text(json.dumps({'created_at_utc':datetime.now(timezone.utc).isoformat(),
    'source_archive':str(archive),'cases':items,'all_original_bytes_preserved':True,
    'images_with_labels_from_existing_dataset_not_verified_ground_truth':True},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'cases':len(items),'sheets':len(list((review/'contact-sheets').glob('*.jpg'))),
    'legacy_working_files':len(list(working.rglob('*.*'))),'human_reviews_created':0}))
