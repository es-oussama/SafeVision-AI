"""Keep a visually suspicious public annotation file intact, outside all splits."""
import csv
import json
from pathlib import Path
import re
import shutil
from collections import Counter

from stage_v4_dataset import BASE, dump, table, file_sha256, parse_labels, make_plots
from refine_v4_dataset_review import load_csv

if __name__=='__main__':
 c=BASE/'candidate';path=c/'split-manifest.csv';rows=load_csv(path)
 name='source-a1ab2dac8d82e19d65f2e1f41195c33e.jpg'
 flagged=[r for r in rows if Path(r['image_relpath']).name==name]
 assert len(flagged)==1,'Do not apply quarantine twice.'
 row=flagged[0];backup=c/'split-manifest.before-annotation-quarantine.csv';assert not backup.exists()
 shutil.copyfile(path,backup)
 moved=[]
 for column,kind in [('image_relpath','images'),('label_relpath','labels')]:
  src=(c/row[column]).resolve();dest=(BASE/'quarantine/public-draft'/kind/src.name).resolve()
  assert src.is_relative_to(c.resolve()) and dest.is_relative_to((BASE/'quarantine').resolve())
  assert src.is_file() and not dest.exists();dest.parent.mkdir(parents=True,exist_ok=True)
  sha=file_sha256(src);src.rename(dest);assert file_sha256(dest)==sha
  moved.append({'original_candidate_path':row[column],'quarantine_path':dest.relative_to(BASE).as_posix(),'sha256':sha})
 rows=[r for r in rows if r is not row];table(path,rows)
 decision={'id':Path(name).stem,'decision':'quarantine_whole_image_with_all_labels_intact',
  'reason':'AI visual review: three Hardhat boxes coincide exactly with full Person boxes for distant workers; helmet extent is suspect. Review all target labels on the original-resolution image.',
  'source_label_rows_preserved':19,'human_verified':False,'annotations_deleted':0,'files':moved}
 dump(BASE/'quarantine/public-draft/decision.json',decision)
 dump(BASE/'quarantine/new-inventory.json',[decision])
 svg=c/'preview'/f'{Path(name).stem}.svg'
 svg.write_text(svg.read_text(encoding='utf-8').replace('../images/test/'+name,
    '../../quarantine/public-draft/images/'+name),encoding='utf-8')
 gallery=c/'gallery.html';text=gallery.read_text(encoding='utf-8')
 text=re.sub(r'<article data-key="'+re.escape(Path(name).stem)+r'">.*?</article>','',text,flags=re.S)
 gallery.write_text(text,encoding='utf-8')
 stats=json.loads((BASE/'analysis/statistics.json').read_text())
 stats['new_images_quarantined']=1;stats['candidate_images']=len(rows)
 stats['provisional_group_count']=len({r['source_group'] for r in rows})
 stats['actual_split_counts']=dict(Counter(r['split'] for r in rows))
 stats['splits']={s:{'images':0,'boxes':0,'classes':Counter(),'empty_labels_unverified':0} for s in ['train','val','test']}
 for r in rows:
  b=parse_labels((c/r['label_relpath']).read_text(),3);st=stats['splits'][r['split']]
  st['images']+=1;st['boxes']+=len(b);st['classes'].update(x['class_id'] for x in b);st['empty_labels_unverified']+=int(not b)
 dump(BASE/'analysis/statistics.json',stats)
 sizes=[r for r in load_csv(BASE/'analysis/box-sizes-640.csv') if r['image']!=name]
 for r in sizes:r['class_id']=int(r['class_id']);r['sqrt_area_at_640']=float(r['sqrt_area_at_640'])
 table(BASE/'analysis/box-sizes-640.csv',sizes)
 summary=json.loads((BASE/'review/summary.json').read_text())
 make_plots(stats,sizes,summary['empty_labels_visual_review'])
 qa=load_csv(BASE/'review/supplement-human-review.csv')
 for r in qa:
  if r['id']==Path(name).stem:r['split']='quarantine';r['notes']=decision['reason']
 table(BASE/'review/supplement-human-review.csv',qa)
 receipt=json.loads((c/'release-checklist.json').read_text());receipt['split_manifest_sha256']=file_sha256(path)
 receipt['dataset_version']='v4_20261213_candidate_public999_r3';dump(c/'release-checklist.json',receipt)
 dump(BASE/'review/public-new-flags-ai-review.json',{
  'human_verified':False,'status':'AI draft',
  'Q01':decision,
  'Q02_Q03':'Very similar view, same work area and person, with a high-visibility vest in Q02 and without that vest in Q03. Keep both unchanged in one group: similarity is not evidence to erase an equipment-state change.'})
 print(json.dumps({'candidate_images':len(rows),'splits':stats['actual_split_counts'],'annotation_rows_preserved_in_quarantine':19},indent=2))
