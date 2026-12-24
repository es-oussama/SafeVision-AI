"""Apply reversible source-group refinements after AI visual review; no training."""
from collections import Counter
import csv
import json
from pathlib import Path
import shutil

from PIL import Image,ImageOps,ImageDraw,ImageFont

from stage_v4_dataset import BASE, NAMES, dump, table, make_plots, file_sha256, parse_labels, overlay_svg


def load_csv(path):
    return list(csv.DictReader(path.open(encoding='utf-8-sig',newline='')))


def main():
    candidate=BASE/'candidate'
    initial=candidate/'split-manifest.initial.csv'
    assert not initial.exists(), 'Refinement is already applied; do not repeat it.'
    manifest=candidate/'split-manifest.csv'
    rows=load_csv(manifest)
    samples=json.loads((BASE/'review/supplement-sample/manifest.json').read_text())
    selected={r['sample_id']:r['image'] for r in samples}
    ids=[selected['S03'],selected['S11']]
    related=[r for r in rows if Path(r['image_relpath']).name in ids]
    assert len(related)==2
    # Deliberately conservative grouping: similar wind farm scene, no assertion
    # that its actual creator/capture session has been established.
    new_group='public-visual-windfarm-S03-S11-pending-provenance'
    changes=[]
    shutil.copyfile(manifest,initial)
    shutil.copyfile(BASE/'analysis/statistics.json',BASE/'analysis/statistics-initial.json')
    for r in related:
        before=dict(r)
        for column,kind in [('image_relpath','images'),('label_relpath','labels')]:
            old=(candidate/r[column]).resolve()
            new=(candidate/kind/'test'/old.name).resolve()
            assert old.is_relative_to(candidate.resolve()) and new.is_relative_to(candidate.resolve())
            assert old.is_file()
            if old!=new:
                assert not new.exists()
                old.rename(new)
            r[column]=new.relative_to(candidate).as_posix()
        r['split']='test';r['source_group']=new_group;r['duplicate_group']=new_group
        r['review_reasons']+=';similar_windfarm_scene_grouped_conservatively_by_AI_not_human_verified'
        svg=candidate/'preview'/(Path(r['image_relpath']).stem+'.svg')
        text=svg.read_text(encoding='utf-8').replace('../images/val/','../images/test/')
        svg.write_text(text,encoding='utf-8')
        changes.append({'before':before,'after':dict(r)})
    table(manifest,rows)
    override={'reason':'S03 and S11 show very similar wind-turbine work areas; grouping is precautionary, capture provenance remains unverified.',
              'members':ids,'source_group':new_group,'human_verified':False,'applied_to_candidate':True,'changes':changes}
    dump(BASE/'review/source-group-refinement.json',override)
    leaks=json.loads((BASE/'analysis/duplicate-and-leakage-checks.json').read_text())
    leaks['visual_similar_scene_groups']=[{k:override[k] for k in ('members','source_group','reason','human_verified')}]
    dump(BASE/'analysis/duplicate-and-leakage-checks.json',leaks)

    stats=json.loads((BASE/'analysis/statistics.json').read_text())
    stats['provisional_group_count']=len({r['source_group'] for r in rows})
    stats['actual_split_counts']=dict(Counter(r['split'] for r in rows))
    stats['visual_similar_scene_groups_kept_together']=1
    stats['splits']={s:{'images':0,'boxes':0,'classes':Counter(),'empty_labels_unverified':0} for s in ('train','val','test')}
    for r in rows:
        b=parse_labels((candidate/r['label_relpath']).read_text(),3)
        st=stats['splits'][r['split']];st['images']+=1;st['boxes']+=len(b)
        st['classes'].update(x['class_id'] for x in b);st['empty_labels_unverified']+=int(not b)
    dump(BASE/'analysis/statistics.json',stats)
    sizes=load_csv(BASE/'analysis/box-sizes-640.csv')
    by_filename={Path(r['image_relpath']).name:r for r in rows}
    for b in sizes:
        b['split']=by_filename[b['image']]['split']
        b['class_id']=int(b['class_id']);b['sqrt_area_at_640']=float(b['sqrt_area_at_640'])
    table(BASE/'analysis/box-sizes-640.csv',sizes)
    qa=load_csv(BASE/'review/supplement-human-review.csv')
    for r in qa:
        if r['id'] in {Path(n).stem for n in ids}:r['split']='test'
    table(BASE/'review/supplement-human-review.csv',qa)
    receipt=json.loads((candidate/'release-checklist.json').read_text())
    receipt['split_manifest_sha256']=file_sha256(manifest)
    receipt['vest_semantics_review_complete']=False
    receipt['test_real_only_verified']=False
    receipt['dataset_version']='v4_20261213_candidate_public1000_r2'
    dump(candidate/'release-checklist.json',receipt)
    summary=json.loads((BASE/'review/summary.json').read_text())
    make_plots(stats,sizes,summary['empty_labels_visual_review'])
    finish_review_outputs()
    print(json.dumps({'source_groups':stats['provisional_group_count'],
                      'actual_split_counts':stats['actual_split_counts'],'source_refinements':len(changes),
                      'human_reviews_created':0,'annotations_deleted':0},indent=2))


def finish_review_outputs():
    # Original and proposed correction views are separate. Draft additions are
    # not inserted into the actual historical or candidate dataset labels.
    proposals=json.loads((BASE/'review/annotations-correction-proposals.json').read_text())
    for r in proposals['proposals']:
        if r['action']!='add_box_proposal':continue
        x1,y1,x2,y2=r['bbox_xyxy_visible_draft']
        b={'class_id':1,'xywh':[(x1+x2)/1280,(y1+y2)/1280,(x2-x1)/640,(y2-y1)/640]}
        overlay_svg(BASE/'review/draft-corrections'/(r['case_id']+'.svg'),
                    '../images/'+r['case_id']+'.jpg',640,640,[b])
    previews=BASE/'review/curated-intake-previews';previews.mkdir(exist_ok=True)
    background=BASE/'supplemental/background-intake'
    for p in sorted(background.glob('*.jpg')):
        with Image.open(p) as im:
            im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((1100,850))
            im.save(previews/p.name,quality=94)
    empty=json.loads((BASE/'review/supplement-empty/manifest.json').read_text())
    dump(BASE/'review/supplement-empty/ai-review.json',{
        'status':'AI draft','human_verified':False,
        'items':[{**r,'finding':'negative_candidate','note':'Chariot élévateur sans conducteur et décor ; pas de classe cible identifiable sur les planches. La répétition du même type de chariot justifie le regroupement du lot.'} for r in empty]})
if __name__=='__main__':main()
