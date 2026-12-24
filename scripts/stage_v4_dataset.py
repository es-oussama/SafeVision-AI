"""Stage a reversible, provisional V4 dataset; never import a detector or train.

The historical ZIP and public source labels remain intact. Source IDs supplied by
the new publisher are image IDs, not verified capture sessions. Thus even a
structurally clean 70/15/15 split is only a candidate, never a sealed final test.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import html
import io
import json
import math
from pathlib import Path
import random
import re
import shutil
import stat
import zipfile

from PIL import Image, ImageDraw, ImageFont, ImageOps

from audit_detection_dataset import file_sha256, image_metrics, parse_data_yaml, safe_member

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'datasets/v4_20261213'
NAMES = {0: 'Hardhat', 1: 'Person', 2: 'Safety Vest'}
PUBLIC_SHA = 'e5817aa9c73f33e525d76ca6bc6af4e4eac9dcea9bcfef1cfd1a71c09fbc1232'
PUBLIC_NAMES = {0: 'helmet', 1: 'gloves', 2: 'vest', 3: 'boots', 4: 'goggles',
                5: 'Person', 6: 'no_helmet', 7: 'no_goggle', 8: 'no_gloves',
                9: 'no_boots', 10: 'forklift', 11: 'no_vest'}
PUBLIC_MAPPING = {0: 0, 5: 1, 2: 2}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def table(path, rows, fields=None):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def parse_labels(text, nc, tolerance=1e-6):
    """Fail closed on bad labels. Do not clip, drop or repair them silently."""
    boxes = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(('YOLO field count', line_number))
        cls = int(fields[0])
        if str(cls) != fields[0] or not 0 <= cls < nc:
            raise ValueError(('class ID', line_number))
        x, y, w, h = map(float, fields[1:])
        if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
            raise ValueError(('nonfinite or nonpositive box', line_number))
        if min(x-w/2, y-h/2) < -tolerance or max(x+w/2, y+h/2) > 1+tolerance:
            raise ValueError(('out of image', line_number))
        boxes.append({'class_id': cls, 'xywh': [x, y, w, h], 'line': line_number,
                      'original_row': line})
    return boxes


def remap_labels(text):
    mapped, decisions = [], []
    for box in parse_labels(text, 12, tolerance=1e-5):
        target = PUBLIC_MAPPING.get(box['class_id'])
        x,y,w,h=box['xywh']
        x1,y1,x2,y2=x-w/2,y-h/2,x+w/2,y+h/2
        clipped=[max(0,x1),max(0,y1),min(1,x2),min(1,y2)]
        changed = max(0,-x1,-y1,x2-1,y2-1)>1e-12
        corrected=[(clipped[0]+clipped[2])/2,(clipped[1]+clipped[3])/2,
                   clipped[2]-clipped[0],clipped[3]-clipped[1]]
        decisions.append({**box, 'source_class': PUBLIC_NAMES[box['class_id']],
                          'target_class_id': target,
                          'coordinate_action': 'clip_subpixel_decimal_rounding_to_visible_image' if changed and target is not None else 'unchanged',
                          'derived_xywh': corrected if changed and target is not None else box['xywh'],
                          'reason': 'numeric_mapping_semantics_pending_review' if target is not None
                          else 'outside_the_three_requested_classes_original_retained'})
        if target is not None:
            # Source decimals produce <=5e-6 boundary overruns in this pinned
            # archive. Only these subpixel rounding cases are clipped, logged,
            # and re-encoded. Larger errors fail closed; originals stay intact.
            coords = ' '.join(f'{v:.10f}' for v in corrected) if changed else ' '.join(box['original_row'].split()[1:])
            mapped.append(str(target) + ' ' + coords)
    return '\n'.join(mapped) + ('\n' if mapped else ''), decisions


def safe_extract(z, destination):
    destination.mkdir(parents=True, exist_ok=False)
    seen = set()
    for info in z.infolist():
        if info.is_dir():
            continue
        name = safe_member(info.filename)
        if not name or name.casefold() in seen or stat.S_ISLNK(info.external_attr >> 16):
            raise ValueError(('Unsafe/duplicate ZIP member', info.filename))
        seen.add(name.casefold())
        target = (destination / name).resolve()
        if not target.is_relative_to(destination.resolve()):
            raise ValueError('Archive traversal')
        target.parent.mkdir(parents=True, exist_ok=True)
        with z.open(info) as source, target.open('xb') as out:
            shutil.copyfileobj(source, out)


class Groups:
    def __init__(self, ids):
        self.parent = {x: x for x in ids}

    def find(self, x):
        while x != self.parent[x]:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x, y):
        a, b = sorted([self.find(x), self.find(y)])
        self.parent[b] = a


def split_groups(rows, seed=42):
    """Keep whole supplied/provisional groups together, before any augmentation."""
    groups = defaultdict(list)
    for row in rows:
        groups[row['source_group']].append(row)
    target = {'train': round(.70*len(rows)), 'val': round(.15*len(rows))}
    target['test'] = len(rows)-sum(target.values())
    ordered = list(groups.items())
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=lambda pair: -len(pair[1]))
    counts = Counter()
    assignment = {}
    for group, items in ordered:
        # Largest remaining absolute quota; deterministic tie order.
        split = max(target, key=lambda k: target[k]-counts[k])
        assignment[group] = split
        counts[split] += len(items)
    return assignment, target, dict(counts)


def relative_box(box, width, height):
    x, y, w, h = box['xywh']
    return [(x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height]


def overlay_svg(path, image_href, width, height, boxes):
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                f'<image href="{html.escape(image_href, quote=True)}" width="{width}" height="{height}"/>']
    colors = ['#fbbf24', '#38bdf8', '#4ade80']
    fontsize = max(12, width/80)
    for b in boxes:
        x1, y1, x2, y2 = relative_box(b, width, height)
        c = colors[b['class_id']]
        elements.append(f'<rect x="{x1:.2f}" y="{y1:.2f}" width="{x2-x1:.2f}" height="{y2-y1:.2f}" fill="none" stroke="{c}" stroke-width="{max(2,width/700):.2f}"/>')
        elements.append(f'<text x="{x1:.2f}" y="{max(fontsize,y1):.2f}" font-size="{fontsize:.2f}" fill="{c}" stroke="#000" stroke-width=".3">{html.escape(NAMES[b["class_id"]])}</text>')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(elements)+ '</svg>', encoding='utf-8')


def main():
    assert BASE.is_relative_to(ROOT) and BASE.is_dir()
    candidate = BASE / 'candidate'
    assert not candidate.exists(), 'Versioned output already exists; do not overwrite it.'
    archive = BASE / 'supplemental/construction-ppe-official.zip'
    assert file_sha256(archive) == PUBLIC_SHA
    print('Verifying and extracting the pinned public archive...', flush=True)
    with zipfile.ZipFile(archive) as z:
        conf = parse_data_yaml(z.read('construction-ppe/data.yaml').decode())
        assert conf['names'] == PUBLIC_NAMES, 'Unexpected release/class mapping'
        publisher_manifest = [json.loads(s) for s in z.read('construction-ppe/manifest.jsonl').decode().splitlines() if s.strip()]
        assert len(publisher_manifest) == 1000
        assert 'Attribution 4.0 International' in z.read('construction-ppe/LICENSE.txt').decode()
        expected_label_sha = {i.filename:hashlib.sha256(z.read(i)).hexdigest() for i in z.infolist() if '/labels/' in i.filename and not i.is_dir()}
        raw_destination=BASE/'supplemental/raw'
        if raw_destination.exists():
            # Resumption after a failed strict check: never overwrite raw files.
            expected={safe_member(i.filename) for i in z.infolist() if not i.is_dir()}
            actual={p.relative_to(raw_destination).as_posix() for p in raw_destination.rglob('*') if p.is_file()}
            assert expected==actual and all(not p.is_symlink() for p in raw_destination.rglob('*'))
            for n in ['LICENSE.txt','README.md','data.yaml','manifest.jsonl']:
                assert (raw_destination/'construction-ppe'/n).read_bytes()==z.read('construction-ppe/'+n)
        else:
            safe_extract(z,raw_destination)
    raw = BASE / 'supplemental/raw/construction-ppe'
    candidate.mkdir()
    (BASE / 'analysis').mkdir(exist_ok=True)
    (BASE / 'quarantine').mkdir(exist_ok=True)

    # These files are an exclusion registry, never annotation/training input.
    diag_path = ROOT / 'outputs/v4-preparation-20261213/annotation-pack'
    diagnostic = json.loads((diag_path/'manifest.json').read_text(encoding='utf-8'))
    diagnostic_rows = []
    for item in diagnostic['images']:
        content = (diag_path/'images'/item['image_file']).read_bytes()
        assert hashlib.sha256(content).hexdigest() == item['file_sha256']
        _, _, pixel_sha, dhash = image_metrics(content, True, True)
        diagnostic_rows.append({**item, 'pixel_sha256_audit': pixel_sha, 'dhash64': dhash,
                                'excluded_from': ['train','val','test'], 'reason': 'previously_used_diagnostic_and_entire_source_clip'})
    exclusions = {'status': 'mandatory', 'diagnostic_count': len(diagnostic_rows),
                  'source_clips': sorted({x['source_video_sha256'] for x in diagnostic_rows}),
                  'images': diagnostic_rows,
                  'scope': 'All 30 images AND all derivatives of their three complete source videos; hash checks cannot identify every transformed derivative.'}
    dump(BASE/'analysis/diagnostic-exclusions.json', exclusions)
    forbidden_bytes = {x['file_sha256'] for x in diagnostic_rows}
    forbidden_pixels = {x['pixel_sha256_audit'] for x in diagnostic_rows}

    legacy_report = json.loads((ROOT/'outputs/v4-preparation-20261213/dataset-audit/report.json').read_text())
    review = json.loads((BASE/'review/ai-visual-review.json').read_text(encoding='utf-8'))
    cases = json.loads((BASE/'review/manifest.json').read_text(encoding='utf-8'))['cases']
    case_for = {c['original_image']: c['case_id'] for c in cases}
    legacy_rows = []
    for r in legacy_report['records']:
        ip, lp = BASE/'legacy-working'/r['image'], BASE/'legacy-working'/r['label']
        assert file_sha256(ip) == r['sha256'] and file_sha256(lp) == r['label_sha256']
        # Legacy training was already augmented into mosaics, with unknown tile
        # parents. Do not randomly redistribute those composites as new sources.
        reasons = ['legacy_original_capture_and_image_rights_not_documented_in_zip']
        if r['split'] == 'train':
            reasons.append('historical_training_preaugmentation_unknown_parent_images')
        if r['image'] in case_for:
            reasons.append('flagged_annotation_pending_human_review')
        if r['sha256'] in forbidden_bytes or r['pixel_sha256'] in forbidden_pixels:
            reasons.append('diagnostic_exclusion_match')
        stem = re.split(r'\.rf\.', Path(r['image']).stem)[0]
        family = re.split(r'[-_]\d+(?:_jpg|_png)?$', stem)[0] if re.search(r'(?i)(mp4|mov|youtube)',stem) else stem
        legacy_rows.append({'image':r['image'], 'label':r['label'], 'image_sha256':r['sha256'],
            'label_sha256':r['label_sha256'], 'old_split':r['split'], 'case_id':case_for.get(r['image'],''),
            'heuristic_family':family, 'conservative_group':'legacy-unresolved-mosaic-parent-pool',
            'decision':'quarantine_intact', 'reasons':';'.join(reasons), 'human_verified':False})
    table(BASE/'quarantine/legacy-inventory.csv', legacy_rows)
    table(BASE/'review/review-156.csv', ({k: (';'.join(v) if isinstance(v,list) else v) for k,v in r.items()} for r in review['cases']))

    rows, all_decisions, quality_issues, helmet_candidates = [], [], [], []
    supplied_ids = set()
    for idx, item in enumerate(publisher_manifest, 1):
        filename, old_split = item['file'], item['split']
        assert filename == Path(filename).name and filename not in supplied_ids and old_split in ('train','val')
        supplied_ids.add(filename)
        ip = raw/'images'/old_split/filename
        lp = raw/'labels'/old_split/Path(filename).with_suffix('.txt')
        image_bytes, original_label = ip.read_bytes(), lp.read_text(encoding='utf-8')
        sha = hashlib.sha256(image_bytes).hexdigest()
        assert sha == item['sha256'], filename
        w, h, pixels, dhash = image_metrics(image_bytes, True, True)
        if item.get('width') is not None:
            assert (w,h) == (item['width'],item['height']), filename
        assert file_sha256(lp)==expected_label_sha['construction-ppe/'+lp.relative_to(raw).as_posix()]
        source_boxes = parse_labels(original_label, 12,tolerance=1e-5)
        assert len(source_boxes) == item['annotations'], filename
        mapped, decisions = remap_labels(original_label)
        boxes = parse_labels(mapped, 3)
        all_decisions.extend({'image':filename, **d} for d in decisions)
        counts = Counter(b['class_id'] for b in boxes)
        item_reasons = ['capture_session_and_real_vs_generated_origin_not_supplied_per_image']
        if counts[2]:
            item_reasons.append('vest_definition_includes_shirts_and_jackets_human_harmonization_required')
        if not boxes:
            item_reasons.append('empty_after_target_filter_not_confirmed_negative')
        if sha in forbidden_bytes or pixels in forbidden_pixels:
            item_reasons.append('diagnostic_exclusion_match')
        with Image.open(io.BytesIO(image_bytes)) as im:
            rgb = ImageOps.exif_transpose(im).convert('RGB')
            lum = rgb.convert('L').resize((32,32)).tobytes()
            brightness = sum(lum)/len(lum)
            target_decisions=[d for d in decisions if d['target_class_id'] is not None]
            for box_index,b in enumerate(boxes):
                if b['class_id'] == 0:
                    xyxy = relative_box(b,w,h)
                    patch = rgb.crop(tuple([max(0,int(xyxy[0])),max(0,int(xyxy[1])),min(w,math.ceil(xyxy[2])),min(h,math.ceil(xyxy[3]))])).convert('L').resize((12,12))
                    mean = sum(patch.tobytes())/144
                    helmet_candidates.append({'image':filename,'source_line':target_decisions[box_index]['line'],
                        'crop_mean_luminance':round(mean,2),'bbox_xyxy':xyxy,
                        'interpretation':'sampling_heuristic_NOT_verified_dark_helmet'})
        rows.append({'id':Path(filename).stem, 'filename':filename,'old_split':old_split,
            'sha256':sha,'label_original_sha256':file_sha256(lp),'pixel_sha256':pixels,'dhash64':dhash,
            'width':w,'height':h,'brightness':round(brightness,2),'mapped_label':mapped,
            'boxes':boxes,'class_counts':dict(counts),'source_file':str(ip),
            'source_group':Path(filename).stem,'source_group_verified':False,
            'min_person_height_at_640':min((b['xywh'][3]*h*640/max(w,h) for b in boxes if b['class_id']==1),default=None),
            'review_reasons':item_reasons,'human_verified':False})
        if idx % 100 == 0:
            print(f'Validated {idx}/1000 new images and source annotations',flush=True)
    # Whole-image hashes: retain their limits explicitly. Source IDs alone do not
    # certify the independence of shoots/scenes or generated variants.
    groups = Groups(r['id'] for r in rows)
    serial_batch=[r for r in rows if re.fullmatch(r'ultralytics-ppe-nov2026-\d+',r['id'])]
    for r in serial_batch[1:]:
        groups.union(serial_batch[0]['id'],r['id'])
    exact = defaultdict(list)
    for r in rows:
        exact[r['pixel_sha256']].append(r)
    duplicate_quarantine = set()
    duplicate_groups = []
    for key, group in exact.items():
        if len(group)>1:
            duplicate_groups.append([r['id'] for r in group])
            # Conflicting target labels: quarantine every version, never choose
            # an annotation as the reference based solely on its filename.
            conflict = len({r['mapped_label'] for r in group})>1
            keep = None if conflict else min(r['id'] for r in group)
            for r in group:
                if r['id'] != keep:
                    duplicate_quarantine.add(r['id'])
                groups.union(group[0]['id'],r['id'])
    near_pairs = []
    for i,a in enumerate(rows):
        for b in rows[i+1:]:
            distance = (a['dhash64']^b['dhash64']).bit_count()
            if distance<=2 and a['pixel_sha256']!=b['pixel_sha256']:
                near_pairs.append({'first':a['id'],'second':b['id'],'dhash_hamming':distance,
                                   'status':'candidate_similarity_not_confirmed_duplicate'})
                groups.union(a['id'],b['id'])
    legacy_pixels = {r['pixel_sha256'] for r in legacy_report['records']}
    cross_legacy = [r['id'] for r in rows if r['pixel_sha256'] in legacy_pixels]
    diagnostic_similar = []
    for r in rows:
        for d in diagnostic_rows:
            distance = (r['dhash64']^d['dhash64']).bit_count()
            if distance<=2:
                diagnostic_similar.append({'candidate':r['id'],'diagnostic':d['image_file'],'hamming':distance})
    quarantined_new = []
    included = []
    diagnostic_similar_ids = {x['candidate'] for x in diagnostic_similar}
    for r in rows:
        if (r['id'] in duplicate_quarantine or r['id'] in cross_legacy or r['id'] in diagnostic_similar_ids
            or 'diagnostic_exclusion_match' in r['review_reasons']):
            quarantined_new.append({'id':r['id'],'reasons':'duplicate_or_diagnostic_overlap_pending_review','original_retained':True})
        else:
            r['source_group'] = 'public-provisional-'+groups.find(r['id'])
            included.append(r)
    assignment, targets, actual = split_groups(included)
    split_manifest, box_sizes = [], []
    stats = {'dataset_status':'provisional_not_approved_for_training', 'original_images_retained':len(legacy_rows),
        'original_images_quarantined':len(legacy_rows),'new_images_downloaded':len(rows),
        'new_images_quarantined':len(quarantined_new),'candidate_images':len(included),
        'independent_test_verified_images':0,'provisional_group_count':len(assignment),
        'source_groups_verified':False,'seed':42,'target_split_counts':targets,'actual_split_counts':actual,
        'public_serial_batch_grouped_conservatively':len(serial_batch),
        'source_box_rounding_fixes_in_derived_labels':sum(d['coordinate_action']!='unchanged' for d in all_decisions),
        'diagnostic_images_excluded':len(diagnostic_rows),'diagnostic_sources_excluded':len(exclusions['source_clips']),
        'class_names':NAMES,'splits':{},'human_verified_images':0,
        'new_exact_pixel_duplicate_groups':len(duplicate_groups),'new_near_pairs_hamming_le_2':len(near_pairs),
        'new_vs_legacy_exact_pixel_matches':len(cross_legacy),'new_vs_diagnostic_near_candidates':len(diagnostic_similar)}
    for split in ('train','val','test'):
        (candidate/'images'/split).mkdir(parents=True)
        (candidate/'labels'/split).mkdir(parents=True)
        stats['splits'][split] = {'images':0,'boxes':0,'classes':Counter(),'empty_labels_unverified':0}
    for r in included:
        split = assignment[r['source_group']]
        ip = candidate/'images'/split/r['filename']
        lp = candidate/'labels'/split/Path(r['filename']).with_suffix('.txt')
        shutil.copyfile(r['source_file'],ip)
        lp.write_text(r['mapped_label'],encoding='utf-8',newline='\n')
        st = stats['splits'][split]
        st['images']+=1; st['boxes']+=len(r['boxes']); st['classes'].update(r['class_counts'])
        st['empty_labels_unverified']+=int(not r['boxes'])
        split_manifest.append({'image_relpath':ip.relative_to(candidate).as_posix(),
            'label_relpath':lp.relative_to(candidate).as_posix(),'split':split,
            'image_sha256':r['sha256'],'label_sha256':file_sha256(lp),'rgb_sha256':r['pixel_sha256'],
            'source_group':r['source_group'],'duplicate_group':r['source_group'],
            'source_group_verified':False,'reviewer':'','human_verified':False,
            'label_version':'publisher_numeric_remap_draft_v1','confirmed_negative':False,
            'source_dataset':'Ultralytics Construction-PPE November 2026','source_split':r['old_split'],
            'license':'CC-BY-4.0','image_origin':'real_or_generated_unspecified',
            'review_reasons':';'.join(r['review_reasons'])})
        overlay_svg(candidate/'preview'/f'{r["id"]}.svg',f'../images/{split}/{r["filename"]}',r['width'],r['height'],r['boxes'])
        for b in r['boxes']:
            xywh=b['xywh']; scale=640/max(r['width'],r['height'])
            box_sizes.append({'image':r['filename'],'split':split,'class_id':b['class_id'],
                'width_at_640':xywh[2]*r['width']*scale,'height_at_640':xywh[3]*r['height']*scale,
                'sqrt_area_at_640':math.sqrt(xywh[2]*r['width']*xywh[3]*r['height'])*scale})
    table(candidate/'split-manifest.csv',split_manifest)
    table(BASE/'analysis/box-sizes-640.csv',box_sizes)
    dump(BASE/'analysis/statistics.json',stats)
    dump(BASE/'analysis/duplicate-and-leakage-checks.json',{
        'pixel_duplicate_groups_new':duplicate_groups,'near_pairs_new':near_pairs,
        'new_legacy_exact_pixel_matches':cross_legacy,'new_diagnostic_near_candidates':diagnostic_similar,
        'pairwise_new_comparisons':len(rows)*(len(rows)-1)//2,
        'legacy_groups_old_cross_split_hints_file':'outputs/v4-preparation-20261213/dataset-audit/source-family-review.json',
        'limitations':['dHash <=2 is a conservative candidate search, not proof of semantic uniqueness.',
            'Whole-image hashes do not reconstruct transformed tiles of historical mosaics.',
            'No per-image real/generated flag, capture date, creator, shoot/clip ID in public manifest.',
            'The public test partition is a reserve candidate, NOT a sealed independent deployment test.']})
    dump(BASE/'quarantine/new-inventory.json',quarantined_new)
    with (BASE/'analysis/annotation-mapping-decisions.jsonl').open('w',encoding='utf-8') as f:
        for row in all_decisions:
            f.write(json.dumps(row,ensure_ascii=False)+'\n')
    table(BASE/'analysis/public-image-inventory.csv',({k:v for k,v in r.items() if k not in
        ('mapped_label','boxes','class_counts','review_reasons')} | {'classes':json.dumps(r['class_counts']),
        'review_reasons':';'.join(r['review_reasons'])} for r in rows))
    table(BASE/'review/supplement-human-review.csv',({'id':r['id'],'split':assignment.get(r['source_group'],'quarantine'),
        'capture_source_group':'','real_or_generated':'unknown','hardhat_color':'unknown','orientation':'unknown',
        'occlusion':'unknown','truncation':'unknown','vest_semantics_approved':False,
        'confirmed_negative':False,'human_verified':False,'reviewer':'','notes':''} for r in rows))
    helmet_candidates.sort(key=lambda x:(x['crop_mean_luminance'],x['image']))
    table(BASE/'review/dark-helmet-sampling-heuristic.csv',({**r,'bbox_xyxy':json.dumps(r['bbox_xyxy'])} for r in helmet_candidates))

    yaml = ('# PROVISIONAL: source/semantic review incomplete; test is not independent.\n'
            'train: images/train\nval: images/val\ntest: images/test\nnc: 3\n'
            'names:\n  0: Hardhat\n  1: Person\n  2: Safety Vest\n')
    (candidate/'data.yaml').write_text(yaml,encoding='utf-8')
    (candidate/'ATTRIBUTION.md').write_text(
        '# Attribution\n\nUltralytics Construction-PPE Dataset, Ultralytics team, November 2026. '
        'Images and annotations: CC BY 4.0.\n\n'
        '[Dataset](https://docs.ultralytics.com/datasets/detect/construction-ppe/) · '
        '[Licence](https://creativecommons.org/licenses/by/4.0/)\n\n'
        'Modifications: class IDs 0 helmet → 0 Hardhat, 5 Person → 1 Person, 2 vest → 2 Safety Vest; '
        'nine other classes omitted from the derived three-class labels only, with every decision logged; '
        'new provisional grouped partition; image pixels unchanged. Vest semantics still require human review. '
        'No human review or real/generated provenance is certified by SafeVision.\n',encoding='utf-8')
    shutil.copyfile(raw/'LICENSE.txt',candidate/'LICENSE-source-CC-BY-4.0.txt')
    receipt = {'status':'not_ready','dataset_version':'v4_20261213_candidate_public1000',
        'annotation_policy':'visible portions; true helmets; actual safety vests, not shirts/jackets/harness alone',
        'approved_by':None,'approved_at':None,'class_names':{str(k):v for k,v in NAMES.items()},
        'source_groups_reviewed':False,'exact_duplicate_conflicts_resolved':not bool(duplicate_groups),
        'near_duplicate_candidates_reviewed':not bool(near_pairs),'annotation_review_complete':False,
        'missing_labels_resolved_or_confirmed_negative':not any(not r['boxes'] for r in included),
        'independent_test_sealed':False,'diagnostic_30_excluded_from_training':True,
        'diagnostic_source_provenance_exclusion_verified':False,
        'audit_has_no_unresolved_blocking_issues':False,
        'dataset_yaml_sha256':file_sha256(candidate/'data.yaml'),
        'split_manifest_sha256':file_sha256(candidate/'split-manifest.csv'),
        'audit_report_sha256':None,
        'blocking_issues':['capture_group_provenance_unverified','real_vs_generated_origin_unverified',
            'vest_semantics_broader_than_user_definition','labels_not_verified_locally_by_humans',
            'independent_final_test_not_sealed','full_source_video_exclusion_cannot_be_certified_from_anonymous_ids'],
        'training_performed':False}
    dump(candidate/'release-checklist.json',receipt)
    review_summary = Counter(r['finding'] for r in review['cases'] if r['case_id'].startswith('E'))
    dump(BASE/'review/summary.json',{'empty_labels_visual_review':dict(review_summary),
        'multiclass_cases_reviewed':10,'human_verified':0,'all_original_annotations_preserved':True,
        'automatic_annotation_deletions':0})
    make_galleries(candidate,included,review['cases'],cases)
    make_sample_sheets(included,helmet_candidates,BASE/'review/supplement-sample')
    make_plots(stats,box_sizes,dict(review_summary))
    print(json.dumps(stats,ensure_ascii=False,indent=2),flush=True)


STYLE = '<style>body{font:16px system-ui;margin:24px;background:#f3f6fa;color:#14213d}h1{font-size:26px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:14px}article{background:white;border:1px solid #ccd4e1;padding:14px;border-radius:8px}img{width:100%;height:300px;object-fit:contain;background:#0b1020}small{color:#42546d}label{margin-right:12px}input{padding:8px;margin:12px 0}a{color:#1454bd}</style>'


def make_galleries(candidate,rows,reviews,cases):
    case_for={r['case_id']:r for r in cases}
    cards=[]
    for r in reviews:
        c=case_for[r['case_id']]
        src=f'overlays/{r["case_id"]}.svg' if r['case_id'].startswith('M') else f'images/{r["case_id"]}.jpg'
        cards.append(f'<article data-key="{html.escape(r["case_id"]+" "+r["finding"])}"><h2>{r["case_id"]} · {r["finding"]}</h2><a href="{src}"><img loading="lazy" src="{src}" alt="{r["case_id"]}"></a><p>{html.escape(r["note"])}</p><small>{html.escape(c["original_image"])}<br>Brouillon IA · vérification humaine requise · original conservé</small></article>')
    filter_js='<script>document.querySelector("input").oninput=e=>document.querySelectorAll("article").forEach(a=>a.hidden=!a.dataset.key.toLowerCase().includes(e.target.value.toLowerCase()))</script>'
    (BASE/'review/index.html').write_text('<!doctype html><meta charset="utf-8"><title>Revue des 156 cas V4</title>'+STYLE+'<h1>156 cas examinés — brouillons IA</h1><p>Aucune signature humaine. Les boîtes affichées sont celles du dataset original, pas de nouvelles annotations.</p><input placeholder="Filtrer : E035, ambiguous, taxonomy…"><main>'+''.join(cards)+'</main>'+filter_js,encoding='utf-8')
    cards=[]
    for r in rows:
        cards.append(f'<article data-key="{html.escape(r["id"])}"><small>{r["id"]}</small><a href="preview/{r["id"]}.svg"><img loading="lazy" src="preview/{r["id"]}.svg" alt="Labels du fournisseur remappés"></a><p>{html.escape(str(r["class_counts"]))}</p><small>Labels fournisseur provisoires · Person bleu, Hardhat jaune, Vest vert. Origine et définition des gilets à vérifier.</small></article>')
    (candidate/'gallery.html').write_text('<!doctype html><meta charset="utf-8"><title>Candidat V4</title>'+STYLE+'<h1>Dataset V4 candidat — non approuvé</h1><p>1 000 images publiques au départ. Ce jeu contient des images réelles et générées selon le fournisseur, sans statut individuel fourni. La partition test reste provisoire.</p><input placeholder="Filtrer par identifiant source"><main>'+''.join(cards)+'</main>'+filter_js,encoding='utf-8')


def make_sample_sheets(rows,helmets,out):
    out.mkdir(parents=True)
    by_name={r['filename']:r for r in rows}
    selected=[]
    for h in helmets:
        if h['image'] not in selected:
            selected.append(h['image'])
        if len(selected)==6: break
    distant=sorted((r for r in rows if r['min_person_height_at_640'] is not None),key=lambda r:r['min_person_height_at_640'])
    for r in distant:
        if r['filename'] not in selected: selected.append(r['filename'])
        if len(selected)==12: break
    for r in sorted(rows,key=lambda r:hashlib.sha256(r['filename'].encode()).hexdigest()):
        if r['filename'] not in selected: selected.append(r['filename'])
        if len(selected)==18: break
    manifest=[]
    for start in range(0,len(selected),6):
        canvas=Image.new('RGB',(1280,2052),'white');draw=ImageDraw.Draw(canvas)
        for j,name in enumerate(selected[start:start+6]):
            r=by_name[name]; col=j%2; row=j//2; ox=col*640;oy=row*684
            with Image.open(r['source_file']) as im:
                im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((640,640))
                canvas.paste(im,(ox+(640-im.width)//2,oy+44+(640-im.height)//2))
            draw.text((ox+4,oy+3),f'S{start+j+1:02d} · {name[:42]}',fill='black',font=ImageFont.load_default(14))
            draw.text((ox+4,oy+23),f'{r["width"]} x {r["height"]} · fournisseur / non vérifié',fill='black',font=ImageFont.load_default(14))
            manifest.append({'sample_id':f'S{start+j+1:02d}','image':name,
                'selection':'dark_crop_heuristic' if start+j<6 else 'small_person_heuristic' if start+j<12 else 'deterministic_variety',
                'contact_sheet':f'sample-{start//6+1:02d}.jpg','human_verified':False})
        canvas.save(out/f'sample-{start//6+1:02d}.jpg',quality=93)
    dump(out/'manifest.json',manifest)


def make_plots(stats,box_sizes,review_counts):
    import os
    os.environ.setdefault('MPLCONFIGDIR',str(BASE/'analysis/.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=BASE/'analysis/plots';out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'figure.dpi':140,'font.family':'DejaVu Sans'})
    fig,ax=plt.subplots(figsize=(9,4.5));splits=['train','val','test'];colors=['#f4b942','#2677cf','#1b9b72']
    import numpy as np
    for i,(c,name) in enumerate(NAMES.items()):
        ax.bar(np.arange(3)+(i-1)*.25,[stats['splits'][s]['classes'].get(c,0) for s in splits],width=.24,label=name,color=colors[i])
    ax.set_xticks(range(3),['Train','Validation','Test candidat']);ax.set_ylabel('Boîtes du fournisseur remappées');ax.set_title('V4 provisoire : supports par classe (aucune précision mesurée)');ax.legend();fig.tight_layout();fig.savefig(out/'class-counts.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    labels=['Train','Validation','Test candidat'];vals=[stats['actual_split_counts'].get(s,0) for s in splits]
    bars=ax.bar(labels,vals,color=['#2677cf','#1b9b72','#b17e27']);ax.bar_label(bars);ax.set_ylabel('Images');ax.set_title('Partition provisoire avant augmentation — sources à confirmer');fig.tight_layout();fig.savefig(out/'split-counts.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.5))
    for c,name in NAMES.items():
        ax.hist([b['sqrt_area_at_640'] for b in box_sizes if b['class_id']==c],bins=[0,8,16,32,64,128,256,640],alpha=.5,label=name)
    ax.set_xscale('symlog',linthresh=8);ax.set_xlabel('Racine de surface des boîtes après letterbox à 640 (px)');ax.set_ylabel('Boîtes');ax.set_title('Tailles des objets — aucune boîte supprimée sur sa taille');ax.legend();fig.tight_layout();fig.savefig(out/'object-sizes-640.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.5));labels=list(review_counts);bars=ax.barh(labels,[review_counts[x] for x in labels],color='#2677cf');ax.bar_label(bars);ax.set_xlabel('Images à annotation vide');ax.set_title('Revue visuelle IA des 146 fichiers vides — à vérifier humainement');fig.tight_layout();fig.savefig(out/'empty-label-review.png');plt.close(fig)


if __name__ == '__main__':
    main()
