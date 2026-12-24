"""Acceptance checks on actual prepared artifacts, without loading any model."""
from collections import Counter
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile

from finalize_v4_quality import BASE, OLD, ROOT, read, read_csv, dump, file_sha256
from validate_v4_quality_release import inspect, inside, truth
from package_v4_quality import frozen


def main():
    results=[]
    def check(name,fn):
        detail=fn()
        results.append({'check':name,'passed':True,'detail':detail})
        print('PASS '+name,flush=True)
    def coverage():
        d=read(BASE/'review/vest-decisions.json')
        assert len(d)==1810 and len({r['review_id'] for r in d})==1810
        assert len({r['image_review_id'] for r in d})==800
        assert all(r['human_verified'] is False for r in d)
        assert Counter(r['decision'].startswith('exclude_') for r in d)[True]==68
        assert sum(r['decision'].startswith('ambiguous_') for r in d)==290
        cov=read(BASE/'review/coverage.json')
        assert cov['ai_visual_review_completed'] is True and cov['human_review_completed'] is False
        return '1810 regions / 800 images, all draft; 2799 legacy triage pages explicitly logged'
    check('actual_visual_review_coverage_and_honest_status',coverage)
    def corrections():
        log=read_csv(BASE/'review/proposed-corrections.csv');assert len(log)==68
        by={}
        for r in log:
            key=(r['image'],int(r['source_line']));assert key not in by
            by[key]=r
        for r in read_csv(BASE/'candidate/all-images-register.csv'):
            name=Path(r['image_relpath']).name
            original=BASE/'candidate/publisher-labels-original'/Path(name).with_suffix('.txt')
            before=original.read_text().splitlines();after=(BASE/'candidate'/r['label_relpath']).read_text().splitlines()
            expected=[]
            for n,line in enumerate(before,1):
                decision=by.get((name,n))
                if decision:
                    assert line==decision['original_row'] and line.split()[0]=='2'
                else:expected.append(line)
            assert expected==after
            assert file_sha256(original)==r['source_label_sha256']
        return '999 source label copies intact; only 68 justified class-2 rows differ in derived files; all H/P rows preserved'
    check('source_preservation_and_exact_correction_log',corrections)
    def partition():
        allrows=read_csv(BASE/'candidate/all-images-register.csv');active=read_csv(BASE/'candidate/split-manifest.csv')
        held={r['image_relpath'] for r in allrows if r['split']=='hold'}
        expected=read(BASE/'quality-summary.json')['partition_images']
        assert len(allrows)==999 and len(active)==sum(expected[k] for k in ['train','val','development_reserve']) and len(held)==expected['hold']
        assert not held.intersection(r['image_relpath'] for r in active)
        assert all(int(r['ambiguous_vest_regions'])==0 and int(r['draft_boxes'])>0 for r in active)
        return inspect(BASE/'candidate',structural=True)
    check('structural_integrity_and_hold_exclusion',partition)
    def strict():
        try:inspect(BASE/'candidate',structural=False)
        except ValueError as e:
            assert 'NOT READY FOR TRAINING' in str(e)
            return 'Strict refusal observed on the actual preparation pack'
        raise AssertionError('Draft was incorrectly accepted')
    check('strict_gate_refuses_unreviewed_data',strict)
    def paths():
        for p in ['../escape.jpg','C:/escape.jpg','images/x.jpg:stream','//server/share/file','/absolute/file']:
            try:inside(BASE/'candidate',p)
            except ValueError:pass
            else:raise AssertionError('Unsafe path accepted: '+p)
        assert not truth('False') and not truth('yes') and not truth(1)
        return 'Traversal, absolute/UNC/ADS paths and misleading booleans refused'
    check('release_gate_path_and_boolean_safety',paths)
    def annotations():
        for folder,expected in [('annotation-pack',800),('full-annotation-pack',999),('recovery-annotation-pack',398)]:
            p=read(BASE/folder/'annotations-ai-draft.json');assert len(p['items'])==expected
            assert p['classes']=={'0':'Hardhat','1':'Person','2':'Safety Vest'}
            for r in p['items']:
                assert r['annotation_status']=='draft'
                assert all(r[k] is None for k in ['annotator','annotated_at','reviewer','reviewed_at','confirmed_empty','all_visible_target_objects_reviewed'])
                assert r['person_equipment_relations'] is None
                for b in r['objects']:
                    x,y,x2,y2=b['bbox']
                    assert 0<=x<x2<=r['width'] and 0<=y<y2<=r['height']
                    assert 'truncated' not in b['attributes']
        return '800 / 999 / 398 drafts; no signatures, invented absence or person-equipment relation'
    check('annotation_boxes_and_no_human_fabrication',annotations)
    def js_contract():
        js='''const fs=require('fs'),path=require('path');const base=process.argv[1];for(const dir of ['annotation-pack','full-annotation-pack','recovery-annotation-pack']){const core=require(path.join(base,dir,'annotation.js'));const d=JSON.parse(fs.readFileSync(path.join(base,dir,'annotations-ai-draft.json'),'utf8'));if(core.validateDocument(d,d)!==true)throw Error('contract failed');let refused=false;try{core.validateDocument(d,d,true)}catch(e){refused=true}if(!refused)throw Error('strict draft accepted');console.log(dir+': valid draft / strict refusal');}'''
        r=subprocess.run(['node','-e',js,str(BASE)],capture_output=True,text=True,encoding='utf-8')
        assert r.returncode==0,r.stderr
        return r.stdout.strip()
    check('existing_annotation_JS_contract_and_strict_refusal',js_contract)
    def raw():
        rows=read(BASE/'recovery-parent-draft/reuse-status.json');assert len(rows)==398
        assert all(r['eligible_for_training'] is False and r['eligible_for_final_test'] is False and r['human_verified'] is False for r in rows)
        empty=[r for r in rows if not r['draft_label_rows']]
        assert len(empty)==242 and all(r['confirmed_empty'] is False for r in empty)
        legacy=read(BASE/'legacy-recovery/register.json')
        assert len(legacy)==2799 and all(r['permanent_exclusion'] is False for r in legacy)
        return 'All 398 recovered files held for reannotation; 242 empty files not certified negative; 2799 legacy files recoverable'
    check('raw_and_historical_recovery_never_becomes_false_negatives',raw)
    def leakage():
        r=read(BASE/'leakage/summary.json')
        assert r['images_compared']==4200 and r['exact_duplicate_groups_by_method']=={}
        assert r['near_duplicate_candidates_hamming_le_2']==58
        assert r['source_group_cross_partition_conflicts']=={} and r['diagnostic_exact_or_pixel_matches']==[]
        assert r['group_independence_certified'] is False
        return r
    check('duplicate_and_diagnostic_exclusion_results',leakage)
    def notebook():
        nb=read(BASE/'notebook/SafeVision_V4_Quality_640_Colab.ipynb')
        codes=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
        assert all(c['execution_count'] is None and c['outputs']==[] for c in nb['cells'] if c['cell_type']=='code')
        env={}
        with contextlib.redirect_stdout(io.StringIO()):
            for i,code in enumerate(codes):exec(compile(code,f'<colab-cell-{i}>','exec'),env)
        assert env['DATA_READY'] is False
        assert all(env[k] is False for k in env if k.startswith('RUN_'))
        assert not any(k in sys.modules for k in ['torch','ultralytics'])
        env['RUN_TRAIN']=True
        train=next(code for code in codes if 'if RUN_TRAIN:' in code)
        try:exec(compile(train,'<blocked-training-cell>','exec'),env)
        except AssertionError as e:assert 'Revue des données' in str(e)
        else:raise AssertionError('Training was not blocked')
        assert not any(k in sys.modules for k in ['torch','ultralytics'])
        return 'All default branches executed locally with no install/mount/extract/model/train; forced RUN_TRAIN refused before ML import'
    check('inert_notebook_and_training_bypass_refusal',notebook)
    def archive():
        count=len(read_csv(BASE/'candidate/split-manifest.csv'))
        p=BASE/f'bundles/v4-quality-candidate-{count}-DRAFT-20261214.zip'
        with zipfile.ZipFile(p) as z:
            names=z.namelist()
            assert sum(x.startswith('candidate/images/all/') for x in names)==count
            assert sum(x.startswith('candidate/labels/all/') for x in names)==count
            assert z.testzip() is None
            receipt=json.loads(z.read('candidate/release-checklist.json'))
            assert receipt['status']=='not_ready' and receipt['approved_by'] is None
        nb=read(BASE/'notebook/SafeVision_V4_Quality_640_Colab.ipynb')
        assert file_sha256(p) in ''.join(nb['cells'][1]['source'])
        return {'members':len(names),'crc_ok':True,'notebook_archive_binding_verified':True}
    check('candidate_archive_contents_CRC_and_SHA_binding',archive)
    check('frozen_application_models_and_original_backup',frozen)
    dump(BASE/'verification/automated-checks.json',{'all_passed':True,'checks':results,
        'human_reviews_created':0,'training_performed':False,'model_inference_performed':False,
        'manual_checks_remaining':['Human inspection of original pixels and boxes','Real source/session/licence verification','Real independent test annotation and sealing','Colab GPU training not run']})
    print(f'{len(results)} acceptance checks passed. No model loaded or trained.')


if __name__=='__main__':main()
