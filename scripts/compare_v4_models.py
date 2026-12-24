"""Four-model adapter around the existing diagnostic evaluator and CPU pipeline.

The strict/provisional reference validators and matching functions are unchanged.
V4 uses its own experimental registry profile; no training or reserved-test access.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime,timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter,process_time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts import evaluate_human_annotations as core
from scripts import evaluate_preliminary_annotations as preliminary
from src.model_registry import get_profile

MODES=('fast','balanced','detailed','experimental_v4')
DEFAULT_OUTPUT=ROOT/'outputs/v4-comparison-20261215'
PACK=ROOT/'outputs/v4-preparation-20261213/annotation-pack'
REFERENCE=PACK/'assisted-review-20261213/annotations-ai-draft.json'

def now():return datetime.now(timezone.utc).isoformat()
def dump(p,value):core.atomic_json(Path(p),value)
def freeze_profiles():
    return {mode:(get_profile(mode).filename,get_profile(mode).architecture,get_profile(mode).input_size) for mode in MODES}

def expected_four(policy):
    result={}
    for mode in MODES:
        profile=get_profile(mode)
        result[mode]={'mode':mode,'checkpoint':profile.filename,'architecture':profile.architecture,
            'input_size':640 if policy=='controlled640' else profile.input_size,
            'profile_default_input_size':profile.input_size,'sha256':core.sha256(profile.path)}
    return result

@contextmanager
def evaluator_four_profiles():
    """Extend only this process's model loop; never edit the old evaluator files."""
    saved_profiles=core.PROFILES;saved_expected=core.expected_models;saved_limits=preliminary.LIMITS
    core.PROFILES=freeze_profiles();core.expected_models=expected_four
    preliminary.LIMITS=[*saved_limits,
        'V4/experimental_v4 is YOLOv8s640 initialized from standard COCO, trained on provisional annotations.',
        'This adapter adds a fourth checkpoint only; original reference gate and match_image/evaluate code are reused unchanged.']
    try:yield
    finally:core.PROFILES=saved_profiles;core.expected_models=saved_expected;preliminary.LIMITS=saved_limits

def diagnostic(output):
    with evaluator_four_profiles():
        result=preliminary.run(SimpleNamespace(preliminary=True,annotations=REFERENCE,pack=PACK,
            validate_only=False,infer=True,predictions=None,output=output))
    manifest_path=output/'manifest.json';manifest=json.loads(manifest_path.read_text('utf-8'))
    manifest['four_model_adapter']={'path':str(Path(__file__).resolve()),'sha256':core.sha256(__file__),
        'matching_evaluator_sha256':core.sha256(Path(core.__file__)),'default_three_model_protocol_unchanged':True}
    dump(manifest_path,manifest)
    return result

def cpu_benchmark(output):
    from scripts import benchmark_models as benchmark
    checked=core.validate_annotations(json.loads(REFERENCE.read_text('utf-8')),PACK,reference_mode='preliminary')
    groups={}
    for item in checked:groups.setdefault(item['source_id'],[]).append(item)
    images=[]
    for source in sorted(groups):
        ordered=sorted(groups[source],key=lambda r:r['frame_index'])
        images.extend([ordered[0]['image_path'],ordered[-1]['image_path']])
    previous_args=sys.argv;previous_profiles=benchmark.PROFILES
    benchmark.PROFILES={mode:get_profile(mode) for mode in MODES}
    sys.argv=['benchmark_models.py','--images',*map(str,images),'--threads','4','--warmup','3',
              '--rounds','4','--runs','3','--output',str(output)]
    try:return benchmark.main()
    finally:sys.argv=previous_args;benchmark.PROFILES=previous_profiles

def videos(output):
    import cv2
    import psutil
    from scripts.benchmark import cpu_name
    from src.detector import PPEDetector
    from src.pipeline import analyze_frame
    from src.video_processor import process_video
    source_paths=[ROOT/'medias_test/videos'/name for name in ['istock.mp4','video2.mp4','video3.mp4']]
    sources=[{'id':p.stem,'path':str(p),'sha256':core.sha256(p)} for p in source_paths]
    models=expected_four('native');output.mkdir(parents=True,exist_ok=True)
    backend_sha={name:core.sha256(ROOT/name) for name in ['src/detector.py','src/video_processor.py','src/pipeline.py',
        'src/model_registry.py','src/compliance.py','src/visualization.py','src/tracking.py']}
    plan={'sources':sources,'models':models,'backend_sha256':backend_sha,'confidence':.25,'iou':.45,
        'tracking':False,'every_n':1,'device':'cpu','threads':4,'adapter_sha256':core.sha256(__file__)}
    plan_hash=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    if (output/'plan.json').exists():
        previous=json.loads((output/'plan.json').read_text('utf-8'))
        if previous['plan_sha256']!=plan_hash:raise ValueError('Resume refused: video/model/code protocol changed')
    else:dump(output/'plan.json',{'plan_sha256':plan_hash,**plan})
    detectors={};load_ms={};jobs=[]
    try:
        for mode in MODES:
            start=perf_counter();detectors[mode]=PPEDetector(mode=mode,threads=4);load_ms[mode]=(perf_counter()-start)*1000
        for index,(path,source) in enumerate(zip(source_paths,sources)):
            order=MODES[index:]+MODES[:index]
            capture=cv2.VideoCapture(str(path));success,bgr=capture.read();capture.release()
            if not success:raise ValueError('Cannot decode video: '+str(path))
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            for mode in order:
                folder=output/(source['id']+'-'+mode);folder.mkdir(exist_ok=True)
                receipt_path=folder/'job.json'
                if receipt_path.exists():
                    record=json.loads(receipt_path.read_text('utf-8'))
                    exports=record.get('export_sha256',{})
                    if record.get('status')=='completed' and record.get('plan_sha256')==plan_hash and all(
                        (folder/name).is_file() and core.sha256(folder/name)==digest for name,digest in exports.items()):
                        jobs.append(record);print('Verified/resumed '+folder.name,flush=True);continue
                warmup_start=perf_counter()
                for _ in range(3):analyze_frame(detectors[mode],rgb,.25,.45,tracking=False)
                warmup_seconds=perf_counter()-warmup_start
                print('Processing '+folder.name+' (all frames, CPU4, tracking off)',flush=True)
                start=perf_counter();cpu_start=process_time()
                result=process_video(detectors[mode],path,folder/'annotated.mp4',confidence=.25,iou=.45,
                                     every_n=1,language='fr',tracking=False)
                elapsed=perf_counter()-start;cpu_seconds=process_time()-cpu_start
                (folder/'analysis.json').write_bytes(result.json_bytes());(folder/'analysis.csv').write_bytes(result.csv_bytes())
                record={'status':'completed','id':folder.name,'plan_sha256':plan_hash,'mode':mode,'source_id':source['id'],
                    'model':result.model_info,'parameters':result.parameters,'frames_written':result.frames_written,
                    'frames_analyzed':result.frames_analyzed,'wall_seconds':elapsed,'process_cpu_seconds':cpu_seconds,
                    'processing_fps':result.processing_fps,'analyzed_fps':result.analyzed_fps,
                    'warmup_seconds_excluded':warmup_seconds,'media_info':result.media_info,'durations':result.durations,
                    'timing_metrics':result.timing_metrics,'detection_totals':result.detection_totals,
                    'tracking_info':result.tracking_info,'completed_at':now(),
                    'export_sha256':{name:core.sha256(folder/name) for name in ['annotated.mp4','analysis.json','analysis.csv']}}
                dump(receipt_path,record);jobs.append(record)
                dump(output/'summary.incremental.json',{'status':'running','jobs':jobs,'plan':plan})
                print(f'Completed {folder.name}: {result.frames_analyzed} frames, {result.processing_fps:.2f} wall FPS',flush=True)
        dump(output/'summary.json',{'status':'completed','measurement_origin':'this_local_computer_NOT_Colab',
            'cpu':cpu_name(),'logical_cores':psutil.cpu_count(),'threads':4,'models_load_ms_excluded':load_ms,
            'plan':plan,'jobs':jobs,'tracking':False,'training_performed':False,'independent_test_used':False,
            'limitations':'Video counts are repeated detections, not precision/recall or distinct workers. Full-frame annotations exist only on the fixed30 diagnostic samples, not every video frame.'})
    finally:detectors.clear();gc.collect()
    return 0

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['diagnostic','cpu','videos'])
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();core.configure_local_inference_cache()
    if not get_profile('experimental_v4').path.is_file():raise FileNotFoundError('Complete validated models/best_v4.pt is required first; no fallback or training.')
    awake=False
    if os.name=='nt':
        import ctypes
        awake=bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
    try:
        if args.phase=='diagnostic':return diagnostic(args.output or DEFAULT_OUTPUT/'diagnostic-four-models')
        if args.phase=='cpu':return cpu_benchmark(args.output or DEFAULT_OUTPUT/'cpu-four-models.json')
        return videos(args.output or DEFAULT_OUTPUT/'videos-four-models')
    finally:
        if os.name=='nt' and awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    raise SystemExit(main())
