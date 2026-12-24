"""Repeat the one disturbed timing run while preserving the original campaign."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from time import perf_counter, process_time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_human_annotations import configure_local_inference_cache, sha256, atomic_json


def main():
    configure_local_inference_cache()
    import cv2
    from src.detector import PPEDetector
    from src.pipeline import analyze_frame
    from src.video_processor import process_video
    output = ROOT / 'outputs/final-validation-20261217/video3-balanced-repeat'
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'receipt.json').exists():
        raise ValueError('Completed repeat already exists')
    if os.name == 'nt':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    source = ROOT / 'medias_test/videos/video3.mp4'
    try:
        detector = PPEDetector(mode='balanced', threads=4)
        capture = cv2.VideoCapture(str(source))
        success, bgr = capture.read()
        capture.release()
        if not success:
            raise ValueError('Source cannot be decoded')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for _ in range(3):
            analyze_frame(detector, rgb, .25, .45, tracking=False)
        def progress(written, expected, frame, record):
            if written % 120 == 0:
                print('Video repeat ' + str(written) + '/' + str(expected), flush=True)
        start, cpu_start = perf_counter(), process_time()
        result = process_video(detector, source, output / 'annotated.mp4', confidence=.25, iou=.45,
                               every_n=1, tracking=False, progress=progress)
        wall, cpu = perf_counter() - start, process_time() - cpu_start
        (output / 'analysis.json').write_bytes(result.json_bytes())
        (output / 'analysis.csv').write_bytes(result.csv_bytes())
        old = json.loads((ROOT / 'outputs/v4-comparison-20261215/videos-four-models/video3-balanced/analysis.json').read_text())
        new = json.loads(result.json_bytes())
        fields = ['frame_index', 'people', 'hardhats', 'vests', 'detected_compliant', 'to_review', 'unassigned_equipment', 'people_details']
        repeated_counts = [[f.get(key) for key in fields] for f in new['frames']]
        original_counts = [[f.get(key) for key in fields] for f in old['frames']]
        receipt = {'status': 'completed', 'model': dict(detector.metadata), 'source_sha256': sha256(source),
                   'parameters': result.parameters, 'frames_analyzed': result.frames_analyzed,
                   'frames_written': result.frames_written, 'wall_seconds': wall, 'process_cpu_seconds': cpu,
                   'processing_fps': result.processing_fps, 'timing_metrics': result.timing_metrics,
                   'durations': result.durations, 'media_info': result.media_info,
                   'detection_totals': result.detection_totals, 'counts_and_assignments_match_original': repeated_counts == original_counts,
                   'original_disturbed_run_retained': True, 'training_performed': False,
                   'completed_at': datetime.now(timezone.utc).isoformat()}
        atomic_json(output / 'receipt.json', receipt)
        print(json.dumps(receipt, ensure_ascii=False), flush=True)
    finally:
        if os.name == 'nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    main()
