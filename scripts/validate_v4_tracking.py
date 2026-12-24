"""Full-frame V4/ByteTrack export checks on the three preserved real clips."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import subprocess
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_human_annotations import configure_local_inference_cache, atomic_json, sha256


def main():
    configure_local_inference_cache()
    from src.detector import PPEDetector
    from src.video_processor import process_video

    output = ROOT / 'outputs/final-audit-20261220/v4-real-tracking'
    output.mkdir(parents=True, exist_ok=True)
    detector = PPEDetector(mode='experimental_v4', threads=4)
    detector.warmup()
    jobs = []
    if os.name == 'nt':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        for clip in ('istock', 'video2', 'video3'):
            folder = output / clip
            folder.mkdir(exist_ok=True)
            receipt_path = folder / 'receipt.json'
            source = ROOT / 'medias_test/videos' / (clip + '.mp4')
            if receipt_path.is_file():
                receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
                assert receipt['model']['sha256'] == detector.metadata['sha256']
                assert receipt['source_sha256'] == sha256(source)
                assert receipt['video_sha256'] == sha256(folder / 'annotated.mp4')
                jobs.append(receipt)
                continue

            def progress(written, expected, frame, record):
                if written % 100 == 0:
                    print(f'{clip} ByteTrack {written}/{expected}', flush=True)

            print('Starting real V4 tracking '+clip, flush=True)
            start = perf_counter()
            try:
                result = process_video(detector, source, folder / 'annotated.mp4', confidence=.25,
                                       iou=.45, every_n=1, tracking=True, progress=progress)
            except subprocess.CalledProcessError as error:
                stderr = error.stderr.decode('utf-8', errors='replace') if isinstance(error.stderr, bytes) else error.stderr
                atomic_json(folder / 'encoding-failure.json', {'returncode': error.returncode,
                            'stderr': stderr, 'source_sha256': sha256(source),
                            'failed_at': datetime.now(timezone.utc).isoformat()})
                raise
            (folder / 'analysis.json').write_bytes(result.json_bytes())
            (folder / 'analysis.csv').write_bytes(result.csv_bytes())
            receipt = {'clip': clip, 'completed_at': datetime.now(timezone.utc).isoformat(),
                       'model': dict(detector.metadata), 'source_sha256': sha256(source),
                       'video_sha256': sha256(folder / 'annotated.mp4'), 'parameters': result.parameters,
                       'frames_analyzed': result.frames_analyzed, 'frames_written': result.frames_written,
                       'wall_seconds': perf_counter()-start, 'tracking': result.tracking_info,
                       'timing_metrics': result.timing_metrics, 'durations': result.durations,
                       'detection_totals': result.detection_totals, 'media': result.media_info,
                       'exhaustive_identity_ground_truth_available': False, 'training_performed': False}
            atomic_json(receipt_path, receipt)
            jobs.append(receipt)
            atomic_json(output / 'progress.json', {'completed_clips': [job['clip'] for job in jobs]})
            print('Completed '+clip+' in '+str(round(receipt['wall_seconds'], 2))+'s', flush=True)

        identifiers = [set(job['tracking']['observed_person_track_ids']) for job in jobs]
        assert all(not identifiers[left].intersection(identifiers[right])
                   for left in range(len(jobs)) for right in range(left+1, len(jobs)))
        atomic_json(output / 'summary.json', {'status': 'completed', 'jobs': jobs,
                    'frames_analyzed': sum(job['frames_analyzed'] for job in jobs),
                    'session_track_ids_disjoint': True, 'identity_accuracy_measured': False,
                    'physical_webcam_validated': False, 'training_performed': False})
    finally:
        if os.name == 'nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    main()
