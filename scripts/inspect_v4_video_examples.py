"""Export existing video frames for visual audit; no inference or new GT labels."""
from collections import Counter
from html import escape
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.report_v4_comparison import MODES,NAMES,OUT,read,atomic_json


def main():
    import cv2
    from PIL import Image,ImageDraw
    video_root=OUT/'videos-four-models'
    histograms=[]
    for path in sorted(video_root.glob('*/analysis.json')):
        frames=read(path)['frames']
        histograms.append({'job':path.parent.name,'frames':len(frames),
            'person_count_histogram':dict(sorted(Counter(f['people'] for f in frames).items()))})
    frames=read(video_root/'video3-experimental_v4/analysis.json')['frames']
    flagged=[f for f in frames if f['people']<2]
    selected=[flagged[0],flagged[len(flagged)//2],flagged[-1]]
    output=OUT/'video-examples';output.mkdir(exist_ok=True)
    html=[];records=[]
    for case in selected:
        index=case['frame_index'];panels=[]
        for mode in ['original',*MODES]:
            source=ROOT/'medias_test/videos/video3.mp4' if mode=='original' else video_root/f'video3-{mode}'/'annotated.mp4'
            capture=cv2.VideoCapture(str(source))
            try:
                capture.set(cv2.CAP_PROP_POS_FRAMES,index);ok,bgr=capture.read()
                if not ok:raise ValueError(f'Cannot decode existing video frame {mode}/{index}')
            finally:capture.release()
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);image=Image.fromarray(rgb)
            name=f'video3-frame-{index:06d}-{mode}.jpg';image.save(output/name,quality=92)
            title='Original' if mode=='original' else NAMES[mode]
            panels.append(f'<figure><a href="{name}"><img src="{name}" loading="lazy"></a><figcaption>{escape(title)}</figcaption></figure>')
        records.append({'frame_index':index,'timestamp_seconds':case['timestamp_seconds'],
                        'v4_reported_person_detections':case['people'],'reference_labels_created':False})
        html.append(f'<section><h2>video3 · frame {index} · {case["timestamp_seconds"]:.3f} s</h2><div class="grid">{"".join(panels)}</div></section>')
    atomic_json(output/'observations.json',{'scope':'descriptive_model_triggered_visual_examples_not_accuracy_statistics',
        'selection':'First, middle and last frame with V4 person count < 2; selected after reading predictions, not random',
        'selected_frames':records,'person_count_histograms':histograms,'ground_truth_created':False,
        'independent_reserve_used':False,'inference_performed':False})
    (output/'index.html').write_text('''<!doctype html><html lang="fr"><meta charset="utf-8"><title>Audit vidéo V4</title><style>body{font:15px system-ui;margin:24px;background:#f4f6fa;color:#142136}.grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px}figure{margin:0}img{width:100%}section{background:white;padding:16px;margin-bottom:24px}p{max-width:1100px;line-height:1.6}@media(max-width:1100px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}</style><h1>Exemples vidéo · observations visuelles</h1><p>Ces trois frames sont les première, médiane et dernière de video3 pour lesquelles V4 indique moins de deux personnes. La sélection est déclenchée par les prédictions ; elle ne forme pas un échantillon représentatif. Les images utilisent les MP4 déjà calculés. Aucune annotation de référence ni métrique de précision n’est créée. Les comptes de détection ne suffisent pas à déterminer la qualité. Cliquer pour agrandir.</p>'''+''.join(html)+'</html>',encoding='utf-8')
    print(json.dumps({'selected':records,'output':str(output)},ensure_ascii=False))


if __name__=='__main__':main()
