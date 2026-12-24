"""Statistics of actual draft boxes; not detection accuracy or human labels."""
from collections import Counter, defaultdict
import csv
import json
import math
import os
from pathlib import Path
import statistics
from PIL import Image
from finalize_v4_quality import BASE, NAMES, read, read_csv, table
from stage_v4_dataset import parse_labels


def main():
    rows=read_csv(BASE/'candidate/split-manifest.csv');sizes=defaultdict(list);images=defaultdict(set)
    for r in rows:
        ip=BASE/'candidate'/r['image_relpath']
        with Image.open(ip) as im:w,h=im.size
        scale=640/max(w,h)
        for b in parse_labels((BASE/'candidate'/r['label_relpath']).read_text(),3):
            cls=NAMES[b['class_id']];bw,bh=b['xywh'][2:]
            sizes[cls].append(math.sqrt((bw*w*scale)*(bh*h*scale)))
            images[cls].add(r['image_relpath'])
    stats=[]
    for cls in NAMES.values():
        v=sizes[cls]
        stats.append({'class':cls,'draft_boxes':len(v),'images_containing_class':len(images[cls]),
            'median_sqrt_area_px_at_640_letterbox':round(statistics.median(v),2),
            'boxes_sqrt_area_below_16_px':sum(x<16 for x in v),
            'boxes_sqrt_area_below_32_px':sum(x<32 for x in v),'human_verified':False,
            'model_inference_performed':False})
    table(BASE/'statistics/class-statistics.csv',stats)
    s=read(BASE/'quality-summary.json')
    table(BASE/'statistics/partition-statistics.csv',[{'partition':k,'images':s['partition_images'][k],
        **s['partition_draft_boxes'][k],'human_verified':False} for k in ['train','val','development_reserve','hold']])
    table(BASE/'statistics/vest-review-statistics.csv',[{'ai_decision':k,'regions':v,'human_verified':False}
        for k,v in s['vest_decisions'].items()])
    os.environ['MPLCONFIGDIR']=str(BASE/'.matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,4),dpi=140)
    for cls in NAMES.values():
        ax.hist(sizes[cls],bins=[0,16,32,64,128,256,640],histtype='step',linewidth=2,label=cls)
    ax.set_xlabel('Racine de l’aire de la boîte après letterbox à 640 px')
    ax.set_ylabel('Boîtes en brouillon');ax.set_title(f'Tailles des {sum(len(v) for v in sizes.values())} boîtes candidates — labels non vérifiés humainement')
    ax.legend();fig.tight_layout();fig.savefig(BASE/'plots/box-size-distributions.png');plt.close(fig)
    reserve=read(BASE/'independent-reserve/intake.json')
    text='''# Attributions et provenance — préparation en brouillon

Il n’existe pas de licence globale qui certifie toutes les images de ce paquet.
Les sources et leurs déclarations sont conservées séparément ; droits individuels
et origine des scènes restent à vérifier avant une diffusion ou un usage final.
Les pixels des images sources sont conservés. Les dérivés d’annotations sont
identifiés comme propositions IA, sans validation humaine créée.

| Source | Licence déclarée | État |
|---|---|---|
| [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) | CC BY 4.0 | 999 images conservées, 861 candidates après tri ; origine réelle/générée et sessions non vérifiées |
| [Roboflow V27](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/27) | CC BY 4.0 | 2 799 images préservées, droits sous-jacents et parents à vérifier |
| [Miroir public V1](https://huggingface.co/datasets/keremberke/construction-safety-object-detection) | CC BY 4.0 | 398 bruts récupérés, annotations incomplètes ; réannotation obligatoire |

## Photos conservées séparément

'''
    for r in reserve:
        text+=f"- [{r['file']}]({r['description_page']}) — {r['creator']} ; {r['license']}. {r.get('reuse_note','Conserver les conditions de la source et le crédit.') }\n"
    text+='\nAucune de ces quatre photos ne possède une annotation humaine vérifiée dans ce paquet. Le casque de musée reste hors test chantier. Les manifestes JSON conservent les SHA, URL, conditions de réutilisation et auteurs.\n'
    (BASE/'ATTRIBUTION_AND_PROVENANCE.md').write_text(text,encoding='utf-8')
    report=BASE/'QUALITY_REPORT_FR.md'
    report_text=report.read_text(encoding='utf-8').split('\n## Distributions géométriques')[0]
    report_text+='\n## Distributions géométriques des boîtes candidates\n\nCes statistiques décrivent les labels en brouillon, pas la précision d’un modèle. La taille est la racine de l’aire après un letterbox théorique à 640 pixels ; elle ne constitue pas une distance physique mesurée.\n\n| Classe | Boîtes | Images | Taille médiane (px) | Taille <16 px |\n|---|---:|---:|---:|---:|\n'
    for r in stats:
        report_text+=f"| {r['class']} | {r['draft_boxes']} | {r['images_containing_class']} | {r['median_sqrt_area_px_at_640_letterbox']} | {r['boxes_sqrt_area_below_16_px']} |\n"
    report_text+='\nCSV : `statistics/class-statistics.csv`, `statistics/partition-statistics.csv`, `statistics/vest-review-statistics.csv`. Graphiques : `plots/classes-by-partition.png`, `plots/box-size-distributions.png`, `plots/vest-semantic-review.png`. Les six exemples annotés sont dans `plots/annotation-examples.png`, dont le cas ambigu V0850 et un gilet suspendu sans porteur.\n'
    report.write_text(report_text,encoding='utf-8')
    index=BASE/'index.html';content=index.read_text(encoding='utf-8')
    if 'statistics/class-statistics.csv' not in content:
        content=content.replace('</main>', '<p><a href="statistics/class-statistics.csv">Statistiques par classe (CSV)</a> · <a href="REVIEW_GUIDE_FR.md">Parcours de revue</a> · <a href="ATTRIBUTION_AND_PROVENANCE.md">Attributions et provenance</a></p><img width="1000" src="plots/box-size-distributions.png" alt="Tailles des boîtes en brouillon"><img width="1200" src="plots/annotation-examples.png" alt="Six exemples de propositions et d’ambiguïté"></main>')
        index.write_text(content,encoding='utf-8')
    print(json.dumps(stats,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
