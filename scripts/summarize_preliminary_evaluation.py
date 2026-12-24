"""Offline tables, plots and report for the preliminary 30-frame evaluation."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import csv
from html import escape
import json
import math
import os
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]
LABELS={'fast':'V1 · Fast · 416','balanced':'V2 · Balanced · 640','detailed':'V3 · Detailed · 640'}
MODES=tuple(LABELS)
COLORS={'fast':'#166b8a','balanced':'#c47c25','detailed':'#53713c'}


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def percent(value):return 'N/A' if value is None else f'{100*value:.2f} %'.replace('.',',')
def csv_rows(path):return list(csv.DictReader(Path(path).open(encoding='utf-8-sig',newline='')))
def md_table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|']+
        ['| '+' | '.join(str(v).replace('|','/') for v in row)+' |' for row in rows])
def html_table(headers,rows):
    return '<div class="table"><table><thead><tr>'+''.join('<th>'+escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def run(study):
    import sys
    sys.path.insert(0,str(ROOT))
    from scripts import evaluate_human_annotations as core
    study=study.resolve();metrics=study/'metrics';d=read(metrics/'summary.json');manifest=read(metrics/'manifest.json')
    assert d['status']=='completed' and d['evaluation_status']=='preliminary_provisional_reference'
    assert d['prediction_cases']==90 and d['confidence']==.25 and d['nms_iou']==.45 and d['evaluation_iou']==.50
    for name,sha in manifest['result_sha256'].items():assert core.sha256(metrics/name)==sha,name
    predictions=read(metrics/'predictions.json')
    assert len(predictions['items'])==90 and predictions['parameters']['confidences']==[.25]
    assert all(r['confidence']==.25 and r['nms_iou']==.45 and r['actual_forward']=={
        'shape':[1,3,r['model']['input_size'],r['model']['input_size']],
        'device':'cpu','dtype':'torch.float32','threads':4} for r in predictions['items'])
    perclass=d['class_metrics'];global_rows=d['global_metrics'];by_mode={r['mode']:r for r in global_rows}
    for r in global_rows:
        group=[v for v in perclass if v['mode']==r['mode']]
        assert all(sum(v[k] for v in group)==r[k] for k in ('tp','fp','fn','support'))
        assert math.isclose(r['f1'],2*r['tp']/(2*r['tp']+r['fp']+r['fn']))
    classes=list(dict.fromkeys(r['class_name'] for r in perclass))
    plots=study/'plots';plots.mkdir(exist_ok=False)
    os.environ['MPLCONFIGDIR']=str(ROOT/'.cache/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
        'axes.titleweight':'bold','figure.facecolor':'white','axes.facecolor':'white','svg.fonttype':'none'})
    def save(fig,name):
        fig.savefig(plots/(name+'.png'),dpi=170,bbox_inches='tight')
        fig.savefig(plots/(name+'.svg'),bbox_inches='tight');plt.close(fig)
    def bars(ax,groups,series,values):
        x=np.arange(len(groups));width=.24
        palette=['#176986','#aa4e1d','#658441']
        for j,metric in enumerate(series):
            b=ax.bar(x+(j-(len(series)-1)/2)*width,values[j],width,label=metric,color=palette[j])
            ax.bar_label(b,labels=[f'{v*100:.1f}' for v in values[j]],padding=3,fontsize=9)
        ax.set_xticks(x,groups);ax.set_ylim(0,1.13);ax.set_yticks([0,.25,.5,.75,1.],['0','25','50','75','100'])
        ax.set_ylabel('%');ax.grid(axis='y',alpha=.17);ax.set_axisbelow(True)
    fig,ax=plt.subplots(figsize=(10,5.8))
    bars(ax,['V1 · 416','V2 · 640','V3 · 640'],['Précision micro','Rappel micro','F1 micro'],
        [[by_mode[m][key] for m in MODES] for key in ('precision','recall','f1')])
    ax.set_title('PRÉLIMINAIRE · scores globaux sur la référence provisoire',pad=22)
    ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.03),frameon=False)
    fig.text(.5,.01,'30 frames corrélées · 140 objets de référence · confiance 0,25 · NMS 0,45 · matching 0,50',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,1));save(fig,'global_metrics_preliminary')
    fig,axs=plt.subplots(1,3,figsize=(15,5.2),sharey=True)
    for ax,cls in zip(axs,classes):
        rows={r['mode']:r for r in perclass if r['class_name']==cls}
        bars(ax,['V1','V2','V3'],['Précision','Rappel','F1'],[[rows[m][k] for m in MODES] for k in ('precision','recall','f1')])
        ax.set_title(f'{cls} · support {rows["fast"]["support"]}')
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='lower center',frameon=False)
    fig.suptitle('PRÉLIMINAIRE · scores par classe, mêmes boîtes provisoires',y=1.01)
    fig.tight_layout(rect=(0,.09,1,1));save(fig,'class_metrics_preliminary')
    sources=sorted({r['source_id'] for r in d['source_global_metrics']})
    fig,axs=plt.subplots(1,len(sources),figsize=(14,4.8))
    common_error_max=max(r[k] for r in d['source_global_metrics'] for k in ('fp','fn'))+5
    for ax,source in zip(axs,sources):
        rows={r['mode']:r for r in d['source_global_metrics'] if r['source_id']==source}
        x=np.arange(3)
        for j,(key,label,color) in enumerate([('fp','Faux positifs','#b55731'),('fn','Faux négatifs','#216e8d')]):
            bars_=ax.bar(x+(j-.5)*.30,[rows[m][key] for m in MODES],.30,label=label,color=color)
            ax.bar_label(bars_,padding=3)
        ax.set_xticks(x,['V1','V2','V3']);ax.set_title(f'{source} · support {rows["fast"]["support"]}')
        ax.set_ylabel('Objets / sorties');ax.set_ylim(0,common_error_max)
        ax.grid(axis='y',alpha=.17);ax.set_axisbelow(True)
    h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,ncol=2,loc='lower center',frameon=False)
    fig.suptitle('PRÉLIMINAIRE · erreurs par source (chaque source : 10 frames)',y=1.02)
    fig.tight_layout(rect=(0,.09,1,1));save(fig,'errors_by_source_preliminary')
    settings=[(0,'helmet_color',['dark','light','other'],'Casques : sombre / clair / autre'),
        (1,'orientation',['back','front'],'Personnes : dos / face'),
        (0,'occlusion',['none','partial','heavy'],'Casques : non occulté / partiel / fort')]
    fig,axs=plt.subplots(1,3,figsize=(15,5))
    for ax,(cls,tag,values,title) in zip(axs,settings):
        rows={(r['mode'],r['value']):r for r in d['gt_tag_strata'] if r['class_id']==cls and r['tag']==tag}
        x=np.arange(len(values))
        for j,mode in enumerate(MODES):
            counts=[rows[(mode,v)]['tp']/rows[(mode,v)]['support'] for v in values]
            b=ax.bar(x+(j-1)*.24,counts,.24,label=mode,color=COLORS[mode])
            ax.bar_label(b,labels=[str(rows[(mode,v)]['tp'])+'/'+str(rows[(mode,v)]['support']) for v in values],padding=3+8*j,fontsize=8)
        french={'dark':'sombre','light':'clair','other':'autre','back':'dos','front':'face','none':'aucune','partial':'partielle','heavy':'forte'}
        ax.set_xticks(x,[french[v] for v in values]);ax.set_ylim(0,1.19);ax.set_yticks([0,.5,1.],['0','50','100']);ax.set_ylabel('Rappel %')
        ax.set_title(title,fontsize=11);ax.grid(axis='y',alpha=.17);ax.set_axisbelow(True)
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,['V1','V2','V3'],ncol=3,loc='lower center',frameon=False)
    fig.suptitle('PRÉLIMINAIRE · rappel par condition (TP / support affiché)',y=1.02)
    fig.tight_layout(rect=(0,.09,1,1));save(fig,'recall_conditions_preliminary')

    global_headers=['Modèle / taille','TP','FP','FN','Précision micro','Rappel micro','F1 micro','F1 macro']
    global_table=[[LABELS[m],by_mode[m]['tp'],by_mode[m]['fp'],by_mode[m]['fn'],*[percent(by_mode[m][k]) for k in ('precision','recall','f1','macro_f1')]] for m in MODES]
    class_headers=['Modèle','Classe','Support','TP','FP','FN','Précision','Rappel','F1']
    class_table=[[LABELS[r['mode']],r['class_name'],r['support'],r['tp'],r['fp'],r['fn'],percent(r['precision']),percent(r['recall']),percent(r['f1'])] for r in perclass]
    source_headers=['Source','Modèle','Support','TP','FP','FN','F1 micro']
    source_table=[[r['source_id'],LABELS[r['mode']],r['support'],r['tp'],r['fp'],r['fn'],percent(r['f1'])] for r in sorted(d['source_global_metrics'],key=lambda r:(r['source_id'],MODES.index(r['mode']))) ]
    condition_headers=['Condition de référence','Modèle','TP','FN','Support','Rappel']
    condition_rows=[]
    for r in d['gt_tag_strata']:
        if r['tag']=='helmet_color' or r['tag']=='orientation' or (r['class_id']==0 and r['tag']=='occlusion'):
            condition_rows.append([r['class_name']+' / '+r['tag']+'='+r['value'],LABELS[r['mode']],r['tp'],r['fn'],r['support'],percent(r['recall'])])
    error_rows=csv_rows(metrics/'error_diagnostics_preliminary.csv')
    frame_errors=defaultdict(Counter)
    for r in error_rows:frame_errors[(r['mode'],r['image_file'])][r['outcome']]+=1
    top_frames=[]
    for mode in MODES:
        ranked=sorted(((name,c) for (m,name),c in frame_errors.items() if m==mode),key=lambda z:(-(z[1]['fn']+z[1]['fp']),z[0]))[:5]
        for filename,c in ranked:top_frames.append([LABELS[mode],filename,c['fp'],c['fn']])
    best=d['preliminary_ranking'][0];runner_up=d['preliminary_ranking'][1]
    gap=100*(by_mode[best]['f1']-by_mode[runner_up]['f1'])
    conclusion=(f"{LABELS[best]} obtient le meilleur F1 micro sur ce lot provisoire : {percent(by_mode[best]['f1'])}. "
        f"L'écart avec {LABELS[runner_up]} est de {gap:.2f} point(s). Le classement est relatif à ces annotations, à ces30 images et aux tailles natives ; ce n'est pas une preuve de supériorité générale.")
    tradeoffs=[
        'V3 améliore globalement Hardhat et Person sur ce lot, mais son F1 Safety Vest est inférieur à ceux de V1 et V2.',
        'Sur les10 références de casques sombres, V1 retrouve5 objets, V2 un et V3 deux. Ces10 observations proviennent du même travailleur et du même clip, avec occultations variables : aucun effet causal de la couleur seule n’est établi.',
        'Sur video3, le gilet droit est apparié sur10/10 frames par V1,9/10 par V2 et7/10 par V3. Le vrai gilet sombre est distingué de simples bandes selon la convention provisoire.',
        'Sur iStock, les FN Person sont7/10 pour V1,10/10 pour V2 et5/10 pour V3. Les FN Vest sont7/10,5/10 et8/10. Ce cas mêle distance, dos, mouvement, lumière et filigrane.',
        'Sur video2, les trois modèles apparient les50 objets de référence sans FP ni FN à IoU0,50. Cela décrit seulement ces10 frames proches, sans établir une fiabilité de100 % en production.',
        'Sur video3-frame-000576.png, les trois modèles retrouvent les deux personnes, les deux gilets et le casque rouge ; le casque sombre droit reste FN pour les trois à confiance0,25.',
    ]
    v4=[
        'Priorité1 — casques sombres et occultations : collecter de nouvelles sources avec casques foncés ET clairs, de face/dos, avec/sans occultation, à plusieurs distances. Les sous-groupes actuels sont trop corrélés pour isoler une cause.',
        'Priorité2 — personnes et gilets éloignés : enrichir les vues de dos, les petits travailleurs et les gilets orange/sombres, avec vrais fonds négatifs de charpentes/crochets/engins. Examiner séparément omissions et localisation des boîtes.',
        'Priorité3 — labels : conserver une règle commune gilet/harnais et visible/amodal. Revoir les146 labels vides et les10 coïncidences multiclasses du dataset historique ; ce sont des suspects, pas146+10 erreurs prouvées.',
        'Priorité4 — indépendance : retrouver les parents des mosaïques et les familles vidéo communes aux splits, puis répartir les sources avant augmentation. Réserver de nouvelles vidéos/sites à un test scellé. Les30 frames restent du diagnostic.',
        'Priorité5 — expérience V4 : préparer une release nettoyée/versionnée, partir d’un protocole640 fixe, comparer nettoyage puis enrichissement sur validation, surveiller aussi Vest et les casques sombres pour éviter une régression masquée par le score global. Aucun entraînement lancé ici.',
        'Avant déploiement : adapter le registre de l’évaluateur au candidat V4 et au nouveau test indépendant, puis contrôler séparément associations, faux conformes, vidéo et webcam physique. Le score de détection ne valide pas ces fonctions.',
    ]
    figures=[('global_metrics_preliminary','Scores globaux'),('class_metrics_preliminary','Scores par classe'),
        ('errors_by_source_preliminary','Erreurs par source'),('recall_conditions_preliminary','Conditions difficiles')]
    sections=[('Résultats globaux',global_headers,global_table),('Résultats par classe',class_headers,class_table),
        ('Résultats par source',source_headers,source_table),('Rappel et supports par condition',condition_headers,condition_rows),
        ('Exemples à revoir — sélection automatique des plus forts comptes d’erreurs',['Modèle','Image','FP','FN'],top_frames)]
    css='body{font:16px/1.55 system-ui,sans-serif;color:#18303a;background:#f4f6f6;margin:0}main{max-width:1240px;margin:auto;padding:28px}h1{font-size:2rem}h2{margin-top:32px}.notice{background:#fff0ce;border-left:5px solid #aa6a10;padding:16px}.table{overflow:auto;background:white}table{border-collapse:collapse;width:100%;font-size:.93rem}td,th{padding:9px 11px;border-bottom:1px solid #dbe3e5;text-align:left;white-space:nowrap}th{background:#e8eff1}img{width:100%;height:auto;margin:12px 0;background:white}a{color:#075e88}code{overflow-wrap:anywhere}li{margin:9px 0}footer{font-size:.86rem;color:#49616b} @media(max-width:700px){main{padding:14px}h1{font-size:1.5rem}}'
    body='<main><h1>SafeVision AI — évaluation PRÉLIMINAIRE V1/V2/V3</h1><div class="notice"><strong>Référence provisoire.</strong> Annotations assistées par IA puis déclarées visuellement contrôlées par l’utilisateur. Aucune signature ni seconde revue indépendante n’est ajoutée. Le fichier reste en brouillon.</div>'
    body+='<p>'+escape(conclusion)+'</p><h2>Protocole et intégrité</h2><p>30 PNG originaux,140 objets (50 Hardhat,50 Person,40 Safety Vest),90 relations de référence contrôlées structurellement.90 prédictions CPU FP32,4 threads effectifs, batch1, sans suivi ni TTA. V1/Fast416 ; V2/Balanced640 ; V3/Detailed640. Confiance0,25 ; NMS par classe IoU0,45 ; correspondance par classe IoU0,50, une référence par TP et sans réutilisation.</p>'
    body+='<p>Le global est micro : comptes additionnés avant calcul. Le F1 macro est la moyenne non pondérée des trois F1 de classe. Aucun vrai négatif, AP/mAP, FPS webcam ou résultat de conformité réelle n’est inventé. Les90 relations ont des IDs/classes/propriétaires cohérents ; la géométrie ne prouve pas à elle seule le port d’un équipement.</p>'
    body+='<p>Référence SHA-256 : <code>'+escape(d['reference_sha256'])+'</code>. Les dates de calcul sont techniques ; les champs de signature du JSON ne sont pas modifiés.</p>'
    for title,headers,rows in sections[:2]:body+='<h2>'+escape(title)+'</h2>'+html_table(headers,rows)
    for name,title in figures[:2]:body+=f'<h2>{escape(title)}</h2><img src="plots/{name}.png" alt="{escape(title)} — préliminaire">'
    body+='<h2>Lecture des écarts</h2><ul>'+''.join('<li>'+escape(s)+'</li>' for s in tradeoffs)+'</ul>'
    for title,headers,rows in sections[2:]:body+='<h2>'+escape(title)+'</h2>'+html_table(headers,rows)
    for name,title in figures[2:]:body+=f'<h2>{escape(title)}</h2><img src="plots/{name}.png" alt="{escape(title)} — préliminaire">'
    body+='<p>Les strates exposent TP/FN/support/rappel. Les FP ne reçoivent pas artificiellement une couleur de casque ou une orientation ; la précision et F1 par ces tags restent non attribuables. Les diagnostics de recouvrement ne sont pas des causes visuelles démontrées.</p>'
    body+='<h2>Améliorations à préparer pour V4</h2><ol>'+''.join('<li>'+escape(s)+'</li>' for s in v4)+'</ol>'
    body+='<h2>Limites</h2><ul>'+''.join('<li>'+escape(s)+'</li>' for s in d['limitations'])+'</ul>'
    files=['global_metrics_preliminary.csv','class_metrics_preliminary.csv','source_class_preliminary.csv',
        'source_global_preliminary.csv','per_image_class_preliminary.csv','gt_tag_strata_preliminary.csv',
        'error_diagnostics_preliminary.csv','reference_relations_preliminary.csv','reference_integrity.json',
        'predictions.json','per_object_errors_preliminary.json','manifest.json','summary.json']
    body+='<h2>Tables et données brutes</h2><ul>'+''.join(f'<li><a href="metrics/{name}">{name}</a></li>' for name in files)+'</ul>'
    body+='<p>Graphiques disponibles en PNG et SVG dans le dossier plots. Les scores restent préliminaires, sans changement de l’application ni des poids.</p></main>'
    (study/'report.html').write_text('<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SafeVision — résultats préliminaires</title><style>'+css+'</style>'+body+'</html>',encoding='utf-8')
    markdown=['# SafeVision AI — évaluation préliminaire V1/V2/V3','',
        '**Référence provisoire, sans signature fabriquée ni seconde revue indépendante.**',
        'L’utilisateur déclare avoir importé et vérifié visuellement les30 images. Le JSON original reste en brouillon et inchangé.','',conclusion,'',
        '## Protocole','',
        '30 images,140 objets de référence (Hardhat50/Person50/Safety Vest40),90 relations structurellement valides. CPU FP32,4 threads vérifiés, batch1, tracking/TTA désactivés. Tailles de référence : V1/Fast416, V2/Balanced640, V3/Detailed640. Confidence0,25 ; NMS IoU0,45 ; matching IoU0,50 par classe, confiance décroissante, meilleur IoU libre, une référence consommée par TP. Un doublon non apparié est FP ; une référence non retrouvée est FN. Ce n’est pas une évaluation COCO mAP.',
        '', 'Précision=TP/(TP+FP), Rappel=TP/(TP+FN), F1=2TP/(2TP+FP+FN). Dénominateur nul : N/A. Global micro par sommes de comptes ; macro par moyenne non pondérée des classes définies. Les trois classes ont ici un support non nul.',
        '', 'Référence SHA-256 : `'+d['reference_sha256']+'`. Snapshot byte-identique dans metrics/reference-provisional-snapshot.json. Le validateur préliminaire ne réécrit ni statut, ni nom, ni date de revue. Le CLI strict continue de refuser ces brouillons.']
    for title,headers,rows in sections:markdown+=['','## '+title,'',md_table(headers,rows)]
    markdown+=['','## Lecture des écarts','']+['- '+s for s in tradeoffs]
    markdown+=['','## V4 — priorités proposées, sans entraînement','']+[str(i+1)+'. '+s for i,s in enumerate(v4)]
    markdown+=['','## Limites','']+['- '+s for s in d['limitations']]
    markdown+=['','## Livrables et reproduction','',
        '[Rapport HTML](report.html), tables CSV UTF-8 avec BOM et données brutes dans [metrics](metrics/summary.json). Graphiques PNG/SVG dans plots.',
        '', '```powershell',
        '.\\.venv\\Scripts\\python.exe -X utf8 -B scripts/evaluate_preliminary_annotations.py --preliminary --annotations outputs/v4-preparation-20261213/annotation-pack/assisted-review-20261213/annotations-ai-draft.json --pack outputs/v4-preparation-20261213/annotation-pack --infer --output outputs/preliminary-evaluation-NOUVEAU/metrics',
        '.\\.venv\\Scripts\\python.exe -X utf8 -B scripts/summarize_preliminary_evaluation.py --study outputs/preliminary-evaluation-NOUVEAU',
        '```','',
        'Choisir un dossier neuf ; les résultats existants ne sont pas écrasés. Une archive exacte peut être réévaluée avec --predictions sans nouvelle inférence. Le mode strict existant garde ses exigences et ses deux seuils historiques ; le nouveau mode distinct ne traite que0,25. Tous les caches du processus d’inférence restent surD:. Cette campagne ne mesure pas les performances webcam ni un débit CPU isolé.']
    for name,title in figures:markdown+=['',f'![{title} — préliminaire](plots/{name}.png)']
    (study/'REPORT_PRELIMINARY.md').write_text('\n'.join(markdown)+'\n',encoding='utf-8')
    (study/'report-summary.json').write_text(json.dumps({'evaluation_status':d['evaluation_status'],
        'best_by_micro_f1':best,'next_by_micro_f1':runner_up,'gap_micro_f1_percentage_points':gap,
        'figures_png_svg':[name for name,_ in figures],'global_table':global_table,'class_table':class_table,
        'no_inference_performed_by_reporter':True},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':'preliminary_report_generated','best_by_micro_f1':best,'figures':4,
        'report':str(study/'report.html')},ensure_ascii=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--study',type=Path,required=True)
    run(ap.parse_args().study)
