"""Analyze only complete CRC-verified training data from the unfinished ZIP.

No weight loading, inference, test access, parameter search or training.
"""
from pathlib import Path
from collections import Counter
import csv,hashlib,json,math,os,sys

BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'outputs/v4-comparison-20261215'

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def main():
    inspection=read(OUT/'intake/download-inspection.json')
    entries=[e for source in inspection['files'] for e in source['recovered_entries'] if e['member'].endswith('/results.csv')]
    if len(entries)!=1:raise ValueError('Exactly one complete CRC-verified results.csv is required')
    source=Path(entries[0]['output'])
    if sha(source)!=entries[0]['sha256']:raise ValueError('Recovered CSV changed')
    folder=OUT/'training-partial';folder.mkdir(exist_ok=True)
    with source.open(encoding='utf-8-sig',newline='') as f:
        rows=[{k.strip():float(v) for k,v in row.items()} for row in csv.DictReader(f)]
    if [r['epoch'] for r in rows]!=list(range(1,51)):raise ValueError('CSV does not contain 50 unique ordered epochs')
    if any(not math.isfinite(value) for row in rows for value in row.values()):raise ValueError('Nonfinite training log value')
    metrics=['metrics/precision(B)','metrics/recall(B)','metrics/mAP50(B)','metrics/mAP50-95(B)']
    if any(not 0<=row[key]<=1 for row in rows for key in metrics):raise ValueError('Invalid metric range')
    if any(a['time']>=b['time'] for a,b in zip(rows,rows[1:])):raise ValueError('Cumulative training times are not monotonic')
    best=max(rows,key=lambda row:row['metrics/mAP50-95(B)']);last=rows[-1];first=rows[0]
    summary={'scope':'provisional_validation_training_log_only','source':'complete CRC-verified CSV entry recovered from incomplete ZIP',
        'results_csv_sha256':sha(source),'csv_epochs_verified':50,'gpu':'Tesla T4 stated by user, not independently verified from complete environment metadata',
        'cumulative_csv_time_seconds':last['time'],'best_logged_map50_95_epoch':int(best['epoch']),
        'best_checkpoint_identity_or_epoch_verified':False,'first_epoch':first,'last_epoch':last,'best_logged_map50_95_row':best,
        'last_ten_map50_95_range':[min(r['metrics/mAP50-95(B)'] for r in rows[-10:]),max(r['metrics/mAP50-95(B)'] for r in rows[-10:])],
        'model_loaded':False,'diagnostic_or_video_inference_performed':False,'independent_test_used':False,'training_performed':False}
    dump(folder/'summary.json',summary)
    # Preserve actual logged numbers. No invented diagnostic TP/FP/FN or F1.
    with (folder/'logged-metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    os.environ['MPLCONFIGDIR']=str(BASE/'.cache/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    epochs=[r['epoch'] for r in rows];fig,axes=plt.subplots(2,3,figsize=(14,7.5))
    for ax,key,title in zip(axes[0],['box_loss','cls_loss','dfl_loss'],['Localisation','Classification','Distribution des boîtes']):
        ax.plot(epochs,[r['train/'+key] for r in rows],label='Train',color='#2463a5')
        ax.plot(epochs,[r['val/'+key] for r in rows],label='Validation provisoire',color='#cd8020')
        ax.set_title(title);ax.set_xlabel('Epoch');ax.set_ylabel('Loss');ax.legend(fontsize=8);ax.grid(alpha=.15)
    for key,color,label in [('metrics/precision(B)','#2463a5','Precision consignée'),('metrics/recall(B)','#21836c','Recall consigné')]:
        axes[1,0].plot(epochs,[r[key]*100 for r in rows],color=color,label=label)
    axes[1,0].set_title('P / R agrégés du CSV');axes[1,0].set_ylabel('%');axes[1,0].legend(fontsize=8)
    for key,color,label in [('metrics/mAP50(B)','#2463a5','AP50'),('metrics/mAP50-95(B)','#7e4da1','AP50–95')]:
        axes[1,1].plot(epochs,[r[key]*100 for r in rows],color=color,label=label)
    axes[1,1].axvline(best['epoch'],color='#666',ls=':',label='Meilleur AP50–95 consigné');axes[1,1].legend(fontsize=8)
    axes[1,1].set_title('Validation provisoire');axes[1,1].set_ylabel('%')
    for key in ['lr/pg0','lr/pg1','lr/pg2']:axes[1,2].plot(epochs,[r[key] for r in rows],label=key)
    axes[1,2].set_title('Learning rates réellement consignés');axes[1,2].set_yscale('log');axes[1,2].legend(fontsize=8)
    for ax in axes[1]:ax.set_xlabel('Epoch');ax.grid(alpha=.15)
    fig.suptitle('V4 — 50 epochs vérifiées dans le CSV récupéré\nRéférences provisoires ; comparaison V1–V4 encore non exécutée',fontsize=13)
    fig.tight_layout();fig.savefig(folder/'learning-curves-PRELIMINARY.png',dpi=160);plt.close(fig)
    # Freeze the existing, unchanged evaluation protocol for the eventual run.
    from scripts import evaluate_human_annotations as core
    from scripts import evaluate_preliminary_annotations as preliminary
    reference=BASE/'outputs/v4-preparation-20261213/annotation-pack/assisted-review-20261213/annotations-ai-draft.json'
    pack=BASE/'outputs/v4-preparation-20261213/annotation-pack'
    document=read(reference);items=core.validate_annotations(document,pack,reference_mode='preliminary')
    previous=read(BASE/'outputs/preliminary-evaluation-20261213/metrics/manifest.json')
    if sha(reference)!=previous['reference']['sha256'] or sha(pack/'manifest.json')!=previous['pack']['manifest_sha256']:
        raise ValueError('Diagnostic reference or source pack differs from the old comparison')
    videos=[]
    for name in ['istock.mp4','video2.mp4','video3.mp4']:
        path=BASE/'medias_test/videos'/name;videos.append({'path':str(path),'sha256':sha(path)})
    protocol={'status':'ready_protocol_waiting_for_complete_v4_weights','diagnostic_images':len(items),
        'reference_sha256':sha(reference),'pack_manifest_sha256':sha(pack/'manifest.json'),
        'reference_status':'provisional_user_declared_visual_review_no_signed_second_review',
        'confidence':.25,'nms_iou':.45,'matching_iou':.50,'matching_rule':core.MATCHING_RULE,
        'evaluator_sha256':sha(Path(core.__file__)),'model_profiles':{'V1':416,'V2':640,'V3':640,'V4':640},
        'device':'cpu','threads':4,'tracking_initially':False,'video_every_n':1,'source_videos':videos,
        'independent_test_28_allowed':False,'training_allowed':False}
    dump(OUT/'comparison-protocol.json',protocol)
    table='\n'.join(f"| {label} | {first[key]*100:.2f} % | {last[key]*100:.2f} % |" for label,key in
        [('Precision consignée',metrics[0]),('Recall consigné',metrics[1]),('AP50',metrics[2]),('AP50–95',metrics[3])])
    report=f'''# V4 — analyse disponible, téléchargement à terminer

Les fichiers complets `best_v4.pt` et `V4_20261215T184231Z_446ad1-results-PRELIMINARY.zip` ne sont pas présents dans les emplacements accessibles recherchés. Deux fichiers `.crdownload` du projet ont été identifiés : un début de checkpoint PyTorch de829431 octets et le début de l'archive des résultats de522997 octets. Leurs annuaires ZIP de fin sont absents. Les originaux ont été conservés ; aucune réparation, désérialisation ou installation du modèle tronqué n'a été tentée.

## Ce qui a réellement été récupéré

Le premier membre de l'archive est bien le `results.csv` du run demandé. Sa fin de flux compressé, son CRC et ses longueurs ont été vérifiés. Le CSV entier de6150 octets contient **50 epochs consécutives**, sans valeurs non finies, et une chronologie cumulative cohérente. Une image `val_batch0_labels.jpg` a aussi été récupérée intégralement avec CRC valide. Le membre suivant `labels.jpg` est tronqué et n'a pas été récupéré.

| Métrique native du CSV, références provisoires | Epoch1 | Epoch50 |
|---|---:|---:|
{table}

Meilleur AP50–95 **consigné** : **{best['metrics/mAP50-95(B)']*100:.2f} % à l'epoch{int(best['epoch'])}**. Cela ne vérifie ni l'identité ni l'epoch exacte des poids `best_v4.pt`, encore incomplets. Temps cumulatif final du CSV :{last['time']:.2f} s, environ{last['time']/60:.2f} minutes ; ce n'est pas un benchmark CPU. Tesla T4 est indiqué par l'utilisateur, sans métadonnées d'environnement complètes accessibles pour confirmation.

Les losses Train et Validation diminuent entre le début et la fin : localisation Train {first['train/box_loss']:.5f}→{last['train/box_loss']:.5f}, Validation {first['val/box_loss']:.5f}→{last['val/box_loss']:.5f} ; classification Train {first['train/cls_loss']:.5f}→{last['train/cls_loss']:.5f}, Validation {first['val/cls_loss']:.5f}→{last['val/cls_loss']:.5f}. Le CSV montre une progression de l'accord avec les références provisoires durant l'entraînement. Ces seules différences ne prouvent pas une amélioration face aux anciens modèles ni l'absence de surapprentissage.

![Courbes récupérées](training-partial/learning-curves-PRELIMINARY.png)

## Comparaison quatre modèles encore bloquée

Les30 images et leurs références sont inchangées par rapport à la comparaison précédente : SHA confirmé. Le protocole existant est conservé : confidence0.25, NMS0.45, correspondanceIoU0.50, appariement par classe identique, CPU quatre threads, V1=416 et V2/V3/V4=640. Les trois vidéos ont été retrouvées et leurs SHA enregistrés dans `comparison-protocol.json`.

**Non exécutés faute de poids V4 complets :** inférence sur30 diagnostics, comptages TP/FP/FN et métriques par classe de V4, comparaison CPU des quatre modèles, tests sur les trois vidéos, vérification des casques noirs/personnes éloignées/gilets masqués et activation d'une V4 sélectionnable dans l'application. Aucun score V4 sur ces entrées n'a été inventé. Les métriques d'entraînement ci-dessus ne sont pas comparées directement aux anciennes métriques de datasets ou seuils différents.

Le modèle par défaut, les anciens modèles, l'application et les références sont inchangés. Les28 images du test réservé n'ont pas été utilisées. Aucun entraînement lancé.

Pour poursuivre, terminer ou recommencer le téléchargement des deux fichiers complets sur D:, puis indiquer leurs chemins. Les `.crdownload` ci-dessus ne doivent pas être simplement renommés : des octets manquent.
'''
    for before,after in [('de829431','de 829 431'),('de522997','de 522 997'),('de6150','de 6 150'),('Epoch1','Epoch 1'),('Epoch50','Epoch 50'),
        ("l'epoch", "l'epoch "),('CSV :','CSV : '),('environ','environ '),('Les30','Les 30'),('sur30','sur 30'),
        ('confidence0.25','confidence 0.25'),('NMS0.45','NMS 0.45'),('correspondanceIoU0.50','correspondance IoU 0.50'),('Les28','Les 28')]:report=report.replace(before,after)
    (OUT/'REPORT_PARTIAL_FR.md').write_text(report,encoding='utf-8')
    print(json.dumps({'status':'partial_training_analysis_complete_waiting_for_weights','epochs':50,
        'last_precision':last[metrics[0]],'last_recall':last[metrics[1]],'last_map50':last[metrics[2]],'last_map50_95':last[metrics[3]],
        'best_logged_map50_95':best['metrics/mAP50-95(B)'],'best_logged_epoch':int(best['epoch']),
        'report':str(OUT/'REPORT_PARTIAL_FR.md'),'training_performed':False},ensure_ascii=False,indent=2))

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    if str(BASE) not in sys.path:sys.path.insert(0,str(BASE))
    main()
