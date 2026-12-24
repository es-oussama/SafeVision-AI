"""Render six visual examples of draft semantics, without changing dataset pixels."""
import json
import os
from pathlib import Path
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'datasets/v4_20261214_quality'
os.environ['MPLCONFIGDIR']=str(BASE/'.matplotlib-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def main():
    rows=json.loads((BASE/'review/vest-decisions.json').read_text(encoding='utf-8'))
    by={r['review_id']:r for r in rows}
    selected=[('V1283','Chemise à manches : retrait proposé'),('V1339','Veste ordinaire : retrait proposé'),
        ('V0850','Gilet ou sangles : cas ambigu'),('V0598','Gilet gris : conservation proposée'),
        ('V0424','Gilet rose : conservation proposée'),('V0694','Gilet sans porteur : conservation proposée')]
    fig,axes=plt.subplots(2,3,figsize=(12,8),dpi=150)
    for ax,(rid,title) in zip(axes.flat,selected):
        r=by[rid];x,y,x2,y2=r['bbox_xyxy'];w,h=x2-x,y2-y
        ip=BASE/'candidate/images/all'/r['filename']
        with Image.open(ip) as im:
            left=max(0,int(x-w*.45));top=max(0,int(y-h*.3))
            right=min(im.width,int(x2+w*.45+1));bottom=min(im.height,int(y2+h*.3+1))
            crop=im.crop((left,top,right,bottom))
            ax.imshow(crop)
        keep=r['decision']=='keep_vest_draft'
        color='#1a9b65' if keep else '#c58b17' if r['decision'].startswith('ambiguous_') else '#e04d37'
        ax.add_patch(Rectangle((x-left,y-top),w,h,fill=False,edgecolor=color,linewidth=2))
        ax.set_title(rid+' — '+title,fontsize=9)
        ax.axis('off')
    fig.suptitle('Exemples de propositions IA — aucune validation humaine\nBoîte fournisseur affichée ; seul le label dérivé est proposé à corriger',fontsize=12)
    fig.tight_layout(rect=[0,0,1,.92]);fig.savefig(BASE/'plots/annotation-examples.png');plt.close(fig)
    print('Six draft semantic examples rendered; original pixels untouched.')


if __name__=='__main__':main()
