"""Recreate observability and prediction vector figures from archived summary CSVs.
Run with Python 3, pandas, matplotlib. No model fitting.
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
P = Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
order=['early','middle','late']; x=np.arange(3)
f=pd.read_csv(P/'factorial_stages_pct.csv').set_index('stage').loc[order]
a=pd.read_csv(P/'all_candidate_stages.csv').set_index('stage').loc[order]
fig,axs=plt.subplots(1,2,figsize=(6.5,2.65),layout='constrained')
for ax,ys,title in [(axs[0],[f.graph_gain,f.history_gain], '(a) Recorded successor'),(axs[1],[100*(a.uniform_target_graph-a.uniform_target_base),100*(a.uniform_target_history-a.uniform_target_base)],'(b) Uniform over candidates')]:
 for y,lab,c,ls,m in zip(ys,['Structural','Historical'],['#235c90','#ac5622'],['-','--'],['o','s']):
  ax.plot(x,y,label=lab,color=c,ls=ls,marker=m,lw=1.6,ms=4.5)
 ax.set_xticks(x,['Early','Middle','Late']); ax.set_ylim(bottom=0); ax.set_title(title,loc='left'); ax.set_ylabel('Resolution gain (pp)'); ax.grid(axis='y',alpha=.23); ax.set_axisbelow(True)
axs[0].legend(loc='upper left',frameon=False); axs[1].legend(loc='upper right',frameon=False)
fig.savefig(P.parent/'observability_stage_gains.pdf',bbox_inches='tight'); plt.close(fig)
q=pd.read_csv(P/'pilot_products_pct.csv').pivot(index=['id','battery'],columns='condition',values='h1').sort_index()
fig,ax=plt.subplots(figsize=(6.1,3.6),layout='constrained'); y=np.arange(len(q));
for off,vals,label,c,m in [(-.19,q.graph-q.base,'Graph minus baseline','#235c90','o'),(0,q.recency-q.base,'Recency minus baseline','#ac5622','s'),(.19,q.joint-q.graph,'Joint minus graph','#4a4a4a','^')]:
 ax.scatter(vals,y+off,label=label,c=c,marker=m,s=20,zorder=3)
ax.axvline(0,color='0.35',lw=.9); ax.set_yticks(y,[b for _,b in q.index]); ax.invert_yaxis(); ax.set_xlabel('Held-out Hits@1 difference (pp)'); ax.grid(axis='x',alpha=.24); ax.set_axisbelow(True); ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False); fig.savefig(P.parent/'recency_pilot_product_differences.pdf',bbox_inches='tight');plt.close(fig)
