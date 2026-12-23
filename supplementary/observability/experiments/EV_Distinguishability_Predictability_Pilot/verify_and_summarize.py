from pathlib import Path
import itertools,numpy as np,pandas as pd,xgboost,sys,json
O=Path('results');s=pd.read_csv(O/'states.csv');assert len(s)==13626 and not s.duplicated(['id','condition','position']).any();assert s.condition.nunique()==6
cols=['h1','h3','mrr','bound'];mapping={'base':0,'graph':1,'recency':2,'joint':3,'scrambled':2,'graph_scrambled':3}
maxerr=0.;index=Path('query_index');index.mkdir(exist_ok=True)
for i in range(1,11):
 d=np.load(f'features/{i}.npz');np.savez_compressed(index/f'{i}.npz',y=d['y'],groups=d['groups'],stages=d['stages'],bounds=d['bounds'],battery=d['battery'])
 for cond,j in mapping.items():
  sc=np.load(O/f'scores_{i}_{cond}.npy');q=np.r_[0,np.cumsum(d['groups'])];assert len(sc)==q[-1];targetrows=s[(s.id==i)&(s.condition==cond)].sort_values('position');vals=[]
  for t,(l,r) in enumerate(zip(q[:-1],q[1:])):
   a=sc[l:r];v=a[d['y'][l:r]==1].item();g=int((a>v+1e-8).sum());k=int((abs(a-v)<=1e-8).sum());vals.append([1/k if g==0 else 0,max(0,min(k,3-g))/k,np.mean(1/np.arange(g+1,g+k+1)),d['bounds'][t,j]])
  maxerr=max(maxerr,float(np.max(np.abs(targetrows[cols].to_numpy()-vals))))
assert maxerr<1e-12,maxerr
p=s.groupby(['id','battery','condition'])[cols].mean()*100;p.to_csv(O/'products_pct.csv');q=p.groupby('condition').mean();q['gap']=q.bound-q.h1;q.to_csv(O/'summary_pct.csv');w=p.h1.unstack();out=[]
for a,b in [('graph','base'),('recency','base'),('joint','graph'),('recency','scrambled'),('joint','graph_scrambled'),('scrambled','base'),('joint','base')]:
 d=w[a]-w[b];sf=np.array(list(itertools.product([-1,1],repeat=10)))@d.to_numpy()/10;out.append([a,b,d.mean(),(d>1e-10).sum(),(d< -1e-10).sum(),(abs(sf)>=abs(d.mean())-1e-10).mean(),(d.sum()-d.max())/9,(d.sum()-d.min())/9])
pd.DataFrame(out,columns=['a','b','delta_pp','wins','losses','unadjusted_signflip_p_exploratory','omission_min','omission_max']).to_csv(O/'contrasts.csv',index=False)
s.groupby(['id','stage','condition'])[cols].mean().groupby(['stage','condition']).mean().mul(100).to_csv(O/'stage_pct.csv');s[s.candidates>1].groupby(['id','condition'])[cols].mean().groupby('condition').mean().mul(100).to_csv(O/'non_singleton_pct.csv');report={'state_records':len(s),'fits':60,'max_score_metric_reconstruction_error':maxerr,'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'xgboost':xgboost.__version__};(O/'verification.json').write_text(json.dumps(report,indent=2));print(report);print(q)
