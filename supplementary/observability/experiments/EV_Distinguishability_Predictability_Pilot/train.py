import numpy as np,pandas as pd,xgboost as xgb
from pathlib import Path
D={i:dict(np.load(f'features/{i}.npz')) for i in range(1,11)}
C={'base':['base'],'graph':['base','graph'],'recency':['base','history'],'joint':['base','graph','history'],'scrambled':['base','scramble'],'graph_scrambled':['base','graph','scramble']}
O=Path('results');O.mkdir(exist_ok=True)
for i,d in D.items():
 rng=np.random.default_rng(17+i);idx=[];qs=[];off=0
 for q in d['groups']:
  y=d['y'][off:off+q];assert y.sum()==1
  if q>1:
   neg=np.flatnonzero(y==0);sel=np.r_[np.flatnonzero(y),rng.choice(neg,min(16,len(neg)),replace=False)];rng.shuffle(sel);idx.extend(off+sel);qs.append(len(sel))
  off+=q
 d['idx']=np.array(idx);d['q']=np.array(qs)
rows=pd.read_csv(O/'states.csv').values.tolist() if (O/'states.csv').exists() else []; done={(r[0],r[2]) for r in rows}
for hold in D:
 train=[i for i in D if i!=hold];test=D[hold];yg=np.concatenate([D[i]['y'][D[i]['idx']] for i in train]);qg=np.concatenate([D[i]['q'] for i in train]);off=np.r_[0,np.cumsum(test['groups'])]
 for name,keys in C.items():
  if (hold,name) in done:continue
  xx=np.concatenate([np.column_stack([D[i][k][D[i]['idx']] for k in keys]) for i in train]);xt=np.column_stack([test[k] for k in keys]);dm=xgb.DMatrix(xx,label=yg,nthread=2);dm.set_group(qg)
  model=xgb.train(dict(objective='rank:pairwise',tree_method='hist',max_depth=4,eta=.08,subsample=.9,colsample_bytree=1,seed=17,nthread=2,verbosity=0),dm,num_boost_round=40)
  score=model.predict(xgb.DMatrix(xt,nthread=2));np.save(O/f'scores_{hold}_{name}.npy',score)
  vals=[]
  for t,(l,r) in enumerate(zip(off[:-1],off[1:])):
   sc=score[l:r];y=test['y'][l:r];target=sc[y==1][0];g=int((sc>target+1e-8).sum());k=int((abs(sc-target)<=1e-8).sum());hit=1/k if g==0 else 0;h3=max(0,min(k,3-g))/k;mrr=np.mean(1/np.arange(g+1,g+k+1));j={'base':0,'graph':1,'recency':2,'joint':3,'scrambled':2,'graph_scrambled':3}[name];bound=test['bounds'][t,j];assert hit<=bound+1e-6,(hold,t,name,hit,bound)
   row=[hold,str(test['battery']),name,t,int(test['stages'][t]),r-l,hit,h3,mrr,bound];rows.append(row);vals.append(row[-4:])
  print(hold,name,np.round(np.mean(vals,axis=0)*100,3),flush=True)
  pd.DataFrame(rows,columns=['id','battery','condition','position','stage','candidates','h1','h3','mrr','bound']).to_csv(O/'states.csv',index=False)
