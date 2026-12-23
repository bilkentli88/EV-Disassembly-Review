from pathlib import Path
import sys,numpy as np,pandas as pd
from EV_Structural_Observability_Audit import LEVELS,NESTED,intern,role_features,wl_colors,target_mask
import argparse, hashlib
ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--output',default='observability_results');args=ap.parse_args()
D=Path(args.data);O=Path(args.output);O.mkdir(parents=True,exist_ok=True)
expected_hashes={'battery_catalogue.csv': 'a1de7eadff569c511f8aeabf1fa7013bc249f4ad450a7f9bf6a09ca1710371b3', 'parts.csv': '3ceaba9d186dcc7342499e3ccf432a07c78b75dbd4cc732c0b43a92aa140c790', 'fixations.csv': '5bc454a59509275b199828fc7376d28507046bffd28c3f4ec23f076d8bd52339', 'operations.csv': '8cfad668c5b87765dc4de044d72c8b8ce439d67740506a422e4597dc4fc4ba05'}
for x,h in expected_hashes.items():assert hashlib.sha256((D/x).read_bytes()).hexdigest()==h,x
bat,p,f,o=[pd.read_csv(D/(x+'.csv')) for x in ['battery_catalogue','parts','fixations','operations']]
pb=p.set_index('id').battery_id.to_dict();fb=f.set_index('id').battery_id.to_dict();o['battery_id']=[fb[int(x)] if pd.notna(x) else pb[int(y)] for x,y in zip(o.fixation_id,o.part_id)]
rows=[]
for b,name in bat.set_index('id').name.items():
 print(b,name,flush=True)
 pp=p[p.battery_id==b];ff=f[f.battery_id==b];oo=o[o.battery_id==b].set_index('id')
 def voc(df,c):return {x:i+1 for i,x in enumerate(sorted(set(df.loc[df.battery_id!=b,c].dropna().astype(str))))}
 pv,fv,sv=voc(p,'class'),voc(f,'class'),voc(o,'skill_id');ids={x:i for i,x in enumerate(pp.id)};n=len(ids);nc=np.array([pv.get(str(x),0) for x in pp['class']]);fd={int(r.id):(ids[r.fromPartID],ids[r.toPartID],fv.get(str(r['class']),0),str(r['class'])) for _,r in ff.iterrows()}
 start=set(oo.index)-set(oo.next_op_id.dropna().astype(int));assert len(start)==1;cur=start.pop();seq=[]
 while True:
  seq.append(cur);nx=oo.loc[cur,'next_op_id']
  if pd.isna(nx):break
  cur=int(nx)
 assert len(seq)==len(oo)==len(set(seq))
 roles=[];cat=[];groups=[];events=[]
 for op in seq:
  r=oo.loc[op];sk=sv.get(str(r.skill_id),0)
  if pd.notna(r.fixation_id):
   fid=int(r.fixation_id);u,v,e,raw=fd[fid];roles.append((u,v,-1));cat.append((sk,0,e,nc[u],nc[v],0));groups.append(('f',str(r.skill_id),raw,u,v));events.append(('f',fid))
  else:
   u=ids[int(r.part_id)];roles.append((-1,-1,u));cat.append((sk,1,0,0,0,nc[u]));groups.append(('p',str(r.skill_id),u));events.append(('p',u))
 roles=np.array(roles);cat=np.array(cat);groups=intern(groups);valid=roles>=0;safe=np.maximum(roles,0);T=len(seq);ts=[set(r[r>=0]) for r in roles];init=np.zeros(n,np.float32)
 for u,v,e,_ in fd.values():init[u]+=1;init[v]+=1
 denom=max(1,float(init.max()));num=(init/denom)[safe]*valid;active=np.ones(n,bool);complete=np.zeros(n,bool);removed=set();touch=np.zeros(n,int);last=np.full(n,-1,int);hist=np.zeros((n,3,len(sv)+1),int)
 def snapshot():
  ret=[{'u':u,'v':v,'edge_type':e} for fid,(u,v,e,_) in fd.items() if fid not in removed and active[u] and active[v]];deg=np.zeros(n,np.float32);typed=np.zeros((n,len(fv)+1),np.float32)
  for r in ret:
   for u in (r['u'],r['v']):deg[u]+=1;typed[u,r['edge_type']]+=1
  local=np.column_stack([x[safe]*valid for x in [deg/denom,deg/np.maximum(init,1),active.astype(np.float32),complete.astype(np.float32)]]+[(typed[safe]*valid[...,None]/denom).reshape(T,-1)]).astype(np.float32)
  return ret,deg,local
 _,_,initial=snapshot()
 for t,(kind,k) in enumerate(events[:-1]):
  if kind=='f':removed.add(k)
  else:complete[k]=True
  ret,deg,_=snapshot();active[complete&(deg==0)]=False;ret,deg,local=snapshot()
  for u in ts[t]:touch[u]+=1;last[u]=t
  mark=np.zeros((n,3),int)
  for j,u in enumerate(roles[t]):
   if u>=0:hist[u,j,cat[t,0]]+=1;mark[u,j]=1
  keys=[(int(nc[u]),int(init[u]),int(deg[u]),bool(active[u]),bool(complete[u]),tuple(mark[u])) for u in range(n)];w1,w2,w3,ws,rounds=wl_colors(keys,ret,n)
  c=np.arange(t+1,T);cr=roles[c];a=ts[t];overlap=np.array([[float(len(a&ts[i])>0),len(a&ts[i])/2,len(a&ts[i])/max(1,len(a|ts[i]))] for i in c],np.float32)
  sem=cat[c];fixed=np.column_stack([sem,num[c],overlap]);frozen=np.column_stack([fixed,initial[c]]);dyn=np.column_stack([fixed,local[c]]);union=np.column_stack([dyn,initial[c]]);seed=np.column_stack([union,role_features(intern(keys),cr)]);wl1=np.column_stack([seed,role_features(w1,cr)]);wl2=np.column_stack([wl1,role_features(w2,cr)]);wl3=np.column_stack([wl2,role_features(w3,cr)]);stable=np.column_stack([wl3,role_features(ws,cr)]);history=np.column_stack([stable,role_features(np.column_stack([touch,t-last,hist.reshape(n,-1)]),cr)])
  gm=groups[c]==groups[t+1];masks=dict(zip(LEVELS,[target_mask(x) for x in [sem,frozen,dyn,union,seed,wl1,wl2,wl3,stable,history]]+[gm]))
  for x,m in masks.items():assert m[0] and np.all(m[gm]),(b,t,x)
  for x,y in zip(NESTED,NESTED[1:]):assert np.all(~masks[y]|masks[x]),(b,t,x,y)
  row=dict(battery_id=b,battery=name,position=t,candidate_size=len(c),stage=['early','middle','late'][min(2,int(3*t/(T-1)))],WL_rounds=rounds)
  for x,m in masks.items():row[x+'_multiplicity']=int(m.sum());row[x+'_bound']=1/m.sum();row[x+'_collision']=m.sum()>1
  rows.append(row)
s=pd.DataFrame(rows);assert len(s)==2271 and s.battery_id.nunique()==10
cols=[k+'_bound' for k in LEVELS];pc=s.groupby(['battery_id','battery'])[[*cols,*[k+'_collision' for k in LEVELS]]].mean().reset_index();avg=pc[cols].mean();summary=pd.DataFrame({'representation':LEVELS,'bound_pct':[100*avg[k+'_bound'] for k in LEVELS],'target_collision_pct':[100*pc[k+'_collision'].mean() for k in LEVELS]});summary['gain_vs_R2_pp']=summary.bound_pct-100*avg['R2_dynamic_bound'];summary['fraction_gap_closed']=summary.gain_vs_R2_pp/(100*(avg['recorded_action_bound']-avg['R2_dynamic_bound']))
s.to_csv(O/'observability_states.csv',index=False);pc.to_csv(O/'observability_products.csv',index=False);summary.to_csv(O/'observability_summary.csv',index=False)
stage=s.groupby(['battery_id','battery','stage'])[cols].mean().reset_index().groupby('stage')[cols].mean()*100;stage.to_csv(O/'observability_stages_pct.csv');(s[s.candidate_size>1].groupby(['battery_id','battery'])[cols].mean().mean()*100).to_csv(O/'observability_without_singletons_pct.csv')
print(summary.to_string(index=False));print(pc[['battery',*cols]].to_string(index=False));print(stage.to_string())
