from pathlib import Path
import sys,numpy as np,pandas as pd
from EV_Structural_Observability_Audit import LEVELS,NESTED,intern,role_features,wl_colors,target_mask
import argparse, hashlib, json
ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--output',default='observability_results');args=ap.parse_args()
D=Path(args.data);O=Path(args.output);O.mkdir(parents=True,exist_ok=True)
expected_hashes={'battery_catalogue.csv': 'a1de7eadff569c511f8aeabf1fa7013bc249f4ad450a7f9bf6a09ca1710371b3', 'parts.csv': '3ceaba9d186dcc7342499e3ccf432a07c78b75dbd4cc732c0b43a92aa140c790', 'fixations.csv': '5bc454a59509275b199828fc7376d28507046bffd28c3f4ec23f076d8bd52339', 'operations.csv': '8cfad668c5b87765dc4de044d72c8b8ce439d67740506a422e4597dc4fc4ba05'}
for x,h in expected_hashes.items():assert hashlib.sha256((D/x).read_bytes()).hexdigest()==h,x
bat,p,f,o=[pd.read_csv(D/(x+'.csv')) for x in ['battery_catalogue','parts','fixations','operations']]
pb=p.set_index('id').battery_id.to_dict();fb=f.set_index('id').battery_id.to_dict();o['battery_id']=[fb[int(x)] if pd.notna(x) else pb[int(y)] for x,y in zip(o.fixation_id,o.part_id)]
rows=[]; witnesses=[]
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
  hist_features=role_features(np.column_stack([touch,t-last,hist.reshape(n,-1)]),cr)
  fm={'base':target_mask(seed),'graph':target_mask(stable),'history':target_mask(np.column_stack([seed,hist_features])),'joint':target_mask(history)}
  assert np.array_equal(fm['joint'],fm['graph'] & fm['history']),(b,t)
  assert np.all(~fm['graph'] | fm['base']) and np.all(~fm['history'] | fm['base']),(b,t)
  gm=groups[c]==groups[t+1];masks=dict(zip(LEVELS,[target_mask(x) for x in [sem,frozen,dyn,union,seed,wl1,wl2,wl3,stable,history]]+[gm]))
  for x,m in masks.items():assert m[0] and np.all(m[gm]),(b,t,x)
  for x,y in zip(NESTED,NESTED[1:]):assert np.all(~masks[y]|masks[x]),(b,t,x,y)
  row=dict(battery_id=b,battery=name,position=t,candidate_size=len(c),stage=['early','middle','late'][min(2,int(3*t/(T-1)))],WL_rounds=rounds)
  for x,m in masks.items():row[x+'_multiplicity']=int(m.sum());row[x+'_bound']=1/m.sum();row[x+'_collision']=m.sum()>1
  for x,m in fm.items():
   assert m[0] and np.all(m[gm]),(b,t,x)
   row[x+'_multiplicity']=int(m.sum());row[x+'_bound']=1/m.sum();row[x+'_collision']=m.sum()>1
  row['removed_by_graph_only']=int((fm['base'] & ~fm['graph'] & fm['history']).sum())
  row['removed_by_history_only']=int((fm['base'] & fm['graph'] & ~fm['history']).sum())
  row['removed_by_both']=int((fm['base'] & ~fm['graph'] & ~fm['history']).sum())

  gmat=stable; hmat=np.column_stack([seed,hist_features]); jmat=history
  def cls(x):
   inv=intern(map(tuple,x.tolist()));ct=np.bincount(inv);return inv,ct[inv],len(ct)
  gi,gs,ng=cls(gmat);hi,hs,nh=cls(hmat);ji,js,nj=cls(jmat);bi,bs,nb=cls(seed)
  pi=intern(zip(gi,hi));assert len(set(zip(pi,ji)))==nj==len(set(pi))
  crossing=(js<gs)&(js<hs)
  row.update(all_candidates_crossing=int(crossing.sum()),crossing_joint_classes=len(set(ji[crossing])),any_crossing=bool(crossing.any()),graph_classes=ng,history_classes=nh,joint_classes=nj,base_classes=nb,uniform_target_joint_gain=float(np.mean(1/js-np.maximum(1/gs,1/hs))),target_crossing=bool(crossing[0]),uniform_target_base=nb/len(c),uniform_target_graph=ng/len(c),uniform_target_history=nh/len(c),uniform_target_joint=nj/len(c),remaining_edge_fraction=len(ret)/len(fd),history_touched_fraction=float(np.mean(touch>0)))
  if crossing.any() and not witnesses:
   i=int(np.flatnonzero(crossing)[0]);j=int(np.flatnonzero((gi==gi[i])&(hi!=hi[i]))[0]);k=int(np.flatnonzero((hi==hi[i])&(gi!=gi[i]))[0]);witnesses.append(dict(battery=name,position=int(t),operation_ids=[int(seq[c[x]]) for x in [i,j,k]],roles=[roles[c[x]].tolist() for x in [i,j,k]],graph_classes=[int(gi[x]) for x in [i,j,k]],history_classes=[int(hi[x]) for x in [i,j,k]],joint_classes=[int(ji[x]) for x in [i,j,k]],recorded_target_id=int(seq[c[0]])))

  for nm,features in [('count',touch),('recency',t-last),('role_skill',hist.reshape(n,-1)),('count_recency',np.column_stack([touch,t-last]))]:
   x=np.column_stack([seed,role_features(features,cr)])
   xi,xs,nx=cls(x)
   row[nm+'_uniform']=nx/len(c);row[nm+'_target']=1/xs[0]
   # Same base and full history include these descriptors, verify nesting.
   assert len(set(zip(hi,xi)))==len(set(hi))
   assert len(set(zip(xi,bi)))==len(set(xi))
   assert np.all(xi[gm]==xi[0])
  rows.append(row)
s=pd.DataFrame(rows);assert len(s)==2271 and s.battery_id.nunique()==10

old=pd.read_csv(Path(__file__).parent/'previous_observability_states.csv')
m=s.merge(old,on=['battery_id','position'],suffixes=('','_old'),validate='one_to_one')
assert len(m)==len(s)==len(old)==2271
for k in LEVELS: np.testing.assert_array_equal(m[k+'_multiplicity'],m[k+'_multiplicity_old'])
levels=['base','graph','history','joint'];cols=[k+'_bound' for k in levels]
for k in ['graph','history','joint']:s[k+'_gain']=s[k+'_bound']-s.base_bound
s['interaction']=s.joint_bound-s.graph_bound-s.history_bound+s.base_bound
s['history_given_graph']=s.joint_bound-s.graph_bound
s['graph_given_history']=s.joint_bound-s.history_bound
for k in ['graph','history','joint']:s[k+'_improves']=s[k+'_multiplicity']<s.base_multiplicity
s['both_improve']=s.graph_improves & s.history_improves
s['positive_interaction']=s.interaction>1e-12
s['negative_interaction']=s.interaction< -1e-12
s['zero_interaction']=~(s.positive_interaction|s.negative_interaction)
metrics=cols+[k+'_collision' for k in levels]+['graph_gain','history_gain','joint_gain','interaction','history_given_graph','graph_given_history','graph_improves','history_improves','joint_improves','both_improve','positive_interaction','negative_interaction','zero_interaction']
products=s.groupby(['battery_id','battery'])[metrics].mean()*100
stage=s.groupby(['battery_id','battery','stage'])[metrics].mean().groupby('stage').mean()*100
summary=products.mean().rename('percent_or_pp')
non=s[s.candidate_size>1].groupby(['battery_id','battery'])[metrics].mean().mean()*100
s.to_csv(O/'factorial_states.csv',index=False);products.to_csv(O/'factorial_products_pct.csv');stage.to_csv(O/'factorial_stages_pct.csv');summary.to_csv(O/'factorial_summary_pct.csv');non.rename('percent_or_pp').to_csv(O/'factorial_without_singletons_pct.csv')
loo=pd.DataFrame({str(b):products.drop(index=b,level=0).mean() for b in products.index.get_level_values(0)}).T
pd.DataFrame({'min':loo.min(),'max':loo.max()}).to_csv(O/'factorial_product_omission_pct.csv')
report={'dataset_hashes':'all four matched','products':10,'states':2271,'previous_audit_state_multiplicities':'all 11 levels exactly reproduced in every state','published_original_S5_state_rows':'not independently compared; same reconstructed feature builder as previous audit','factorial_intersection':'exact equality for every target class','recorded_group_invariance':'passed for every target class','metric':'ideal per-query target-class ranking, uniform tie-breaking; not achieved accuracy','interaction':'joint - graph - history + base; descriptive bound-scale interaction, not information-theoretic synergy or causal attribution','units':'percent for bounds and indicator means, percentage points for differences','aggregation':'equal product weights; stages equal products within stage'}
(O/'verification.json').write_text(json.dumps(report,indent=2))
(O/'crossing_witness.json').write_text(json.dumps(witnesses,indent=2))
extra=['any_crossing','all_candidates_crossing','crossing_joint_classes','uniform_target_joint_gain','uniform_target_base','uniform_target_graph','uniform_target_history','uniform_target_joint','remaining_edge_fraction','history_touched_fraction']
s.groupby(['battery_id','battery'])[extra].mean().to_csv(O/'all_candidate_products.csv')
s.groupby(['battery_id','stage'])[extra].mean().groupby('stage').mean().to_csv(O/'all_candidate_stages.csv')
print('ALL CANDIDATES:',s[extra].sum().to_string()); print('target crossing',s.target_crossing.sum()); print('candidate occurrences',s.candidate_size.sum());print('equal product means',s.groupby('battery_id')[extra].mean().mean().to_string()); print('witness',witnesses)
print(summary.to_string());print(products[cols+['interaction']].to_string());print(stage[cols+['interaction','history_given_graph','graph_given_history']].to_string());print(non[cols+['interaction']].to_string())

metrics2=[x for x in s if x.endswith('_uniform') or x.endswith('_target')]+['uniform_target_base','uniform_target_graph','uniform_target_history','base_bound','history_bound']
s[['battery_id','battery','position','stage','candidate_size']+metrics2].to_csv(O/'history_ablation_states.csv',index=False)
s.groupby('battery_id')[metrics2].mean().to_csv(O/'history_ablation_products.csv')
s.groupby(['battery_id','stage'])[metrics2].mean().groupby('stage').mean().to_csv(O/'history_ablation_stages.csv')
print('HISTORY ABLATION',s.groupby('battery_id')[metrics2].mean().mean().to_string());print(s.groupby(['battery_id','stage'])[metrics2].mean().groupby('stage').mean().to_string())
