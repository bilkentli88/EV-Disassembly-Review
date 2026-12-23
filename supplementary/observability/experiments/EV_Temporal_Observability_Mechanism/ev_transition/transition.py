"""Controlled fixed-inventory node-action resolution study. No learning."""
import argparse, itertools, math
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx

def intern(keys):
    d={}; return [d.setdefault(k,len(d)) for k in keys]
def classes(keys): return len(set(keys))
def wl(base,edges,n):
    adj=[[] for _ in range(n)]
    for u,v,z in edges: adj[u].append((v,z));adj[v].append((u,z))
    c=intern(base)
    for _ in range(n):
        d=intern((c[i],tuple(sorted((z,c[j]) for j,z in adj[i]))) for i in range(n))
        if len(set(d))==len(set(c)):return d
        c=d
    raise RuntimeError('WL failed to stabilize')
def make(f,n,rng):
    s=int(rng.integers(2**31))
    if f=='cycle':g=nx.cycle_graph(n)
    elif f=='regular4':g=nx.random_regular_graph(4,n,seed=s)
    elif f=='ER_sparse':g=nx.gnp_random_graph(n,.085,seed=s)
    elif f=='ER_dense':g=nx.gnp_random_graph(n,.22,seed=s)
    elif f=='cliques':g=nx.disjoint_union_all([nx.complete_graph(6) for _ in range(n//6)])
    elif f=='matching':g=nx.Graph();g.add_nodes_from(range(n));g.add_edges_from((i,i+1) for i in range(0,n,2))
    else:raise ValueError(f)
    return sorted((min(u,v),max(u,v)) for u,v in g.edges)
def order(edges,policy,n,rng):
    if policy=='random':return [edges[i] for i in rng.permutation(len(edges))]
    rank=rng.permutation(n); p=rng.random(len(edges))
    if policy=='concentrated':return [edges[i] for i in sorted(range(len(edges)),key=lambda i:(min(rank[edges[i][0]],rank[edges[i][1]]),p[i]))]
    counts=np.zeros(n,int);remaining=set(range(len(edges)));out=[]
    while remaining:
        i=min(remaining,key=lambda i:(counts[edges[i][0]]+counts[edges[i][1]],max(counts[edges[i][0]],counts[edges[i][1]]),p[i]));remaining.remove(i);u,v=edges[i];counts[u]+=1;counts[v]+=1;out.append(edges[i])
    return out

def snapshot(n,initial,deleted,labels,types,mark=False):
    deleted=list(deleted); rem=set(initial)-set(deleted)
    d0=np.zeros((n,2),int);dt=d0.copy();touch=np.zeros(n,int);last=np.full(n,-1,int); full=[[] for _ in range(n)]
    for u,v in initial:d0[u,types[u,v]]+=1;d0[v,types[u,v]]+=1
    for u,v in rem:dt[u,types[u,v]]+=1;dt[v,types[u,v]]+=1
    for i,(u,v) in enumerate(deleted):
        for x in (u,v):touch[x]+=1;last[x]=i;full[x].append(i)
    current=set(deleted[-1]) if deleted and mark else set()
    base=[(int(labels[i]),tuple(d0[i]),tuple(dt[i]),i in current) for i in range(n)]
    g=wl(base,[(u,v,types[u,v]) for u,v in sorted(rem)],n)
    h=[(base[i],int(touch[i]),int(last[i])) for i in range(n)]
    hc=[(base[i],int(touch[i])) for i in range(n)]
    hf=[(base[i],tuple(full[i])) for i in range(n)]
    # Recency+touch exact formula; same-base implies equal touch because deletion-only.
    untouched=len({base[i] for i in range(n) if last[i]<0});touched=int((last>=0).sum())
    mutual=sum(last[u]==last[v]==i and base[u]==base[v] for i,(u,v) in enumerate(deleted))
    assert classes(h)==touched-mutual+untouched
    assert classes(hc)==classes(base)
    # Full incidence-history formula: indistinguishable touched pairs must share their sole deleted edge.
    isolated_pair=sum(touch[u]==touch[v]==1 and base[u]==base[v] for u,v in deleted)
    assert classes(hf)==touched-isolated_pair+untouched
    counts=[classes(x) for x in (base,g,h,list(zip(g,h)),hf,list(zip(g,hf)))]; b,ng,nh,nj,nf,njf=counts
    assert b<=ng<=nj and b<=nh<=nj and nh<=nf<=njf and nj<=njf
    return dict(base=b/n,graph=ng/n,history=nh/n,joint=nj/n,full_history=nf/n,joint_full=njf/n,graph_gain=(ng-b)/n,history_gain=(nh-b)/n,full_history_gain=(nf-b)/n,touched=touched/n,mutual=mutual/n,untouched_classes=untouched/n,remaining=len(rem)/max(1,len(initial)))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='results');ap.add_argument('--seeds',type=int,default=12);a=ap.parse_args();o=Path(a.out);o.mkdir(parents=True,exist_ok=True);n=48;rows=[]
    fams=['cycle','regular4','ER_sparse','ER_dense','cliques','matching'];policies=['random','concentrated','dispersed'];labels_modes=['homogeneous','typed'];grid=np.linspace(0,1,21)
    for fi,f in enumerate(fams):
      for s in range(a.seeds):
        rng=np.random.default_rng(np.random.SeedSequence([732,fi,s]));e=make(f,n,rng)
        for li,l in enumerate(labels_modes):
          r=np.random.default_rng(np.random.SeedSequence([733,fi,s,li]));labels=np.zeros(n,int) if li==0 else r.integers(0,3,n);types={x:0 if li==0 else int(r.integers(0,2)) for x in e}
          for pi,p in enumerate(policies):
            seq=order(e,p,n,np.random.default_rng(np.random.SeedSequence([734,fi,s,pi])))
            for mark in [False,True]:
              for q in grid:
                k=round(q*len(e));row=snapshot(n,e,seq[:k],labels,types,mark);rows.append(dict(family=f,seed=s,labels=l,policy=p,mark=mark,progress=q,k=k,m=len(e),**row))
    df=pd.DataFrame(rows);df.to_csv(o/'snapshots.csv',index=False)
    core=df[(~df.mark)&(df.labels=='homogeneous')&(df.policy=='random')]; metrics=['base','graph_gain','history_gain','full_history_gain','joint','touched']
    core.groupby(['family','progress'])[metrics].mean().to_csv(o/'primary_curves.csv')
    # Stages omit endpoints, fixed grid and equal seed/family weight. Transition = strictly graph > history early and converse late.
    d=df[(df.progress>0)&(df.progress<1)].copy();d['stage']=pd.cut(d.progress,[0,1/3,2/3,1],labels=['early','middle','late']);group=['family','seed','labels','policy','mark'];st=d.groupby(group+['stage'],observed=True)[metrics].mean().reset_index();st.to_csv(o/'replicate_stages.csv',index=False)
    v=st.pivot(index=group,columns='stage',values=['graph_gain','history_gain']);e=v['graph_gain']['early']-v['history_gain']['early'];l=v['graph_gain']['late']-v['history_gain']['late'];eps=1e-12;v2=pd.DataFrame({'early_difference':e,'late_difference':l,'transition':(e>eps)&(l< -eps),'reverse':(e< -eps)&(l>eps),'early_graph':e>eps,'late_history':l< -eps});v2.to_csv(o/'replicate_transitions.csv')
    v2.groupby(['family','labels','policy','mark']).mean().to_csv(o/'transition_summary.csv');st.groupby(['family','labels','policy','mark','stage'],observed=True)[metrics].mean().to_csv(o/'stage_summary.csv')
    # Exhaustive check of the conditional expected recency class count formula.
    E=[(0,1),(1,2),(2,3),(3,4),(1,3)];n0=6;lab=np.zeros(n0,int);ty={x:0 for x in E};degs=Counter(x for edge in E for x in edge);vals=[snapshot(n0,E,list(p),lab,ty)['history']*n0 for p in itertools.permutations(E)];base=[(degs[i],0) for i in range(n0)];same=[(u,v) for u,v in E if base[u]==base[v]];expected=len(degs)+len({base[i] for i in range(n0) if not degs[i]})-sum(1/(degs[u]+degs[v]-1) for u,v in same);assert abs(np.mean(vals)-expected)<1e-12
    print('rows',len(df),'replicate trajectories',len(v2),'all assertions passed');print('conditional enumeration',len(vals),np.mean(vals),expected)
    sel=v2.reset_index();sel=sel[(~sel.mark)&(sel.labels=='homogeneous')&(sel.policy=='random')];print(sel.groupby('family')[['early_difference','late_difference','transition','reverse']].mean().to_string());print('stage core');print(st[(~st.mark)&(st.labels=='homogeneous')&(st.policy=='random')].groupby(['family','stage'],observed=True)[metrics].mean().to_string());print('all conditions',v2[['transition','reverse','early_graph','late_history']].mean().to_string());print('by policy',v2.groupby('policy')[['transition','reverse']].mean().to_string());print('by labels',v2.groupby('labels')[['transition','reverse']].mean().to_string())
if __name__=='__main__':main()
