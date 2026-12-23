"""Construct a deletion-only multigraph process with genuinely crossing classes."""
import numpy as np, json
from EV_Structural_Observability_Audit import intern, wl_colors, role_features
# Nodes a,b,c,d,x,y,z,p,q. a,b,c,d share class A; x,y share X; z has Y.
labels=list('abcdxyzpq'); n=len(labels); idx={v:i for i,v in enumerate(labels)}
# All fixation types and removal skills equal. Parallel edges distinct.
initial=[('b','d'),('d','b'),('a','c'),('c','a'),('p','q'),('a','x'),('b','y'),('c','z')]
edges=[(idx[u],idx[v]) for u,v in initial]; deg0=np.bincount(np.array(edges).ravel(),minlength=n)
# Remove first 5 records. Final current operation touches neither a,b,c.
touch=np.zeros(n,int); last=np.full(n,-1,int); hist=np.zeros((n,3),int)
for t,(u,v) in enumerate(edges[:5]):
 for i in {u,v}:touch[i]+=1;last[i]=t
 hist[u,0]+=1;hist[v,1]+=1
ret=[{'u':u,'v':v,'edge_type':1} for u,v in edges[5:]]
deg=np.bincount(np.array(edges[5:]).ravel(),minlength=n); mark=np.zeros((n,3),int);mark[edges[4][0],0]=1;mark[edges[4][1],1]=1
nc=[0,0,0,0,1,1,2,3,3]
seed=[(nc[u],int(deg0[u]),int(deg[u]),True,False,tuple(mark[u])) for u in range(n)]
_,_,_,stable,_=wl_colors(seed,ret,n)
roles=np.array([[-1,-1,idx[v]] for v in 'abc'])
# Same candidate part operation skill/class, no overlap, same initial and current degrees/type counts/status.
base=role_features(intern(seed),roles)
g=np.column_stack([base,role_features(stable,roles)])
h=np.column_stack([base,role_features(np.column_stack([touch,t-last,hist]),roles)])
j=np.column_stack([g,h]);
def target_set(x):return [v for v,k in zip('abc',np.all(x==x[0],axis=1)) if k]
assert len(set(map(tuple,base)))==1
assert target_set(g)==['a','b'];assert target_set(h)==['a','c'];assert target_set(j)==['a']
result=dict(initial_edges=initial,removed_prefix=initial[:5],remaining_edges=initial[5:],candidate_parts=list('abc'),target='a',graph=target_set(g),history=target_set(h),joint=target_set(j),bound_graph=.5,bound_history=.5,bound_joint=1.)
print(json.dumps(result,indent=2))
