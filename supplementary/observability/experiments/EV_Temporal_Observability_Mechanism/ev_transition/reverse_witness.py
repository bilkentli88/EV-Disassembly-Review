"""Reverse transition on a finite deletion prefix, not complete teardown."""
from transition import snapshot
import numpy as np, pandas as pd
from pathlib import Path
n=48;e=[(i,i+1) for i in range(39)]+[(0,39)]+[(40,41),(42,43),(44,45),(46,47)]
seq=e[-4:]+[(0,39)];ty={x:0 for x in e};la=np.zeros(n,int)
df=pd.DataFrame([dict(k=k,**snapshot(n,e,seq[:k],la,ty)) for k in range(6)])
assert df.loc[4,'history_gain']>df.loc[4,'graph_gain']
assert df.loc[5,'graph_gain']>df.loc[5,'history_gain']
path=Path(__file__).parent/'results';path.mkdir(exist_ok=True);df.to_csv(path/'reverse_witness.csv',index=False);print(df.to_string(index=False))
