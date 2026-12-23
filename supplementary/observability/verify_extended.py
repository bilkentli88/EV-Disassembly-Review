"""Read-only verification of the observability archive (no KIT data or training needed)."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import hashlib
import ast
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent

def check_archive(z):
    assert z.testzip() is None, 'ZIP CRC failure'
    # Hash is the first column, path the second. Do not key by hash (duplicate file contents).
    entries = [line.split(maxsplit=1) for line in z.read('SHA256SUMS').decode().splitlines() if line.strip()]
    assert {p for _, p in entries} == set(z.namelist()) - {'SHA256SUMS'}
    for digest, path in entries:
        assert hashlib.sha256(z.read(path)).hexdigest() == digest, path
    count = 0
    for path in z.namelist():
        if path.endswith('.zip'):
            with ZipFile(BytesIO(z.read(path))) as sub:
                assert sub.testzip() is None, path
                for name in sub.namelist():
                    if name.endswith('.py'):
                        ast.parse(sub.read(name).decode('utf-8'), filename=name)
                        count += 1
    print(f'Archive: {len(entries)} SHA-256 entries; nested ZIP integrity and {count} Python sources checked')

def csv(z, name):
    return pd.read_csv(BytesIO(z.read(name)))

def check_audit(z):
    d=csv(z,'table_sources/factorial_states.csv')
    assert len(d)==2271 and d.battery_id.nunique()==10
    assert not d.duplicated(['battery_id','position']).any()
    assert d.candidate_size.sum()==300937
    for name in ['base','graph','history','joint']:
        np.testing.assert_allclose(d[name+'_bound'],1/d[name+'_multiplicity'],rtol=0,atol=1e-12)
    assert (d.joint_multiplicity<=d[['graph_multiplicity','history_multiplicity']].min(axis=1)).all()
    assert d.all_candidates_crossing.sum()==428 and d.any_crossing.sum()==77 and d.target_crossing.sum()==0
    keys=['base_bound','graph_bound','history_bound','joint_bound']
    got=d.groupby('battery_id')[keys].mean().mean()*100
    expected=[52.24736722486638,54.611558,55.57313695329096,57.399108]
    np.testing.assert_allclose(got,expected,rtol=0,atol=1e-5)
    print('Audit: 2,271 states, 300,937 candidates, crossing counts and product-equal bounds verified')
    print(got.to_string())

def check_pilot(z):
    with ZipFile(BytesIO(z.read('EV_Distinguishability_Predictability_Pilot.zip'))) as a:
        states=csv(a,'results/states.csv')
        assert len(states)==13626 and not states.duplicated(['id','condition','position']).any()
        mapping={'base':0,'graph':1,'recency':2,'joint':3,'scrambled':2,'graph_scrambled':3}
        assert set(states.condition)==set(mapping)
        cols=['h1','h3','mrr','bound']; err=0.; n_scores=0
        for i in range(1,11):
            with np.load(BytesIO(a.read(f'query_index/{i}.npz')),allow_pickle=False) as d:
                q=np.r_[0,np.cumsum(d['groups'])]; y=d['y']; bounds=d['bounds']
                for cond,j in mapping.items():
                    sc=np.load(BytesIO(a.read(f'results/scores_{i}_{cond}.npy')),allow_pickle=False)
                    assert len(sc)==q[-1]; n_scores+=len(sc)
                    vals=[]
                    for t,(l,r) in enumerate(zip(q[:-1],q[1:])):
                        s=sc[l:r]; v=s[y[l:r]==1].item(); g=int((s>v+1e-8).sum()); k=int((abs(s-v)<=1e-8).sum())
                        vals.append([1/k if g==0 else 0,max(0,min(k,3-g))/k,np.mean(1/np.arange(g+1,g+k+1)),bounds[t,j]])
                    rows=states[(states.id==i)&(states.condition==cond)].sort_values('position')
                    err=max(err,float(np.max(np.abs(rows[cols].to_numpy()-vals))))
        assert err<1e-12 and n_scores==1805622
        got=states.groupby(['id','condition'])[cols].mean().groupby('condition').mean()*100
        expected=csv(a,'results/summary_pct.csv').set_index('condition').sort_index()[cols]
        np.testing.assert_allclose(got,expected,rtol=0,atol=1e-10)
        print(f'Pilot: 60 score vectors, {n_scores:,} scores, {len(states):,} state records; max metric error {err:.3g}')
        print(got.to_string(float_format=lambda x:f'{x:.4f}'))

if __name__=='__main__':
    with ZipFile(P/'ESM_2.zip') as z:
        check_archive(z); check_audit(z); check_pilot(z)
    print('PASS — saved-output verification only; no feature reconstruction or new model fitting.')
