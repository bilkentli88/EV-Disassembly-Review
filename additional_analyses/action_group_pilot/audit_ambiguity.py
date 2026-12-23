"""Recompute representation-conditioned exact-reference ranking bounds."""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).parent/'src'))
import baseline_core as core
from run_pilot import recorded_groups


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    core.initialize(args.data,'cpu')
    rows=[]
    for b in sorted(core.chains):
        vocab=core.build_fold_vocab([k for k in sorted(core.chains) if k!=b])
        item=core.build_scalar_state_pack(b,vocab)
        base=item['base_pack'];labels,_=recorded_groups(b)
        for t in range(base['n_ops']-1):
            candidates=np.arange(t+1,base['n_ops'])
            fixed=[base['op_categorical'][candidates],base['op_numeric'][candidates],
                   item['overlaps'][t,candidates]]
            static=np.column_stack(fixed+[item['initial_local'][candidates]])
            dynamic=np.column_stack(fixed+[item['local'][t,candidates]])
            counts=[int((labels[candidates]==labels[t+1]).sum()),
                    int(np.all(static==static[0],axis=1).sum()),
                    int(np.all(dynamic==dynamic[0],axis=1).sum())]
            row=dict(battery_id=b,battery=core.battery_names[b],position=t,
                     candidate_size=len(candidates))
            for name,count in zip(['recorded_action','initial_scalar','state_scalar'],counts):
                row[name+'_multiplicity']=count;row[name+'_bound']=1/count
            rows.append(row)
    states=pd.DataFrame(rows)
    states.to_csv(out/'ambiguity_states.csv',index=False)
    products=states.groupby(['battery_id','battery']).agg(
        states=('position','size'),
        recorded_action_bound=('recorded_action_bound','mean'),
        initial_scalar_bound=('initial_scalar_bound','mean'),
        state_scalar_bound=('state_scalar_bound','mean'),
        recorded_action_ambiguous_fraction=('recorded_action_multiplicity',lambda x:(x>1).mean()),
        state_scalar_ambiguous_fraction=('state_scalar_multiplicity',lambda x:(x>1).mean())).reset_index()
    products.to_csv(out/'ambiguity_products.csv',index=False)
    print(products.round(6).to_string(index=False))
    print('Equal-product bounds:',products[['recorded_action_bound','initial_scalar_bound','state_scalar_bound']].mean().to_dict())


if __name__=='__main__':main()
