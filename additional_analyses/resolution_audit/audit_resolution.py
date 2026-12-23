"""Recompute representation-conditioned exact-reference ranking bounds."""
from pathlib import Path
import argparse
import hashlib
import numpy as np
import pandas as pd

import feature_core as core

EXPECTED_HASHES = {
    'battery_catalogue.csv':'a1de7eadff569c511f8aeabf1fa7013bc249f4ad450a7f9bf6a09ca1710371b3',
    'parts.csv':'3ceaba9d186dcc7342499e3ccf432a07c78b75dbd4cc732c0b43a92aa140c790',
    'fixations.csv':'5bc454a59509275b199828fc7376d28507046bffd28c3f4ec23f076d8bd52339',
    'operations.csv':'8cfad668c5b87765dc4de044d72c8b8ce439d67740506a422e4597dc4fc4ba05',
}

def recorded_groups(battery):
    keys = []
    for op_id in core.chains[battery]:
        row = core.ops_by_id.loc[op_id]
        if pd.notna(row.fixation_id):
            fixation = core.fix_info_raw[int(row.fixation_id)]
            key = ('fix',str(row.skill_id),str(fixation['class']),
                   int(fixation['fromPartID']),int(fixation['toPartID']))
        else:
            key = ('part',str(row.skill_id),int(row.part_id))
        keys.append(key)
    # Group identifiers never enter the predictive feature vector.
    labels = {key:i for i,key in enumerate(dict.fromkeys(keys))}
    return np.array([labels[key] for key in keys]), keys


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    for filename, expected in EXPECTED_HASHES.items():
        actual = hashlib.sha256((Path(args.data) / filename).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Dataset hash mismatch: {filename}")
    core.initialize(args.data)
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
