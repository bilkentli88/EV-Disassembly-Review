"""Supporting audit: reproduce the historical overlap-count heuristic definition.

The pilot's internal SharedComponent label uses binary any-overlap. This
separate diagnostic uses intersection size, matching the historical E3 code.
It does not change models, primary metrics, or the continuation screen.
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).parent/'src'))
import baseline_core as core
from run_pilot import recorded_groups,measure


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    core.initialize(args.data,'cpu')
    rows=[]
    for b in sorted(core.chains):
        vocab=core.build_fold_vocab([k for k in sorted(core.chains) if k!=b])
        item=core.build_scalar_state_pack(b,vocab)
        labels,_=recorded_groups(b)
        metrics=[]
        for t in range(item['base_pack']['n_ops']-1):
            candidate=np.arange(t+1,item['base_pack']['n_ops'])
            scores=item['overlaps'][t,candidate,1]*2
            metrics.append(measure(scores,labels[candidate]))
        frame=pd.DataFrame(metrics)
        rows.append(dict(battery_id=b,battery=core.battery_names[b],
                         exact_hits1=float(frame.exact_hits1.mean()),
                         group_hits1_informative=float(frame.loc[frame.n_groups>1,'group_hits1'].mean())))
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(output/'historical_overlap_count_heuristic.csv',index=False)
    print(pd.DataFrame(rows).round(6).to_string(index=False))


if __name__=='__main__':main()
