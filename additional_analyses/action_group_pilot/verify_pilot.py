"""Independently reconstruct saved pilot metrics and inspect two checkpoints."""
from pathlib import Path
from collections import defaultdict
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd


def metrics(scores, target, tol):
    score=float(scores[target])
    scores=np.asarray(scores,dtype=float)
    greater=int(np.count_nonzero(scores>score+tol))
    equal=int(np.count_nonzero(np.abs(scores-score)<=tol))
    ranks=list(range(greater+1,greater+equal+1))
    return [sum(r<=1 for r in ranks)/len(ranks),
            sum(r<=3 for r in ranks)/len(ranks),
            sum(1/r for r in ranks)/len(ranks)]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',default=str(Path(__file__).parent/'results'))
    parser.add_argument('--data')
    parser.add_argument('--check-checkpoints',action='store_true')
    args=parser.parse_args()
    root=Path(args.results)
    protocol=json.loads((root/'protocol.json').read_text())
    signature=protocol.pop('signature')
    distribution = Path(__file__).parent/'distribution_provenance.json'
    if distribution.exists() and json.loads(distribution.read_text())['recorded_protocol_signature']==signature:
        provenance=json.loads(distribution.read_text())
        assert hashlib.sha256((root/'protocol.json').read_bytes()).hexdigest()==provenance['distributed_protocol_file_sha256']
        assert protocol['source_hashes']==provenance['recorded_source_sha256']
        source_hashes=provenance['distributed_source_sha256']
    else:
        assert hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()==signature
        source_hashes=protocol['source_hashes']
    for name,value in source_hashes.items():
        assert hashlib.sha256((Path(__file__).parent/'src'/name).read_bytes()).hexdigest()==value
    completion=json.loads((root/'completion.json').read_text())
    assert completion['status']=='COMPLETE' and completion['protocol_signature']==signature
    assert completion['fresh_fits']==72 and completion['evaluation_records']==180
    training=list((root/'training').glob('*.json'))
    assert len(training)==72
    for path in training:
        row=json.loads(path.read_text())
        assert len(row['loss_curve'])==30 and np.isfinite([x['loss'] for x in row['loss_curve']]).all()
        assert not set(row['train_ids'])&set(row['test_ids'])
        assert hashlib.sha256((root/'models'/(path.stem+'.pt')).read_bytes()).hexdigest()==row['model_sha256']
        if row['objective']=='RecordedActionGroup':
            assert row['negative_diagnostics']['replaced_negatives']>0
    seen=set();state_rows=0;max_error=0.0
    for path in sorted((root/'evaluations').glob('*.json')):
        row=json.loads(path.read_text())
        assert row['protocol_signature']==signature
        if row['objective']=='SharedComponent':continue
        frame=pd.read_csv(root/row['state_path'])
        informative=frame.n_groups>1
        np.testing.assert_allclose(frame.exact_hits1.mean(),row['exact_hits1'],rtol=0,atol=1e-12)
        np.testing.assert_allclose(frame.loc[informative,'group_hits1'].mean(),row['group_hits1_informative'],rtol=0,atol=1e-12)
        if row['score_path'] in seen:continue
        seen.add(row['score_path'])
        pack=np.load(root/row['score_path'])
        scores,offsets,groups=pack['scores'],pack['offsets'],pack['operation_groups']
        assert len(offsets)==len(groups) and len(frame)==len(groups)-1
        candidate_sizes=frame.candidate_size.to_numpy()
        expected_rows=frame[['exact_hits1','exact_hits3','exact_mrr','group_hits1','group_hits3','group_mrr']].to_numpy(dtype=float)
        for t in range(len(frame)):
            candidate=scores[offsets[t]:offsets[t+1]]
            cg=groups[t+1:]
            assert len(candidate)==len(cg)==int(candidate_sizes[t])
            keys,inverse=np.unique(cg,return_inverse=True)
            counts=np.bincount(inverse)
            group_scores=np.bincount(inverse,weights=candidate.astype(float))/counts
            target=int(inverse[0])
            actual=metrics(candidate,0,1e-8)+metrics(group_scores,target,1e-6)
            expected=expected_rows[t]
            max_error=max(max_error,float(np.abs(np.array(actual)-expected).max()))
            np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)
        state_rows+=len(frame)
    aggregate=pd.read_csv(root/'aggregate.csv').set_index(['split','objective'])
    records=pd.DataFrame([json.loads(p.read_text()) for p in (root/'evaluations').glob('*.json')])
    cols=['exact_hits1','group_hits1_informative']
    expected=records.groupby(['split','objective','battery_id'])[cols].mean().groupby(['split','objective']).mean()
    np.testing.assert_allclose(expected.to_numpy(),aggregate.loc[expected.index,cols].to_numpy(),rtol=0,atol=1e-12)
    report=dict(status='PASS',fresh_checkpoints=72,evaluation_records=180,
                unique_score_exports=len(seen),unique_state_rows=state_rows,
                maximum_metric_reconstruction_error=max_error)
    if args.check_checkpoints:
        assert args.data
        import torch
        sys.path.insert(0,str(Path(__file__).parent/'src'))
        import baseline_core as core
        import run_pilot
        torch.set_num_threads(protocol['threads']);torch.use_deterministic_algorithms(True)
        core.initialize(args.data,protocol['device'])
        checked=[]
        for key,b in [('product_product01_17_ReferenceOrder',1),
                      ('manufacturer_BMW_43_RecordedActionGroup',4)]:
            state=torch.load(root/'models'/(key+'.pt'),map_location='cpu',weights_only=True)
            vocab=state['vocab'];item=core.build_scalar_state_pack(b,vocab)
            model=core.ScalarOperationRanker(vocab,item['local'].shape[-1],state['width']).to(core.DEVICE)
            model.load_state_dict(state['state_dict'])
            value,frame=run_pilot.evaluate(model,item,run_pilot.recorded_groups(b)[0])
            old=json.loads((root/'evaluations'/(key+f'_b{b:02d}.json')).read_text())
            np.testing.assert_allclose([value[c] for c in cols],[old[c] for c in cols],rtol=0,atol=1e-12)
            checked.append(key)
        report['checkpoints_rerun']=checked
    (root/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
