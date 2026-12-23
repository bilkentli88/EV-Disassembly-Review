"""A bounded, descriptive GraphEV action-group pilot.

Groups encode equality of recorded action/connection references, not physical
feasibility or interchangeability. 
"""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

import baseline_core as core

EXPECTED_HASHES = {
    'battery_catalogue.csv':'a1de7eadff569c511f8aeabf1fa7013bc249f4ad450a7f9bf6a09ca1710371b3',
    'parts.csv':'3ceaba9d186dcc7342499e3ccf432a07c78b75dbd4cc732c0b43a92aa140c790',
    'fixations.csv':'5bc454a59509275b199828fc7376d28507046bffd28c3f4ec23f076d8bd52339',
    'operations.csv':'8cfad668c5b87765dc4de044d72c8b8ce439d67740506a422e4597dc4fc4ba05',
}
METRICS = ['exact_hits1','exact_hits3','exact_mrr','exact_hits1_stable',
           'group_hits1','group_hits3','group_mrr','group_hits1_tight']
OBJECTIVES = ['ReferenceOrder','RecordedActionGroup']


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.part')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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


def make_pairs(n, groups, rng, replacement_rng, objective):
    cur, pos, neg, progress = core.make_training_pairs(n,8,rng)
    eligible = np.ones(len(cur),dtype=bool)
    replacements = 0
    collisions = int((groups[neg] == groups[pos,None]).sum())
    if objective == 'RecordedActionGroup':
        for i,t in enumerate(cur):
            same = groups[neg[i]] == groups[pos[i]]
            if not same.any():
                continue
            pool = np.arange(t+2,n,dtype=np.int64)
            pool = pool[groups[pool] != groups[pos[i]]]
            if not len(pool):
                eligible[i] = False
                continue
            count = int(same.sum())
            neg[i,same] = replacement_rng.choice(pool,size=count,replace=len(pool)<count)
            replacements += count
        cur,pos,neg,progress = cur[eligible],pos[eligible],neg[eligible],progress[eligible]
        assert len(cur) and not (groups[neg] == groups[pos,None]).any()
    return cur,pos,neg,dict(original_collisions=collisions,replaced_negatives=replacements,
                            skipped_queries=int((~eligible).sum()))


def train(items, groups, train_ids, vocab, seed, objective, epochs):
    core.set_seed(seed)
    local_dim = items[train_ids[0]]['local'].shape[-1]
    width,count,target = core.matched_mlp_width(vocab,local_dim)
    core.set_seed(seed)
    model = core.ScalarOperationRanker(vocab,local_dim,width).to(core.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(),lr=0.002,weight_decay=0.0001)
    rng = np.random.default_rng(seed)
    losses, diagnostics = [], Counter()
    for epoch in range(epochs):
        order = list(train_ids)
        rng.shuffle(order)
        epoch_losses = []
        model.train()
        for b in order:
            item = items[b]
            replacement_rng = np.random.default_rng([20261023,seed,epoch,b])
            cur,pos,neg,diagnostic = make_pairs(item['base_pack']['n_ops'],groups[b],rng,
                                               replacement_rng,objective)
            diagnostics.update(diagnostic)
            k = neg.shape[1]
            current = model.encode_selected(item,cur,cur,True)
            positive = model.score_selected(item,cur,cur,pos,True,current_repr=current)
            repeated = current[:,None].expand(-1,k,-1).reshape(-1,model.width)
            negative = model.score_selected(item,np.repeat(cur,k),np.repeat(cur,k),
                                             neg.reshape(-1),True,current_repr=repeated)
            negative = negative.reshape(len(cur),k)
            loss = F.softplus(-(positive[:,None]-negative)).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        losses.append(dict(epoch=epoch+1,loss=float(np.mean(epoch_losses))))
    return model,dict(width=width,parameter_count=count,original_gnn_parameter_count=target,
                       optimizer_updates=epochs*len(train_ids),loss_curve=losses,
                       negative_diagnostics=dict(diagnostics))


def measure(scores, candidate_groups, tol=1e-6):
    """Target is candidate 0; group scores are arithmetic means of member scores."""
    scores = np.asarray(scores,dtype=np.float64)
    labels, inverse = np.unique(candidate_groups,return_inverse=True)
    counts = np.bincount(inverse)
    means = np.bincount(inverse,weights=scores)/counts
    target = int(inverse[0])
    exact = core.expected_tie_metrics(scores,0,tol=1e-8)
    grouped = core.expected_tie_metrics(means,target,tol=tol)
    tight = core.expected_tie_metrics(means,target,tol=1e-8)
    stable_exact = core.expected_tie_metrics(scores,0,tol=tol)[0]
    return dict(exact_hits1=exact[0],exact_hits3=exact[1],exact_mrr=exact[2],
                exact_hits1_stable=stable_exact,group_hits1=grouped[0],
                group_hits3=grouped[1],group_mrr=grouped[2],group_hits1_tight=tight[0],
                n_groups=len(labels),target_group_size=int(counts[target]))


def evaluate(model, item, labels, outstem=None):
    rows,scores_all,offsets = [],[],[0]
    n = item['base_pack']['n_ops']
    max_reordered_score_difference = 0.0
    maximum_within_group_spread = 0.0
    if model is not None:
        model.eval()
    with torch.no_grad():
        for t in range(n-1):
            candidates = np.arange(t+1,n,dtype=np.int64)
            states = np.full(len(candidates),t,dtype=np.int64)
            if model is None:
                scores = item['overlaps'][t,candidates,0].astype(np.float64)
            else:
                scores = model.score_selected(item,states,states,candidates,True).cpu().numpy()
                if t in {0,(n-1)//2,n-2}:
                    order = np.random.default_rng(20261023+t).permutation(len(candidates))
                    reordered = model.score_selected(item,states,states,candidates[order],True).cpu().numpy()
                    max_reordered_score_difference = max(max_reordered_score_difference,
                        float(np.abs(scores[order]-reordered).max()))
            assert np.isfinite(scores).all()
            cg = labels[candidates]
            for g in np.unique(cg):
                subset = scores[cg==g]
                maximum_within_group_spread = max(maximum_within_group_spread,
                                                  float(subset.max()-subset.min()))
            row = dict(position=t,candidate_size=len(candidates),**measure(scores,cg))
            row['exact_random_hits1'] = 1/len(candidates)
            row['group_random_hits1'] = 1/row['n_groups']
            rows.append(row)
            scores_all.append(scores.astype(np.float32))
            offsets.append(offsets[-1]+len(scores))
    frame = pd.DataFrame(rows)
    if outstem is not None:
        stem = Path(outstem)
        frame.to_csv(str(stem)+'_states.csv.gz',index=False,compression='gzip')
        np.savez_compressed(str(stem)+'_scores.npz',scores=np.concatenate(scores_all),
                            offsets=np.array(offsets,dtype=np.int64),
                            operation_groups=labels.astype(np.int64))
    result = {m:float(frame[m].mean()) for m in METRICS}
    informative = frame.n_groups>1
    result.update(n_states=len(frame),n_informative_group_states=int(informative.sum()),
                  group_hits1_informative=float(frame.loc[informative,'group_hits1'].mean()),
                  group_hits3_informative=float(frame.loc[informative,'group_hits3'].mean()),
                  group_random_hits1_informative=float(frame.loc[informative,'group_random_hits1'].mean()),
                  group_hits1_informative_tight=float(frame.loc[informative,'group_hits1_tight'].mean()),
                  exact_hits1_without_singleton=float(frame.iloc[:-1].exact_hits1.mean()),
                  max_reordered_score_difference=max_reordered_score_difference,
                  maximum_within_group_spread=maximum_within_group_spread)
    return result,frame


def verify_preflight(items,groups):
    # A group is an observational equality, never an asserted feasibility set.
    b = sorted(items)[0]
    item = items[b]
    for battery,item in items.items():
        base = item['base_pack']
        for t in sorted({0,(base['n_ops']-1)//2,base['n_ops']-2}):
            candidate = np.arange(t+1,base['n_ops'])
            matrix = np.column_stack([base['op_categorical'][candidate],
                         base['op_numeric'][candidate],item['local'][t,candidate],
                         item['overlaps'][t,candidate]])
            for label in np.unique(groups[battery][candidate]):
                rows = matrix[groups[battery][candidate]==label]
                assert np.all(rows==rows[0]),'A recorded group has different model inputs'
    # Reordering candidate rows genuinely precedes scoring in the evaluation check.
    rng = np.random.default_rng(17)
    cur,pos,neg,d = make_pairs(6,np.array([0,1,1,2,3,3]),rng,
                              np.random.default_rng(5),'RecordedActionGroup')
    assert not (np.array([0,1,1,2,3,3])[neg] == np.array([0,1,1,2,3,3])[pos,None]).any()
    m = measure(np.array([2.,2.,1.]),np.array([7,7,9]))
    assert m['exact_hits1']==0.5 and m['group_hits1']==1.0
    m = measure(np.ones(3),np.array([7,7,9]))
    assert np.isclose(m['exact_hits1'],1/3) and m['group_hits1']==0.5
    print('PREFLIGHT PASS: group/input equality, no within-group negatives, and metric checks',flush=True)


def fold_design():
    all_ids = sorted(core.chains)
    brands = {b:core.battery_names[b].split()[0] for b in all_ids}
    folds = []
    for b in all_ids:
        folds.append(dict(split='product',fold=f'product{b:02d}',test=[b],
                          train=[k for k in all_ids if k!=b]))
    for brand in sorted(set(brands.values())):
        tests = [b for b in all_ids if brands[b]==brand]
        if len(tests)==1:
            # The same fit/evaluation is reused and explicitly labelled; this
            # manufacturer sensitivity is new only for BMW and Chevrolet.
            folds.append(dict(split='manufacturer',fold=brand,test=tests,
                              train=[b for b in all_ids if b not in tests],
                              reuse_product_fold=f'product{tests[0]:02d}'))
        else:
            folds.append(dict(split='manufacturer',fold=brand,test=tests,
                              train=[b for b in all_ids if b not in tests]))
    return folds,brands


def summarize(output,protocol):
    records = []
    for path in sorted((output/'evaluations').glob('*.json')):
        record = json.loads(path.read_text())
        assert record['protocol_signature']==protocol['signature']
        records.append(record)
    frame = pd.DataFrame(records)
    if frame.empty:return
    frame.to_csv(output/'fit_product_results.csv',index=False)
    cols = METRICS+['group_hits1_informative','group_hits3_informative',
                    'group_random_hits1_informative','group_hits1_informative_tight',
                    'exact_hits1_without_singleton']
    products = frame.groupby(['split','objective','battery_id','battery','manufacturer'])[cols].mean().reset_index()
    products.to_csv(output/'product_means.csv',index=False)
    aggregate = products.groupby(['split','objective'])[cols].mean().reset_index()
    aggregate.to_csv(output/'aggregate.csv',index=False)
    manufacturer_means = products.groupby(['split','objective','manufacturer'])[cols].mean().reset_index()
    manufacturer_means.to_csv(output/'manufacturer_means.csv',index=False)
    contrasts=[]
    for split in products.split.unique():
        sub = products[(products.split==split)&products.objective.isin(OBJECTIVES)]
        for metric in cols:
            wide=sub.pivot(index='battery_id',columns='objective',values=metric).dropna()
            if not set(OBJECTIVES).issubset(wide.columns):continue
            difference=wide.RecordedActionGroup-wide.ReferenceOrder
            contrasts.append(dict(split=split,metric=metric,mean_difference=float(difference.mean()),
                                  product_wins=int((difference>1e-12).sum()),
                                  product_ties=int((np.abs(difference)<=1e-12).sum()),
                                  products=len(difference),minimum=float(difference.min()),
                                  maximum=float(difference.max())))
    pd.DataFrame(contrasts).to_csv(output/'descriptive_contrasts.csv',index=False)
    print(aggregate[['split','objective','exact_hits1','group_hits1_informative']].round(5).to_string(index=False),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--seeds',nargs='+',type=int,default=[17,29,43])
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    output=Path(args.output).resolve();output.mkdir(parents=True,exist_ok=True)
    for subdir in ['models','evaluations','predictions','training']:(output/subdir).mkdir(exist_ok=True)
    hashes={name:sha(Path(args.data)/name) for name in EXPECTED_HASHES}
    assert hashes==EXPECTED_HASHES,'Wrong raw dataset version'
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    core.initialize(args.data,args.device)
    groups={b:recorded_groups(b)[0] for b in sorted(core.chains)}
    folds,brands=fold_design()
    if args.smoke:folds=folds[:1]
    source_hashes={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    protocol=dict(version='GraphEV-recorded-action-group-pilot-v1',
                  status='Exploratory; not preregistered; no confirmatory p-values',
                  planned_before_training=True,seeds=args.seeds,epochs=args.epochs,
                  device=args.device,threads=args.threads,objectives=OBJECTIVES,
                  model='Original state-aware E9 MLP; same inputs and nominal capacity',
                  group_definition='Fixation: raw skill, raw fixation class, ordered component endpoints. Part: raw skill, referenced part.',
                  group_interpretation='Equality under recorded information; physical equivalence/feasibility remains unvalidated.',
                  group_score='Mean candidate score per recorded group; count each group once',
                  primary_metric='group_hits1_informative: exclude single-group states; average seeds then products equally',
                  tie_tolerance_group=1e-6,tie_tolerance_legacy_exact=1e-8,
                  training_change='Resample only original sampled negatives from the recorded target group; retain 8 negatives per informative training query. A separate replacement RNG preserves original battery-order/base-negative RNG draws.',
                  other_settings=dict(lr=.002,weight_decay=.0001,dropout=.10,negatives=8),
                  data_hashes=hashes,source_hashes=source_hashes,folds=folds,
                  environment=dict(python=platform.python_version(),torch=torch.__version__,
                                   numpy=np.__version__,pandas=pd.__version__),
                  continuation_screen=dict(group_gain_pp_at_least=2,positive_products_at_least=7,
                     splits=['product','manufacturer'],maximum_exact_drop_pp=2,
                     interpretation='Descriptive performance criterion only; not a significance test.'),
                  limitations=['Same ten products and reference-prefix states','No GNN/XGB comparison in this pilot',
                    'Single-manufacturer products reuse identical product fits; not independent replication',
                    'No expert/physical validation or autonomous rollouts','Analysis direction chosen after seeing earlier data'])
    signature=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    protocol['signature']=signature
    path=output/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol,'Protocol mismatch: use a new output directory'
    else:save_json(path,protocol)
    started=time.time()
    planned_new=sum('reuse_product_fold' not in f for f in folds)*len(args.seeds)*2
    print(f'LOCKED protocol {signature}; {planned_new} fresh fits',flush=True)
    for fold in folds:
        split,name=fold['split'],fold['fold']
        print(f'BUILD {split}/{name}; train={fold["train"]}; test={fold["test"]}',flush=True)
        if 'reuse_product_fold' in fold:
            for seed in args.seeds:
                for objective in OBJECTIVES+['SharedComponent']:
                    b=fold['test'][0]
                    original=output/'evaluations'/f'product_{fold["reuse_product_fold"]}_{seed}_{objective}_b{b:02d}.json'
                    record=json.loads(original.read_text())
                    record.update(split=split,fold=name,origin='Identical product-fold fit reused',
                                  reused_evaluation=str(original.relative_to(output)))
                    save_json(output/'evaluations'/f'{split}_{name}_{seed}_{objective}_b{b:02d}.json',record)
            continue
        vocab=core.build_fold_vocab(fold['train'])
        items={b:core.build_scalar_state_pack(b,vocab) for b in sorted(core.chains)}
        if fold==folds[0]:verify_preflight(items,groups)
        for seed in args.seeds:
            for objective in OBJECTIVES:
                key=f'{split}_{name}_{seed}_{objective}'
                record_path=output/'training'/(key+'.json')
                if record_path.exists():
                    print('RESUME skip '+key,flush=True)
                    continue
                begin=time.time()
                model,diagnostics=train(items,groups,fold['train'],vocab,seed,objective,args.epochs)
                model_path=output/'models'/(key+'.pt')
                torch.save(dict(state_dict=model.state_dict(),vocab=vocab,model_class='ScalarOperationRanker',
                                objective=objective,**diagnostics),model_path)
                evaluated=[]
                for b in fold['test']:
                    stem=output/'predictions'/(key+f'_b{b:02d}')
                    metrics,detail=evaluate(model,items[b],groups[b],stem)
                    record=dict(protocol_signature=signature,split=split,fold=name,seed=seed,
                                objective=objective,battery_id=b,battery=core.battery_names[b],
                                manufacturer=brands[b],origin='Fresh matched pilot fit',
                                model_path=str(model_path.relative_to(output)),
                                state_path=str(stem.relative_to(output))+'_states.csv.gz',
                                score_path=str(stem.relative_to(output))+'_scores.npz',**metrics)
                    save_json(output/'evaluations'/(key+f'_b{b:02d}.json'),record)
                    evaluated.append(b)
                save_json(record_path,dict(protocol_signature=signature,train_ids=fold['train'],
                          test_ids=evaluated,seed=seed,objective=objective,runtime_seconds=time.time()-begin,
                          model_sha256=sha(model_path),**diagnostics))
                print(f'DONE {key}: {time.time()-begin:.1f}s',flush=True)
                del model
            # Deterministic heuristic is repeated per seed solely for uniform aggregation.
            for b in fold['test']:
                metrics,_=evaluate(None,items[b],groups[b])
                record=dict(protocol_signature=signature,split=split,fold=name,seed=seed,
                            objective='SharedComponent',battery_id=b,battery=core.battery_names[b],
                            manufacturer=brands[b],origin='Deterministic heuristic',**metrics)
                save_json(output/'evaluations'/f'{split}_{name}_{seed}_SharedComponent_b{b:02d}.json',record)
        summarize(output,protocol)
        del items
    summarize(output,protocol)
    records=list((output/'training').glob('*.json'))
    assert len(records)==planned_new,(len(records),planned_new)
    save_json(output/'completion.json',dict(status='COMPLETE',fresh_fits=len(records),
              evaluation_records=len(list((output/'evaluations').glob('*.json'))),
              elapsed_seconds=time.time()-started,protocol_signature=signature))


if __name__=='__main__':main()
