"""Training-free extension of the published S5 EV input-resolution audit.
Run with the original repository and hash-matched KIT CSVs. No learned model.
"""
from pathlib import Path
import argparse, hashlib, json, sys
import numpy as np
import pandas as pd

LEVELS = ['R0_semantic','R1_frozen','R2_dynamic','R2_union','R2_node_seed','R3_WL1','R4_WL2','R4_WL3','R4_WLstable','R5_history','recorded_action']
NESTED = ['R2_dynamic','R2_union','R2_node_seed','R3_WL1','R4_WL2','R4_WL3','R4_WLstable','R5_history','recorded_action']
EXPECTED = {'R1_frozen': .505797248, 'R2_dynamic': .522107372, 'recorded_action': .613789784}


def intern(keys):
    """Exact equality classes, integer codes used only within a state, never as learned inputs."""
    mapping = {}
    return np.array([mapping.setdefault(k, len(mapping)) for k in keys], dtype=np.int64)


def role_features(values, roles):
    """Gather ordered source/target/part values with an explicit missing-role sentinel."""
    values = np.asarray(values)
    if values.ndim == 1:
        values = values[:, None]
    gathered = values[np.maximum(roles, 0)].copy()
    gathered[roles < 0] = -1
    return gathered.reshape(len(roles), -1)


def wl_colors(initial_keys, retained, n):
    """Typed undirected multigraph 1-WL; parallel fixation records remain separate."""
    adj = [[] for _ in range(n)]
    for r in retained:
        u,v,e = int(r['u']),int(r['v']),int(r['edge_type'])
        adj[u].append((e,v)); adj[v].append((e,u))
    colors = intern(initial_keys)
    result = []
    stable = False
    for step in range(1,max(n,3)+1):
        new = intern([(int(colors[u]), tuple(sorted((e,int(colors[v])) for e,v in adj[u]))) for u in range(n)])
        # Old color included: no merging. Equal class counts imply partition stabilization.
        stable = len(set(new)) == len(set(colors))
        colors = new
        result.append(colors.copy())
        if stable and step >= 3:
            break
    if not stable:
        raise AssertionError('WL did not stabilize within the vertex-count bound')
    return result[0],result[1],result[2],result[-1],len(result)


def target_mask(matrix):
    matrix=np.asarray(matrix)
    return np.all(matrix == matrix[0], axis=1)


def audit_product(core, old_audit, b, vocab):
    pack = core.build_scalar_state_pack(b,vocab)
    base = pack['base_pack']; roles=base['op_graph_nodes']; n=pack['n_nodes']
    _,part_map,records=core._battery_structure_records(b,vocab)
    group_labels,_=old_audit.recorded_groups(b)
    removed=set(); active=np.ones(n,dtype=bool); complete=np.zeros(n,dtype=bool)
    # Prefix-only history: node touch counts, recency and per-role/per-skill counts.
    touches=np.zeros(n,dtype=np.int64); last=np.full(n,-1,dtype=np.int64)
    hist=np.zeros((n,3,len(vocab['skill'])),dtype=np.int64)
    initial_degree = np.zeros(n,dtype=np.int64)
    for r in records: initial_degree[r['u']]+=1;initial_degree[r['v']]+=1
    rows=[]
    for t in range(base['n_ops']-1):
        op=core.ops_by_id.loc[int(core.chains[b][t])]
        if pd.notna(op.fixation_id): removed.add(int(op.fixation_id))
        else: complete[part_map[int(op.part_id)]]=True
        core._deactivate_completed_parts(records,removed,active,complete)
        for node in set(int(x) for x in roles[t] if x>=0):
            touches[node]+=1;last[node]=t
        skill=int(base['op_categorical'][t,0])
        for role,node in enumerate(roles[t]):
            if node>=0: hist[int(node),role,skill]+=1
        retained=[r for r in records if r['fixation_id'] not in removed and active[r['u']] and active[r['v']]]
        degree=np.zeros(n,dtype=np.int64)
        for r in retained: degree[r['u']]+=1;degree[r['v']]+=1
        # Independent consistency check against canonical scalar updater.
        np.testing.assert_allclose(degree/max(1,initial_degree.max()),pack['node_degrees'][t],atol=1e-7,rtol=1e-7)
        # Mark the current operation's endpoint roles, not raw node IDs.
        current_marks=np.zeros((n,3),dtype=np.int64)
        for role,node in enumerate(roles[t]):
            if node>=0: current_marks[node,role]=1
        seed_keys=[(int(base['node_part_class'][u]),int(initial_degree[u]),int(degree[u]),bool(active[u]),bool(complete[u]),tuple(current_marks[u])) for u in range(n)]
        w1,w2,w3,ws,rounds=wl_colors(seed_keys,retained,n)
        candidates=np.arange(t+1,base['n_ops'])
        cr=roles[candidates]
        semantic=base['op_categorical'][candidates]
        fixed=[semantic,base['op_numeric'][candidates],pack['overlaps'][t,candidates]]
        frozen=np.column_stack(fixed+[pack['initial_local'][candidates]])
        dynamic=np.column_stack(fixed+[pack['local'][t,candidates]])
        # R1 and R2 are historical alternatives, NOT asserted to be nested.
        # Explicit union retains both and supplies a truly nested extension.
        union=np.column_stack([dynamic,pack['initial_local'][candidates]])
        seed=np.column_stack([union,role_features(intern(seed_keys),cr)])
        wl1=np.column_stack([seed,role_features(w1,cr)])
        wl2=np.column_stack([wl1,role_features(w2,cr)])
        wl3=np.column_stack([wl2,role_features(w3,cr)])
        wlstable=np.column_stack([wl3,role_features(ws,cr)])
        node_history=np.column_stack([touches, t-last, hist.reshape(n,-1)])
        history=np.column_stack([wlstable,role_features(node_history,cr)])
        group_mask=group_labels[candidates]==group_labels[t+1]
        masks=dict(zip(LEVELS,[target_mask(x) for x in [semantic,frozen,dynamic,union,seed,wl1,wl2,wl3,wlstable,history]]+[group_mask]))
        # All group-identical operations must stay tied in every structural condition.
        for k,m in masks.items():
            assert np.all(m[group_mask]), (b,t,k,'recorded group was split')
            assert m[0] and np.any(m), (b,t,k,'target missing')
        for a,c in zip(NESTED,NESTED[1:]):
            assert np.all(~masks[c]|masks[a]),(b,t,a,c,'non-nested target class')
        row={'battery_id':int(b),'battery':core.battery_names[b],'position':t,'candidate_size':len(candidates),'stage':['early','middle','late'][min(2,int(3*t/(base['n_ops']-1)))],'WL_rounds':rounds}
        for k,m in masks.items():
            count=int(m.sum());row[k+'_multiplicity']=count;row[k+'_bound']=1/count
        rows.append(row)
    return rows


def run(data,repo,output):
    src=Path(repo)/'additional_analyses'/'resolution_audit'
    if not (src/'feature_core.py').is_file(): raise FileNotFoundError(f'Missing original S5 feature_core.py: {src}')
    sys.path.insert(0,str(src))
    import feature_core as core
    import audit_resolution as old_audit
    for filename,expected in old_audit.EXPECTED_HASHES.items():
        actual=hashlib.sha256((Path(data)/filename).read_bytes()).hexdigest()
        if actual!=expected: raise ValueError(f'Dataset hash mismatch: {filename}')
    core.initialize(data)
    rows=[]; batteries=sorted(core.chains)
    for b in batteries:
        print('Auditing',core.battery_names[b],flush=True)
        vocab=core.build_fold_vocab([x for x in batteries if x!=b])
        rows.extend(audit_product(core,old_audit,b,vocab))
    states=pd.DataFrame(rows)
    assert len(batteries)==10 and len(states)==2271
    cols=[k+'_bound' for k in LEVELS]
    for k in LEVELS: states[k+'_collision']=states[k+'_multiplicity']>1
    # Verify every state against saved S5 records, not only aggregate agreement.
    saved=pd.read_csv(src/'results'/'ambiguity_states.csv')
    match=states.merge(saved,on=['battery_id','position'],validate='one_to_one',suffixes=('','_saved'))
    assert len(match)==len(states)==len(saved)
    for k,old in [('R1_frozen','initial_scalar'),('R2_dynamic','state_scalar'),('recorded_action','recorded_action')]:
        saved_col=old+'_multiplicity'+('_saved' if k==old else '')
        np.testing.assert_array_equal(match[k+'_multiplicity'],match[saved_col])
    products=states.groupby(['battery_id','battery'])[[*cols,*[k+'_collision' for k in LEVELS]]].mean().reset_index()
    avg=products[cols].mean()
    for k,v in EXPECTED.items(): np.testing.assert_allclose(avg[k+'_bound'],v,atol=5e-9,rtol=0)
    summary=pd.DataFrame({'representation':LEVELS,'bound_pct':[100*avg[k+'_bound'] for k in LEVELS],'target_collision_pct':[100*products[k+'_collision'].mean() for k in LEVELS]})
    summary['gain_vs_R2_pp']=summary.bound_pct-100*avg['R2_dynamic_bound']
    denom=avg['recorded_action_bound']-avg['R2_dynamic_bound']
    summary['fraction_of_R2_to_recorded_group_gap_closed']=summary.gain_vs_R2_pp/(100*denom)
    stage=states.groupby(['battery_id','battery','stage'])[cols].mean().reset_index()
    stages=stage.groupby('stage')[cols].mean().reset_index()
    nonsingle=states[states.candidate_size>1].groupby(['battery_id','battery'])[cols].mean().mean()
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    states.to_csv(out/'observability_states.csv',index=False)
    products.to_csv(out/'observability_products.csv',index=False)
    summary.to_csv(out/'observability_summary.csv',index=False)
    stages.to_csv(out/'observability_stages.csv',index=False)
    (100*nonsingle).rename('bound_pct').to_csv(out/'observability_without_singletons.csv')
    report={'dataset_hashes':'verified','S5_state_multiplicities':'exactly reproduced','products':len(batteries),'states':len(states),'nested_checks':'passed for every query','recorded_group_invariance':'passed for every query','interpretation':'Ideal target-class ranking with fair tie-breaking; not achievable accuracy or feasibility. R1 and R2 are alternatives; R2_union adds the frozen features to R2. Visibility lists are excluded because their timing is tied to recorded removal events.'}
    (out/'verification.json').write_text(json.dumps(report,indent=2))
    print(summary.round(4).to_string(index=False));print(json.dumps(report,indent=2))
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--repo',required=True);p.add_argument('--output',default='observability_results');a=p.parse_args();run(a.data,a.repo,a.output)
