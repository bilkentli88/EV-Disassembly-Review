"""Pure NumPy/pandas feature construction for the representation-resolution audit.
Adapted from the supplied MIT-licensed GraphEV E9 feature builder.
Only data and feature definitions are retained; no model fitting is performed.
"""
from pathlib import Path
import numpy as np
import pandas as pd
GRAPH_SHUFFLE_BASE = 20261119
ROLE_NAMES = ['source', 'target', 'part']

def operation_battery(row):
    if pd.notna(row.fixation_id):
        return int(fix_battery[int(row.fixation_id)])
    return int(part_battery[int(row.part_id)])

def raw_full_signature(op_id):
    r = ops_by_id.loc[int(op_id)]
    skill = str(r.skill_id)
    if pd.notna(r.fixation_id):
        fi = fix_info_raw[int(r.fixation_id)]
        src_cls = str(part_class_raw[int(fi['fromPartID'])])
        dst_cls = str(part_class_raw[int(fi['toPartID'])])
        return f"{skill}|fix:{fi['class']}|{src_cls}->{dst_cls}"
    return f'{skill}|part:{part_class_raw[int(r.part_id)]}'

def make_vocab(values):
    vals = sorted({str(x) for x in values if pd.notna(x)})
    return {'<UNK>': 0, **{v: i + 1 for i, v in enumerate(vals)}}

def lookup(vocab, value):
    if pd.isna(value):
        return 0
    return vocab.get(str(value), 0)

def build_fold_vocab(train_batteries):
    return {'part': make_vocab(parts[parts['battery_id'].isin(train_batteries)]['class']), 'fix': make_vocab(fix[fix['battery_id'].isin(train_batteries)]['class']), 'skill': make_vocab(ops[ops['battery_id'].isin(train_batteries)]['skill_id'])}

def build_battery_pack(battery_id, vocab, graph_mode='real', shuffle_id=0):
    assert graph_mode in {'real', 'shuffle', 'noedge'}
    psub = parts[parts['battery_id'] == battery_id].copy()
    fsub = fix[fix['battery_id'] == battery_id].copy()
    part_id_to_local = {int(pid): i for i, pid in enumerate(psub['id'].astype(int))}
    n_nodes = len(psub)
    true_degree = np.zeros(n_nodes, dtype=np.float32)
    edge_src = []
    edge_dst = []
    edge_type = []
    for _, r in fsub.iterrows():
        a = part_id_to_local[int(r.fromPartID)]
        b = part_id_to_local[int(r.toPartID)]
        true_degree[a] += 1
        true_degree[b] += 1
        edge_src += [a, b]
        edge_dst += [b, a]
        et = lookup(vocab['fix'], r['class'])
        edge_type += [et, et]
    true_degree_norm = true_degree / max(1.0, float(true_degree.max()))
    node_part_class = np.array([lookup(vocab['part'], cls) for cls in psub['class']], dtype=np.int64)
    true_edge_index = np.array([edge_src, edge_dst], dtype=np.int64)
    true_edge_type = np.array(edge_type, dtype=np.int64)
    if graph_mode == 'real':
        graph_edge_index = true_edge_index.copy()
        graph_edge_type = true_edge_type.copy()
        graph_degree_norm = true_degree_norm.copy()
    elif graph_mode == 'shuffle':
        rng_graph = np.random.default_rng(GRAPH_SHUFFLE_BASE + 10007 * int(shuffle_id) + int(battery_id))
        permutation = rng_graph.permutation(n_nodes)
        graph_edge_index = permutation[true_edge_index]
        graph_edge_type = true_edge_type.copy()
        shuffled_degree = np.bincount(graph_edge_index.reshape(-1), minlength=n_nodes).astype(np.float32)
        graph_degree_norm = shuffled_degree / max(1.0, float(shuffled_degree.max()))
    else:
        graph_edge_index = np.empty((2, 0), dtype=np.int64)
        graph_edge_type = np.empty((0,), dtype=np.int64)
        graph_degree_norm = np.zeros(n_nodes, dtype=np.float32)
    seq = [int(x) for x in chains[battery_id]]
    categorical = []
    graph_nodes = []
    numeric = []
    signatures = []
    for op_id in seq:
        r = ops_by_id.loc[op_id]
        skill_idx = lookup(vocab['skill'], r.skill_id)
        if pd.notna(r.fixation_id):
            fi = fix_info_raw[int(r.fixation_id)]
            src_pid = int(fi['fromPartID'])
            dst_pid = int(fi['toPartID'])
            src_node = part_id_to_local[src_pid]
            dst_node = part_id_to_local[dst_pid]
            categorical.append([skill_idx, 0, lookup(vocab['fix'], fi['class']), lookup(vocab['part'], part_class_raw[src_pid]), lookup(vocab['part'], part_class_raw[dst_pid]), 0])
            graph_nodes.append([src_node, dst_node, -1])
            numeric.append([true_degree_norm[src_node], true_degree_norm[dst_node], 0.0])
        else:
            pid = int(r.part_id)
            node = part_id_to_local[pid]
            categorical.append([skill_idx, 1, 0, 0, 0, lookup(vocab['part'], part_class_raw[pid])])
            graph_nodes.append([-1, -1, node])
            numeric.append([0.0, 0.0, true_degree_norm[node]])
        signatures.append(raw_full_signature(op_id))
    return {'battery_id': int(battery_id), 'battery_name': battery_names[int(battery_id)], 'node_part_class': node_part_class, 'node_degree': graph_degree_norm.astype(np.float32), 'edge_index': graph_edge_index, 'edge_type': graph_edge_type, 'op_categorical': np.asarray(categorical, dtype=np.int64), 'op_graph_nodes': np.asarray(graph_nodes, dtype=np.int64), 'op_numeric': np.asarray(numeric, dtype=np.float32), 'full_signatures': signatures, 'n_ops': len(seq), 'graph_mode': graph_mode, 'shuffle_id': int(shuffle_id)}

def initialize(data_dir):
    global battery_names, fix_battery, part_battery, part_class_raw, fix_info_raw, ops_by_id, chains, raw_signatures, bat, parts, fix, ops
    data_dir = Path(data_dir)
    bat = pd.read_csv(data_dir / "battery_catalogue.csv")
    parts = pd.read_csv(data_dir / "parts.csv")
    fix = pd.read_csv(data_dir / "fixations.csv")
    ops = pd.read_csv(data_dir / "operations.csv")
    battery_names = bat.set_index('id')['name'].to_dict()
    fix_battery = fix.set_index('id')['battery_id'].to_dict()
    part_battery = parts.set_index('id')['battery_id'].to_dict()
    part_class_raw = parts.set_index('id')['class'].to_dict()
    fix_info_raw = fix.set_index('id')[['class', 'fromPartID', 'toPartID']].to_dict('index')
    ops['battery_id'] = ops.apply(operation_battery, axis=1)
    ops_by_id = ops.set_index('id')
    chains = {}
    for b in sorted(ops['battery_id'].unique()):
        sub = ops[ops['battery_id'] == b]
        ids = set(sub['id'].astype(int))
        next_ids = set(sub['next_op_id'].dropna().astype(int))
        starts = list(ids - next_ids)
        terminals = sub[sub['next_op_id'].isna()]['id'].astype(int).tolist()
        assert len(starts) == 1
        assert len(terminals) == 1
        seq = []
        seen = set()
        cur = int(starts[0])
        while cur in ids and cur not in seen:
            seen.add(cur)
            seq.append(cur)
            nxt = ops_by_id.loc[cur, 'next_op_id']
            if pd.isna(nxt):
                break
            cur = int(nxt)
        assert len(seq) == len(ids), f'Broken chain for battery {b}'
        chains[int(b)] = seq
    raw_signatures = {b: [raw_full_signature(op_id) for op_id in seq] for b, seq in chains.items()}

def _battery_structure_records(battery_id, vocab):
    psub = parts[parts['battery_id'] == battery_id].copy()
    fsub = fix[fix['battery_id'] == battery_id].copy()
    part_ids = psub['id'].astype(int).tolist()
    part_id_to_local = {pid: i for i, pid in enumerate(part_ids)}
    records = []
    for _, r in fsub.iterrows():
        records.append({'fixation_id': int(r['id']), 'u': part_id_to_local[int(r.fromPartID)], 'v': part_id_to_local[int(r.toPartID)], 'edge_type': lookup(vocab['fix'], r['class'])})
    return (psub, part_id_to_local, records)

def _has_remaining_incident_fixation(node, records, removed_fixations, active_nodes):
    """
    Causal check: does this currently active node still participate in any
    modeled fixation that has not yet been executed and whose other endpoint
    is also structurally active?
    """
    for rec in records:
        if rec['fixation_id'] in removed_fixations:
            continue
        u = int(rec['u'])
        v = int(rec['v'])
        if not active_nodes[u] or not active_nodes[v]:
            continue
        if node == u or node == v:
            return True
    return False

def _deactivate_completed_parts(records, removed_fixations, active_nodes, part_completed):
    """
    Deactivate a part only after:
      1) its part operation has already occurred, and
      2) it has no remaining active incident fixation.

    Iterate to a fixed point because deactivating one completed isolated node
    can make another completed node isolated as well.
    """
    changed = True
    while changed:
        changed = False
        pending = np.flatnonzero(part_completed & active_nodes)
        for node in pending:
            node = int(node)
            if not _has_remaining_incident_fixation(node=node, records=records, removed_fixations=removed_fixations, active_nodes=active_nodes):
                active_nodes[node] = False
                changed = True
    return active_nodes

def build_scalar_state_pack(battery_id, vocab):
    """Reproduce E6's post-current state without exposing adjacency to a learner."""
    base = build_battery_pack(battery_id, vocab, graph_mode='real')
    _, part_map, records = _battery_structure_records(battery_id, vocab)
    n = len(part_map)
    n_states = base['n_ops'] - 1
    n_types = len(vocab['fix'])
    roles = base['op_graph_nodes']
    valid = roles >= 0
    safe_roles = np.maximum(roles, 0)
    initial = np.zeros(n, dtype=np.float32)
    for r in records:
        initial[r['u']] += 1
        initial[r['v']] += 1
    denom = max(1.0, float(initial.max()))
    removed = set()
    active = np.ones(n, dtype=bool)
    complete = np.zeros(n, dtype=bool)
    local_names = []
    for group in ['degree_norm', 'degree_fraction', 'active', 'completed']:
        local_names.extend((f'{group}_{role}' for role in ROLE_NAMES))
    type_labels = [k for k, _ in sorted(vocab['fix'].items(), key=lambda kv: kv[1])]
    for role in ROLE_NAMES:
        local_names.extend((f'incident_type_{role}_{label}' for label in type_labels))

    def snapshot():
        degree = np.zeros(n, dtype=np.float32)
        typed = np.zeros((n, n_types), dtype=np.float32)
        retained = 0
        for r in records:
            if r['fixation_id'] in removed or not (active[r['u']] and active[r['v']]):
                continue
            retained += 1
            for node in [r['u'], r['v']]:
                degree[node] += 1
                typed[node, r['edge_type']] += 1
        group = [degree / denom, degree / np.maximum(initial, 1.0), active.astype(np.float32), complete.astype(np.float32)]
        local = [x[safe_roles] * valid for x in group]
        incident = typed[safe_roles] * valid[..., None] / denom
        local.append(incident.reshape(base['n_ops'], -1))
        local = np.concatenate(local, axis=1).astype(np.float32)
        global_features = np.array([retained / max(1, len(records)), active.mean(), complete.mean()], dtype=np.float32)
        return (local, global_features, degree / denom)
    initial_local, initial_global, _ = snapshot()
    local_states, global_states, node_degrees = ([], [], [])
    for t in range(n_states):
        row = ops_by_id.loc[int(chains[battery_id][t])]
        if pd.notna(row.fixation_id):
            removed.add(int(row.fixation_id))
        else:
            complete[part_map[int(row.part_id)]] = True
        _deactivate_completed_parts(records, removed, active, complete)
        local, global_features, degree = snapshot()
        local_states.append(local)
        global_states.append(global_features)
        node_degrees.append(degree)
    overlaps = np.zeros((base['n_ops'], base['n_ops'], 3), dtype=np.float32)
    touched = [set((int(x) for x in row if x >= 0)) for row in roles]
    for i, a in enumerate(touched):
        for j, b in enumerate(touched):
            shared = len(a & b)
            overlaps[i, j] = [float(shared > 0), shared / 2.0, shared / max(1, len(a | b))]
    return {'base_pack': base, 'local': np.stack(local_states), 'global': np.stack(global_states), 'initial_local': initial_local, 'initial_global': initial_global, 'overlaps': overlaps, 'node_degrees': np.stack(node_degrees), 'local_names': local_names, 'n_nodes': n}
