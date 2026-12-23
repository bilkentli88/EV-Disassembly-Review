"""Original E9 MLP and feature definitions, extracted without training execution.
Adapted from the user-supplied MIT-licensed GraphEV review repository.
The copied definitions retain the original feature construction and architecture.
"""
from pathlib import Path
from collections import Counter, defaultdict
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
EMBED_DIM=12
HIDDEN_DIM=64
GNN_DIM=32
DROPOUT=0.10
EPOCHS=30
NEGATIVES_PER_STATE=8
LR=0.002
WEIGHT_DECAY=0.0001
GRAPH_SHUFFLE_BASE=20261119
ROLE_NAMES=['source','target','part']
DEVICE=torch.device('cpu')


_DATA_SETUP_CODE = 'battery_names = bat.set_index(\'id\')[\'name\'].to_dict()\nfix_battery = fix.set_index(\'id\')[\'battery_id\'].to_dict()\npart_battery = parts.set_index(\'id\')[\'battery_id\'].to_dict()\npart_class_raw = parts.set_index(\'id\')[\'class\'].to_dict()\nfix_info_raw = fix.set_index(\'id\')[[\'class\', \'fromPartID\', \'toPartID\']].to_dict(\'index\')\n\ndef operation_battery(row):\n    if pd.notna(row.fixation_id):\n        return int(fix_battery[int(row.fixation_id)])\n    return int(part_battery[int(row.part_id)])\nops[\'battery_id\'] = ops.apply(operation_battery, axis=1)\nops_by_id = ops.set_index(\'id\')\nchains = {}\nfor b in sorted(ops[\'battery_id\'].unique()):\n    sub = ops[ops[\'battery_id\'] == b]\n    ids = set(sub[\'id\'].astype(int))\n    next_ids = set(sub[\'next_op_id\'].dropna().astype(int))\n    starts = list(ids - next_ids)\n    terminals = sub[sub[\'next_op_id\'].isna()][\'id\'].astype(int).tolist()\n    assert len(starts) == 1\n    assert len(terminals) == 1\n    seq = []\n    seen = set()\n    cur = int(starts[0])\n    while cur in ids and cur not in seen:\n        seen.add(cur)\n        seq.append(cur)\n        nxt = ops_by_id.loc[cur, \'next_op_id\']\n        if pd.isna(nxt):\n            break\n        cur = int(nxt)\n    assert len(seq) == len(ids), f\'Broken chain for battery {b}\'\n    chains[int(b)] = seq\nprint({battery_names[b]: len(seq) for b, seq in chains.items()})\n\ndef raw_full_signature(op_id):\n    r = ops_by_id.loc[int(op_id)]\n    skill = str(r.skill_id)\n    if pd.notna(r.fixation_id):\n        fi = fix_info_raw[int(r.fixation_id)]\n        src_cls = str(part_class_raw[int(fi[\'fromPartID\'])])\n        dst_cls = str(part_class_raw[int(fi[\'toPartID\'])])\n        return f"{skill}|fix:{fi[\'class\']}|{src_cls}->{dst_cls}"\n    return f\'{skill}|part:{part_class_raw[int(r.part_id)]}\'\nraw_signatures = {b: [raw_full_signature(op_id) for op_id in seq] for b, seq in chains.items()}\n\ndef make_vocab(values):\n    vals = sorted({str(x) for x in values if pd.notna(x)})\n    return {\'<UNK>\': 0, **{v: i + 1 for i, v in enumerate(vals)}}\n\ndef lookup(vocab, value):\n    if pd.isna(value):\n        return 0\n    return vocab.get(str(value), 0)\n\ndef build_fold_vocab(train_batteries):\n    return {\'part\': make_vocab(parts[parts[\'battery_id\'].isin(train_batteries)][\'class\']), \'fix\': make_vocab(fix[fix[\'battery_id\'].isin(train_batteries)][\'class\']), \'skill\': make_vocab(ops[ops[\'battery_id\'].isin(train_batteries)][\'skill_id\'])}\n\ndef build_battery_pack(battery_id, vocab, graph_mode=\'real\', shuffle_id=0):\n    assert graph_mode in {\'real\', \'shuffle\', \'noedge\'}\n    psub = parts[parts[\'battery_id\'] == battery_id].copy()\n    fsub = fix[fix[\'battery_id\'] == battery_id].copy()\n    part_id_to_local = {int(pid): i for i, pid in enumerate(psub[\'id\'].astype(int))}\n    n_nodes = len(psub)\n    true_degree = np.zeros(n_nodes, dtype=np.float32)\n    edge_src = []\n    edge_dst = []\n    edge_type = []\n    for _, r in fsub.iterrows():\n        a = part_id_to_local[int(r.fromPartID)]\n        b = part_id_to_local[int(r.toPartID)]\n        true_degree[a] += 1\n        true_degree[b] += 1\n        edge_src += [a, b]\n        edge_dst += [b, a]\n        et = lookup(vocab[\'fix\'], r[\'class\'])\n        edge_type += [et, et]\n    true_degree_norm = true_degree / max(1.0, float(true_degree.max()))\n    node_part_class = np.array([lookup(vocab[\'part\'], cls) for cls in psub[\'class\']], dtype=np.int64)\n    true_edge_index = np.array([edge_src, edge_dst], dtype=np.int64)\n    true_edge_type = np.array(edge_type, dtype=np.int64)\n    if graph_mode == \'real\':\n        graph_edge_index = true_edge_index.copy()\n        graph_edge_type = true_edge_type.copy()\n        graph_degree_norm = true_degree_norm.copy()\n    elif graph_mode == \'shuffle\':\n        rng_graph = np.random.default_rng(GRAPH_SHUFFLE_BASE + 10007 * int(shuffle_id) + int(battery_id))\n        permutation = rng_graph.permutation(n_nodes)\n        graph_edge_index = permutation[true_edge_index]\n        graph_edge_type = true_edge_type.copy()\n        shuffled_degree = np.bincount(graph_edge_index.reshape(-1), minlength=n_nodes).astype(np.float32)\n        graph_degree_norm = shuffled_degree / max(1.0, float(shuffled_degree.max()))\n    else:\n        graph_edge_index = np.empty((2, 0), dtype=np.int64)\n        graph_edge_type = np.empty((0,), dtype=np.int64)\n        graph_degree_norm = np.zeros(n_nodes, dtype=np.float32)\n    seq = [int(x) for x in chains[battery_id]]\n    categorical = []\n    graph_nodes = []\n    numeric = []\n    signatures = []\n    for op_id in seq:\n        r = ops_by_id.loc[op_id]\n        skill_idx = lookup(vocab[\'skill\'], r.skill_id)\n        if pd.notna(r.fixation_id):\n            fi = fix_info_raw[int(r.fixation_id)]\n            src_pid = int(fi[\'fromPartID\'])\n            dst_pid = int(fi[\'toPartID\'])\n            src_node = part_id_to_local[src_pid]\n            dst_node = part_id_to_local[dst_pid]\n            categorical.append([skill_idx, 0, lookup(vocab[\'fix\'], fi[\'class\']), lookup(vocab[\'part\'], part_class_raw[src_pid]), lookup(vocab[\'part\'], part_class_raw[dst_pid]), 0])\n            graph_nodes.append([src_node, dst_node, -1])\n            numeric.append([true_degree_norm[src_node], true_degree_norm[dst_node], 0.0])\n        else:\n            pid = int(r.part_id)\n            node = part_id_to_local[pid]\n            categorical.append([skill_idx, 1, 0, 0, 0, lookup(vocab[\'part\'], part_class_raw[pid])])\n            graph_nodes.append([-1, -1, node])\n            numeric.append([0.0, 0.0, true_degree_norm[node]])\n        signatures.append(raw_full_signature(op_id))\n    return {\'battery_id\': int(battery_id), \'battery_name\': battery_names[int(battery_id)], \'node_part_class\': node_part_class, \'node_degree\': graph_degree_norm.astype(np.float32), \'edge_index\': graph_edge_index, \'edge_type\': graph_edge_type, \'op_categorical\': np.asarray(categorical, dtype=np.int64), \'op_graph_nodes\': np.asarray(graph_nodes, dtype=np.int64), \'op_numeric\': np.asarray(numeric, dtype=np.float32), \'full_signatures\': signatures, \'n_ops\': len(seq), \'graph_mode\': graph_mode, \'shuffle_id\': int(shuffle_id)}'


def initialize(data_dir, device='cpu'):
    global bat, parts, fix, ops, DEVICE
    DEVICE=torch.device(device)
    data_dir=Path(data_dir)
    bat=pd.read_csv(data_dir/'battery_catalogue.csv')
    parts=pd.read_csv(data_dir/'parts.csv')
    fix=pd.read_csv(data_dir/'fixations.csv')
    ops=pd.read_csv(data_dir/'operations.csv')
    exec(_DATA_SETUP_CODE, globals())


class BaseOperationRanker(nn.Module):
    """
    Product-invariant MLP operation ranker.

    It never receives battery/product IDs or raw entity IDs.
    """

    def __init__(self, n_skill, n_fix, n_part, emb_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM, dropout=DROPOUT):
        super().__init__()
        self.skill_emb = nn.Embedding(n_skill, emb_dim)
        self.kind_emb = nn.Embedding(2, 4)
        self.fix_emb = nn.Embedding(n_fix, emb_dim)
        self.part_emb = nn.Embedding(n_part, emb_dim)
        op_input_dim = emb_dim + 4 + emb_dim + emb_dim + emb_dim + emb_dim + 3
        self.op_mlp = nn.Sequential(nn.Linear(op_input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.score_mlp = nn.Sequential(nn.Linear(hidden_dim * 4 + 1, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1))

    def base_operation_encoding(self, pack):
        cats = torch.as_tensor(pack['op_categorical'], dtype=torch.long, device=DEVICE)
        nums = torch.as_tensor(pack['op_numeric'], dtype=torch.float32, device=DEVICE)
        skill = cats[:, 0]
        kind = cats[:, 1]
        fix_class = cats[:, 2]
        src_class = cats[:, 3]
        dst_class = cats[:, 4]
        part_class = cats[:, 5]
        x = torch.cat([self.skill_emb(skill), self.kind_emb(kind), self.fix_emb(fix_class), self.part_emb(src_class), self.part_emb(dst_class), self.part_emb(part_class), nums], dim=-1)
        return self.op_mlp(x)

    def encode_operations(self, pack):
        return self.base_operation_encoding(pack)

    def score_pairs(self, current_repr, candidate_repr, progress):
        x = torch.cat([current_repr, candidate_repr, torch.abs(current_repr - candidate_repr), current_repr * candidate_repr, progress], dim=-1)
        return self.score_mlp(x).squeeze(-1)

class GraphEncoder(nn.Module):
    """
    Two-layer product-invariant message-passing network.
    """

    def __init__(self, n_part, n_fix, part_emb_dim=EMBED_DIM, edge_emb_dim=8, graph_dim=GNN_DIM, dropout=DROPOUT):
        super().__init__()
        self.part_emb = nn.Embedding(n_part, part_emb_dim)
        self.edge_emb = nn.Embedding(n_fix, edge_emb_dim)
        self.input_proj = nn.Linear(part_emb_dim + 1, graph_dim)
        self.message_layers = nn.ModuleList([nn.Linear(graph_dim + edge_emb_dim, graph_dim) for _ in range(2)])
        self.self_layers = nn.ModuleList([nn.Linear(graph_dim, graph_dim) for _ in range(2)])
        self.dropout = dropout

    def forward(self, pack):
        node_class = torch.as_tensor(pack['node_part_class'], dtype=torch.long, device=DEVICE)
        degree = torch.as_tensor(pack['node_degree'], dtype=torch.float32, device=DEVICE).unsqueeze(-1)
        h = F.relu(self.input_proj(torch.cat([self.part_emb(node_class), degree], dim=-1)))
        edge_index = torch.as_tensor(pack['edge_index'], dtype=torch.long, device=DEVICE)
        edge_type = torch.as_tensor(pack['edge_type'], dtype=torch.long, device=DEVICE)
        src = edge_index[0]
        dst = edge_index[1]
        edge_embedding = self.edge_emb(edge_type)
        for message_layer, self_layer in zip(self.message_layers, self.self_layers):
            msg = message_layer(torch.cat([h[src], edge_embedding], dim=-1))
            agg = torch.zeros((h.shape[0], h.shape[1]), dtype=h.dtype, device=DEVICE)
            agg.index_add_(0, dst, msg)
            counts = torch.zeros((h.shape[0], 1), dtype=h.dtype, device=DEVICE)
            counts.index_add_(0, dst, torch.ones((dst.numel(), 1), dtype=h.dtype, device=DEVICE))
            agg = agg / counts.clamp_min(1.0)
            h = F.relu(self_layer(h) + agg)
            h = F.dropout(h, p=self.dropout, training=self.training)
        return h

class GNNOperationRanker(BaseOperationRanker):

    def __init__(self, n_skill, n_fix, n_part, emb_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM, graph_dim=GNN_DIM, dropout=DROPOUT):
        super().__init__(n_skill=n_skill, n_fix=n_fix, n_part=n_part, emb_dim=emb_dim, hidden_dim=hidden_dim, dropout=dropout)
        self.graph_encoder = GraphEncoder(n_part=n_part, n_fix=n_fix, part_emb_dim=emb_dim, graph_dim=graph_dim, dropout=dropout)
        self.structural_projection = nn.Sequential(nn.Linear(graph_dim * 3, hidden_dim), nn.ReLU())
        self.combine = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU())

    def encode_operations(self, pack):
        base = self.base_operation_encoding(pack)
        node_h = self.graph_encoder(pack)
        op_nodes = torch.as_tensor(pack['op_graph_nodes'], dtype=torch.long, device=DEVICE)
        n_ops = op_nodes.shape[0]
        a = torch.zeros((n_ops, node_h.shape[1]), device=DEVICE)
        b = torch.zeros_like(a)
        fixation_mask = op_nodes[:, 0] >= 0
        if fixation_mask.any():
            a[fixation_mask] = node_h[op_nodes[fixation_mask, 0]]
            b[fixation_mask] = node_h[op_nodes[fixation_mask, 1]]
        part_mask = op_nodes[:, 2] >= 0
        if part_mask.any():
            a[part_mask] = node_h[op_nodes[part_mask, 2]]
        structural = self.structural_projection(torch.cat([a, b, torch.abs(a - b)], dim=-1))
        return self.combine(torch.cat([base, structural], dim=-1))

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def make_training_pairs(n_ops, k, rng):
    current, positive, negative, progress = ([], [], [], [])
    for t in range(n_ops - 2):
        pool = np.arange(t + 2, n_ops, dtype=np.int64)
        neg = rng.choice(pool, size=k, replace=len(pool) < k)
        current.append(t)
        positive.append(t + 1)
        negative.append(neg)
        progress.append(t / max(1, n_ops - 1))
    return (np.asarray(current, dtype=np.int64), np.asarray(positive, dtype=np.int64), np.stack(negative), np.asarray(progress, dtype=np.float32))

def expected_tie_metrics(scores, target_position=0, tol=1e-08):
    """
    Scores correspond to candidate operations.

    Returns the expected Hits@1, Hits@3, and reciprocal rank
    under random ordering within exact/near score ties.
    """
    scores = np.asarray(scores)
    target_score = scores[target_position]
    greater = int(np.sum(scores > target_score + tol))
    equal = int(np.sum(np.abs(scores - target_score) <= tol))
    equal = max(equal, 1)
    hits1 = max(0, min(equal, 1 - greater)) / equal if greater < 1 else 0.0
    hits3 = max(0, min(equal, 3 - greater)) / equal if greater < 3 else 0.0
    ranks = np.arange(greater + 1, greater + equal + 1, dtype=float)
    mrr = float(np.mean(1.0 / ranks))
    return (hits1, hits3, mrr)

def count_trainable_parameters(model):
    return sum((p.numel() for p in model.parameters() if p.requires_grad))

def training_signature_set(train_batteries):
    s = set()
    for b in train_batteries:
        s.update(raw_signatures[b])
    return s

def _battery_structure_records(battery_id, vocab):
    psub = parts[parts['battery_id'] == battery_id].copy()
    fsub = fix[fix['battery_id'] == battery_id].copy()
    part_ids = psub['id'].astype(int).tolist()
    part_id_to_local = {pid: i for i, pid in enumerate(part_ids)}
    records = []
    for _, r in fsub.iterrows():
        records.append({'fixation_id': int(r['id']), 'u': part_id_to_local[int(r.fromPartID)], 'v': part_id_to_local[int(r.toPartID)], 'edge_type': lookup(vocab['fix'], r['class'])})
    return (psub, part_id_to_local, records)

def _dynamic_permutation(battery_id, n_nodes, shuffle_id):
    rng = np.random.default_rng(DYNAMIC_SHUFFLE_BASE + 10007 * int(shuffle_id) + int(battery_id))
    return rng.permutation(n_nodes)

def _state_edges_and_degree(n_nodes, records, removed_fixations, active_nodes, initial_max_degree):
    edge_src = []
    edge_dst = []
    edge_type = []
    degree = np.zeros(n_nodes, dtype=np.float32)
    for rec in records:
        if rec['fixation_id'] in removed_fixations:
            continue
        u = int(rec['u'])
        v = int(rec['v'])
        if not active_nodes[u] or not active_nodes[v]:
            continue
        degree[u] += 1.0
        degree[v] += 1.0
        edge_src += [u, v]
        edge_dst += [v, u]
        edge_type += [int(rec['edge_type']), int(rec['edge_type'])]
    if len(edge_src):
        edge_index = np.asarray([edge_src, edge_dst], dtype=np.int64)
        edge_type = np.asarray(edge_type, dtype=np.int64)
    else:
        edge_index = np.empty((2, 0), dtype=np.int64)
        edge_type = np.empty((0,), dtype=np.int64)
    degree_norm = (degree / max(1.0, float(initial_max_degree))).astype(np.float32)
    return (edge_index, edge_type, degree_norm)

def _complete_state_edges_and_degree(active_nodes):
    active = np.flatnonzero(active_nodes).astype(np.int64)
    n_nodes = len(active_nodes)
    if len(active) <= 1:
        return (np.empty((2, 0), dtype=np.int64), np.empty((0,), dtype=np.int64), np.zeros(n_nodes, dtype=np.float32))
    src = np.repeat(active, len(active))
    dst = np.tile(active, len(active))
    keep = src != dst
    src = src[keep]
    dst = dst[keep]
    edge_index = np.asarray([src, dst], dtype=np.int64)
    edge_type = np.zeros(len(src), dtype=np.int64)
    degree_norm = np.zeros(n_nodes, dtype=np.float32)
    degree_norm[active] = (len(active) - 1) / max(1, n_nodes - 1)
    return (edge_index, edge_type, degree_norm)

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

def build_e6_state_pack(battery_id, vocab, condition, shuffle_id=0):
    """
    Conditions:
      static_real
      dynamic_real
      dynamic_noedge
      dynamic_complete
      dynamic_shuffle

    Returns the invariant operation pack plus one block-diagonal graph
    containing all post-current ranking states t=0,...,n_ops-2.
    """
    assert condition in {'static_real', 'dynamic_real', 'dynamic_noedge', 'dynamic_complete', 'dynamic_shuffle'}
    base_pack = build_battery_pack(battery_id, vocab, graph_mode='real', shuffle_id=0)
    psub, part_id_to_local, true_records = _battery_structure_records(battery_id, vocab)
    n_nodes = len(psub)
    n_states = base_pack['n_ops'] - 1
    initial_degree = np.zeros(n_nodes, dtype=np.float32)
    for rec in true_records:
        initial_degree[rec['u']] += 1.0
        initial_degree[rec['v']] += 1.0
    initial_max_degree = max(1.0, float(initial_degree.max()))
    if condition == 'dynamic_shuffle':
        permutation = _dynamic_permutation(battery_id, n_nodes, shuffle_id)
        records = [{'fixation_id': rec['fixation_id'], 'u': int(permutation[rec['u']]), 'v': int(permutation[rec['v']]), 'edge_type': rec['edge_type']} for rec in true_records]
        event_node_map = permutation
    else:
        permutation = np.arange(n_nodes, dtype=np.int64)
        records = [dict(rec) for rec in true_records]
        event_node_map = permutation
    static_edge_index, static_edge_type, static_degree = _state_edges_and_degree(n_nodes=n_nodes, records=records, removed_fixations=set(), active_nodes=np.ones(n_nodes, dtype=bool), initial_max_degree=initial_max_degree)
    removed_fixations = set()
    active_nodes = np.ones(n_nodes, dtype=bool)
    part_completed = np.zeros(n_nodes, dtype=bool)
    state_edge_indices = []
    state_edge_types = []
    state_degrees = []
    state_active_fraction = []
    state_edge_fraction = []
    initial_undirected_edges = len(true_records)
    seq = [int(x) for x in chains[battery_id]]
    for t in range(n_states):
        op_id = seq[t]
        r = ops_by_id.loc[op_id]
        if condition != 'static_real':
            if pd.notna(r.fixation_id):
                removed_fixations.add(int(r.fixation_id))
            else:
                semantic_node = part_id_to_local[int(r.part_id)]
                structural_node = int(event_node_map[semantic_node])
                part_completed[structural_node] = True
            active_nodes = _deactivate_completed_parts(records=records, removed_fixations=removed_fixations, active_nodes=active_nodes, part_completed=part_completed)
        if condition == 'static_real':
            edge_index = static_edge_index
            edge_type = static_edge_type
            degree_norm = static_degree
            active_fraction = 1.0
            edge_fraction = 1.0
        elif condition == 'dynamic_noedge':
            edge_index = np.empty((2, 0), dtype=np.int64)
            edge_type = np.empty((0,), dtype=np.int64)
            degree_norm = np.zeros(n_nodes, dtype=np.float32)
            active_fraction = float(active_nodes.mean())
            edge_fraction = 0.0
        elif condition == 'dynamic_complete':
            edge_index, edge_type, degree_norm = _complete_state_edges_and_degree(active_nodes)
            active_fraction = float(active_nodes.mean())
            max_directed = n_nodes * max(0, n_nodes - 1)
            edge_fraction = edge_index.shape[1] / max(1, max_directed)
        else:
            edge_index, edge_type, degree_norm = _state_edges_and_degree(n_nodes=n_nodes, records=records, removed_fixations=removed_fixations, active_nodes=active_nodes, initial_max_degree=initial_max_degree)
            active_fraction = float(active_nodes.mean())
            edge_fraction = edge_index.shape[1] / 2.0 / max(1, initial_undirected_edges)
        state_edge_indices.append(edge_index)
        state_edge_types.append(edge_type)
        state_degrees.append(degree_norm)
        state_active_fraction.append(active_fraction)
        state_edge_fraction.append(edge_fraction)
    block_src = []
    block_dst = []
    block_type = []
    for state_idx, (edge_index, edge_type) in enumerate(zip(state_edge_indices, state_edge_types)):
        offset = state_idx * n_nodes
        if edge_index.shape[1]:
            block_src.append(edge_index[0] + offset)
            block_dst.append(edge_index[1] + offset)
            block_type.append(edge_type)
    if block_src:
        block_edge_index = np.asarray([np.concatenate(block_src), np.concatenate(block_dst)], dtype=np.int64)
        block_edge_type = np.concatenate(block_type).astype(np.int64)
    else:
        block_edge_index = np.empty((2, 0), dtype=np.int64)
        block_edge_type = np.empty((0,), dtype=np.int64)
    block_pack = {'node_part_class': np.tile(base_pack['node_part_class'], n_states).astype(np.int64), 'node_degree': np.concatenate(state_degrees).astype(np.float32), 'edge_index': block_edge_index, 'edge_type': block_edge_type}
    return {'base_pack': base_pack, 'state_graph_pack': block_pack, 'n_nodes': int(n_nodes), 'n_states': int(n_states), 'state_active_fraction': np.asarray(state_active_fraction, dtype=np.float32), 'state_edge_fraction': np.asarray(state_edge_fraction, dtype=np.float32), 'condition': condition, 'shuffle_id': int(shuffle_id), 'permutation': permutation.astype(np.int64)}

def build_e6_model(vocab):
    return GNNOperationRanker(n_skill=len(vocab['skill']), n_fix=len(vocab['fix']), n_part=len(vocab['part'])).to(DEVICE)

def compose_state_operation_repr(model, base_repr, node_h, base_pack, n_nodes, state_indices, op_indices):
    state_indices = torch.as_tensor(state_indices, dtype=torch.long, device=DEVICE)
    op_indices = torch.as_tensor(op_indices, dtype=torch.long, device=DEVICE)
    op_nodes_all = torch.as_tensor(base_pack['op_graph_nodes'], dtype=torch.long, device=DEVICE)
    op_nodes = op_nodes_all[op_indices]
    offsets = state_indices * int(n_nodes)
    n_items = len(op_indices)
    a = torch.zeros((n_items, node_h.shape[1]), dtype=node_h.dtype, device=DEVICE)
    b = torch.zeros_like(a)
    fixation_mask = op_nodes[:, 0] >= 0
    if fixation_mask.any():
        a[fixation_mask] = node_h[offsets[fixation_mask] + op_nodes[fixation_mask, 0]]
        b[fixation_mask] = node_h[offsets[fixation_mask] + op_nodes[fixation_mask, 1]]
    part_mask = op_nodes[:, 2] >= 0
    if part_mask.any():
        a[part_mask] = node_h[offsets[part_mask] + op_nodes[part_mask, 2]]
    structural = model.structural_projection(torch.cat([a, b, torch.abs(a - b)], dim=-1))
    return model.combine(torch.cat([base_repr[op_indices], structural], dim=-1))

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

def scalar_inputs(item, states, operations, state_aware):
    states = np.asarray(states, dtype=np.int64)
    operations = np.asarray(operations, dtype=np.int64)
    if state_aware:
        return item['local'][states, operations]
    return item['initial_local'][operations]

def pair_extra(item, states, current, candidate, state_aware):
    states = np.asarray(states, dtype=np.int64)
    if state_aware:
        global_values = item['global'][states]
    else:
        global_values = np.repeat(item['initial_global'][None], len(states), axis=0)
    return np.concatenate([global_values, item['overlaps'][current, candidate]], axis=1)

class ScalarOperationRanker(BaseOperationRanker):
    """Shared operation MLP plus local state scalars; no graph/message passing."""

    def __init__(self, vocab, n_local, width):
        super().__init__(len(vocab['skill']), len(vocab['fix']), len(vocab['part']), hidden_dim=width)
        self.width = width
        self.op_mlp = nn.Sequential(nn.Linear(67 + n_local, width), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(width, width), nn.ReLU())
        self.score_mlp = nn.Sequential(nn.Linear(width * 4 + 1 + 6, width), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(width, 1))

    def encode_selected(self, item, states, operations, state_aware):
        base = item['base_pack']
        operations = np.asarray(operations, dtype=np.int64)
        cats = torch.as_tensor(base['op_categorical'][operations], dtype=torch.long, device=DEVICE)
        nums = np.concatenate([base['op_numeric'][operations], scalar_inputs(item, states, operations, state_aware)], axis=1)
        nums = torch.as_tensor(nums, dtype=torch.float32, device=DEVICE)
        values = [self.skill_emb(cats[:, 0]), self.kind_emb(cats[:, 1]), self.fix_emb(cats[:, 2]), self.part_emb(cats[:, 3]), self.part_emb(cats[:, 4]), self.part_emb(cats[:, 5]), nums]
        return self.op_mlp(torch.cat(values, dim=-1))

    def score_selected(self, item, states, current, candidate, state_aware, current_repr=None, candidate_repr=None):
        cur = current_repr if current_repr is not None else self.encode_selected(item, states, current, state_aware)
        cand = candidate_repr if candidate_repr is not None else self.encode_selected(item, states, candidate, state_aware)
        progress = np.asarray(states, dtype=np.float32) / max(1, item['base_pack']['n_ops'] - 1)
        extra = np.column_stack([progress, pair_extra(item, states, current, candidate, state_aware)])
        extra = torch.as_tensor(extra, dtype=torch.float32, device=DEVICE)
        return self.score_mlp(torch.cat([cur, cand, torch.abs(cur - cand), cur * cand, extra], dim=-1)).squeeze(-1)

def matched_mlp_width(vocab, n_local):
    """Analytical parameter matching; does not inspect any validation/test score."""
    target = count_trainable_parameters(GNNOperationRanker(len(vocab['skill']), len(vocab['fix']), len(vocab['part'])))
    embeddings = 12 * (len(vocab['skill']) + len(vocab['fix']) + len(vocab['part'])) + 8
    counts = {w: embeddings + 5 * w * w + (67 + n_local + 11) * w + 1 for w in range(32, 161)}
    width = min(counts, key=lambda w: (abs(counts[w] - target), w))
    actual = count_trainable_parameters(ScalarOperationRanker(vocab, n_local, width))
    assert actual == counts[width], (actual, counts[width])
    return (width, actual, target)

DYNAMIC_SHUFFLE_BASE=GRAPH_SHUFFLE_BASE

