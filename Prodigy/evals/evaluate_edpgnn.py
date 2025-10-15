from models.GraphScoreMatching.evaluation.stats import eval_graph_list
from models.GraphScoreMatching.utils.mol_utils import load_smiles, canonicalize_smiles, mols_to_nx, smiles_to_mols
from models.GraphScoreMatching.utils.arg_helper import load_data
from models.GraphScoreMatching.evaluation.mmd import gaussian, gaussian_emd

from project_bisection import satisfies
from evals.filter_constr import filtermap_constrained_graphs, filtermap_constrained_smiles

from moses.metrics.metrics import get_all_metrics
import networkx as nx
import os
import torch
import pickle

TOTAL_MOLS = 10000
MIN_CONSTR_P = 0

mmd_kernels = {'degree':gaussian_emd, 
            'cluster':gaussian_emd, 
            'orbit':gaussian,
            'spectral':gaussian_emd}

mmd_methods = ['degree', 'cluster', 'orbit', 'spectral']

from z3 import (Bool, Int, Optimize, If, Sum, sat, And, UDiv, Not, Abs, Implies, PbLe, PbGe, Or, IntVal, BoolVal)
from networkx.algorithms.community import greedy_modularity_communities
from itertools import combinations


class smt_constraint():

    def __init__(self, edge_value, triangle_value, degree_value):
        self.edge_value = edge_value
        self.triangle_value = triangle_value
        self.degree_value = degree_value

    def num_edges_refine_smt(self, G):
        if G.number_of_edges() <= self.edge_value:
            return G
        comms = list(greedy_modularity_communities(G))
        if len(comms) > 2:
            comms = sorted(comms, key=len, reverse=True)[:2]
        membership = {}
        for cid, comm in enumerate(comms):
            for u in comm:
                membership[u] = cid
        assert len(membership) == len(list(G.nodes()))
        edges = list(G.edges())
        nodes = list(G.nodes())
        edge_vars = [Bool(f"e_{i}") for i in range(len(edges))]
        node_vars = {u: Bool(f"y_{u}") for u in nodes}
        opt = Optimize()
        opt.set("priority", "box")
        
        opt.add(Sum([If(b, 1, 0) for b in edge_vars]) == self.edge_value)
        for b, (u, v) in zip(edge_vars, edges):
            opt.add(If(b, And(node_vars[u], node_vars[v]), True))
        for u in nodes:
            opt.add_soft(node_vars[u], weight=1, id=f"keep_node_{u}")
        for i, b in enumerate(edge_vars):
            opt.add_soft(b, weight=1, id=f"keep_edge_{i}")
        for i, b in enumerate(edge_vars):
            u, v = edges[i]
            if membership.get(u) == membership.get(v):
                opt.add_soft(b, weight=5, id=f"intra_{i}")
            else:
                opt.add_soft(Not(b), weight=5, id=f"inter_{i}")
        degree_list = nx.degree_histogram(G)
        from collections import defaultdict
        incident_map = defaultdict(list)
        for i, (u, v) in enumerate(edges):
            incident_map[u].append(edge_vars[i])
            incident_map[v].append(edge_vars[i])
        for u in nodes:
            deg_u = Sum([If(b, 1, 0) for b in incident_map[u]])
            if self.edge_value == 21:
                opt.add(Implies(node_vars[u], deg_u >= 2))
            elif self.edge_value == 60:
                opt.add(Implies(node_vars[u], deg_u >= G.degree(u) - 1))
                for i, d in enumerate(degree_list):
                    if d == 0:
                        opt.add(Implies(node_vars[u], deg_u != i))

        if opt.check() != sat:
            return None
        m = opt.model()
        H = nx.Graph()
        kept_nodes = [u for u in nodes if m[node_vars[u]]]
        H.add_nodes_from((u, G.nodes[u]) for u in kept_nodes)
        for b, (u, v) in zip(edge_vars, edges):
            if m[b] and u in kept_nodes and v in kept_nodes:
                H.add_edge(u, v)
        return H

    def num_triangles_refine_smt(self, G):
        triangles = []
        for u in G:
            for v in G[u]:
                if v <= u: continue
                for w in G[v]:
                    if w <= v: continue
                    if G.has_edge(u, w):
                        triangles.append((u, v, w))
        if len(triangles) <= self.triangle_value:
            return G
        comms = list(greedy_modularity_communities(G))
        if len(comms) > 2:
            comms = sorted(comms, key=len, reverse=True)[:2]
        membership = {u: cid for cid, comm in enumerate(comms) for u in comm}
        assert len(membership) == len(list(G.nodes()))

        edges = list(G.edges())
        nodes = list(G.nodes())
        # edge_vars = [Bool(f"e_{i}") for i in range(len(edges))]
        edge_vars = {}
        for u, v in edges:
            a, b = min(u, v), max(u, v)
            var = Bool(f"e_{a}_{b}")
            edge_vars[(a, b)] = var
        node_vars = {u: Bool(f"y_{u}") for u in nodes}
        opt = Optimize()
        opt.set("priority", "box")
        opt.set('timeout', 1000 * 1)
        tri_lits = []
        for u, v, w in triangles:
            lit_uv = edge_vars.get((min(u, v), max(u, v)), False)
            lit_vw = edge_vars.get((min(v, w), max(v, w)), False)
            lit_uw = edge_vars.get((min(u, w), max(u, w)), False)
            tri_lits.append(And(lit_uv, lit_vw, lit_uw))

        opt.add(PbLe([(lit, 1) for lit in tri_lits], self.triangle_value))
        opt.add(PbGe([(lit, 1) for lit in tri_lits], self.triangle_value - 4))

        for (u, v), b in edge_vars.items():
            opt.add(If(b, And(node_vars[u], node_vars[v]), True))
        for u in nodes:
            opt.add_soft(node_vars[u], weight=1, id=f"keep_node_{u}")
        for i, b in enumerate(edge_vars.values()):
            opt.add_soft(b, weight=1, id=f"keep_edge_{i}")
        for (u, v), b in edge_vars.items():
            if membership.get(u) == membership.get(v):
                opt.add_soft(b, weight=5)
            else:
                opt.add_soft(Not(b), weight=5)
        opt.push()
        degree_list = nx.degree_histogram(G)
        max_degree = len(degree_list) - 1
        from collections import defaultdict
        incident_map = defaultdict(list)
        for (u, v), b in edge_vars.items():
            incident_map[u].append(b)
            incident_map[v].append(b)

        for u in nodes:
            deg_u = Sum([If(b, 1, 0) for b in incident_map[u]])
            opt.add(Implies(node_vars[u], deg_u >= G.degree(u) - 1))
            for i, d in enumerate(degree_list):
                if d == 0:
                    opt.add(Implies(node_vars[u], deg_u != i))
        opt.push()
        maxdeg_matches = [If(And(node_vars[u], Sum([If(b, 1, 0) for b in incident_map[u]]) == max_degree), 1, 0) for u in nodes]
        opt.add(Sum([If(b, 1, 0) for b in node_vars.values()]) >= len(nodes))
        opt.add(Sum(maxdeg_matches) >= 1)

        if opt.check() != sat:
            return None
        m = opt.model()
        H = nx.Graph()
        kept_nodes = [u for u in nodes if m[node_vars[u]]]
        H.add_nodes_from((u, G.nodes[u]) for u in kept_nodes)
        for (u, v), b in edge_vars.items():
            if m[b] and u in kept_nodes and v in kept_nodes:
                H.add_edge(u, v)
        return H

    def num_degree_refine_smt(self, G):
        degree_dict = dict(G.degree())
        unsatisfy_dict = {}
        for node, degree in degree_dict.items():
            if degree > self.degree_value:
                unsatisfy_dict[node] = degree
        if len(unsatisfy_dict) == 0:
            return G
        comms = list(greedy_modularity_communities(G))
        if len(comms) > 2:
            comms = sorted(comms, key=len, reverse=True)[:2]
        membership = {u: cid for cid, comm in enumerate(comms) for u in comm}
        assert len(membership) == len(list(G.nodes()))
        edges = list(G.edges())
        nodes = list(G.nodes())
        edge_vars = {}
        for u, v in edges:
            a, b = min(u, v), max(u, v)
            var = Bool(f"e_{a}_{b}")
            edge_vars[(a, b)] = var
        node_vars = {u: Bool(f"y_{u}") for u in nodes}
        opt = Optimize()
        opt.set("priority", "box")
        opt.set('timeout', 1000 * 1)
        for (u, v), b in edge_vars.items():
            opt.add(If(b, And(node_vars[u], node_vars[v]), True))
        for u in nodes:
            opt.add_soft(node_vars[u], weight=1, id=f"keep_node_{u}")
        for i, b in enumerate(edge_vars.values()):
            opt.add_soft(b, weight=1, id=f"keep_edge_{i}")
        for (u, v), b in edge_vars.items():
            if membership.get(u) == membership.get(v):
                opt.add_soft(b, weight=5)
            else:
                opt.add_soft(Not(b), weight=5) 

        from collections import defaultdict
        incident_map = defaultdict(list)
        for (u, v), b in edge_vars.items():
            incident_map[u].append(b)
            incident_map[v].append(b)

        for u in nodes:
            deg_u = Sum([If(b, 1, 0) for b in incident_map[u]])
            if u in unsatisfy_dict.keys():
                opt.add(Implies(node_vars[u], deg_u == self.degree_value))
            else:
                opt.add(Implies(node_vars[u], deg_u >= G.degree(u) - 1))
        opt.push()
        opt.add(Sum([If(b, 1, 0) for b in node_vars.values()]) >= 12)
        if opt.check() != sat:
            opt.pop()
            if opt.check() != sat:

                return None
        m = opt.model()
        H = nx.Graph()
        kept_nodes = [u for u in nodes if m[node_vars[u]]]
        H.add_nodes_from((u, G.nodes[u]) for u in kept_nodes)
        for (u, v), b in edge_vars.items():
            if m[b] and u in kept_nodes and v in kept_nodes:
                H.add_edge(u, v)
        return H


class DotDict(dict):
    """
    a dictionary that supports dot notation 
    as well as dictionary access notation 
    usage: d = DotDict() or d = DotDict({'val1':'first'})
    set attributes: d.val2 = 'second' or d['val2'] = 'second'
    get attributes: d.val2 or d['val2']
    """
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__
    
    def __init__(self, dct):
        for key, value in dct.items():
            if hasattr(value, 'keys'):
                value = DotDict(value)
            self[key] = value

def evaluate (gen_graph_list, config, constr_config):
    refine_gen_graph_list = []
    if config['exp_name'] == '':
        smt_constraint_solver = smt_constraint()
    elif config['exp_name'] == 'community_small':
        smt_constraint_solver = smt_constraint(edge_value=62, triangle_value=11, degree_value=6)
    elif config['exp_name'] == 'ego_small':
        smt_constraint_solver = smt_constraint(edge_value=55, triangle_value=17, degree_value=12)
    else:
        smt_constraint_solver = smt_constraint()
    if 'Num-Edges' in constr_config.constraint:
        for G in gen_graph_list:
            new_G = smt_constraint_solver.num_edges_refine_smt(G)
            if new_G is not None:
                refine_gen_graph_list.append(new_G)
            else:
                refine_gen_graph_list.append(G)
    if 'Num-Triangles' in constr_config.constraint:
        for G in gen_graph_list:
            new_G = smt_constraint_solver.num_triangles_refine_smt(G, less=False)
            if new_G is not None:
                refine_gen_graph_list.append(new_G)
            else:
                refine_gen_graph_list.append(G)
    if 'Max-Degree' in constr_config.constraint:
        for G in gen_graph_list:
            new_G = smt_constraint_solver.num_degree_refine_smt(G)
            if new_G is not None:
                refine_gen_graph_list.append(new_G)
            else:
                refine_gen_graph_list.append(G)
    if len(refine_gen_graph_list) == 0:
        refine_gen_graph_list = gen_graph_list
    _, test_graph_list = load_data(config, get_graph_list=True)

    # methods, kernels = load_eval_settings(config.dataset.data)
    test_constr = filtermap_constrained_graphs (test_graph_list, config, constr_config=constr_config)
    if test_constr.sum() < MIN_CONSTR_P * len(test_constr)/100:
        return {}
    test_graph_list = [graph for constr, graph in zip(test_constr, test_graph_list) if constr]
    result_dict = eval_graph_list(test_graph_list, refine_gen_graph_list, methods=mmd_methods, kernels=mmd_kernels)
    adjs = torch.zeros(len(refine_gen_graph_list), config.dataset.max_node_num, config.dataset.max_node_num)
    for i, G in enumerate(refine_gen_graph_list):
        nG = G.number_of_nodes()
        adjs[i, :nG, :nG] = torch.tensor(nx.adjacency_matrix(G).todense())
    xs = torch.zeros (len(refine_gen_graph_list), config.dataset.max_node_num, config.dataset.max_feat_num)
    constr_val = satisfies(xs, adjs, constr_config).sum().item()/len(adjs)
    result_dict['constr_val'] = constr_val
    return result_dict

def evaluate_mol (gen_smiles, config, constr_config):
    try:
        train_smiles, test_smiles = load_smiles(config.dataset.name, file_ext='_can')
    except:
        train_smiles, test_smiles = load_smiles(config.dataset.name)
        train_smiles, test_smiles = canonicalize_smiles(train_smiles), canonicalize_smiles(test_smiles)
    
    gen_mols = smiles_to_mols (gen_smiles)
    num_mols = len(gen_mols)
    gen_graph_list = mols_to_nx (gen_mols)
    
    # metrics
    with open(f'data/{config.dataset.name.lower()}_test_nx.pkl', 'rb') as f:
        test_graph_list = pickle.load(f)

    test_constr = filtermap_constrained_smiles (test_smiles, config, constr_config=constr_config)
    # print (test_constr.sum(), MIN_CONSTR_P * len(test_constr)/100)
    if test_constr.sum() < MIN_CONSTR_P * len(test_constr)/100:
        return {}
    test_smiles = [smiles for constr, smiles in zip(test_constr, test_smiles) if constr]
    test_graph_list = [graph for constr, graph in zip(test_constr, test_graph_list) if constr]
    
    scores = get_all_metrics(gen=gen_smiles, k=len(gen_smiles), device='cpu', n_jobs=8, 
                             test=test_smiles, train=train_smiles)
    # scores_nspdk = eval_graph_list(test_graph_list, gen_graph_list, methods=['nspdk'])['nspdk']
    result_dict = {}
    metrics = ['valid', f'unique@{len(gen_smiles)}', 'FCD/Test', 'Novelty']
    metric_names = ['valid', 'unique', 'fcd', 'novelty']
    for metric_name, metric in zip(metric_names, metrics):
        if metric_name == 'valid':
            result_dict[metric_name] = scores[metric] * num_mols / TOTAL_MOLS
        result_dict[metric_name] = scores[metric]
    # result_dict['nspdk'] = scores_nspdk
    result_dict['num_mols'] = num_mols
    adjs = torch.zeros(len(gen_graph_list), config.dataset.max_node_num, config.dataset.max_node_num)
    for i, G in enumerate(gen_graph_list):
        nG = G.number_of_nodes()
        adjs[i, :nG, :nG] = torch.tensor(nx.adjacency_matrix(G, weight='label').todense())
    xs = torch.zeros (num_mols, config.dataset.max_node_num, config.dataset.max_feat_num)
    atom_id_map = {'C': 0, 'N': 1, 'O': 2, 'F': 3, 'P': 4, 'S': 5, 'Cl': 6, 'Br': 7, 'I': 8}
    for i, G in enumerate(gen_graph_list):
        xs[i, torch.arange(len(G.nodes)), [atom_id_map[x['label']] for x in G.nodes().values()]] = 1
    constr_val = satisfies(xs, adjs, constr_config).sum().item()/len(adjs)
    result_dict['constr_val'] = constr_val
    return result_dict
