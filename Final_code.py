import igraph as ig
import infomap
import time
import numpy as np
import pandas as pd
import os
from collections import Counter
from math import log2
import networkx as nx

DATASETS = {"Polbooks": "polbooks.gml", "WikiTalk": "WikiTalk.txt", "roadNet-CA": "roadNet-CA.txt", "cit-Patents": "cit-Patents.txt", "gplus": "gplus.txt"}

def load_graph(path):
    print(f'Loading {path}...')
    if not os.path.exists(path):
        print(f'ERROR: File not found: {path}')
        return None

    try:
        if path.endswith('.gml'):
            nx_graph = nx.read_gml(path, label='id')
        else:
            nx_graph = nx.read_edgelist(path, comments='#', data=False)
        edges = list(nx_graph.edges())
        
        g = ig.Graph.TupleList(edges, directed=False)

        print(f'Loaded {g.vcount():,} nodes and {g.ecount():,} edges')
        return g

    except Exception as e:
        print(f'Failed to load {path}: {e}')
        return None
 
def run_infomap(g):

    im = infomap.Infomap(silent=True, two_level=True)
    im.add_links(g.get_edgelist())
    im.run()

    membership = [-1] * g.vcount()
    results = im.get_modules()

    for node, mod in results.items(): 
        if node < g.vcount(): membership[node] = mod

    next_id = max(results.values()) + 1 if results else 0
    for i in range(len(membership)):
        if membership[i] == -1:
            membership[i] = next_id
            next_id += 1

    return ig.VertexClustering(g, membership=membership)

def calculate_conductance(g, partition):
    membership = partition.membership
    n_comms = max(membership) + 1

    comm_vol_total = [0] * n_comms
    degrees = g.degree()
    for n, c in enumerate(membership):
        comm_vol_total[c] += degrees[n]

    comm_vol_internal = [0] * n_comms
    for e in g.es:
        s, t = e.tuple
        if membership[s] == membership[t]:
            comm_vol_internal[membership[s]] += 2 

    scores = []
    total_vol = 2 * g.ecount() 
    
    for c in range(n_comms):
        vol = comm_vol_total[c]
        if vol == 0: continue
        cut = vol - comm_vol_internal[c] 
        denom = min(vol, total_vol - vol) 
        scores.append(cut / denom if denom > 0 else 0.0)
            
    return np.mean(scores) if scores else 0 

def get_disconnected_pct(g, partition):
    try:
        subs = partition.subgraphs()
        if not subs: return 0
        disc = sum(1 for s in subs if not s.is_connected()) 
        return (disc / len(subs)) * 100 
    except:
        return float('nan')

def calculate_map_equation(g, partition):

    membership = partition.membership
    if not membership or g.ecount() == 0: return 0
    
    n_comms = max(membership) + 1
    total_weight = 2 * g.ecount()
    
    degrees = g.degree()
    node_p_log_p_sum = 0
    comm_p_log_p_sum = [0.0] * n_comms
    comm_flow_sum = [0.0] * n_comms 
    
    for i, d in enumerate(degrees):
        p = d / total_weight
        comm_flow_sum[membership[i]] += p
        if p > 0:
            val = p * log2(p)
            comm_p_log_p_sum[membership[i]] += val

    comm_exit_prob = [0.0] * n_comms
    weight = 1.0 / total_weight
    
    for e in g.es:
        s, t = e.tuple
        c_s, c_t = membership[s], membership[t]
        if c_s != c_t:
            comm_exit_prob[c_s] += weight
            comm_exit_prob[c_t] += weight
    
    total_exit_prob = sum(comm_exit_prob)
    if total_exit_prob == 0: return 0 
    
    h_Q = 0
    for q_i in comm_exit_prob:
        if q_i > 0:
            h_Q -= (q_i / total_exit_prob) * log2(q_i / total_exit_prob)
    L_index = total_exit_prob * h_Q
    
    L_module = 0
    for i in range(n_comms):
        q_i = comm_exit_prob[i]
        p_circle = q_i + comm_flow_sum[i]
        
        if p_circle > 0:
            
            term_q = q_i * log2(q_i) if q_i > 0 else 0
            term_nodes = comm_p_log_p_sum[i]
            
            entropy_sum = term_q + term_nodes
            h_P_i = - (entropy_sum - p_circle * log2(p_circle)) / p_circle
            
            L_module += p_circle * h_P_i

    return L_index + L_module

def calculate_density(g, partition):
    membership = partition.membership
    count_nodes = Counter(membership)
    
    if not count_nodes: return 0
    n_comms = max(membership) + 1
    
    internal_edges = [0] * n_comms
    for e in g.es:
        s, t = e.tuple
        if membership[s] == membership[t]:
            internal_edges[membership[s]] += 1 
    
    densities = []
    for c, n in count_nodes.items():
        if n <= 1: 
            densities.append(0)
            continue
        max_edges = n * (n - 1) / 2  
        dens = internal_edges[c] / max_edges
        densities.append(dens)

    return np.mean(densities)

def main():
    final_results = []

    for name, path in DATASETS.items():
        print(f"\n=== Processing {name} ===")
        g = load_graph(path)
        if g is None: continue

        algorithms = [("Louvain", lambda: g.community_multilevel()),
                      ("Leiden",  lambda: g.community_leiden(objective_function="modularity")),
                      ("Infomap", lambda: run_infomap(g))]
        
        for alg_name, alg_func in algorithms:
            print(f"  Running {alg_name}...")
            t0 = time.time()

            partition = alg_func()
            runtime = time.time() - t0

            print(f"    Calculating metrics for {alg_name}...")
            mod = g.modularity([int(x) for x in partition.membership])
            cond = calculate_conductance(g, partition)
            dens = calculate_density(g, partition)
            l_score = calculate_map_equation(g, partition)
            disc = get_disconnected_pct(g, partition)

            # Store results
            final_results.append({"Dataset": name,
                                  "Algorithm": alg_name,
                                  "Modularity": round(mod, 4),
                                  "Map Eq L": round(l_score, 4),
                                  "Conductance": round(cond, 4),
                                  "Density": round(dens, 4),
                                  "Disconnected (%)": round(disc, 2),
                                  "Time (s)": round(runtime, 4)})
                                  
    print("\n\n=== FINAL RESULTS TABLE ===")
    if final_results:
        print(pd.DataFrame(final_results).to_markdown(index=False))
    else:
        print("No results generated (check file paths)")

if __name__ == "__main__":
    main()