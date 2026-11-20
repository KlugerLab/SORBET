"""Niche analysis, step 0: a cell state for every cell (SORBET.reasoning.niches; the module docstring has the design).

One of:
    --gates CSV --key KEY     marker gates (IMC / CODEX; resources/marker_categories/gates_<dataset>.csv): columns type,
                              parent, rule (see niches.parse_gates); thresholds by Otsu over all cells (label-free)
    --h5ad RUN:PATH ...       annotated types of CosMx (scVI mapping): obs['predicted_cell_type'], obs names
                              '<cell>_<fov>-...', graphs run_<RUN>_fov_<fov>, vertex = cell id; '?' is unassigned
    --model_states K          label-free: k-means (K clusters) of the cells' standardized model inputs (the own block of
                              the 2_2 cell file); states named by their top markers
    --table CSV               published annotations, one row per cell: --cell_column (the graphs' vertex ids) and
                              --type_column; cell ids unique over the table, or --graph_column with --graph_format (the
                              start of the graph id, {} its value). --unassigned: types treated as unassigned (artefacts).
                              CODEX: Schurch et al.'s ClusterName of the raw table (the default columns), the graph of a
                              cell found by its CellID

Outputs (the reasoning directory; NAME: --name, default types, or model for --model_states):
    statistics/cell_states_<NAME>.csv          graph, vertex, state (also usable as 5_2 --cell_types)
    statistics/cell_states_<NAME>_summary.csv  per state: cells, fraction, graphs with the state, median per-graph
                                               fraction, spatial coherence (> 1: the state clusters in space, as cell
                                               types do; ~1: scattered, e.g. gating noise)
    statistics/cell_states_<NAME>_gates.csv    (--gates) per marker: Otsu threshold, positive fraction, Ashman's D of a
                                               two-component mixture (> 2: separated populations; < 2: one population,
                                               the gate cuts noise; niches.gate_quality) and the high component's weight

Usage (from the repository root):
    python3 scripts/4_0_cell_states.py REASONING_DIR GRAPHS_DIR --gates resources/marker_categories/gates_codex.csv --key log_p100_zc4
    python3 scripts/4_0_cell_states.py REASONING_DIR GRAPHS_DIR --h5ad 5612:adata_1.h5ad 5619:adata_2.h5ad
    python3 scripts/4_0_cell_states.py REASONING_DIR GRAPHS_DIR --model_states 12
    python3 scripts/4_0_cell_states.py outputs/CODEX/reasoning/ data/CODEX/graphs/ --table data/CODEX/raw_data/CRC_clusters_neighborhoods_markers.csv
"""
import os, re, csv
from collections import Counter

import numpy as np

import SORBET.reasoning as reasoning
from SORBET.reasoning import niches
from SORBET.data_handling import graph_files # the OmicsGraph files of a directory (by extension; other files ignored)

def from_gates(graphs_dir, gates_csv, key):
    G = {niches.graph_id(f): niches.read_graph_h5(os.path.join(graphs_dir, f), [key]) for f in graph_files(graphs_dir)}
    markers = next(iter(G.values()))[key][0]
    assert all(g[key][0] == markers for g in G.values()), f'{key}: the graphs have different markers'
    with open(gates_csv) as f: gates = niches.parse_gates(list(csv.DictReader(f)), markers)
    labs, thr, sep = niches.gate_cells({g: np.asarray(v[key][1], dtype=np.float64) for g, v in G.items()}, markers, gates)
    rows = [{"marker": markers[i], "threshold": f'{thr[i]:.4g}', "positive_fraction": f'{np.mean(np.concatenate([v[key][1][:, i] for v in G.values()]) > thr[i]):.3f}',
             "ashman_d": f'{sep[i][0]:.2f}', "high_component_weight": f'{sep[i][1]:.3f}'} for i in sorted(thr)]
    return G, {g: (G[g]["vertices"], labs[g]) for g in G}, rows

def from_h5ad(graphs_dir, specs):
    import anndata as ad
    G = {niches.graph_id(f): niches.read_graph_h5(os.path.join(graphs_dir, f)) for f in graph_files(graphs_dir)}
    types = dict() # (graph, cell) -> type
    for spec in specs:
        run, path = spec.split(':', 1)
        obs = ad.read_h5ad(path, backed='r').obs
        assert 'predicted_cell_type' in obs.columns, f"{path}: no obs['predicted_cell_type']"
        for name, t in zip(obs.index, obs['predicted_cell_type'].astype(str)):
            cell, fov = str(name).split('-')[0].split('_')
            if t != '?': types[(f'run_{run}_fov_{int(fov)}', str(int(cell)))] = t
    out = {g: (v["vertices"], np.array([types.get((g, niches.vertex_key(x)), 'unassigned') for x in v["vertices"]], dtype=object)) for g, v in G.items()}
    typed = np.mean(np.concatenate([s != 'unassigned' for _, s in out.values()]))
    assert typed > 0.5, f'only {typed:.0%} of the graph cells have a type: check the h5ad files / run ids'
    return G, out, []

def from_table(graphs_dir, table, cell_column, type_column, graph_column=None, graph_format='{}', unassigned=()):
    import pandas as pd
    G = {niches.graph_id(f): niches.read_graph_h5(os.path.join(graphs_dir, f)) for f in graph_files(graphs_dir)}
    cols = [cell_column, type_column] + ([graph_column] if graph_column else [])
    df = pd.read_csv(table, usecols=cols)
    cells = df[cell_column].map(lambda v: niches.vertex_key(int(v) if isinstance(v, float) and float(v).is_integer() else v))
    tps = df[type_column].astype(str).str.strip()
    skip = set(unassigned)
    if graph_column: # cell ids unique within a graph: the graph from its column
        def graph_of(v):
            hits = [g for g in G if g.startswith(graph_format.format(v))]
            assert len(hits) <= 1, f'{graph_format.format(v)}: several graphs ({hits[:3]})'
            return hits[0] if hits else None
        gmap = {v: graph_of(v) for v in df[graph_column].unique()}
        types = {(gmap[g], c): t for g, c, t in zip(df[graph_column], cells, tps) if gmap[g] is not None and t not in skip}
        lookup = lambda g, c: types.get((g, c), 'unassigned')
    else:
        assert cells.is_unique, f'{table}: {cell_column} is not unique over the table: give --graph_column'
        types = {c: t for c, t in zip(cells, tps) if t not in skip}
        lookup = lambda g, c: types.get(c, 'unassigned')
    out = {g: (v["vertices"], np.array([lookup(g, niches.vertex_key(x)) for x in v["vertices"]], dtype=object)) for g, v in G.items()}
    typed = np.mean(np.concatenate([s != 'unassigned' for _, s in out.values()]))
    print(f'{table}: {len(set(tps))} types ({len(skip & set(tps))} as unassigned: {sorted(skip & set(tps))}); {typed:.1%} of the graph cells typed')
    assert typed > 0.5, f'only {typed:.0%} of the graph cells have a type: check --cell_column / --graph_column'
    return G, out, []

def from_model(reasoning_dir, graphs_dir, k, seed):
    from sklearn.cluster import MiniBatchKMeans
    record = reasoning.load_data_split_record(reasoning_dir)
    C = reasoning.load_embeddings(record.cell_embedding_file)
    own = ~C["graph_mask"].astype(bool)
    X = C["standardized"][:, own].astype(np.float64)
    names = [str(c).rsplit('|', 1)[0] for c in C["columns"][own]]
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=5, batch_size=4096).fit(X)
    lab = km.labels_
    state_names = list()
    for s in range(k):
        top = np.argsort(-km.cluster_centers_[s])[:3]
        state_names.append(f's{s}:' + '+'.join(re.split(r'[_.]', names[j])[-1] for j in top))
    G = {niches.graph_id(f): niches.read_graph_h5(os.path.join(graphs_dir, f)) for f in graph_files(graphs_dir)}
    graphs, verts = C["graphs"].astype(str), C["vertices"]
    out = dict()
    for g, v in G.items():
        rows = {niches.vertex_key(x): i for i, x in zip(np.where(graphs == g)[0], verts[graphs == g])}
        out[g] = (v["vertices"], np.array([state_names[lab[rows[k]]] if k in rows else 'unassigned'
                  for k in map(niches.vertex_key, v["vertices"])], dtype=object))
    return G, out, []

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reasoning_dir", type=str)
    parser.add_argument("graphs_dir", type=str)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--gates", type=str, help="Gate table (type,parent,rule); with --key")
    src.add_argument("--h5ad", nargs='+', help="RUN:PATH of the CosMx typing files")
    src.add_argument("--model_states", type=int, help="k-means clusters of the model inputs")
    src.add_argument("--table", type=str, help="CSV of published cell annotations (see the module docstring)")
    parser.add_argument("--cell_column", type=str, default="CellID", help="--table: the cell id column (the graphs' vertex ids)")
    parser.add_argument("--type_column", type=str, default="ClusterName", help="--table: the cell type column")
    parser.add_argument("--graph_column", type=str, default=None, help="--table: the graph column, if cell ids repeat across graphs")
    parser.add_argument("--graph_format", type=str, default="{}", help="--table: the start of a graph id, {} the graph column's value")
    parser.add_argument("--unassigned", nargs='*', default=["dirt", "undefined", "tattoo"], help="--table: types counted as unassigned "
                        "(default: Schurch et al.'s artefact classes)")
    parser.add_argument("--key", type=str, default=None, help="--gates: the node data key gated (e.g. the normalization key)")
    parser.add_argument("--name", type=str, default=None, help="Output name (default: types, or model for --model_states)")
    parser.add_argument("--seed", type=int, default=0)
    opts = parser.parse_args()
    name = opts.name or ('model' if opts.model_states else 'types')
    # gates / h5ad need no model: the directory may not exist yet (e.g. the types of the ladder's feat_types row, before 2_1)
    record = reasoning.load_data_split_record(opts.reasoning_dir) if opts.model_states else reasoning.create_data_split_record(opts.reasoning_dir)
    if opts.name is None and not opts.model_states and os.path.exists(os.path.join(record.statistics_dir, 'cell_states_types.csv')):
        print('note: replacing statistics/cell_states_types.csv (the niche stages and the feat_types ladder row read it)')

    gate_rows = []
    if opts.gates:
        assert opts.key, '--gates needs --key (the node data key to gate)'
        G, states, gate_rows = from_gates(opts.graphs_dir, opts.gates, opts.key)
    elif opts.h5ad:
        G, states, _ = from_h5ad(opts.graphs_dir, opts.h5ad)
    elif opts.table:
        G, states, _ = from_table(opts.graphs_dir, opts.table, opts.cell_column, opts.type_column, opts.graph_column, opts.graph_format, opts.unassigned)
    else:
        G, states, _ = from_model(opts.reasoning_dir, opts.graphs_dir, opts.model_states, opts.seed)

    niches.write_states(os.path.join(record.statistics_dir, f'cell_states_{name}.csv'), states)
    allstates = sorted(set(np.concatenate([s for _, s in states.values()]).tolist()))
    counts = Counter(np.concatenate([s for _, s in states.values()]).tolist()); total = sum(counts.values())
    with open(os.path.join(record.statistics_dir, f'cell_states_{name}_summary.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(["state", "cells", "fraction", "graphs_with_state", "median_graph_fraction", "coherence"])
        print(f'{"state":28s} {"cells":>8s} {"frac":>6s} {"graphs":>6s} {"med frac":>8s} {"coher":>6s}')
        for s in allstates:
            fr = [np.mean(st == s) for _, st in states.values()]
            coh = [niches.coherence(G[g]["adjacency"], states[g][1] == s) for g in G if np.any(states[g][1] == s)]
            row = [s, counts[s], counts[s] / total, sum(x > 0 for x in fr), float(np.median(fr)), float(np.nanmedian(coh)) if coh else np.nan]
            w.writerow([row[0], row[1], f'{row[2]:.4f}', row[3], f'{row[4]:.4f}', f'{row[5]:.3f}'])
            print(f'{s:28s} {row[1]:8d} {row[2]:6.3f} {row[3]:6d} {row[4]:8.3f} {row[5]:6.2f}')
    if gate_rows:
        with open(os.path.join(record.statistics_dir, f'cell_states_{name}_gates.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=["marker", "threshold", "positive_fraction", "ashman_d", "high_component_weight"]); w.writeheader(); w.writerows(gate_rows)
        print('gates (Ashman D > 2: separated populations; < 2: the gate cuts one population): '
              + ', '.join(f'{r["marker"]} D {r["ashman_d"]}' + ('' if float(r["ashman_d"]) > 2 else ' (!)') for r in gate_rows))
    print(f'{total} cells, {len(allstates)} states -> {os.path.join(record.statistics_dir, f"cell_states_{name}.csv")}')
