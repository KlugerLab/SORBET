"""Fits all generic baselines (SORBET/baselines) on one dataset and one normalization key, over the saved repeat_* data
splits. Each fold trains on train + val and predicts test; predictions are written in the perf format of the model runs
(<learning_dirpath>/repeat_*/perf/<run>/split_<fold>.json), so they compare directly with the model runs. The key is the
features' key of the SORBET fit (presets.sh BKEY; IMC asinh_c5_rq995).

Baselines:
    prior                 training label rate (reference)
    pseudobulk_mean       the mean of each marker over all cells, logistic regression
    pseudobulk_counts     (--counts) the summed raw counts of each gene (node data --count_key, control probes left out)
                          as log2 CPM, logistic regression
    subgraph_mean         --n_hops-hop neighborhoods around --n_subgraphs_per_graph uniformly drawn cells, the mean of each
                          marker per neighborhood, logistic regression on neighborhoods (each labeled with its graph's
                          label); graph prediction the mean neighborhood probability over --test_draws draws
    subgraph_mean_shuffled  subgraph_mean on cells permuted within each graph
    cell_mil              logistic regression on cells, mean cell probability
    attention_mil         gated-attention MIL over cells (no C; regularized by --weight_decay)
    composition           fractions of --n_clusters k-means clusters (fitted on the training graphs' cells), logistic regression
    cellular_neighborhoods  --n_cell_clusters k-means clusters of cells; each cell's --window_hops-hop window as cluster
                          fractions, clustered into --n_neighborhoods neighborhoods; neighborhood fractions, logistic regression
Runs are named <prefix>_<baseline>_<normalization_key>_C<C> (one per --C), or without the C suffix for prior and
attention_mil. Each invocation updates <prefix>_summary_<normalization_key>.json in the learning directory (its runs
replaced, the others kept).

Example:
    python3 scripts/1_2_fit_generic_baselines.py data/IMC/graphs/ outputs/IMC/learning/ asinh_c5_rq995 --repeats 0 2 5
    python3 scripts/1_2_fit_generic_baselines.py data/CosMx/graphs/ outputs/CosMx/learning/ pearson_c5 \\
        --baselines pseudobulk_mean subgraph_mean subgraph_mean_shuffled --counts --C 0.1
"""
import os
import json
from collections import defaultdict

import numpy as np

import SORBET.baselines as baselines

_baseline_names = ["prior", "pseudobulk_mean", "pseudobulk_counts", "subgraph_mean", "subgraph_mean_shuffled", "cell_mil",
        "attention_mil", "composition", "cellular_neighborhoods"]

def make_baselines(name: str, normalization_key: str, Cs: list, opts) -> dict:
    """Run suffix -> unfitted baseline (one per C for baselines with an L2 penalty)
    """
    key = normalization_key
    subgraph = lambda C: baselines.SubgraphLinear(key, n_hops=opts.n_hops, n_subgraphs=opts.n_subgraphs_per_graph,
            pooling=("mean",), train_draws=opts.train_draws, test_draws=opts.test_draws, C=C, random_state=opts.seed)
    per_C = {
            "pseudobulk_mean": lambda C: baselines.Pseudobulk(key, pooling=("mean",), C=C),
            "pseudobulk_counts": lambda C: baselines.CountPseudobulk(opts.count_key, C=C),
            "subgraph_mean": subgraph,
            "subgraph_mean_shuffled": lambda C: baselines.ShuffledCells(subgraph(C), shuffle_seed=opts.seed),
            "cell_mil": lambda C: baselines.CellMIL(key, C=C, random_state=opts.seed),
            "composition": lambda C: baselines.ClusterComposition(key, n_clusters=opts.n_clusters, C=C, random_state=opts.seed),
            "cellular_neighborhoods": lambda C: baselines.CellularNeighborhoods(key, n_cell_clusters=opts.n_cell_clusters,
                n_neighborhoods=opts.n_neighborhoods, window_hops=opts.window_hops, C=C, random_state=opts.seed)
            }
    if name in per_C:
        return {f'_C{C:g}': per_C[name](C) for C in Cs}
    if name == "prior":
        return {"": baselines.Prior(key)}
    if name == "attention_mil":
        return {"": baselines.AttentionMIL(key, n_epochs=opts.mil_epochs, weight_decay=opts.weight_decay, device=opts.device,
            random_state=opts.seed)}
    raise ValueError(name)

def audit_count_panels(directory, key):
    """Read just the retained HDF5 marker names, before any fit or cache access."""
    import h5py
    from SORBET.data_handling import graph_files
    files = graph_files(directory)
    reference = None
    reordered = []
    for name in files:
        with h5py.File(os.path.join(directory, name), 'r') as graph:
            path = f'node_data/{key}/markers'
            if path not in graph:
                raise ValueError(f'{name}: missing raw marker panel {key}')
            panel = tuple(baselines.CountPseudobulk.retained_panel(graph[path].asstr()[:]).values())
        if reference is None:
            reference = panel
        elif set(panel) != set(reference):
            raise ValueError(f'{name}: retained raw marker set differs from {files[0]} in {key}')
        elif panel != reference:
            reordered.append(name)
    print(f'{len(files)} raw panels checked, {len(reference)} retained markers; '
          f'graphs in a different order from {files[0]}: {len(reordered)} {reordered}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("graphs_dirpath", type=str, help="Directory of the dataset's OmicsGraph files")
    parser.add_argument("learning_dirpath", type=str, help="Directory containing repeat_* split records")
    parser.add_argument("normalization_key", type=str, help="Node data key of the OmicsGraphs used as cell features")
    parser.add_argument("--baselines", type=str, nargs='+', default=[b for b in _baseline_names if b != "pseudobulk_counts"],
            choices=_baseline_names, help="Default: all but pseudobulk_counts (added by --counts)")
    parser.add_argument("--counts", action="store_true", help="Also pseudobulk_counts (transcriptomic panels: CosMx)")
    parser.add_argument("--count_key", type=str, default="non_normalized", help="pseudobulk_counts: the node data of the raw counts")
    parser.add_argument("--check_count_panel", action="store_true", help="Audit retained raw marker names and order across graphs, then exit before fitting")
    parser.add_argument("--prefix", type=str, default="bl", help="Prefix of the run names")
    parser.add_argument("--C", type=float, nargs='+', default=[0.01, 0.1, 1.0])
    parser.add_argument("--repeats", type=int, nargs='+', default=None)
    parser.add_argument("--exclude_graphs", type=str, nargs='+', default=list(), help="Graph ids dropped from all sets")
    parser.add_argument("--seed", type=int, default=0, help="Seed of anchors, shuffles, subsampling and k-means")
    parser.add_argument("--n_hops", type=int, default=3, help="subgraph: neighborhood radius")
    parser.add_argument("--n_subgraphs_per_graph", type=int, default=50)
    parser.add_argument("--train_draws", type=int, default=1, help="subgraph: anchor draws pooled for training")
    parser.add_argument("--test_draws", type=int, default=20, help="subgraph: anchor draws averaged per test graph")
    parser.add_argument("--n_clusters", type=int, default=10, help="composition: k-means clusters")
    parser.add_argument("--n_cell_clusters", type=int, default=10, help="cellular_neighborhoods: cell clusters")
    parser.add_argument("--n_neighborhoods", type=int, default=10, help="cellular_neighborhoods: neighborhoods")
    parser.add_argument("--window_hops", type=int, default=1, help="cellular_neighborhoods: window radius")
    parser.add_argument("--mil_epochs", type=int, default=100, help="attention_mil: epochs")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="attention_mil: L2 penalty")
    parser.add_argument("--device", type=str, default="cpu", help="attention_mil: torch device")
    opts = parser.parse_args()
    if opts.counts and "pseudobulk_counts" not in opts.baselines: opts.baselines.append("pseudobulk_counts")

    if opts.check_count_panel or "pseudobulk_counts" in opts.baselines:
        audit_count_panels(opts.graphs_dirpath, opts.count_key)
        if opts.check_count_panel:
            raise SystemExit(0)
    graphs = baselines.load_graphs(opts.graphs_dirpath)
    _first = next(iter(graphs.values()))
    assert opts.normalization_key in _first.get_node_data_types(), \
            f'{opts.normalization_key} not in the graphs; keys: {_first.get_node_data_types()}'
    _panel = list(_first.get_node_data(opts.normalization_key)[0])
    for gid, g in graphs.items(): # the baselines read the matrices without marker names: one ordered panel for every graph
        assert opts.normalization_key in g.get_node_data_types(), f'{gid}: no {opts.normalization_key}'
        assert list(g.get_node_data(opts.normalization_key)[0]) == _panel, f'{gid}: other markers / marker order than the first graph in {opts.normalization_key}'
    print(f'{len(graphs)} graphs from {opts.graphs_dirpath}, features {opts.normalization_key} '
            f'({len(_first.get_node_data(opts.normalization_key)[0])} markers)')

    summary = dict()
    for name in opts.baselines:
        for suffix, baseline in make_baselines(name, opts.normalization_key, opts.C, opts).items():
            run = f'{opts.prefix}_{name}_{opts.normalization_key}{suffix}'
            aurocs = baselines.run_splits(baseline, graphs, opts.learning_dirpath, run, opts.repeats, opts.exclude_graphs)
            per_repeat = [np.nanmean(v) for v in aurocs.values()] # nan: a test fold with one label
            se = np.std(per_repeat, ddof=1) / np.sqrt(len(per_repeat)) if len(per_repeat) > 1 else np.nan
            summary[run] = (float(np.mean(per_repeat)), float(se))

    print(f'\n== Mean split AUROC ({opts.normalization_key}; SE over repeats) ==')
    for run, (mean, se) in summary.items():
        print(f'{run:60s} {mean:.3f} ± {se:.3f}')
    summary_fpath = os.path.join(opts.learning_dirpath, f'{opts.prefix}_summary_{opts.normalization_key}.json')
    previous = dict()
    if os.path.exists(summary_fpath): # a partial refit keeps the other baselines' entries
        with open(summary_fpath) as ifile: previous = json.load(ifile)
    with open(summary_fpath, 'w') as ofile:
        json.dump({**previous, **summary}, ofile, indent=1)
    print(f'Summary written to {summary_fpath}')
