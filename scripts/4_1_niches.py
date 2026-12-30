"""Niche analysis, step 1: niche types from the composition of each cell's surroundings (SORBET.reasoning.niches).

Per cell, the fraction of each state (4_0, statistics/cell_states_<NAME>.csv; unassigned cells are not counted) among
the cells in each exact ring of 1..--hops hops; k-means of these compositions over all cells gives --k niche types.
Every cell gets a niche type (its own state does not enter: 4_2 conditions on it). Stability: adjusted Rand index
between seeds for each k in --stability_ks. Expected counts: per graph, the niche counts under --n_perm permutations of
the states among its cells (composition kept, arrangement removed), for observed / expected ratios in 4_2.

Outputs (the reasoning directory):
    embeddings/niches_<NAME>.npz         per cell: graphs, vertices, states, niche, composition (float32), ring sizes;
                                         features ("<state>|hop<k>"), centroids, state names, graph ids, labels,
                                         expected counts (graphs x niches), options
    statistics/niche_types_<NAME>.csv    per niche type: cells, fraction, graphs, top features of the centroid, the
                                         most frequent center states
    statistics/niche_stability_<NAME>.csv
    plots/niche_types_<NAME>             centroid heatmap and center-state composition per niche type

Usage (from the repository root):
    python3 scripts/4_1_niches.py REASONING_DIR GRAPHS_DIR --k K [--states types] [--hops 3] [--n_perm 20]
    python3 scripts/4_1_niches.py REASONING_DIR --plots_only     # redraw the figure from the saved niches (no clustering)
"""
import os, csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import SORBET.reasoning as reasoning
from SORBET.reasoning import niches
from SORBET.data_handling import graph_files
from _style import SEQ_CMAP, category_colors, frame, block_name, state_name, savefig

def plot_niche_types(centroids, features, names, states, niche, fpath):
    """Centroid heatmap (state fraction per ring) and the center-state composition of each niche type
    centroids: niche types x features ("<state>|hop<k>"); names: the states; states, niche: per cell
    """
    k, nF = centroids.shape
    allst = list(names) + (["unassigned"] if np.any(states == "unassigned") else [])
    fig, axes = plt.subplots(1, 2, figsize=(0.2 * nF + 4.0, 0.4 * k + 2.2), gridspec_kw={"width_ratios": [0.2 * nF, 3], "wspace": 1.0 / ((0.2 * nF + 3) / 2)})
    im = axes[0].imshow(centroids, aspect='auto', cmap=SEQ_CMAP, vmin=0)
    nh = nF // max(len(names), 1)
    for h in range(1, nh): axes[0].axvline(h * len(names) - 0.5, color='w', lw=1.5)
    axes[0].set_xticks(range(nF)); axes[0].set_xticklabels([f'{state_name(f.split("|")[0])} ({block_name(f.split("|")[1]).lower()})' for f in features], rotation=90, fontsize=6)
    axes[0].set_yticks(range(k)); axes[0].set_yticklabels([f'N{j}' for j in range(k)], fontsize=7)
    axes[0].set_title('Niche centroids (cell-type fraction per ring)', fontsize=9)
    cb = fig.colorbar(im, ax=axes[0], fraction=0.025, pad=0.01); cb.set_label('Cell-type fraction', fontsize=7); cb.ax.tick_params(labelsize=6)
    P = np.array([[np.mean(states[niche == j] == s) if np.any(niche == j) else 0 for s in allst] for j in range(k)])
    col = category_colors(allst); left = np.zeros(k)
    for j, s in enumerate(allst):
        axes[1].barh(range(k), P[:, j], left=left, color=col[s], label=state_name(s), height=0.8, edgecolor='w', linewidth=0.3); left += P[:, j]
    frame(axes[1]); axes[1].grid(axis='y', visible=False)
    axes[1].set_ylim(k - 0.5, -0.5); axes[1].set_xlim(0, 1); axes[1].set_yticks(range(k)); axes[1].set_yticklabels([f'N{j}' for j in range(k)], fontsize=7)
    axes[1].tick_params(axis='x', labelsize=7); axes[1].set_xlabel('Fraction of the niche type\'s cells', fontsize=7)
    axes[1].set_title('Center cell types', fontsize=9)
    rows = max(int((0.4 * k + 2.2) / 0.17), 1)
    axes[1].legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.02, 1), frameon=False, ncol=int(np.ceil(len(allst) / rows)),
                   handlelength=1, handleheight=0.8, borderaxespad=0)
    savefig(fig, fpath)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reasoning_dir", type=str)
    parser.add_argument("graphs_dir", type=str, nargs='?', default=None, help="Not needed with --plots_only")
    parser.add_argument("--plots_only", action="store_true", help="Only redraw plots/niche_types_<NAME> from the saved niches_<NAME>.npz (no clustering)")
    parser.add_argument("--states", type=str, default="types", help="The 4_0 output name (cell_states_<NAME>.csv)")
    parser.add_argument("--tag", type=str, default="", help="Suffix of the niche outputs and inputs (niches_<states><tag>.npz etc.; "
                        "e.g. _seed1 for another k-means seed, 4_1 --seed 1; default: none, the main result)")
    parser.add_argument("--hops", type=int, default=3)
    parser.add_argument("--k", type=int, default=None, help="Niche types (required unless --plots_only; no default, so that a "
                        "cohort is never clustered at a value nobody chose; the cohorts use CosMx 6, IMC 6, CODEX 8)")
    parser.add_argument("--stability_ks", type=int, nargs='*', default=[6, 8, 10, 12, 14])
    parser.add_argument("--stability_seeds", type=int, default=5)
    parser.add_argument("--n_perm", type=int, default=20, help="Within-graph state permutations for the expected counts (0: none)")
    parser.add_argument("--seed", type=int, default=0)
    opts = parser.parse_args()
    opts.name = opts.states + opts.tag # the niche files: niches_<name>.npz, niche_*_<name>.csv
    if opts.plots_only:
        Z = np.load(os.path.join(opts.reasoning_dir, 'embeddings', f'niches_{opts.name}.npz'), allow_pickle=False)
        plot_niche_types(Z["centroids"], [str(f) for f in Z["features"]], [str(s) for s in Z["state_names"]], Z["states"].astype(str), Z["niche"],
                         os.path.join(opts.reasoning_dir, 'plots', f'niche_types_{opts.name}'))
        raise SystemExit(0)
    assert opts.graphs_dir, 'GRAPHS_DIR is needed unless --plots_only'
    if opts.k is None: parser.error('--k (the number of niche types) is required unless --plots_only (the cohorts use CosMx 6, IMC 6, CODEX 8)')
    record = reasoning.load_data_split_record(opts.reasoning_dir)
    S = niches.load_states(os.path.join(record.statistics_dir, f'cell_states_{opts.states}.csv'))
    names = sorted({s for g in S.values() for s in g.values()} - {"unassigned"})
    nS = len(names)

    files = graph_files(opts.graphs_dir)
    per = dict()
    for f in files:
        gid = niches.graph_id(f)
        if gid not in S: print(f'{gid}: no states; skipped'); continue
        G = niches.read_graph_h5(os.path.join(opts.graphs_dir, f))
        codes = niches.state_codes(G["vertices"], S[gid], names)
        rings = niches.ring_matrices(G["adjacency"], opts.hops)
        F, sizes = niches.niche_composition(rings, codes, nS)
        per[gid] = dict(vertices=G["vertices"], codes=codes, rings=rings, F=F, sizes=sizes, label=G["label"])
    gids = sorted(per)
    F = np.vstack([per[g]["F"] for g in gids])
    print(f'{len(gids)} graphs, {len(F)} cells, {nS} states, {opts.hops} rings -> {F.shape[1]} composition features')

    stab = niches.niche_stability(F, opts.stability_ks, range(opts.stability_seeds)) if opts.stability_ks else []
    for r in stab: print(f'k {r["k"]:3d}: ARI between seeds mean {r["ari_mean"]:.3f}, min {r["ari_min"]:.3f}')
    model = niches.fit_niche_types(F, opts.k, opts.seed)
    for g in gids: per[g]["niche"] = model.predict(per[g]["F"])

    rng = np.random.default_rng(opts.seed)
    expected = np.array([niches.expected_niche_counts(per[g]["rings"], per[g]["codes"], nS, model, opts.k, opts.n_perm, rng)
                         if opts.n_perm > 0 else np.full(opts.k, np.nan) for g in gids])
    features = [f'{s}|hop{h + 1}' for h in range(opts.hops) for s in names]
    state_of = lambda g: np.array([names[c] if c >= 0 else "unassigned" for c in per[g]["codes"]], dtype=object)
    np.savez(os.path.join(record.embeddings_dir, f'niches_{opts.name}.npz'),
             graphs=np.concatenate([np.full(len(per[g]["codes"]), g) for g in gids]),
             vertices=np.concatenate([np.array([niches.vertex_key(v) for v in per[g]["vertices"]]) for g in gids]),
             states=np.concatenate([state_of(g) for g in gids]).astype(str), niche=np.concatenate([per[g]["niche"] for g in gids]),
             composition=F.astype(np.float32), ring_sizes=np.vstack([per[g]["sizes"] for g in gids]).astype(np.float32),
             features=np.array(features), centroids=model.cluster_centers_, state_names=np.array(names), graph_ids=np.array(gids),
             labels=np.array([per[g]["label"] for g in gids]), expected=expected, hops=opts.hops, k=opts.k, n_perm=opts.n_perm, seed=opts.seed)

    niche = np.concatenate([per[g]["niche"] for g in gids]); states = np.concatenate([state_of(g) for g in gids])
    gcol = np.concatenate([np.full(len(per[g]["codes"]), g) for g in gids])
    with open(os.path.join(record.statistics_dir, f'niche_types_{opts.name}.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(["niche", "cells", "fraction", "graphs", "top_features", "top_center_states"])
        for k in range(opts.k):
            m = niche == k
            top = np.argsort(-model.cluster_centers_[k])[:5]
            cs = sorted(((np.mean(states[m] == s), s) for s in set(states[m])), reverse=True)[:3] if m.any() else []
            w.writerow([k, int(m.sum()), f'{m.mean():.4f}', len(set(gcol[m])), '; '.join(f'{features[j]} {model.cluster_centers_[k, j]:.2f}' for j in top),
                        '; '.join(f'{s} {p:.2f}' for p, s in cs)])
    with open(os.path.join(record.statistics_dir, f'niche_stability_{opts.name}.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=["k", "ari_mean", "ari_min"]); w.writeheader(); w.writerows(stab)

    plot_niche_types(model.cluster_centers_, features, names, states, niche, os.path.join(record.plots_dir, f'niche_types_{opts.name}'))
    print(f'niche types -> {os.path.join(record.embeddings_dir, f"niches_{opts.name}.npz")}')
