"""IDWS of each cell (its row of the 2_2 cell file: by default its 2-hop niche pooled as a patch, in the patch space) against the model's patches
(SORBET.reasoning.cell_niche_significance: the score and its label-permutation null), plotted on the cell UMAP of 2_3.

The distances (--space): by default on 2_3's PCs (map): one PCA basis, fitted on the patches of one draw, its
components chosen by parallel analysis (those above a column-permuted null), the cells and all patches projected onto
it. As the original SORBET method (Euclidean distance on the leading PCs, one basis), with the components chosen against a
null instead of an explained-variance cut-off; the components below the null are column-specific noise, which adds
about the same to every distance and flattens the contrast IDWS reads (CosMx: half of the variance). Cells and
patches share the one basis, so their coordinates are comparable.
--space full: the whole representation; --space pcs --n_pcs k: k PCs fitted on the cells.

Anchors: the patches of the other samples (default): the score asks which other patients' tissue a cell's niche
resembles. Each anchor sample counts by the mean of its patches' weights d^-p (score = sum_g W_g u_g / sum_g W_g), in
the scores, the shares and the null alike, so a sample's weight does not grow with its number of patches. Its null
holds the cell's own label fixed and permutes the other samples' labels (excluding a sample of the
cell's own label shifts the remaining anchors' label mix against it; the null centres that out). --include_own_graph:
every patch; a cell's 2-hop niche overlaps the patches containing it, so its own sample then decides the ranking at
every p (the other samples' contributions are nearly equal across cells, so even a small own-sample weight orders them).

Inference (sample_analysis): every cell's score is a weighted vote over the same 29-47 sample labels, so the cells are
not independent tests and the per-cell q-values are descriptive. The tests are across samples: per sample, the excess
(its cells' mean score minus what its label predicts); per p, the AUROC of the excess against the sample labels with a
label-permutation p (the scores recomputed under each permutation), over all cells, per cell type (4_0) and per niche
type (4_1). Per group, two tests: absolute (does the group's excess separate the labels? In CosMx every type does: the
signal is tissue-wide) and relative, the group's cells against the same sample's other cells ((M_group - M_rest) . u:
the label expectation cancels; AUROC > 0.5 when the group's niches resemble same-label tissue more than the rest of
its own sample does): which niches are the most representative of the label, not only whether they are.

Inputs (2_2 / 2_3 outputs in the reasoning directory): the cell and patch files, and the cell-niche UMAP coordinates
(UMAP_<umap_k>, as computed by 2_3; umap_k must be one of 2_3's values).

Outputs (each name with --tag appended, e.g. idws_cell_types_standardized.csv):
    embeddings/<idw_scores_filename> (default idw_scores.npz), in the cell file's row order:
        p_<p:g>                     the score per p (read by 3_2)
        z_p_<p:g>, null_mean_p_<p:g>, null_sd_p_<p:g>, p_high_p_<p:g>, p_low_p_<p:g>    with the null (label anchors)
        q_high_p_<p:g>, q_low_p_<p:g>   Benjamini-Hochberg q of p_high / p_low; the family: all cells, per p and direction
                                    (the permutation p is at least 1 / (1 + --n_permutations), which bounds how many
                                    cells can reach a small q)
        share_p_<p:g>               (n x G) each cell's share of the weight on each anchor graph, W_g / sum W (anchor_graphs order)
        graphs, vertices            the cell file's graph / vertex of each row (3_2 checks the alignment)
        anchor_graphs, anchor_values, p, n_pcs, explained_variance_ratio, embedding, anchors, n_permutations, seed
    statistics/idws_samples.csv          per p and sample: label, cells, mean score, mean z, fractions with z > 2 / < -2,
                                         the excess
    statistics/idws_sample_level.csv     per p: the AUROC of the samples' excess against their labels, permutation p
    statistics/idws_cell_types.csv       per p and cell type (--states; samples with >= --min_cells such cells): mean
                                         excess per label, AUROC, Cliff's delta, permutation p, BH q over the types;
                                         rel_*: the same for the within-sample contrast (BH separately)
    statistics/idws_niche_types.csv      the same per 4_1 niche type (--niches; after 4_1: 3_1 --from_scores)
    plots/idws_z_umap_sweep, idws_z_umap_<p> (z, range [-3, 3]), idws_umap_sweep (raw scores, centred on the anchor
        graphs' base rate): blue - grey - red, high = near label-1 tissue, the label names at the colorbar's ends
    plots/idws_sample_auroc         the AUROC over p with its permutation p
    plots/idws_relative_types / idws_relative_niches    the within-sample contrast (Cliff's delta, label 1 vs 0; label colours)
                                                        per group and p
    plots/idws_distance_diagnostic  distance to the nearest patch of another sample, cells vs. patches

Usage (from the repository root):
    python3 scripts/3_1_plot_idws_embeddings.py REASONING_DIR UMAP_K [-p 1 2 4] [--space map] [--include_own_graph] [--n_permutations 1000]
        [--groups graph_groups.csv] [--use_predictions] [--embedding embeddings|standardized] [--label_names NDB DCB]
    python3 scripts/3_1_plot_idws_embeddings.py REASONING_DIR UMAP_K --from_scores     # sample tests only (after 4_1)
"""
import os
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

import SORBET.reasoning as reasoning
from SORBET.reasoning.cell_niche_significance import idws_space, euclidean_distances
from SORBET.reasoning.enrichment import bh
from _style import COLOR, POS, NEG, LABEL_CMAP, SIGNED_CMAP, frame, refline, add_label_args, label_names, fmt_p, natural_key, savefig, state_name

TAG = "" # --tag: appended to every output's name

def _save(fig, output_dir, name):
    if output_dir is not None: savefig(fig, os.path.join(output_dir, name + TAG))
    else: plt.close(fig)

def label_colorbar(fig, mappable, ax, label: str, names: dict, **kw):
    """A colorbar labelled, with the label names at its ends (label 1 at the top, red; label 0 at the bottom, blue)
    """
    cb = fig.colorbar(mappable, ax=ax, label=label, **kw)
    cb.ax.text(0.5, 1.02, names[1], transform=cb.ax.transAxes, ha='center', va='bottom', fontsize=7, color=COLOR[1])
    cb.ax.text(0.5, -0.02, names[0], transform=cb.ax.transAxes, ha='center', va='top', fontsize=7, color=COLOR[0])
    return cb

def score_limits(anchor_values) -> tuple:
    """Colour limits of the raw score: symmetric around the anchor graphs' base rate b (mean of 2v - 1; the score at
    p -> 0), half-width 1 - |b| (within [-1, 1])
    """
    b = float(np.mean(2 * np.asarray(anchor_values, dtype=float) - 1))
    return b - (1 - abs(b)), b + (1 - abs(b))

def _umap_axis(ax):
    frame(ax); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")

def plot_umap_embeddings(umap_coords: np.ndarray, values: dict, names: dict, output_dir: str = None, vlim: tuple = (-1, 1),
        cbar_label: str = 'CPS', umap_parameter_sweep: str = 'idws_umap_sweep', umap_individual_plot: str = 'idws_umap_{0}'):
    """The cell UMAP coloured by a per-cell value for each p ({p: values}; LABEL_CMAP over vlim, high = near label-1
    tissue): a sweep over p (one shared colorbar) and (umap_individual_plot not None) one plot per p
    """
    ps = sorted(values.keys())
    s = float(np.clip(20000 / max(len(umap_coords), 1), 0.2, 3))
    fig, axes = plt.subplots(1, len(ps), figsize=(3.2 * len(ps) + 0.8, 3.4), squeeze=False)
    for i, p in enumerate(ps):
        ax = axes[0, i]
        sc = ax.scatter(umap_coords[:, 0], umap_coords[:, 1], c=values[p], cmap=LABEL_CMAP, s=s, vmin=vlim[0], vmax=vlim[1], linewidths=0, rasterized=True)
        ax.set_title(f'α = {p:g}', fontsize=9); _umap_axis(ax)
    label_colorbar(fig, sc, axes, cbar_label, names, shrink=0.8, pad=0.02)
    _save(fig, output_dir, umap_parameter_sweep)

    if umap_individual_plot is None: return
    for p in ps:
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        sc = ax.scatter(umap_coords[:, 0], umap_coords[:, 1], c=values[p], cmap=LABEL_CMAP, s=s, vmin=vlim[0], vmax=vlim[1], linewidths=0, rasterized=True)
        ax.set_title(f'α = {p:g}', fontsize=9); _umap_axis(ax)
        label_colorbar(fig, sc, ax, cbar_label, names, shrink=0.8)
        _save(fig, output_dir, umap_individual_plot.format(f'{p:g}'))

def plot_distance_diagnostic(cell_coords: np.ndarray, patch_coords: np.ndarray, patch_graphs: np.ndarray, cell_graphs: np.ndarray,
        n_samples: int = 5000, seed: int = 0, output_dir: str = None, name: str = 'idws_distance_diagnostic'):
    """Distance to the nearest patch of another graph (as the IDWS anchors), for (sampled) cells and for (sampled)
    patches. A cell is a one-cell patch, while patches pool many cells, and max / quantile statistics grow with set
    size: cells systematically farther from all patches than patches are from each other show that size offset in the
    space. Returns the two medians
    """
    rng = np.random.default_rng(seed)
    ci = rng.choice(len(cell_coords), min(n_samples, len(cell_coords)), replace=False)
    pi = rng.choice(len(patch_coords), min(n_samples, len(patch_coords)), replace=False)
    def nearest(X, g): # rows of X (graphs g) -> nearest patch of another graph
        D = euclidean_distances(X, patch_coords)
        D[g[:, None] == patch_graphs[None, :]] = np.inf
        return D.min(1)
    dc = np.concatenate([nearest(cell_coords[ci[a:a + 500]], cell_graphs[ci[a:a + 500]]) for a in range(0, len(ci), 500)])
    dp = np.concatenate([nearest(patch_coords[pi[a:a + 500]], patch_graphs[pi[a:a + 500]]) for a in range(0, len(pi), 500)])
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    bins = np.linspace(0, np.quantile(np.concatenate([dc, dp]), 0.99), 60)
    ax.hist(dc, bins=bins, alpha=0.6, density=True, color=POS, label=f'Cell → nearest patch of another sample (median {np.median(dc):.3g})')
    ax.hist(dp, bins=bins, alpha=0.6, density=True, color=NEG, label=f'Patch → nearest patch of another sample (median {np.median(dp):.3g})')
    ax.set(xlabel='Distance (CPS space)', ylabel='Density'); frame(ax)
    ax.legend(fontsize=7, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=1)
    _save(fig, output_dir, name)
    return float(np.median(dc)), float(np.median(dp))

def group_tests(o, cg, ag, u, excl, groups, kind, p, opts):
    """Per group of cells (cell types, niche types) at one p: the absolute test (the group's excess against the
    sample labels, sample_level_test) and the relative one (the group's cells against the same sample's other cells,
    reference = their mean shares); samples with >= --min_cells cells of the group (and, for the relative test, of the
    rest); BH over the groups per test. Rows for the CSV
    """
    from SORBET.reasoning.cell_niche_significance import sample_shares, sample_level_test
    part = []
    for t in [t for t in sorted(set(groups)) if t != 'unassigned']:
        Mt, _, hast = sample_shares(o["share"], cg, ag, mask=groups == t, min_cells=opts.min_cells)
        if min(int(((u > 0) & hast).sum()), int(((u < 0) & hast).sum())) < 3: continue
        rt = sample_level_test(Mt, hast, u, excl, opts.n_sample_permutations, opts.seed)
        e1, e0 = rt["excess"][hast & (u > 0)], rt["excess"][hast & (u < 0)]
        row = {"p": p, kind: t, "samples_1": rt["n_1"], "samples_0": rt["n_0"], "mean_excess_1": e1.mean(), "mean_excess_0": e0.mean(),
               "auroc": rt["auroc"], "cliffs_delta": 2 * rt["auroc"] - 1, "permutation_p": rt["p"]}
        Mr, _, hasr = sample_shares(o["share"], cg, ag, mask=(groups != t) & (groups != 'unassigned'), min_cells=opts.min_cells)
        both = hast & hasr
        if min(int(((u > 0) & both).sum()), int(((u < 0) & both).sum())) >= 3:
            rr = sample_level_test(Mt, both, u, excl, opts.n_sample_permutations, opts.seed, reference=Mr)
            r1, r0 = rr["excess"][both & (u > 0)], rr["excess"][both & (u < 0)]
            row.update({"rel_samples": int(both.sum()), "rel_mean_1": r1.mean(), "rel_mean_0": r0.mean(), "rel_auroc": rr["auroc"],
                        "rel_cliffs_delta": 2 * rr["auroc"] - 1, "rel_permutation_p": rr["p"]})
        else:
            row.update({"rel_samples": int(both.sum()), "rel_mean_1": np.nan, "rel_mean_0": np.nan, "rel_auroc": np.nan,
                        "rel_cliffs_delta": np.nan, "rel_permutation_p": np.nan})
        part.append(row)
    for key, qkey in (("permutation_p", "q"), ("rel_permutation_p", "rel_q")):
        for row, q in zip(part, bh([x[key] for x in part])): row[qkey] = q
    sig = lambda key, qkey, dkey: ", ".join(f'{x[kind]} ({x[dkey]:+.2f})' for x in part if x[qkey] < 0.05) or "none"
    print(f'   per {kind}: {len(part)} tested; q < 0.05 absolute: {sig("permutation_p", "q", "cliffs_delta")}; '
          f'relative (vs the sample\'s other cells): {sig("rel_permutation_p", "rel_q", "rel_cliffs_delta")}')
    return part

def sample_analysis(record, cells: dict, scores: dict, info: dict, opts):
    """Per sample (anchor graph) and p: the cells' mean score, mean z, the fractions with z > 2 / z < -2 and the excess
    (the mean score minus its expectation given the sample's label; SORBET.reasoning.cell_niche_significance
    sample_level_test) -> statistics/idws_samples.csv; per p, whether label-1 samples' cells resemble the other label-1
    samples more than the label mix predicts (AUROC of the excess across samples, with its label-permutation p), over
    all cells -> idws_sample_level.csv; per cell type (4_0 states) and per niche type (4_1 niches) -> idws_cell_types.csv,
    idws_niche_types.csv (group_tests: absolute, and relative to the sample's other cells: which cells' niches are the
    most representative of the label within their own tissue); plots/idws_sample_auroc. The units are the samples, not
    the cells: every cell's score is a weighted vote over the same samples' labels
    """
    from SORBET.reasoning.cell_niche_significance import sample_shares, sample_level_test
    from SORBET.reasoning import niches
    if not bool(info["null"]): print('sample-level tests: need label anchors (no null)'); return
    if opts.groups: print('sample-level tests: per graph only (not with --groups); skipped'); return
    ag = [str(a) for a in info["graphs"]]; u = 2 * np.asarray(info["graph_values"], dtype=np.float64) - 1
    cg = np.asarray(cells["graphs"]).astype(str); excl = not opts.include_own_graph
    vk = [niches.vertex_key(v) for v in cells["vertices"]]
    types = nich = None
    fp = os.path.join(record.statistics_dir, f'cell_states_{opts.states}.csv')
    if os.path.exists(fp):
        st = niches.load_states(fp)
        types = np.array([st.get(g, {}).get(v, 'unassigned') for g, v in zip(cg, vk)])
        print(f'cell types: {fp} ({np.mean(types != "unassigned"):.0%} of the cells typed)')
    else: print(f'no {fp}: no per-type tests')
    fn = os.path.join(record.embeddings_dir, f'niches_{opts.niches or opts.states}.npz')
    if os.path.exists(fn):
        Zn = np.load(fn, allow_pickle=False)
        nk = {(g, v): f'N{n}' for g, v, n in zip(Zn["graphs"].astype(str), Zn["vertices"].astype(str), Zn["niche"])}
        nich = np.array([nk.get((g, v), 'unassigned') for g, v in zip(cg, vk)])
        print(f'niche types: {fn} ({np.mean(nich != "unassigned"):.0%} of the cells matched)')
    else: print(f'no {fn}: no per-niche tests (run 4_1, then 3_1 --from_scores)')
    rows_s, rows_l, rows_t, rows_n = [], [], [], []
    for p in sorted(scores):
        o = scores[p]
        M, n, has = sample_shares(o["share"], cg, ag, min_cells=opts.min_cells)
        res = sample_level_test(M, has, u, excl, opts.n_sample_permutations, opts.seed)
        rows_l.append({"p": p, "samples_1": res["n_1"], "samples_0": res["n_0"], "auroc": res["auroc"], "permutation_p": res["p"]})
        for i, a in enumerate(ag):
            m = cg == a
            rows_s.append({"p": p, "sample": a, "label": int(u[i] > 0), "cells": int(m.sum()), "mean_score": o["score"][m].mean() if m.any() else np.nan,
                           "mean_z": o["z"][m].mean() if m.any() else np.nan, "frac_z_above_2": np.mean(o["z"][m] > 2) if m.any() else np.nan,
                           "frac_z_below_-2": np.mean(o["z"][m] < -2) if m.any() else np.nan, "excess": res["excess"][i]})
        print(f'p {p:g}: samples\' excess AUROC {res["auroc"]:.3f} (permutation p {res["p"]:.3g}; {res["n_1"]} / {res["n_0"]} samples)')
        if types is not None: rows_t += group_tests(o, cg, ag, u, excl, types, "type", p, opts)
        if nich is not None: rows_n += group_tests(o, cg, ag, u, excl, nich, "niche", p, opts)
    for name, rows in (('idws_samples', rows_s), ('idws_sample_level', rows_l), ('idws_cell_types', rows_t), ('idws_niche_types', rows_n)):
        if not rows: continue
        with open(os.path.join(record.statistics_dir, f'{name}{TAG}.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
            w.writerows([{k: (f'{v:.5g}' if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    fig, ax = plt.subplots(figsize=(4.5, 3.3))
    ps = [x["p"] for x in rows_l]; floor = 1 / (1 + opts.n_sample_permutations)
    refline(ax, y=0.5)
    ax.plot(ps, [x["auroc"] for x in rows_l], 'o-', color='k', ms=4, lw=1, zorder=3)
    for x in rows_l: ax.annotate(f'perm. p\n{fmt_p(x["permutation_p"], floor)}', (x["p"], x["auroc"]), fontsize=6, xytext=(0, -7),
                                 textcoords='offset points', ha='center', va='top')
    if max(ps) / min(ps) > 8:
        ax.set_xscale('log'); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlim(min(ps) / 1.6, max(ps) * 1.6)
    ax.set_xticks(ps); ax.set_xticklabels([f'{x:g}' for x in ps])
    ax.set(xlabel='Distance exponent α', ylabel='AUROC of the sample excess', ylim=(0, 1),
           title='CPS: ' + ('other samples only' if excl else 'all anchors'))
    ax.title.set_fontsize(9); frame(ax)
    _save(fig, record.plots_dir, 'idws_sample_auroc')
    names = label_names(opts.label_names, opts.reasoning_dir)
    for rows, kind in ((rows_t, "type"), (rows_n, "niche")): # the relative contrast per group and p
        rows = [r for r in rows if np.isfinite(r["rel_auroc"])]
        if not rows: continue
        gs = sorted({r[kind] for r in rows}, key=natural_key); pp = sorted({r["p"] for r in rows})
        A = np.full((len(gs), len(pp)), np.nan); Qm = np.ones_like(A)
        for r in rows: A[gs.index(r[kind]), pp.index(r["p"])] = r["rel_cliffs_delta"]; Qm[gs.index(r[kind]), pp.index(r["p"])] = r["rel_q"]
        fig, ax = plt.subplots(figsize=(0.5 * len(pp) + 3.0, 0.3 * len(gs) + 1.5))
        # Cliff's delta of the within-sample contrast, label 1 vs label 0: positive (red) when the group's cells are more
        # label-1-like than the rest of their sample in label-1 samples than in label-0 samples
        im = ax.imshow(A, aspect='auto', cmap=LABEL_CMAP, vmin=-1, vmax=1)
        for i, j in zip(*np.where(Qm < 0.05)): ax.text(j, i, '*', ha='center', va='center', fontsize=9)
        ax.set_xticks(range(len(pp))); ax.set_xticklabels([f'{x:g}' for x in pp]); ax.set_xlabel('Distance exponent α')
        ax.set_yticks(range(len(gs))); ax.set_yticklabels([state_name(g) for g in gs], fontsize=7)
        label_colorbar(fig, im, ax, f"Within-tissue contrast, Cliff's δ\n({names[1]} vs {names[0]})", names, shrink=0.8)
        ax.set_title(f'Per {"cell" if kind == "type" else "niche"} type', fontsize=9) # the colorbar names the contrast; the caption, the stars
        _save(fig, record.plots_dir, f'idws_relative_{kind}s')

def load_scores(record, opts):
    """The scores of an earlier run (embeddings/<idw_scores_filename>) for --from_scores: (cells, scores, info), the
    options of that run applied to opts (own-graph exclusion)
    """
    d = np.load(os.path.join(record.embeddings_dir, opts.idw_scores_filename), allow_pickle=False)
    scores = {float(p): {"score": d[f'p_{p:g}'], "share": d[f'share_p_{p:g}'], **({"z": d[f'z_p_{p:g}']} if f'z_p_{p:g}' in d.files else {})}
              for p in d["p"]}
    info = {"graphs": d["anchor_graphs"], "graph_values": d["anchor_values"],
            "null": np.array(int(d["n_permutations"]) > 0 and str(d["anchors"]) == "labels")}
    opts.include_own_graph = not bool(d["exclude_own_graph"])
    print(f'--from_scores: {opts.idw_scores_filename} (p {", ".join(f"{p:g}" for p in sorted(scores))}; '
          + ('own graph excluded' if not opts.include_own_graph else 'own graph included') + ')')
    return {"graphs": d["graphs"], "vertices": d["vertices"]}, scores, info

if __name__=='__main__':
    _default_distance_weights = [0.5,1,2,3,4,5,10]
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reasoning_dir", type=str)
    parser.add_argument("umap_k", type=int, help="The UMAP of 2_3 to plot on (UMAP_<umap_k>; one of 2_3's n_neighbors)")
    parser.add_argument("-p", "--distance_parameters", type=float, nargs='+', default=_default_distance_weights)
    parser.add_argument("--space", type=str, default="map", choices=["map", "full", "pcs"],
            help="The distances' space: map (default): 2_3's PCs, one basis fitted on the patches (parallel analysis), the cells "
                 "projected; full: the whole representation; pcs: --n_pcs PCs fitted here on the cells")
    parser.add_argument("--n_pcs", type=int, default=0, help="--space pcs: the PCs (fit on the cells, applied to the patches)")
    parser.add_argument("--embedding", type=str, default="embeddings", choices=["embeddings", "standardized"],
            help="Representation: head-weighted (embeddings) or standardized (before the head weight)")
    parser.add_argument("--use_predictions", action='store_true', default=False, help="Anchor values: the patches' predicted probabilities (2p - 1) instead of their labels (no null)")
    parser.add_argument("--n_permutations", type=int, default=1000, help="Label permutations of the null (0: none)")
    parser.add_argument("--include_own_graph", action="store_true", help="Every patch an anchor, the cell's own graph's included (default: "
            "excluded; including it makes the score follow the cell's own label at every p, see the module docstring)")
    parser.add_argument("--states", type=str, default="types", help="The 4_0 cell states (statistics/cell_states_<NAME>.csv) of the "
            "per-type sample tests (skipped if missing)")
    parser.add_argument("--min_cells", type=int, default=20, help="Cells of a sample (of a type) for it to enter the sample tests")
    parser.add_argument("--n_sample_permutations", type=int, default=10000, help="Label permutations of the sample-level tests")
    parser.add_argument("--niches", type=str, default=None, help="The 4_1 niche types (embeddings/niches_<NAME>.npz) of the per-niche "
            "sample tests (default: --states; skipped if missing)")
    parser.add_argument("--from_scores", action="store_true", help="Only the sample-level tests, on the scores of an earlier run "
            "(embeddings/<idw_scores_filename>; e.g. after 4_1 for the per-niche tests); no maps")
    parser.add_argument("--groups", type=str, default=None, help="CSV with columns graph,group: permute labels per group (e.g. patient) instead of per graph")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chunk", type=int, default=2000, help="Cells per block of the distance computation (default 2000; 0: all at "
            "once, about 24 * cells * patches bytes at peak). The scores do not depend on it")
    parser.add_argument("--diagnostic_samples", type=int, default=5000)
    parser.add_argument("--embedding_coordinates_filename", type=str, default="{0}_embedding_dimred_coords.npz")
    parser.add_argument("--idw_scores_filename", type=str, default=None, help="Default idw_scores<tag>.npz")
    parser.add_argument("--tag", type=str, default="", help="Appended to every output's name (scores, CSVs, plots), e.g. "
            "_standardized for a sensitivity run beside the main one")
    add_label_args(parser)
    opts = parser.parse_args()
    TAG = opts.tag
    opts.idw_scores_filename = opts.idw_scores_filename or f'idw_scores{TAG}.npz'
    assert opts.idw_scores_filename == f'idw_scores{TAG}.npz', (f'--idw_scores_filename {opts.idw_scores_filename} and --tag "{TAG}" '
        f'disagree: the outputs would mix two runs (use --tag with the default scores name idw_scores<tag>.npz)')

    record = reasoning.create_data_split_record(opts.reasoning_dir)
    if opts.from_scores:
        sample_analysis(record, *load_scores(record, opts), opts)
        raise SystemExit(0)
    cells = reasoning.load_embeddings(record.cell_embedding_file)
    patches = reasoning.load_embeddings(record.subgraph_embedding_file)

    coords_file = os.path.join(record.embeddings_dir, opts.embedding_coordinates_filename.format("cell_niche"))
    cell_arr = np.load(coords_file)
    assert f'UMAP_{opts.umap_k}' in cell_arr.files, f'{coords_file} has {cell_arr.files}; umap_k must be one of 2_3\'s values'
    umap_coords = cell_arr[f'UMAP_{opts.umap_k}']

    assert not opts.use_predictions or "predictions" in patches, '--use_predictions: the patch file has no predictions'
    anchor_values = patches["predictions"] if opts.use_predictions else patches["labels"]
    groups = None
    if opts.groups:
        with open(opts.groups) as f:
            groups = {r["graph"]: r["group"] for r in csv.DictReader(f)}

    # one space for both: cells and patches share the representation, so their coordinates come from one projection
    if opts.space == "map": # 2_3's PCs: one basis for the cells and the patches (fitted on the patches)
        assert opts.embedding == "embeddings", '--space map: 2_3\'s PCs are of the head-weighted embeddings (--embedding embeddings)'
        patch_arr = np.load(os.path.join(record.embeddings_dir, opts.embedding_coordinates_filename.format("subgraph")))
        cell_coords, patch_coords = cell_arr["PCA"].astype(np.float64), patch_arr["PCA"].astype(np.float64)
        assert len(cell_coords) == len(cells["labels"]) and len(patch_coords) == len(patches["labels"]) and cell_coords.shape[1] == patch_coords.shape[1], \
            'the 2_3 coordinates do not match the cell / patch files (rerun 2_3 after 2_2)'
        evr = None
        print(f'IDWS space: the {cell_coords.shape[1]} PCs of 2_3 (one basis, fitted on the patches)')
    else:
        assert opts.space == "full" or opts.n_pcs > 0, '--space pcs: give --n_pcs'
        cell_coords, patch_coords, evr = idws_space(cells[opts.embedding], patches[opts.embedding], opts.n_pcs if opts.space == "pcs" else 0, opts.seed)
        print(f'IDWS space: ' + (f'{len(evr)} PCs, {evr.sum():.3f} of the cell variance' if evr is not None else f'the full representation ({cell_coords.shape[1]} columns)'))
    scores, info = reasoning.cell_niche_idws(cell_coords, patch_coords, patches["graphs"], anchor_values, p=opts.distance_parameters,
            n_pcs=None, n_permutations=opts.n_permutations, graph_groups=groups, seed=opts.seed, chunk=opts.chunk or None,
            cell_graphs=cells["graphs"], exclude_own_graph=not opts.include_own_graph)
    print('anchors: every patch' + (' (the cell\'s own graph included)' if opts.include_own_graph else ' except the cell\'s own graph\'s (null: its label fixed)'))

    output = {"graphs": cells["graphs"], "vertices": cells["vertices"], "anchor_graphs": info["graphs"], "anchor_values": info["graph_values"],
            "p": info["p"], "n_pcs": np.array(cell_coords.shape[1] if opts.space != "full" else 0), "space": np.array(opts.space),
            "exclude_own_graph": np.array(not opts.include_own_graph),
            "explained_variance_ratio": evr if evr is not None else np.zeros(0),
            "embedding": np.array(opts.embedding), "anchors": np.array("predictions" if opts.use_predictions else "labels"),
            "n_permutations": info["n_permutations"], "seed": np.array(opts.seed)}
    for p, o in scores.items():
        if "p_high" in o:
            o["q_high"], o["q_low"] = bh(o["p_high"]), bh(o["p_low"])
            print(f'p {p:g}: cells with q < 0.05: {int((o["q_high"] < 0.05).sum())} high, {int((o["q_low"] < 0.05).sum())} low (of {len(o["q_high"])}; '
                  f'smallest possible p {1 / (1 + int(info["n_permutations"])):.2g})')
    for p, o in scores.items():
        output[f'p_{p:g}'] = o["score"] # p_2, p_0.5 (the IDWS cell plots read p_<p:g>)
        for k in ("z", "null_mean", "null_sd", "p_high", "p_low", "q_high", "q_low", "share"):
            if k in o: output[f'{k}_p_{p:g}'] = o[k]
    np.savez(os.path.join(record.embeddings_dir, opts.idw_scores_filename), **output)
    sample_analysis(record, cells, scores, info, opts)

    # maps: z (the score against its null) per p, and the raw scores' sweep (near the label base rate at small p)
    names = label_names(opts.label_names, opts.reasoning_dir)
    if bool(info["null"]):
        plot_umap_embeddings(umap_coords, {p: o["z"] for p, o in scores.items()}, names, record.plots_dir, vlim=(-3, 3), cbar_label='CPS z',
                umap_parameter_sweep='idws_z_umap_sweep', umap_individual_plot='idws_z_umap_{0}')
    plot_umap_embeddings(umap_coords, {p: o["score"] for p, o in scores.items()}, names, record.plots_dir,
            vlim=score_limits(info["graph_values"]) if bool(info["null"]) else (-1, 1), umap_individual_plot=None)
    mc, mp = plot_distance_diagnostic(cell_coords, patch_coords, np.asarray(patches["graphs"]).astype(str), np.asarray(cells["graphs"]).astype(str),
            opts.diagnostic_samples, opts.seed, record.plots_dir)
    print(f'nearest-patch distance of another graph (median): cells {mc:.3g}, patches {mp:.3g}')
