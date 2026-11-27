"""Niche analysis, step 2: niche types against the label, per patient, and in the model (SORBET.reasoning.niches).

Units: patients (each graph, or the graphs of a --groups group, e.g. one patient's ROIs; their labels must agree).
Families of per-unit values, each tested across units (niches.patient_tests: Mann-Whitney p, Cliff's delta label 1 vs
0 with a bootstrap 95% CI, BH q within the family; and the discoveries expected under permuted unit labels):
    abundance     fraction of the unit's cells in each niche type
    composition   what each niche type is made of: per niche type, the share of each center state among the unit's
                  typed cells in it (units with >= --min_cells typed cells in the niche). Tested hierarchically
                  (Benjamini & Bogomolov 2014): per niche type an omnibus, a two-group PERMANOVA (euclidean distances
                  on the Hellinger-transformed shares; --n_omnibus unit-label permutations) of whether the niche's
                  make-up differs between the labels; BH over the niche types selects them at --q; within the R
                  selected of k niche types, the states' Mann-Whitney q-values are scaled by k / R (q column; NaN for
                  niche types not selected). Separates a different niche (its make-up) from more of the same niche
                  (abundance). Its expected discoveries: the whole procedure under --n_perm permuted labels
    conditional   (--conditional) per center state: the fraction of its cells in each niche type; where a cell type
                  sits. Largely redundant with abundance: a more abundant niche type raises every state's fraction in it
    oe            log2 (observed + 0.5) / (expected + 0.5) niche counts, expected under within-graph permutations of the
                  states (4_1): arrangement beyond composition
    cell_logit    the mean model score of the cells in each niche type (the 2_2 cell file's logits: each cell's 2-hop
                  niche pooled as a patch, by default; units with >= --min_cells such cells)
    readout       (with the model) each niche type's share of the graph readout: the readout sum_p a_p logit_p (a: the
                  readout weights) split over niche types by the share of each patch's cells in each type, averaged over
                  --draws partitions; exact (the shares sum to the readout; the calibrated graph logit is an increasing
                  function of it when the readout is the weighted mean, pool_stats mean, and the calibration slope is
                  positive). The difference of the label means splits the readout difference over niche types
cell_logit and readout are descriptive (delta and CI; no p / q): they are scores of the combined model, which was fitted
on these labels (--all_graphs), so a test against the same labels is in-sample by construction and permuting the labels
does not undo the fit. They show how the model uses each niche type; the other families test the tissue itself.

Outputs (the reasoning directory):
    statistics/niche_response_<NAME>.csv           per family and niche (and center state): units, label means, delta
                                                   with CI, p, q
    statistics/niche_response_<NAME>_families.csv  per family: tests, discoveries at q < --q, expected under permuted
                                                   labels (mean, 95th percentile)
    statistics/niche_composition_<NAME>.csv        per niche type: units, PERMANOVA pseudo-F, p, q, selected
    statistics/niche_readout_<NAME>.csv            (with the model) per unit: label, readout, the share of each niche type
    plots/niche_response_<NAME>                    deltas with CIs of abundance and observed / expected; (with the
                                                   model) the readout difference by niche type (in-sample; cell_logit
                                                   and readout deltas saturate and are in the CSV only)
    plots/niche_composition_<NAME>                 Cliff's delta of each state's share in each niche type (discoveries
                                                   marked; omnibus q per niche type)

Usage (from the repository root):
    python3 scripts/4_2_niche_response.py REASONING_DIR [--states types] [--groups graph_groups.csv] [--no_model] [--label_names NAME0 NAME1]
    python3 scripts/4_2_niche_response.py REASONING_DIR --plots_only [--no_readout_panel]     # redraw the figures from the saved CSVs
"""
import os, csv

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import SORBET.reasoning as reasoning
from SORBET.reasoning import niches
from SORBET.reasoning import testing
from _style import COLOR, DARK_GREY, LABEL_CMAP, frame, refline, add_label_args, label_names, state_name, savefig

FAMILY_TITLES = {"abundance": "Abundance", "oe": "Observed / expected", "composition": "Composition", "conditional": "Conditional",
                 "cell_logit": "Cell logit", "readout": "Readout"}

def plot_composition(D, Q, names, q_omni, testable, q, ln, fpath):
    """Cliff's delta (label 1 vs 0) of each center state's share (columns) in each niche type (rows); q_bb < q marked,
    the omnibus q per niche type in the row labels
    """
    k = D.shape[0]
    fig, ax = plt.subplots(figsize=(0.35 * len(names) + 3, 0.35 * k + 1.5))
    im = ax.imshow(np.ma.masked_invalid(D), aspect='auto', cmap=LABEL_CMAP, vmin=-1, vmax=1)
    jj, ii = np.where(np.nan_to_num(Q, nan=np.inf) < q)
    ax.scatter(ii, jj, s=30, color=DARK_GREY, edgecolors='w', linewidths=0.6, zorder=3)
    ax.set_xticks(range(len(names))); ax.set_xticklabels([state_name(n) for n in names], rotation=90, fontsize=7)
    ax.set_yticks(range(k)); ax.set_yticklabels([f'N{j} (q {q_omni[j]:.2g})' if testable[j] else f'N{j} (not tested)' for j in range(k)], fontsize=7)
    ax.set_xlabel('Center state', fontsize=8); ax.set_ylabel('Niche type (omnibus q)', fontsize=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label(f"Cliff's delta of the share ({ln[1]} vs {ln[0]})", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    ax.set_title(f'Niche make-up (dots: hierarchical q < {q:g})', fontsize=9)
    savefig(fig, fpath)

def plot_response(fams, k, dk, q, ln, fpath):
    """Per family (name, delta, lo, hi, q over the k niche types): Cliff's delta (label 1 vs 0) with its CI, q < q
    filled; with dk (the label-1 minus label-0 mean readout share per niche type), a bar panel of the readout difference
    """
    n = len(fams) + (dk is not None)
    fig, axes = plt.subplots(1, n, figsize=(2.8 * n + 0.6, 0.3 * k + 1.6), sharey=True, squeeze=False)
    yy = np.arange(k)
    for ax, (fam, d, lo, hi, qq) in zip(axes[0], fams):
        refline(ax, x=0)
        ax.errorbar(d, yy, xerr=[d - lo, hi - d], fmt='o', mfc='w', mec='k', color='k', ms=4, capsize=2, lw=0.8, zorder=2)
        sig = np.nan_to_num(qq, nan=np.inf) < q
        ax.plot(d[sig], yy[sig], 'o', color=DARK_GREY, mec='k', ms=5, zorder=3)
        frame(ax); ax.set_xlim(-1.05, 1.05); ax.set_title(FAMILY_TITLES.get(fam, fam), fontsize=9)
        ax.set_xlabel(f"Cliff's delta ({ln[1]} vs {ln[0]})", fontsize=8); ax.tick_params(labelsize=7)
    if dk is not None:
        ax = axes[0][-1]
        ax.barh(yy, dk, color=[COLOR[1] if v > 0 else COLOR[0] for v in dk], height=0.6, zorder=2)
        refline(ax, x=0); frame(ax); ax.tick_params(labelsize=7)
        lo_, hi_ = min(float(dk.min()), 0.0), max(float(dk.max()), 0.0); pad = 0.12 * max(hi_ - lo_, 1e-9)
        ax.set_xlim(lo_ - pad, hi_ + pad)
        ax.set_title('Readout difference (model fit in-sample)', fontsize=9)
        ax.set_xlabel(f'Mean readout share, {ln[1]} − {ln[0]}', fontsize=8)
    axes[0][0].set_yticks(yy); axes[0][0].set_yticklabels([f'N{j}' for j in range(k)], fontsize=7); axes[0][0].set_ylim(k - 0.5, -0.5)
    axes[0][0].set_ylabel('Niche type', fontsize=8)
    if any((np.nan_to_num(f[4], nan=np.inf) < q).any() for f in fams):
        from matplotlib.lines import Line2D
        axes[0][0].legend(handles=[Line2D([], [], marker='o', ls='', color=DARK_GREY, mec='k', ms=5, label=f'q < {q:g}')], fontsize=7,
                          loc='lower left', bbox_to_anchor=(0, 1.08), frameon=False, borderaxespad=0)
    fig.tight_layout()
    savefig(fig, fpath)

def replot(opts):
    """Redraw plots/niche_composition_<NAME> and niche_response_<NAME> from the saved CSVs and niches_<NAME>.npz
    """
    import pandas as pd
    st, pl = os.path.join(opts.reasoning_dir, 'statistics'), os.path.join(opts.reasoning_dir, 'plots')
    Z = np.load(os.path.join(opts.reasoning_dir, 'embeddings', f'niches_{opts.name}.npz'), allow_pickle=False)
    k, names = int(Z["k"]), [str(s) for s in Z["state_names"]]
    R = pd.read_csv(os.path.join(st, f'niche_response_{opts.name}.csv')); R["feature"] = R.feature.astype(str)
    C = R[R.family == "composition"].set_index("feature")
    get = lambda col: np.array([[C.loc[f'N{j}: {s}', col] if f'N{j}: {s}' in C.index else np.nan for s in names] for j in range(k)], dtype=float)
    O = pd.read_csv(os.path.join(st, f'niche_composition_{opts.name}.csv')).set_index("niche")
    q_omni = np.array([O.loc[f'N{j}', "q"] if f'N{j}' in O.index else np.nan for j in range(k)], dtype=float)
    ln = label_names(opts.label_names, opts.reasoning_dir)
    plot_composition(get("delta"), get("q"), names, q_omni, np.isfinite(q_omni), opts.q, ln, os.path.join(pl, f'niche_composition_{opts.name}'))
    fams = []
    for fam in ("abundance", "oe"):
        if not (R.family == fam).any(): continue # oe absent when 4_1 ran without permutations (as the full run)
        d = R[R.family == fam].set_index("feature").loc[[f'N{j}' for j in range(k)]]
        fams.append((fam, d.delta.values.astype(float), d.delta_lo.values.astype(float), d.delta_hi.values.astype(float), d.q.values.astype(float)))
    dk, fp = None, os.path.join(st, f'niche_readout_{opts.name}.csv')
    if os.path.exists(fp) and not opts.no_readout_panel:
        A = pd.read_csv(fp); cols = [f'N{j}' for j in range(k)]
        dk = A[A.label == 1][cols].mean().values - A[A.label == 0][cols].mean().values
    plot_response(fams, k, dk, opts.q, ln, os.path.join(pl, f'niche_response_{opts.name}'))

@torch.no_grad()
def readout_shares(reasoning_dir, niche_of, k, draws, device, overrides):
    """graph id -> (readout, k niche shares), averaged over the draws
    """
    model, graphs, info, _ = reasoning.load_combined(reasoning_dir, device, overrides)
    model = model.to(device).eval()
    assert getattr(model, "reweight", "none") == "none", ('the combined model has a reweighted read-out (--reweight): the niche shares '
            'here use the fixed read-out weights ("attention") and would not sum to its read-out')
    if getattr(model, "pool_stats", ["mean"]) != ["mean"]:
        print(f'readout: pool_stats {model.pool_stats}: the shares split the weighted-mean readout statistic only')
    out = dict()
    for gf in sorted(graphs.graphs):
        gid = niches.graph_id(gf)
        vids = [niches.vertex_key(v) for v in graphs.vertex_ids[gf]]
        lab = np.array([niche_of[gid].get(v, -1) for v in vids])
        assert (lab >= 0).all(), f'{gid}: cells without a niche type (rerun 4_1 on the same graphs)'
        acc, ro = np.zeros(k), 0.0
        for d in draws:
            data = graphs.batch([gf], [d], device)
            hk = data.hierarchy_kwargs()
            o = model.forward_full(data.x, data.edge_index, data.batch, **hk)
            a1 = hk["assign_1"].cpu().numpy(); P = int(a1.max()) + 1
            share = np.zeros((P, k)); np.add.at(share, (a1, lab), 1.0); share /= share.sum(1, keepdims=True)
            wl = (o["attention"] * o["instance"]).cpu().numpy()
            acc += wl @ share; ro += float(wl.sum())
        out[gid] = (ro / len(draws), acc / len(draws))
    return out

def write_family(w, family, labels, res, extra=None):
    for j, lab in enumerate(labels):
        w.writerow([family, lab if extra is None else extra[j], int(res["n_0"][j]), int(res["n_1"][j]), f'{res["mean_0"][j]:.5g}', f'{res["mean_1"][j]:.5g}',
                    f'{res["delta"][j]:.3f}', f'{res["delta_lo"][j]:.3f}', f'{res["delta_hi"][j]:.3f}', f'{res["p"][j]:.4g}', f'{res["q"][j]:.4g}'])

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reasoning_dir", type=str)
    parser.add_argument("--states", type=str, default="types", help="The 4_0 / 4_1 output name")
    parser.add_argument("--tag", type=str, default="", help="Suffix of the niche outputs and inputs (niches_<states><tag>.npz etc.; "
                        "e.g. _seed1 for another k-means seed, 4_1 --seed 1; default: none, the main result)")
    parser.add_argument("--groups", type=str, default=None, help="CSV graph,group: units = groups (e.g. patients with several ROIs)")
    parser.add_argument("--min_cells", type=int, default=20)
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--n_perm", type=int, default=200, help="Label permutations for the expected discoveries per family")
    parser.add_argument("--n_omnibus", type=int, default=9999, help="Label permutations of the composition omnibus (PERMANOVA)")
    parser.add_argument("--conditional", action="store_true", help="Also the conditional family (each state's fraction in each niche type)")
    parser.add_argument("--q", type=float, default=0.05)
    parser.add_argument("--no_model", action="store_true", help="Skip the readout decomposition (no model / dataset loading)")
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--graphs_dirpath", type=str, default=None)
    parser.add_argument("--locations", type=str, default=None)
    parser.add_argument("--learning_dirpath", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--plots_only", action="store_true", help="Only redraw the figures from the saved CSVs (no tests, no model)")
    parser.add_argument("--no_readout_panel", action="store_true", help="Leave the in-sample readout panel out of plots/niche_response_<NAME> (the CSV keeps it)")
    add_label_args(parser)
    opts = parser.parse_args()
    opts.name = opts.states + opts.tag # the niche files: niches_<name>.npz, niche_*_<name>.csv
    if opts.plots_only:
        replot(opts); raise SystemExit(0)
    record = reasoning.load_data_split_record(opts.reasoning_dir)
    Z = np.load(os.path.join(record.embeddings_dir, f'niches_{opts.name}.npz'), allow_pickle=False)
    k, gids = int(Z["k"]), [str(g) for g in Z["graph_ids"]]
    cg, niche, states = Z["graphs"].astype(str), Z["niche"], Z["states"].astype(str)
    unit_of = niches.units(gids, opts.groups)
    U = sorted(set(unit_of.values()))
    glab = dict(zip(gids, Z["labels"].tolist()))
    y = np.array([glab[[g for g in gids if unit_of[g] == u][0]] for u in U])
    assert all(glab[g] == y[U.index(unit_of[g])] for g in gids), 'labels differ within a group'
    ucell = np.array([U.index(unit_of[g]) for g in cg])
    counts = np.zeros((len(U), k)); np.add.at(counts, (ucell, niche), 1)
    families, rows = [], []
    test = lambda X, t=True: niches.patient_tests(X, y, opts.n_boot, opts.n_perm, opts.q, opts.seed, test=t)

    # abundance and observed / expected
    ab = counts / counts.sum(1, keepdims=True)
    families.append(("abundance", [f'N{j}' for j in range(k)], test(ab), None))
    if np.isfinite(Z["expected"]).all():
        exp = np.zeros((len(U), k))
        for gi, g in enumerate(gids): exp[U.index(unit_of[g])] += Z["expected"][gi]
        families.append(("oe", [f'N{j}' for j in range(k)], test(np.log2((counts + 0.5) / (exp + 0.5))), None))
    # composition of each niche type: omnibus per niche type, then its states (hierarchical)
    names = [str(s) for s in Z["state_names"]]
    typed = states != "unassigned"
    comp, comp_ok = [], []
    for j in range(k):
        m = (niche == j) & typed
        c = np.zeros((len(U), len(names))); np.add.at(c, (ucell[m], np.searchsorted(names, states[m])), 1) # names sorted (4_1)
        n_j = c.sum(1); ok = n_j >= opts.min_cells
        comp.append(c / np.maximum(n_j, 1)[:, None]); comp_ok.append(ok)
    Yp = testing.permutation_matrix(y, opts.n_omnibus, np.random.default_rng(opts.seed + 2)) # units x (1 + B)
    F_stat, omni, testable = [], [], []
    for j in range(k):
        ok = comp_ok[j]
        good = (ok & (y == 1)).sum() >= 3 and (ok & (y == 0)).sum() >= 3
        testable.append(good)
        if not good: F_stat.append(np.full(Yp.shape[1], np.nan)); omni.append(np.full(Yp.shape[1], np.nan)); continue
        Yj = Yp[ok]
        valid = (Yj.sum(0) >= 1) & (Yj.sum(0) <= ok.sum() - 1)
        Fj = np.full(Yp.shape[1], np.nan); Fj[valid] = testing.permanova_two_group(np.sqrt(comp[j][ok]), Yj[:, valid])
        F_stat.append(Fj); omni.append(testing.omnibus_p(Fj))
    def comp_tests(yy): # per testable niche type: the states' Mann-Whitney p (units with the niche)
        out = []
        for j in range(k):
            X = np.where(comp_ok[j][:, None], comp[j], np.nan)
            out.append(niches.patient_tests(X, yy, 0, 0, opts.q, opts.seed)["p"] if testable[j] else np.full(len(names), np.nan))
        return out
    def comp_procedure(b, yy):
        ps = comp_tests(yy)
        return testing.benjamini_bogomolov(np.array([omni[j][b] for j in range(k)]), [niches.bh(p) for p in ps], opts.q)
    sel, q_bb = comp_procedure(0, y)
    q_omni = niches.bh(np.array([omni[j][0] for j in range(k)]))
    cols, res_c = [], None
    for j in range(k):
        X = np.where(comp_ok[j][:, None], comp[j], np.nan)
        r = niches.patient_tests(X, y, opts.n_boot, 0, opts.q, opts.seed)
        r["q"] = q_bb[j]
        res_c = r if res_c is None else {key: (np.concatenate([res_c[key], r[key]]) if isinstance(r[key], np.ndarray) else r[key]) for key in r}
        cols += [f'N{j}: {s}' for s in names]
    null_c = [int(sum(np.nansum(x < opts.q) for x in comp_procedure(b, Yp[:, b].astype(int))[1])) for b in range(1, min(opts.n_perm, opts.n_omnibus) + 1)]
    res_c["discoveries"] = int(sum(np.nansum(x < opts.q) for x in q_bb))
    res_c["null_discoveries_mean"] = float(np.mean(null_c)) if null_c else np.nan
    res_c["null_discoveries_q95"] = float(np.percentile(null_c, 95)) if null_c else np.nan
    families.append(("composition", cols, res_c, None))
    with open(os.path.join(record.statistics_dir, f'niche_composition_{opts.name}.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(["niche", "units_0", "units_1", "pseudo_F", "p", "q", "selected", "discoveries"])
        for j in range(k):
            w.writerow([f'N{j}', int((comp_ok[j] & (y == 0)).sum()), int((comp_ok[j] & (y == 1)).sum()), f'{F_stat[j][0]:.4g}', f'{omni[j][0]:.4g}',
                        f'{q_omni[j]:.4g}', int(sel[j]), int(np.nansum(q_bb[j] < opts.q))])
    print('composition omnibus (PERMANOVA): ' + ', '.join(f'N{j} q {q_omni[j]:.3g}' for j in range(k) if testable[j])
          + f'; selected {[f"N{j}" for j in range(k) if sel[j]]}')
    if opts.conditional: # where each center state sits
        cols, X = [], []
        for s in names:
            m = states == s
            n_s = np.bincount(ucell[m], minlength=len(U))
            ok = n_s >= opts.min_cells
            if (ok & (y == 1)).sum() < 2 or (ok & (y == 0)).sum() < 2: continue
            c = np.zeros((len(U), k)); np.add.at(c, (ucell[m], niche[m]), 1)
            frac = c / np.maximum(n_s, 1)[:, None]; frac[~ok] = np.nan
            X.append(frac); cols += [f'{s} in N{j}' for j in range(k)]
        if X: families.append(("conditional", cols, test(np.hstack(X)), None))
    # the model's cell scores per niche
    C = reasoning.load_embeddings(record.cell_embedding_file)
    pc = np.clip(C["predictions"].astype(np.float64), 1e-6, 1 - 1e-6)
    key = {(g, niches.vertex_key(v)): i for i, (g, v) in enumerate(zip(C["graphs"].astype(str), C["vertices"]))}
    rows_c = np.array([key.get((g, v), -1) for g, v in zip(cg, Z["vertices"].astype(str))])
    assert (rows_c >= 0).mean() > 0.99, 'the cell file and the niche file name different cells (rerun 2_2 / 4_1)'
    logit = np.where(rows_c >= 0, np.log(pc[rows_c] / (1 - pc[rows_c])), np.nan)
    s_, n_ = np.zeros((len(U), k)), np.zeros((len(U), k))
    ok = ~np.isnan(logit); np.add.at(s_, (ucell[ok], niche[ok]), logit[ok]); np.add.at(n_, (ucell[ok], niche[ok]), 1)
    cl = s_ / np.maximum(n_, 1); cl[n_ < opts.min_cells] = np.nan
    families.append(("cell_logit", [f'N{j}' for j in range(k)], test(cl, False), None)) # descriptive: the model saw these labels
    # the readout decomposition
    if not opts.no_model:
        device = torch.device(opts.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        niche_of = {g: dict() for g in gids}
        for g, v, n in zip(cg, Z["vertices"].astype(str), niche): niche_of[g][v] = int(n)
        R = readout_shares(opts.reasoning_dir, niche_of, k, range(opts.draws), device,
                           dict(graphs_dirpath=opts.graphs_dirpath, locations=opts.locations, learning_dirpath=opts.learning_dirpath))
        sh, ro = np.zeros((len(U), k)), np.zeros(len(U)); nu = np.zeros(len(U))
        for g, (r, s) in R.items():
            u = U.index(unit_of[g]); sh[u] += s; ro[u] += r; nu[u] += 1
        sh /= nu[:, None]; ro /= nu
        assert np.allclose(sh.sum(1), ro, atol=1e-6), 'readout shares do not sum to the readout'
        families.append(("readout", [f'N{j}' for j in range(k)], test(sh, False), None)) # descriptive (as cell_logit)
        with open(os.path.join(record.statistics_dir, f'niche_readout_{opts.name}.csv'), 'w', newline='') as f:
            w = csv.writer(f); w.writerow(["unit", "label", "readout"] + [f'N{j}' for j in range(k)])
            for u in range(len(U)): w.writerow([U[u], y[u], f'{ro[u]:.5g}'] + [f'{v:.5g}' for v in sh[u]])
        dk = sh[y == 1].mean(0) - sh[y == 0].mean(0)
        print(f'readout difference (label 1 - 0) {ro[y == 1].mean() - ro[y == 0].mean():+.3f} = sum over niche types: '
              + ', '.join(f'N{j} {dk[j]:+.3f}' for j in np.argsort(-np.abs(dk))[:5]) + ' ...')

    with open(os.path.join(record.statistics_dir, f'niche_response_{opts.name}.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(["family", "feature", "units_0", "units_1", "mean_0", "mean_1", "delta", "delta_lo", "delta_hi", "p", "q"])
        for fam, labs, res, ex in families: write_family(w, fam, labs, res, ex)
    with open(os.path.join(record.statistics_dir, f'niche_response_{opts.name}_families.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(["family", "tests", "discoveries", "null_mean", "null_q95"])
        for fam, labs, res, _ in families:
            w.writerow([fam, len(labs), res["discoveries"], f'{res["null_discoveries_mean"]:.2f}', f'{res["null_discoveries_q95"]:.1f}'])
            if np.isnan(res["null_discoveries_mean"]): print(f'{fam:12s}: {len(labs):4d} effect sizes (descriptive: the combined model was fitted on these labels)'); continue
            print(f'{fam:12s}: {len(labs):4d} tests, {res["discoveries"]} with q < {opts.q} (permuted labels: mean {res["null_discoveries_mean"]:.2f}, '
                  f'95th pct {res["null_discoveries_q95"]:.0f})')

    # the figures (the cell_logit and readout deltas are in the CSV only: in-sample by construction, they saturate)
    ln = label_names(opts.label_names, opts.reasoning_dir)
    plot_composition(res_c["delta"].reshape(k, len(names)), res_c["q"].reshape(k, len(names)), names, q_omni, testable, opts.q, ln,
                     os.path.join(record.plots_dir, f'niche_composition_{opts.name}'))
    plot_response([(fam, res["delta"], res["delta_lo"], res["delta_hi"], res["q"]) for fam, labs, res, _ in families if fam in ("abundance", "oe")],
                  k, None if (opts.no_model or opts.no_readout_panel) else dk, opts.q, ln, os.path.join(record.plots_dir, f'niche_response_{opts.name}'))
    print(f'-> {os.path.join(record.statistics_dir, f"niche_response_{opts.name}.csv")}')
