"""Follow-ups of the lymphoid IDWS result (3_1: CD4 T-cell niches the most label-1-typical part of label-1 tissue), in
four parts. Units: graphs (CosMx: one FOV per patient). No fitting; reads the outputs of 1_7, 3_1 and 4_1.

Part 1, label-1-like regions in label-0 tissue (CosMx: Responder-like regions in Non-responders). Why do they appear
in label-0 tissue at all, and what do they do to the predictions?
    Region cells     cells of a label-0 graph with IDWS z > --z (3_1, z_p_<p>; the null keeps the cell's own label
                     fixed, so z > 2 is more label-1-like than a label-0 cell is expected to be)
    burden           per graph, the fraction of its cells that are region cells
    Clinical (--clinical: a CSV with graph and --category_column, e.g. 1_8's clinical_cosmx.csv):
        primary      burden at p = --p, --category_b (SD) against --category_a (PD) among the label-0 graphs (Mann-Whitney,
                     Cliff's delta with a bootstrap CI; niches.patient_tests). Primary, a single test
        secondary    the same at the other p of 3_1; graphs with >= --min_region_cells region cells (Fisher); burden
                     against the --clinical_columns within label 0 (Kruskal-Wallis, Spearman for numeric columns; BH over
                     the columns; slide included as a batch check)
    Impact on the out-of-fold predictions (1_7: per cell its readout weight w and the mean logit l of its patches; the
    readout R = sum w l reproduces 1_7's mean_logit):
        weight_share     the region cells' share of the readout weight, sum over the region of w
        contribution     their part of the readout, sum over the region of w l
        R_without        the readout over the other cells, (R - contribution) / (1 - weight_share)
        prob_*           the readouts on the probability scale: a logistic fit of the out-of-fold graph probability on R
                         over all graphs (each run has its own calibration; the fit and its R^2 are printed and saved)
        flip             a label-0 graph on the label-1 side (prob_full >= 0.5) that is on the label-0 side without them
    Spearman of the burden with the out-of-fold probability, and misclassified against correct label-0 graphs
    (Mann-Whitney). A decomposition of the readout, not a re-scoring: the other cells' patch logits keep their region
    neighbours. The regions come from the combined model (in-sample, 3_1), the predictions from the cross-validation
    runs (out-of-fold).

Part 2, neighbours (CosMx: the T cell - B cell interactions of the original analysis). Per graph and ordered pair of
states (center a, neighbour b), on the 4_1 rings (k-NN graph; hop h: the typed cells exactly h steps away):
    log2 O/E     log2 (observed + 0.5) / (expected + 0.5): observed, the b cells in the hop-h rings of the graph's a
                 cells; expected, the same under a permutation of the states among the graph's typed cells (the ring
                 sizes times (n_b - [a = b]) / (n_typed - 1), exact conditional on the centre cells): arrangement beyond abundance (B cells are more
                 abundant in Responders; the raw neighbour shares would follow that)
    Graphs with >= --min_center a cells and >= --min_neighbour b cells.
    Tests: is the pair enriched (one-sample Wilcoxon of log2 O/E against 0, all graphs), does it differ by label
    (Mann-Whitney, Cliff's delta label 1 vs 0 with a bootstrap CI), with --clinical across the categories
    (Kruskal-Wallis). Primary: the --pairs at hop --hop, BH over the pairs per test. Secondary: every pair of states
    at every hop, BH over the pairs per hop and test.

Part 3, representative tissues for the maps. Per graph: the mean IDWS z (the tissue-wide shift), the relative contrast
of --exemplar_state (3_1's within-sample excess; the lymphoid tilt) and the out-of-fold probability; per category (else
label), the correctly classified graphs ranked by their distance to the group's median (sum of |percentile rank - 0.5|
over the three; percentile rank (rank - 0.5) / n, so the group's median sits at 0.5). Chosen by rule,
not by eye.

Part 4, robustness of the headline statistics: the relative IDWS of --robust_states (AUROC), the primary neighbour pairs
(Cliff's delta) and the part-1 primary (Cliff's delta), each per stratum (--stratum_column, e.g. slide), leaving one
graph out (range; for the part-1 primary the largest leave-one-out Mann-Whitney p), with a permutation p of the labels permuted within strata (--n_robust_perm), and: the relative IDWS
against the number of the state's cells; the pairs at the next hop; the burden at other z thresholds (--robust_z) and
with z taken from each graph's own median (local pockets beyond the graph's overall shift).

Outputs (--out_dir, default <reasoning_dir>/statistics/; plots in <reasoning_dir>/plots/):
    regions_graphs.csv          per graph: label, category, clinical columns, cells, region cells and burden per p,
                                readout, weight share, contribution, R_without, prob (out-of-fold), prob_full, prob_without,
                                flip (label-0 graphs; label-1 graphs for reference)
    regions_tests.csv           the part-1 tests (primary first)
    regions_states.csv          per label-0 graph with >= --min_region_cells region cells: the states of its region cells
                                and of its other cells (counts; descriptive)
    neighbours_oe.csv           per graph, hop and pair: centers, neighbours, observed, expected, log2 O/E
    neighbours_tests.csv        per hop and pair: graphs, mean log2 O/E (all, per label), Wilcoxon p / q, Cliff's delta with
                                CI, Mann-Whitney p / q, Kruskal-Wallis p / q, primary
    plots/regions_burden        burden by category (label-0 categories against each other; label-1 for reference)
    plots/regions_impact        per label-0 graph, prob_full -> prob_without, ordered by burden
    plots/regions_maps          label-0 graphs with >= --min_region_cells region cells: region cells (red) on the tissue
    plots/neighbours_primary    log2 O/E per graph of the primary pairs, by label
    plots/neighbours_delta_hop<h>  Cliff's delta (label 1 vs 0) of log2 O/E, every pair; q < --q marked
    idws_exemplars.csv          per graph: group, mean z, relative contrast, probability, correct, distance, rank in group
    plots/idws_exemplars        the first exemplar per group: IDWS z maps
    robustness.csv              analysis, measure, check, value, p, n

Usage (from the repository root):
    python3 scripts/4_4_regions_and_neighbours.py outputs/CosMx/reasoning/ --clinical outputs/report/clinical_cosmx.csv
        [--p 10] [--z 2] [--category_a PD --category_b SD] [--pairs T.CD4:B.cell T.CD8:B.cell T.CD4:T.CD8 T.CD4:Mal] [--hop 1]
        [--heterogeneity_dir outputs/CosMx/heterogeneity/] [--q 0.05] [--label_names Non-responder Responder]
"""
import os, argparse

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from SORBET.reasoning import niches
from SORBET.reasoning.niches import bh
from _style import write_csv, COLOR, DARK_GREY, LIGHT_GREY, LABEL_CMAP, frame, refline, add_label_args, label_names, add_tissue_args, \
    outlines_for, tissue_map, natural_key, savefig, state_name as show, tissue_name

def p_of(name: str) -> str:
    return name[len('z_p_'):]

def fit_probability(R: np.ndarray, prob: np.ndarray):
    """Logistic map from the readout to the out-of-fold probability, least squares on the logit scale: (a, b, R^2 on the
    probability scale)
    """
    lp = np.log(np.clip(prob, 1e-4, 1 - 1e-4) / (1 - np.clip(prob, 1e-4, 1 - 1e-4)))
    a, b = np.polyfit(R, lp, 1)
    fit = 1 / (1 + np.exp(-(a * R + b)))
    return a, b, 1 - np.sum((prob - fit) ** 2) / np.sum((prob - prob.mean()) ** 2)

def two_group(x: np.ndarray, is_b: np.ndarray, n_boot: int, seed: int) -> dict:
    """Mann-Whitney and Cliff's delta (b vs a) with a bootstrap CI (niches.patient_tests on one column)
    """
    r = niches.patient_tests(x[:, None], is_b.astype(int), n_boot=n_boot, n_perm=0, seed=seed)
    return {"n_a": int(r["n_0"][0]), "n_b": int(r["n_1"][0]), "mean_a": r["mean_0"][0], "mean_b": r["mean_1"][0], "delta": r["delta"][0],
            "delta_lo": r["delta_lo"][0], "delta_hi": r["delta_hi"][0], "p": r["p"][0]}

# ---------------------------------------------------------------------------------------------------------------- part 1
def region_tables(I, H, lab, clin, a):
    """Per graph: region cells and burden per p, and the readout decomposition at --p (rows); the cells' region flags
    """
    zs = sorted([k for k in I.files if k.startswith('z_p_')], key=lambda k: float(p_of(k)))
    assert f'z_p_{a.p:g}' in zs, f'--p {a.p:g}: 3_1 has {[p_of(k) for k in zs]}'
    hpos = {(g, str(v)): i for i, (g, v) in enumerate(zip(H['graph'], H['vertex']))}
    idx = np.array([hpos[(g, str(v))] for g, v in zip(I['graphs'], I['vertices'])]) # 1_7 rows in the IDWS order (all present: checked by the lookup)
    w, l = H['weight'][idx], H['logit'][idx]
    graphs = np.asarray(I['graphs'])
    het = pd.read_csv(os.path.join(a.heterogeneity_dir, 'heterogeneity_graphs.csv')).set_index('graph')
    rows, region = [], {}
    for g in sorted(set(graphs), key=natural_key):
        m = graphs == g
        r = {"graph": g, "label": lab[g], "category": clin.get(g, {}).get(a.category_column, ""), "cells": int(m.sum())}
        for k in zs:
            hi = I[k][m] > a.z
            r[f"region_cells_p{p_of(k)}"], r[f"burden_p{p_of(k)}"] = int(hi.sum()), float(hi.mean())
        hi = I[f'z_p_{a.p:g}'][m] > a.z; region[g] = hi
        W, L = w[m], l[m]
        R = float(np.sum(W * L) / np.sum(W))
        ws, c = float(W[hi].sum() / W.sum()), float(np.sum(W[hi] * L[hi]) / W.sum())
        r.update({"readout": R, "mean_logit_1_8": float(het.loc[g, "mean_logit"]), "weight_share": ws, "contribution": c,
                  "R_without": (R - c) / (1 - ws) if ws < 1 else np.nan, "prob": float(het.loc[g, "prob"])})
        r.update({k: clin.get(g, {}).get(k, "") for k in a.clinical_columns})
        rows.append(r)
    A, B, r2 = fit_probability(np.array([r["readout"] for r in rows]), np.array([r["prob"] for r in rows]))
    sig = lambda x: 1 / (1 + np.exp(-(A * x + B)))
    for r in rows:
        r["prob_full"], r["prob_without"] = float(sig(r["readout"])), float(sig(r["R_without"]))
        r["flip"] = int(r["label"] == 0 and r["prob_full"] >= a.threshold and r["prob_without"] < a.threshold)
    print(f'readout -> probability: logistic fit a {A:.3f}, b {B:+.3f}, R^2 {r2:.3f}; readout vs 1_7 mean_logit max |diff| '
          f'{max(abs(r["readout"] - r["mean_logit_1_8"]) for r in rows):.3f}')
    return rows, region, zs, (A, B, r2)

def region_tests(rows, zs, a):
    """The part-1 tests (dicts; primary first)
    """
    d = pd.DataFrame(rows); d0 = d[d.label == 0]
    ab = d0[d0.category.isin([a.category_a, a.category_b])]
    is_b = (ab.category == a.category_b).values
    out = []
    def add(test, measure, kind, res, **kw):
        out.append({"test": test, "measure": measure, "kind": kind, **res, **kw})
    if len(ab) and is_b.any() and (~is_b).any():
        add(f"{a.category_b} vs {a.category_a}", f"burden_p{a.p:g}", "primary", two_group(ab[f"burden_p{a.p:g}"].values, is_b, a.n_boot, a.seed))
        for k in zs:
            if p_of(k) != f'{a.p:g}': add(f"{a.category_b} vs {a.category_a}", f"burden_p{p_of(k)}", "secondary",
                                          two_group(ab[f"burden_p{p_of(k)}"].values, is_b, a.n_boot, a.seed))
        has = ab[f"region_cells_p{a.p:g}"].values >= a.min_region_cells
        tab = [[int((has & is_b).sum()), int((~has & is_b).sum())], [int((has & ~is_b).sum()), int((~has & ~is_b).sum())]]
        add(f"{a.category_b} vs {a.category_a}", f">= {a.min_region_cells} region cells (p {a.p:g})", "secondary",
            {"n_b": int(is_b.sum()), "n_a": int((~is_b).sum()), "mean_b": tab[0][0] / max(is_b.sum(), 1), "mean_a": tab[1][0] / max((~is_b).sum(), 1),
             "p": stats.fisher_exact(tab)[1]}, odds_ratio=stats.fisher_exact(tab)[0])
    x = d0[f"burden_p{a.p:g}"].values
    part = []
    for col in a.clinical_columns:
        v = d0[col]
        num = pd.to_numeric(v, errors='coerce')
        if num.notna().sum() >= 0.8 * len(v) and num.nunique() > 5:
            ok = num.notna().values; rho, p = stats.spearmanr(x[ok], num[ok]); part.append({"test": f"{col} (Spearman)", "rho": rho, "p": p, "n": int(ok.sum())})
        else:
            gs = [x[(v.astype(str) == c).values] for c in sorted(v.astype(str).unique()) if c not in ('', 'nan') and (v.astype(str) == c).sum() >= 2]
            p = stats.kruskal(*gs).pvalue if len(gs) >= 2 and np.ptp(np.concatenate(gs)) > 0 else np.nan
            part.append({"test": f"{col} (Kruskal-Wallis, {len(gs)} groups)", "p": p, "n": int(sum(len(g) for g in gs))})
    for r, q in zip(part, bh([r["p"] for r in part])): out.append({"measure": f"burden_p{a.p:g}", "kind": "clinical (label 0)", **r, "q": q})
    rho, p = stats.spearmanr(x, d0.prob.values)
    out.append({"test": "out-of-fold probability (Spearman, label 0)", "measure": f"burden_p{a.p:g}", "kind": "impact", "rho": rho, "p": p, "n": len(d0)})
    wrong = (d0.prob.values >= a.threshold)
    if wrong.sum() >= 2 and (~wrong).sum() >= 2:
        add("misclassified vs correct (label 0)", f"burden_p{a.p:g}", "impact", two_group(x, wrong, a.n_boot, a.seed))
    return out

def region_states(rows, region, I, states, min_cells: int):
    """Per label-0 graph with enough region cells: the states of its region cells and of its other cells
    """
    graphs = np.asarray(I['graphs']); out = []
    names = sorted(set(states))
    for r in rows:
        if r["label"] != 0 or region[r["graph"]].sum() < min_cells: continue
        st = states[graphs == r["graph"]]; hi = region[r["graph"]]
        for part, m in (("region", hi), ("other", ~hi)):
            out.append({"graph": r["graph"], "category": r["category"], "cells": part, **{s: int((st[m] == s).sum()) for s in names}})
    return out

# ---------------------------------------------------------------------------------------------------------------- part 2
def neighbour_oe(N, a):
    """Per graph, hop and ordered pair (center, neighbour): observed and expected neighbour counts, log2 O/E (rows)
    """
    names = list(N['state_names']); S = len(names); hops = int(N['hops'])
    comp, sizes = N['composition'], N['ring_sizes']
    graphs, st = np.asarray(N['graphs']), np.asarray(N['states'])
    lab = dict(zip(N['graph_ids'], N['labels'].astype(int)))
    rows = []
    for g in sorted(set(graphs), key=natural_key):
        m = graphs == g
        code = np.array([names.index(s) if s in names else -1 for s in st[m]])
        n_typed = int((code >= 0).sum()); n_of = np.bincount(code[code >= 0], minlength=S)
        for h in range(hops):
            counts = comp[m][:, h * S:(h + 1) * S] * sizes[m][:, h:h + 1] # typed neighbours of each state, per cell
            for i in range(S):
                ci = code == i
                if ci.sum() < a.min_center: continue
                obs = counts[ci].sum(0); ring = sizes[m][ci, h].sum()
                for j in range(S):
                    if n_of[j] - (i == j) < a.min_neighbour: continue
                    exp = ring * (n_of[j] - (i == j)) / max(n_typed - 1, 1)
                    rows.append({"graph": g, "label": lab[g], "hop": h + 1, "center": names[i], "neighbour": names[j], "centers": int(ci.sum()),
                                 "neighbours": int(n_of[j]), "observed": float(obs[j]), "expected": float(exp),
                                 "log2_oe": float(np.log2((obs[j] + 0.5) / (exp + 0.5)))})
    return rows

def neighbour_tests(oe, cat, a):
    """Per hop and pair: enrichment (Wilcoxon), label 1 vs 0 (Mann-Whitney, Cliff's delta), categories (Kruskal-Wallis);
    BH over the primary pairs and, separately, over every pair per hop
    """
    d = pd.DataFrame(oe); primary = {tuple(p.split(':')) for p in a.pairs}
    out = []
    for (h, c, nb), s in d.groupby(["hop", "center", "neighbour"]):
        x, y = s.log2_oe.values, s.label.values
        r = {"hop": h, "center": c, "neighbour": nb, "graphs": len(s), "graphs_0": int((y == 0).sum()), "graphs_1": int((y == 1).sum()),
             "mean_log2_oe": x.mean(), "mean_0": x[y == 0].mean() if (y == 0).any() else np.nan, "mean_1": x[y == 1].mean() if (y == 1).any() else np.nan,
             "wilcoxon_p": stats.wilcoxon(x).pvalue if len(x) >= 5 and np.any(x != 0) else np.nan,
             "primary": int(h == a.hop and (c, nb) in primary)}
        r.update({k: v for k, v in two_group(x, y == 1, a.n_boot, a.seed).items() if k in ("delta", "delta_lo", "delta_hi", "p")})
        r["mw_p"] = r.pop("p")
        if cat:
            k = s.graph.map(cat); gs = [x[(k == v).values] for v in sorted(set(k)) if v and (k == v).sum() >= 2]
            r["kw_p"] = stats.kruskal(*gs).pvalue if len(gs) >= 2 and np.ptp(x) > 0 else np.nan
        out.append(r)
    t = pd.DataFrame(out)
    tests = ["wilcoxon_p", "mw_p"] + (["kw_p"] if cat else [])
    for col in tests:
        qc = col.replace('_p', '_q')
        t[qc] = np.nan
        for h, s in t.groupby("hop"): t.loc[s.index, qc] = bh(s[col].values)
        pr = t.primary == 1
        t[qc.replace('_q', '_q_primary')] = np.nan
        if pr.any(): t.loc[pr, qc.replace('_q', '_q_primary')] = bh(t.loc[pr, col].values)
    missing = primary - {(r.center, r.neighbour) for r in t[t.primary == 1].itertuples()}
    if missing: print(f'(primary pairs without enough graphs at hop {a.hop}: {sorted(missing)})')
    return t.sort_values(["primary", "hop", "mw_p"], ascending=[False, True, True])

# ---------------------------------------------------------------------------------------------------------- shared
def relative_contrasts(I, states, state: str, p: float, min_cells: int):
    """3_1's within-sample contrast of one cell state at one p, per anchor graph: D (graphs x anchors), the mean anchor
    shares of the state's cells minus those of the graph's other typed cells, so that D . u (u: the anchors' labels as
    -1 / 1) is 3_1's relative excess; graphs with >= min_cells cells of the state and of the rest (others NaN)
    """
    S = I[f'share_p_{p:g}']; cg = np.asarray(I['graphs']); ag = [str(g) for g in I['anchor_graphs']]
    D = np.full((len(ag), S.shape[1]), np.nan)
    for i, g in enumerate(ag):
        m = cg == g; t = m & (states == state); r = m & (states != state) & (states != 'unassigned')
        if t.sum() >= min_cells and r.sum() >= min_cells: D[i] = S[t].mean(0) - S[r].mean(0)
    return D

def auroc(x: np.ndarray, y: np.ndarray) -> float:
    """P(x of label 1 > x of label 0), ties half (Mann-Whitney)
    """
    return float(stats.mannwhitneyu(x[y == 1], x[y == 0]).statistic / ((y == 1).sum() * (y == 0).sum()))

def permute_within(y: np.ndarray, strata: np.ndarray, rng) -> np.ndarray:
    """y permuted within each stratum (e.g. slide)
    """
    out = y.copy()
    for k in np.unique(strata):
        i = np.flatnonzero(strata == k); out[i] = y[rng.permutation(i)]
    return out

# ---------------------------------------------------------------------------------------------------------- part 3
def exemplar_table(I, states, rows, a):
    """Per graph: mean IDWS z (the tissue-wide shift), the relative contrast of --exemplar_state (the tilt), the out-of-fold
    probability; per category (else label) the distance to the group's median, sum over the three of |percentile rank -
    0.5| (ranks within the group); candidates: correctly classified graphs with all three values
    """
    z = I[f'z_p_{a.p:g}']; cg = np.asarray(I['graphs']); ag = [str(g) for g in I['anchor_graphs']]
    u = 2 * np.asarray(I['anchor_values'], dtype=float) - 1
    e = relative_contrasts(I, states, a.exemplar_state, a.p, a.min_center) @ u
    rel = dict(zip(ag, e))
    d = pd.DataFrame([{"graph": r["graph"], "label": r["label"], "category": r["category"] or ("label 1" if r["label"] else "label 0"),
                       "cells": r["cells"], "mean_z": float(z[cg == r["graph"]].mean()), f"relative_{a.exemplar_state}": rel.get(r["graph"], np.nan),
                       "prob": r["prob"], f"burden_p{a.p:g}": r[f"burden_p{a.p:g}"]} for r in rows])
    d["correct"] = ((d.prob >= a.threshold) == (d.label == 1)).astype(int)
    F = ["mean_z", f"relative_{a.exemplar_state}", "prob"]
    d["distance"] = np.nan
    for c, s in d.groupby("category"):
        d.loc[s.index, "distance"] = ((s[F].rank() - 0.5) / len(s) - 0.5).abs().sum(1) # centred percentile: the median rank sits at 0.5
    ok = (d.correct == 1) & d[F].notna().all(1)
    d["rank_in_group"] = np.nan
    for c, s in d[ok].groupby("category"): d.loc[s.index, "rank_in_group"] = s.distance.rank(method='first')
    order = {c: i for i, c in enumerate(a.category_order)}
    return d.sort_values(["category", "rank_in_group"], key=lambda x: x.map(order).fillna(len(order)) if x.name == "category" else x)

def plot_exemplars(ex, I, H, outlines, a, ln, fpath):
    """The first exemplar per group: its IDWS z map (blue - grey - red, [-3, 3]), groups in --category_order
    """
    top = ex[ex.rank_in_group == 1]
    if not len(top): return
    xy_of = {(g, str(v)): xy for g, v, xy in zip(H['graph'], H['vertex'], H['xy'])}
    cg, verts, z = np.asarray(I['graphs']), np.asarray(I['vertices']), I[f'z_p_{a.p:g}']
    fig, axs = plt.subplots(1, len(top), figsize=(2.3 * len(top) + 0.6, 2.6), squeeze=False)
    for ax, r in zip(axs[0], top.itertuples()):
        m = cg == r.graph; v = verts[m]
        polys = outlines.get(r.graph, list(v))
        xy = None if polys is not None else np.array([xy_of[(r.graph, str(x))] for x in v])
        im = tissue_map(ax, z[m], LABEL_CMAP, -3, 3, xy=xy, polys=polys, title=f'{r.category}: {r.graph}\nprob {r.prob:.2f}')
    cb = fig.colorbar(im, ax=list(axs[0]), shrink=0.8, pad=0.02); cb.set_label(f'CPS z (α = {a.p:g})', fontsize=7); cb.ax.tick_params(labelsize=6)
    cb.ax.text(0.5, 1.02, ln[1], transform=cb.ax.transAxes, ha='center', va='bottom', fontsize=6, color=COLOR[1])
    cb.ax.text(0.5, -0.02, ln[0], transform=cb.ax.transAxes, ha='center', va='top', fontsize=6, color=COLOR[0])
    savefig(fig, fpath)

# ---------------------------------------------------------------------------------------------------------- part 4
def robustness(I, states, rows, oe, a, stratum: dict):
    """Sensitivity of the headline statistics (rows: analysis, measure, check, value, p, n): per stratum (--stratum_column,
    e.g. slide), leave one graph out (range), a permutation p with the labels permuted within strata (--n_robust_perm;
    one-sided for the relative IDWS as in 3_1, else two-sided), and per analysis: cell counts (relative IDWS), the next
    hop (neighbours), other z thresholds and z from each graph's own median (burden)
    """
    rng = np.random.default_rng(a.seed); out = []
    add = lambda an, me, ch, v, p=np.nan, n=np.nan: out.append({"analysis": an, "measure": me, "check": ch, "value": v, "p": p, "n": n})
    cg = np.asarray(I['graphs']); ag = [str(g) for g in I['anchor_graphs']]
    u = 2 * np.asarray(I['anchor_values'], dtype=float) - 1
    strata_all = np.array([stratum.get(g, "") for g in ag])
    for st in a.robust_states: # relative IDWS
        D = relative_contrasts(I, states, st, a.p, a.min_center); has = ~np.isnan(D[:, 0])
        if has.sum() < 6: continue
        e, y = D[has] @ u, (u[has] > 0).astype(int)
        A = auroc(e, y); an = "relative IDWS"; me = f'{st} (p {a.p:g}, AUROC)'
        U = np.stack([permute_within(u, strata_all, rng) for _ in range(a.n_robust_perm)], 1)
        Ap = np.array([auroc(D[has] @ U[:, b], (U[has, b] > 0).astype(int)) for b in range(U.shape[1])])
        Ap = Ap[np.isfinite(Ap)] # a draw that leaves the tested tissues with one class has no AUROC: not a valid draw
        add(an, me, "all", A, (1 + np.sum(Ap >= A - 1e-12)) / (1 + len(Ap)) if np.isfinite(A) and len(Ap) else np.nan, int(has.sum()))
        for k in sorted(set(strata_all[has])):
            w = strata_all[has] == k
            if min((y[w] == 1).sum(), (y[w] == 0).sum()) >= 2: add(an, me, f"stratum {k}", auroc(e[w], y[w]), n=int(w.sum()))
        jk = [auroc(np.delete(e, i), np.delete(y, i)) for i in range(len(e))]
        add(an, me, "leave one out: min", min(jk)); add(an, me, "leave one out: max", max(jk))
        n_cells = np.array([((cg == g) & (states == st)).sum() for g in np.array(ag)[has]])
        rho, pr = stats.spearmanr(e, n_cells); add(an, me, f"Spearman with the number of {st} cells", rho, pr, int(has.sum()))
    o = pd.DataFrame(oe) # neighbours
    for pair in a.pairs:
        c, nb = pair.split(':')
        for h in (a.hop, a.hop + 1):
            s = o[(o.hop == h) & (o.center == c) & (o.neighbour == nb)]
            if len(s) < 6: continue
            x, y, k = s.log2_oe.values, s.label.values, np.array([stratum.get(g, "") for g in s.graph])
            dl = niches.cliffs_delta(x[y == 1], x[y == 0]); an = "neighbours"; me = f'{c} -> {nb} (hop {h}, delta)'
            if h != a.hop: add(an, me, "next hop", dl, n=len(s)); continue
            dp = np.array([niches.cliffs_delta(x[yy == 1], x[yy == 0]) for yy in (permute_within(y, k, rng) for _ in range(a.n_robust_perm))])
            add(an, me, "all", dl, (1 + np.sum(np.abs(dp) >= abs(dl) - 1e-12)) / (1 + len(dp)), len(s))
            for kk in sorted(set(k)):
                w = k == kk
                if min((y[w] == 1).sum(), (y[w] == 0).sum()) >= 2: add(an, me, f"stratum {kk}", niches.cliffs_delta(x[w & (y == 1)], x[w & (y == 0)]), n=int(w.sum()))
            jk = [niches.cliffs_delta(np.delete(x, i)[np.delete(y, i) == 1], np.delete(x, i)[np.delete(y, i) == 0]) for i in range(len(x))]
            add(an, me, "leave one out: min", min(jk)); add(an, me, "leave one out: max", max(jk))
    d = pd.DataFrame(rows) # burden
    d = d[(d.label == 0) & d.category.isin([a.category_a, a.category_b])]
    if len(d) >= 6:
        zz = I[f'z_p_{a.p:g}']; isb = (d.category == a.category_b).values.astype(int); k = np.array([stratum.get(g, "") for g in d.graph])
        def burden(thr, own=False):
            return np.array([np.mean((zz[cg == g] - (np.median(zz[cg == g]) if own else 0)) > thr) for g in d.graph])
        an = "burden"; me = f'{a.category_b} vs {a.category_a} (z > {a.z:g}, p {a.p:g}, delta)'
        b = burden(a.z); dl = niches.cliffs_delta(b[isb == 1], b[isb == 0])
        dp = np.array([niches.cliffs_delta(b[yy == 1], b[yy == 0]) for yy in (permute_within(isb, k, rng) for _ in range(a.n_robust_perm))])
        add(an, me, "all", dl, (1 + np.sum(np.abs(dp) >= abs(dl) - 1e-12)) / (1 + len(dp)), len(d))
        def strata_and_jackknife(bb, mm):
            """Per stratum, Cliff's delta; leaving one graph out, the range of the delta (as for the other analyses)"""
            for kk in sorted(set(k)):
                w = k == kk
                if min((isb[w] == 1).sum(), (isb[w] == 0).sum()) >= 2: add(an, mm, f"stratum {kk}", niches.cliffs_delta(bb[w & (isb == 1)], bb[w & (isb == 0)]), n=int(w.sum()))
            jd = [niches.cliffs_delta(np.delete(bb, i)[np.delete(isb, i) == 1], np.delete(bb, i)[np.delete(isb, i) == 0]) for i in range(len(bb))]
            add(an, mm, "leave one out: min", min(jd)); add(an, mm, "leave one out: max", max(jd))
        strata_and_jackknife(b, me)
        jk = [stats.mannwhitneyu(np.delete(b, i)[np.delete(isb, i) == 1], np.delete(b, i)[np.delete(isb, i) == 0]).pvalue for i in range(len(b))]
        add(an, me, "leave one out: largest Mann-Whitney p", max(jk))
        # other thresholds and z from the graph's own median: the value on all graphs stays a check row of the main
        # measure (Mann-Whitney p, as before); each also gets its own measure with the per-stratum delta and the
        # leave-one-out range (2026-12-20, Supplementary Table 23)
        for thr in a.robust_z:
            bt = burden(thr); add(an, me, f"z > {thr:g}", niches.cliffs_delta(bt[isb == 1], bt[isb == 0]), stats.mannwhitneyu(bt[isb == 1], bt[isb == 0]).pvalue, len(d))
            strata_and_jackknife(bt, f'{a.category_b} vs {a.category_a} (z > {thr:g}, p {a.p:g}, delta)')
        bo = burden(a.z, own=True)
        add(an, me, f"z - own median > {a.z:g}", niches.cliffs_delta(bo[isb == 1], bo[isb == 0]), stats.mannwhitneyu(bo[isb == 1], bo[isb == 0]).pvalue, len(d))
        strata_and_jackknife(bo, f'{a.category_b} vs {a.category_a} (z - own median > {a.z:g}, p {a.p:g}, delta)')
    return out

# ---------------------------------------------------------------------------------------------------------------- plots
def plot_burden(rows, a, ln, tests, fpath):
    d = pd.DataFrame(rows); col = f"burden_p{a.p:g}"
    cats = [c for c in a.category_order if c in set(d.category)] or sorted(set(d.category))
    zoom = [c for c in cats if c in set(d[d.label == 0].category)]
    fig, axs = plt.subplots(1, 2, figsize=(0.7 * (len(cats) + len(zoom)) + 2.2, 2.6), gridspec_kw={"width_ratios": [len(zoom), len(cats)]})
    rng = np.random.default_rng(0)
    for ax, cs in zip(axs, (zoom, cats)):
        for i, c in enumerate(cs):
            s = d[d.category == c]
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(s)), 100 * s[col], s=14, color=[COLOR[int(l)] for l in s.label], edgecolors='w', linewidths=0.4, zorder=3)
            ax.plot([i - 0.25, i + 0.25], [100 * s[col].median()] * 2, color=DARK_GREY, lw=1.2)
        ax.set_xticks(range(len(cs))); ax.set_xticklabels(cs, fontsize=8); ax.tick_params(labelsize=7); frame(ax)
    axs[0].set_ylabel(f'{ln[1]}-like cells (%, CPS z > {a.z:g}, α = {a.p:g})', fontsize=8)
    pt = next((t for t in tests if t.get("kind") == "primary"), None)
    axs[0].set_title(f'{ln[0]}' + (f'\n{a.category_b} vs {a.category_a}: $\\delta$ {pt["delta"]:+.2f}, p {pt["p"]:.2g}' if pt else ''), fontsize=7.5)
    axs[1].set_title('All', fontsize=7.5)
    savefig(fig, fpath)

def plot_impact(rows, a, ln, fpath):
    d = pd.DataFrame([r for r in rows if r["label"] == 0]).sort_values(f"burden_p{a.p:g}")
    fig, ax = plt.subplots(figsize=(3.4, 0.16 * len(d) + 0.8))
    yy = np.arange(len(d))
    for y, r in zip(yy, d.itertuples()):
        ax.annotate('', xy=(r.prob_without, y), xytext=(r.prob_full, y), arrowprops=dict(arrowstyle='->', color=DARK_GREY, lw=0.8))
        ax.scatter([r.prob_full], [y], s=10, color=COLOR[0], zorder=3)
    refline(ax, x=a.threshold, color=DARK_GREY, lw=0.6)
    ax.set_yticks(yy); ax.set_yticklabels([f'{tissue_name(g)} ({c}, {100 * b:.1f}%)' for g, c, b in zip(d.graph, d.category, d[f"burden_p{a.p:g}"])], fontsize=5.5)
    ax.set_xlabel(f'Probability: all cells -> without the {ln[1]}-like cells', fontsize=7); ax.tick_params(axis='x', labelsize=6)
    ax.set_xlim(0, 1); frame(ax); savefig(fig, fpath)

def plot_maps(rows, region, I, H, outlines, a, ln, fpath):
    sel = [r for r in rows if r["label"] == 0 and region[r["graph"]].sum() >= a.min_region_cells]
    if not sel: return
    xy_of = {(g, str(v)): xy for g, v, xy in zip(H['graph'], H['vertex'], H['xy'])}
    graphs, verts = np.asarray(I['graphs']), np.asarray(I['vertices']) # as saved (the outlines are keyed by the original ids)
    nc = min(4, len(sel)); nr = int(np.ceil(len(sel) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(2.2 * nc, 2.3 * nr), squeeze=False)
    cmap = ListedColormap([LIGHT_GREY, COLOR[1]])
    for ax, r in zip(axs.ravel(), sel):
        m = graphs == r["graph"]; v = verts[m]
        polys = outlines.get(r["graph"], list(v))
        xy = None if polys is not None else np.array([xy_of[(r["graph"], str(x))] for x in v])
        tissue_map(ax, region[r["graph"]].astype(float), cmap, 0, 1, xy=xy, polys=polys,
                   title=f'{r["graph"]} ({r["category"]})\n{r[f"region_cells_p{a.p:g}"]} cells, prob {r["prob"]:.2f}')
    for ax in axs.ravel()[len(sel):]: ax.axis('off')
    fig.suptitle(f'{ln[0]}: {ln[1]}-like cells (red; CPS z > {a.z:g}, α = {a.p:g})', fontsize=8)
    savefig(fig, fpath)

def plot_primary(oe, t, a, ln, fpath):
    d = pd.DataFrame(oe); pr = t[t.primary == 1]
    if not len(pr): return
    fig, ax = plt.subplots(figsize=(0.9 * len(pr) + 1.2, 2.6)); rng = np.random.default_rng(0)
    for i, r in enumerate(pr.itertuples()):
        s = d[(d.hop == r.hop) & (d.center == r.center) & (d.neighbour == r.neighbour)]
        for l, off in ((0, -0.18), (1, 0.18)):
            v = s[s.label == l].log2_oe
            ax.scatter(i + off + rng.uniform(-0.08, 0.08, len(v)), v, s=10, color=COLOR[l], edgecolors='w', linewidths=0.3, zorder=3)
            ax.plot([i + off - 0.12, i + off + 0.12], [v.median()] * 2, color=DARK_GREY, lw=1.2)
    refline(ax, y=0, color=DARK_GREY, lw=0.6)
    ax.set_xticks(range(len(pr)))
    ax.set_xticklabels([f'{show(r.center)} ->\n{show(r.neighbour)}\nenrichment q {r.wilcoxon_q_primary:.2g}\nlabel q {r.mw_q_primary:.2g}' for r in pr.itertuples()], fontsize=6)
    ax.set_ylabel(f'log2 observed / expected (hop {a.hop})', fontsize=7); ax.tick_params(axis='y', labelsize=6)
    ax.scatter([], [], color=COLOR[0], s=10, label=ln[0]); ax.scatter([], [], color=COLOR[1], s=10, label=ln[1])
    ax.legend(fontsize=6, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
    frame(ax); savefig(fig, fpath)

def plot_delta(t, h, a, ln, fpath):
    s = t[t.hop == h]; names = sorted(set(s.center) | set(s.neighbour))
    D = np.full((len(names), len(names)), np.nan); Q = np.full_like(D, np.nan)
    for r in s.itertuples(): D[names.index(r.center), names.index(r.neighbour)] = r.delta; Q[names.index(r.center), names.index(r.neighbour)] = r.mw_q
    fig, ax = plt.subplots(figsize=(0.32 * len(names) + 2.4, 0.32 * len(names) + 1.2))
    im = ax.imshow(np.ma.masked_invalid(D), cmap=LABEL_CMAP, vmin=-1, vmax=1)
    jj, ii = np.where(np.nan_to_num(Q, nan=np.inf) < a.q)
    ax.scatter(ii, jj, s=20, color=DARK_GREY, edgecolors='w', linewidths=0.5)
    ax.set_xticks(range(len(names))); ax.set_xticklabels([show(n) for n in names], rotation=90, fontsize=7)
    ax.set_yticks(range(len(names))); ax.set_yticklabels([show(n) for n in names], fontsize=7)
    ax.set_xlabel('Neighbor', fontsize=8); ax.set_ylabel('Center', fontsize=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label(f"Cliff's delta of log2 O/E ({ln[1]} vs {ln[0]})", fontsize=7); cb.ax.tick_params(labelsize=6)
    ax.set_title(f'Hop {h}', fontsize=8) # dots (q < --q): in the caption
    savefig(fig, fpath)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reasoning_dir", type=str)
    p.add_argument("--idws_file", default="embeddings/idw_scores.npz", help="3_1's scores, relative to the reasoning directory")
    p.add_argument("--niches_file", default="embeddings/niches_types.npz", help="4_1's rings and states, relative to the reasoning directory")
    p.add_argument("--heterogeneity_dir", default=None, help="1_7's outputs (default <reasoning_dir>/../heterogeneity/)")
    p.add_argument("--clinical", default=None, help="CSV with graph, --category_column and the --clinical_columns")
    p.add_argument("--category_column", default="best_response")
    p.add_argument("--category_a", default="PD", help="Part 1 primary: the reference label-0 category")
    p.add_argument("--category_b", default="SD", help="Part 1 primary: the tested label-0 category")
    p.add_argument("--category_order", nargs='+', default=["PD", "SD", "PR", "CR"])
    p.add_argument("--clinical_columns", nargs='+', default=["slide", "specimen", "stage", "prior_icb", "treatment", "mutation", "sex", "age"])
    p.add_argument("--p", type=float, default=10, help="IDWS exponent of the primary analysis (3_1's p)")
    p.add_argument("--z", type=float, default=2, help="IDWS z above which a label-0 cell is label-1-like")
    p.add_argument("--min_region_cells", type=int, default=20, help="Region cells for the maps, the state table and the Fisher test")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--pairs", nargs='+', default=["T.CD4:B.cell", "T.CD8:B.cell", "T.CD4:T.CD8", "T.CD4:Mal"], help="Part 2 primary pairs center:neighbour")
    p.add_argument("--hop", type=int, default=1, help="Part 2 primary hop")
    p.add_argument("--min_center", type=int, default=20)
    p.add_argument("--min_neighbour", type=int, default=10)
    p.add_argument("--exemplar_state", default="T.CD4", help="Part 3: the state whose relative contrast enters the exemplar choice")
    p.add_argument("--robust_states", nargs='+', default=["T.CD4", "T.CD8", "T.cell", "B.cell"], help="Part 4: relative IDWS states")
    p.add_argument("--robust_z", nargs='+', type=float, default=[1.5, 2.5, 3], help="Part 4: other z thresholds of the burden")
    p.add_argument("--stratum_column", default="slide", help="Part 4: the --clinical column to stratify by")
    p.add_argument("--n_robust_perm", type=int, default=9999, help="Part 4: label permutations within strata")
    p.add_argument("--q", type=float, default=0.05)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", default=None)
    add_label_args(p); add_tissue_args(p)
    a = p.parse_args()
    rd = a.reasoning_dir
    a.heterogeneity_dir = a.heterogeneity_dir or os.path.join(os.path.dirname(os.path.normpath(rd)), 'heterogeneity')
    out = a.out_dir or os.path.join(rd, 'statistics'); plots = os.path.join(rd, 'plots'); os.makedirs(out, exist_ok=True)
    ln = label_names(a.label_names, rd)

    I = np.load(os.path.join(rd, a.idws_file)); N = np.load(os.path.join(rd, a.niches_file))
    H = np.load(os.path.join(a.heterogeneity_dir, 'heterogeneity_cells.npz'))
    assert list(N['graphs']) == list(I['graphs']) and list(np.asarray(N['vertices']).astype(str)) == list(np.asarray(I['vertices']).astype(str)), \
        '3_1 and 4_1 cell orders differ'
    lab = dict(zip(N['graph_ids'], N['labels'].astype(int)))
    clin = {}
    if a.clinical:
        c = pd.read_csv(a.clinical, dtype=str).fillna('')
        clin = {r["graph"]: r for r in c.to_dict('records')}
        miss = set(lab) - set(clin)
        assert len(miss) < len(lab), f'--clinical has none of the {len(lab)} graphs of {rd} (e.g. {sorted(lab)[0]}): the reasoning '\
            f'directory and the clinical CSV are from different datasets?'
        assert not miss, f'--clinical lacks {sorted(miss)[:5]}'
        for g, l in lab.items():
            if "label" in clin[g]: assert int(clin[g]["label"]) == l, f'{g}: label differs from --clinical'
        a.clinical_columns = [k for k in a.clinical_columns if k in c.columns]
    else:
        a.clinical_columns = []

    # part 1
    rows, region, zs, fit = region_tables(I, H, lab, clin, a)
    tests = region_tests(rows, zs, a)
    write_csv(os.path.join(out, 'regions_graphs.csv'), rows); write_csv(os.path.join(out, 'regions_tests.csv'), tests)
    write_csv(os.path.join(out, 'regions_states.csv'), region_states(rows, region, I, np.asarray(N['states']), a.min_region_cells))
    d0 = [r for r in rows if r["label"] == 0]
    print(f'Part 1: {len(d0)} {ln[0]} graphs; region cells (z > {a.z:g}, p {a.p:g}): {sum(r[f"region_cells_p{a.p:g}"] for r in d0)} of '
          f'{sum(r["cells"] for r in d0)}; graphs with >= {a.min_region_cells}: {sum(r[f"region_cells_p{a.p:g}"] >= a.min_region_cells for r in d0)}; '
          f'flips: {sum(r["flip"] for r in d0)} of {sum(r["prob_full"] >= a.threshold for r in d0)} on the {ln[1]} side')
    for t in tests:
        print('  ' + ', '.join(f'{k} {v:.3g}' if isinstance(v, (float, np.floating)) else f'{k} {v}' for k, v in t.items()))
    plot_burden(rows, a, ln, tests, os.path.join(plots, 'regions_burden'))
    plot_impact(rows, a, ln, os.path.join(plots, 'regions_impact'))
    outlines = outlines_for(rd, a)
    plot_maps(rows, region, I, H, outlines, a, ln, os.path.join(plots, 'regions_maps'))

    # part 2
    oe = neighbour_oe(N, a)
    t = neighbour_tests(oe, {g: clin[g].get(a.category_column, "") for g in clin} if clin else None, a)
    write_csv(os.path.join(out, 'neighbours_oe.csv'), oe); write_csv(os.path.join(out, 'neighbours_tests.csv'), t)
    print(f'Part 2: primary (hop {a.hop}):')
    print(t[t.primary == 1][["center", "neighbour", "graphs", "mean_0", "mean_1", "wilcoxon_q_primary", "delta", "delta_lo", "delta_hi", "mw_q_primary"]
                            + (["kw_q_primary"] if clin else [])].round(3).to_string(index=False))
    for h in sorted(set(t.hop)):
        s = t[t.hop == h]
        print(f'  hop {h}: {len(s)} pairs; enriched / depleted at q < {a.q:g}: {int(((s.wilcoxon_q < a.q) & (s.mean_log2_oe > 0)).sum())} / '
              f'{int(((s.wilcoxon_q < a.q) & (s.mean_log2_oe < 0)).sum())}; label differences: {int((s.mw_q < a.q).sum())}')
        plot_delta(t, h, a, ln, os.path.join(plots, f'neighbours_delta_hop{h}'))
    plot_primary(oe, t, a, ln, os.path.join(plots, 'neighbours_primary'))

    # part 3
    states = np.asarray(N['states'])
    ex = exemplar_table(I, states, rows, a)
    write_csv(os.path.join(out, 'idws_exemplars.csv'), ex)
    print('Part 3: exemplars (closest to their group\'s median; correctly classified):')
    print(ex[ex.rank_in_group <= 2][["category", "graph", "rank_in_group", "mean_z", f"relative_{a.exemplar_state}", "prob", "distance"]].round(3).to_string(index=False))
    plot_exemplars(ex, I, H, outlines, a, ln, os.path.join(plots, 'idws_exemplars'))

    # part 4
    stratum = {g: clin[g].get(a.stratum_column, "") for g in clin} if clin else {}
    rb = robustness(I, states, rows, oe, a, stratum)
    write_csv(os.path.join(out, 'robustness.csv'), rb)
    print(f'Part 4: robustness (strata: {a.stratum_column if stratum else "none"}; {a.n_robust_perm} permutations within strata)')
    print(pd.DataFrame(rb).round(3).to_string(index=False))
