"""Mixed CPS evidence across the clinical classes, and what the Responder-like islands of Non-responder tissue are.
Post hoc follow-up of 4_4. Units: graphs (CosMx: one FOV per
patient). No fitting; reads the outputs of 1_7 (per-cell out-of-fold evidence and the categories), 3_1 (CPS: z and the
share of each cell's similarity mass on every other graph) and 4_1 (cell states and niche types). The program parts
(3b and 4) read each cell's own expression from the OmicsGraph files (--graphs_dir, node data --key: CosMx pearson_c5,
the model's feature key); without --graphs_dir they are skipped. (2_2's cell embeddings are not used for this: their
rows are each cell's 2-hop niche pooled as a patch and head-weighted, not the cell's own profile.)

Part 1, the asymmetry between the labels. Per cell, the share of its CPS similarity mass (3_1's share_p_<p>; the cell's
own graph has share 0, every other graph equal prior weight) that falls on graphs of its own label, minus the share
expected if the similarity were uniform over the other graphs, (n_same - 1) / (n - 1). Per graph, the mean over its
cells (same_label_excess). Tested against 0 per label (Wilcoxon) and between the labels (Mann-Whitney, Cliff's delta).
A positive excess means the graph's niches resemble the other graphs of its label more than chance.

Part 2, mixed evidence per graph at every p of 3_1: the median and the SD of the CPS z over the graph's cells (z_sd, the
spread), the shares of cells with z > --z (Responder-like) and z < -z (Non-responder-like), and the mixing score, the
smaller of the two shares. Tests, Mann-Whitney with Cliff's delta (class_a minus class_b of the row: the first-named
group of the test is class_a, so median_a is its median; e.g. "SD vs PD" has class_a SD): --category_b vs --category_a within
label 0 (SD vs PD), --category_d vs --category_c within label 1 (PR vs CR), the intermediate classes (b, d) vs the
extreme ones (a, c), and Kruskal-Wallis over the four. BH over p within each (measure, test). Median z by state and
class (p = --p) is written for description.

Part 3, the Responder-like islands (4_4's region cells: label-0 cells with z > --z at p = --p), in the label-0 graphs
with >= --min_region_cells such cells:
    PR vs CR    per island cell, the share of its similarity mass on the label-1 graphs that falls on --category_d (PR)
                graphs, against the share expected under equal weights (n_PR / n_label1). Per graph, the mean over its
                island immune cells; the mean over graphs is compared with a null that permutes the PR / CR categories
                among the label-1 graphs (--n_perm), and the same quantity is reported for the graph's other immune
                cells and for the immune cells of the PR and CR graphs themselves (reference).
    Niches      the share of island cells in each niche type of 4_1, against the graph's other cells.
    Programs    (--graphs_dir) per cell the mean of the gene-standardized expression (--key) over each program's genes (PROGRAMS; genes absent
                from the panel are dropped and listed). Per graph, island T cells (T.CD4, T.CD8, T.cell) against the
                graph's other T cells, and malignant cells near the island (within --near_hops hops of an island cell on
                the symmetric k-NN graph of the positions, k = --knn, not island cells themselves) against malignant
                cells far from it (>= --far_hops hops); paired Wilcoxon over graphs with the median paired difference.
                The same programs for T cells and malignant cells of each class are reported for reference.
Part 0, the out-of-fold prediction by best response (1_7's heterogeneity_graphs.csv): the probability of --category_b
against --category_a (SD vs PD) and of --category_c against --category_d (CR vs PR), Mann-Whitney with Cliff's delta and
a bootstrap 95% CI over graphs; and the class medians of 1_7's mixing index. Written to prediction_classes_tests.csv
(class_a / class_b: the classes of median_a / median_b; delta = class_a minus class_b).

Part 4 (--graphs_dir), the continuum without the CPS. Cytotoxic cells: T and NK cells whose cytotoxic program score is
in the top --cyto_quantile of all T and NK cells; patch cells: cytotoxic cells with >= --patch_min other cytotoxic
cells within --near_hops hops. Per graph: the share of T / NK cells that are cytotoxic, the share in patches, and the
programs of the malignant cells near a patch (within --near_hops hops of a patch cell) against those far from any
patch (>= --far_hops hops), as paired differences. Tests across the classes as in part 2, and (near - far) of the
malignant IFN-gamma and MHC class I programs, label 1 against SD. Every selection here is by expression and position
only, not by the model.
Caveats, stated in the outputs: the islands are defined by the CPS of a representation that contains the cell's own
profile, so the island T-cell programs are partly selected; the near malignant cells are selected by position only. The
CPS comes from the combined model (in-sample, 3_1). Transcript spillover between neighbouring cells can move T-cell
genes into adjacent malignant cells. All tests here are post hoc and descriptive.

Outputs (--out_dir, default <reasoning_dir>/statistics/):
    mixed_evidence_graphs.csv       per graph and p: label, category, cells, same_label_excess, z_median, z_sd, frac_hi,
                                    frac_lo, mixing
    mixed_evidence_tests.csv        part 1 and part 2 tests
    mixed_evidence_states.csv       median z by state and class (p = --p)
    islands_graphs.csv              per island graph: island cells, island immune cells, PR share (island, other immune),
                                    program scores (island / other T cells; near / far malignant cells)
    islands_tests.csv               part 3 tests (PR share null; paired program tests; niche shares)
    islands_reference.csv           per class: PR share of immune cells, program medians of T cells and malignant cells
    prediction_classes_tests.csv    part 0: the out-of-fold probability by best response, mixing-index class medians
    continuum_graphs.csv            (--graphs_dir) per graph: cytotoxic and patch shares, malignant programs near / far
    continuum_tests.csv             (--graphs_dir) part 4 tests

Usage (from the repository root):
    python3 scripts/4_6_cps_mixed_evidence.py outputs/CosMx/reasoning/ --heterogeneity_dir outputs/CosMx/heterogeneity/
        [--graphs_dir data/CosMx/graphs/ --key pearson_c5] [--p 10] [--z 2] [--min_region_cells 20] [--n_perm 10000]
"""
import os, argparse

import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from sklearn.neighbors import NearestNeighbors

IMMUNE = ["T.CD4", "T.CD8", "T.cell", "B.cell", "NK", "Macrophage"]
T_CELLS = ["T.CD4", "T.CD8", "T.cell"]
PROGRAMS = {  # literature programs; genes missing from the panel are dropped (and listed in the outputs)
    "cytotoxic": ["GZMA", "GZMB", "GZMH", "GZMK", "PRF1", "GNLY", "NKG7"],
    "IFN-gamma (Ayers 6)": ["IFNG", "STAT1", "CXCL9", "CXCL10", "IDO1", "HLA-DRA"],
    "exhaustion / checkpoint": ["PDCD1", "LAG3", "HAVCR2", "TIGIT", "CTLA4", "TOX"],
    "memory / naive": ["SELL", "IL7R", "CCR7"],
    "MHC class I": ["HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1"],
    "MHC class II": ["HLA-DRA", "HLA-DRB1", "HLA-DPA1", "CD74"],
    "PD-L1 / IFN signaling": ["CD274", "JAK1", "JAK2", "STAT1"],
    # IFN-gamma response genes that malignant cells induce themselves, without the immune-expressed IFNG, CXCL9/10, IDO1
    # and HLA class II of the Ayers set (the panel lacks IRF1, GBP1-5, PSMB8/9)
    "IFN-gamma response, tumor-intrinsic": ["STAT1", "CIITA", "TAP1", "TAP2", "B2M", "HLA-A", "HLA-B", "HLA-C", "HLA-E", "ICAM1"],
    "STAT1 / CIITA": ["STAT1", "CIITA"],
    "proliferation": ["MKI67"],
}

def cliff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float((a[:, None] > b).mean() - (a[:, None] < b).mean()) if len(a) and len(b) else np.nan

def mw(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return stats.mannwhitneyu(a, b).pvalue if len(a) > 1 and len(b) > 1 else np.nan

def bh(p):
    p = np.asarray(p, float); q = np.full_like(p, np.nan); ok = ~np.isnan(p)
    if ok.any():
        o = np.argsort(p[ok]); r = p[ok][o] * ok.sum() / np.arange(1, ok.sum() + 1)
        q[np.where(ok)[0][o]] = np.minimum.accumulate(r[::-1])[::-1].clip(max=1)
    return q

def load(a):
    I = np.load(os.path.join(a.reasoning_dir, "embeddings", "idw_scores.npz"), allow_pickle=True)
    N = np.load(os.path.join(a.reasoning_dir, "embeddings", "niches_types.npz"), allow_pickle=True)
    H = np.load(os.path.join(a.heterogeneity_dir, "heterogeneity_cells.npz"), allow_pickle=True)
    G = pd.read_csv(os.path.join(a.heterogeneity_dir, "heterogeneity_graphs.csv")).set_index("graph")
    key = lambda g, v: pd.Index([f"{x}|{y}" for x, y in zip(g, np.asarray(v).astype(str))])
    k_idw = key(I["graphs"], I["vertices"])
    assert k_idw.equals(key(N["graphs"], N["vertices"])), "3_1 and 4_1 cells differ"
    cells = pd.DataFrame({"graph": I["graphs"], "state": N["states"], "niche": N["niche"]}, index=k_idw)
    h = pd.DataFrame({"x": H["xy"][:, 0], "y": H["xy"][:, 1], "logit": H["logit"]}, index=key(H["graph"], H["vertex"]))
    cells = cells.join(h, how="left")
    cells["label"] = cells.graph.map(G.label); cells["category"] = cells.graph.map(G.category)
    ps = [int(p) if float(p).is_integer() else float(p) for p in I["p"]] # 10 -> "10", 0.5 -> "0.5": the keys 3_1 writes (:g)
    for p in ps: cells[f"z_{p}"] = I[f"z_p_{p:g}"]
    return I, cells, G, ps, list(I["anchor_graphs"])

def expression(a, index):
    """Each cell's own expression (node data --key of the OmicsGraph files), gene-standardized over all cells; None
    without --graphs_dir"""
    if not a.graphs_dir: return None
    from SORBET.reasoning import niches
    from SORBET.data_handling import graph_files
    files = {niches.graph_id(f): f for f in graph_files(a.graphs_dir)}
    blocks, markers = [], None
    gids = pd.Index(index.str.split("|").str[0]).unique()
    for g in gids:
        G = niches.read_graph_h5(os.path.join(a.graphs_dir, files[g]), [a.key]); mk, V = G[a.key]
        markers = markers or mk; assert mk == markers, f"{g}: other markers than the first graph"
        blocks.append(pd.DataFrame(np.asarray(V, np.float32), index=[f"{g}|{niches.vertex_key(v)}" for v in G["vertices"]], columns=mk))
    X = pd.concat(blocks).reindex(index)
    assert X.notna().all(axis=1).mean() > 0.99, "cells of 3_1 missing from the graph files"
    return (X - X.mean()) / X.std(ddof=0).replace(0, np.nan)

def program_scores(Xs):
    out, used = {}, {}
    for name, genes in PROGRAMS.items():
        g = [x for x in genes if x in Xs.columns]; used[name] = (g, [x for x in genes if x not in Xs.columns])
        if g: out[name] = Xs[g].mean(axis=1)
    return pd.DataFrame(out), used

def hops_from(graph_cells, seeds, k):
    xy = graph_cells[["x", "y"]].values
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(xy))).fit(xy); _, idx = nn.kneighbors(xy)
    r = np.repeat(np.arange(len(xy)), idx.shape[1] - 1); c = idx[:, 1:].ravel()
    A = csr_matrix((np.ones(len(r)), (r, c)), shape=(len(xy), len(xy))); A = ((A + A.T) > 0).astype(float)
    s = np.where(seeds)[0]
    return shortest_path(A, unweighted=True, indices=s).min(axis=0) if len(s) else np.full(len(xy), np.inf)

def continuum(a, cells, P, G):
    """Part 4: cytotoxic T / NK cells, their patches, and the malignant programs near them (module docstring)"""
    cy = cells.state.isin(T_CELLS + ["NK"]); thr = P.loc[cy, "cytotoxic"].quantile(1 - a.cyto_quantile)
    rows = []
    for g, x in cells.groupby("graph"):
        isc = (x.state.isin(T_CELLS + ["NK"]) & (P.loc[x.index, "cytotoxic"] >= thr)).values
        r = {"graph": g, "label": int(G.label[g]), "category": G.category[g], "t_nk": int(x.state.isin(T_CELLS + ["NK"]).sum()),
             "cytotoxic_share": isc.sum() / max(1, x.state.isin(T_CELLS + ["NK"]).sum())}
        if isc.sum() > a.patch_min:
            xy = x[["x", "y"]].values; nn = NearestNeighbors(n_neighbors=a.knn + 1).fit(xy); _, idx = nn.kneighbors(xy)
            rr = np.repeat(np.arange(len(xy)), a.knn); A = csr_matrix((np.ones(len(rr)), (rr, idx[:, 1:].ravel())), shape=(len(xy),) * 2)
            A = ((A + A.T) > 0).astype(float); s_ = np.where(isc)[0]
            D = shortest_path(A, unweighted=True, indices=s_)
            close = (D[:, s_] <= a.near_hops).sum(1) - 1; patch = np.zeros(len(xy), bool); patch[s_[close >= a.patch_min]] = True
            r["patch_share"] = patch.sum() / max(1, x.state.isin(T_CELLS + ["NK"]).sum())
            if patch.any():
                hop = D[np.isin(s_, np.where(patch)[0])].min(0); mal = (x.state == "Mal").values
                near, far = mal & (hop >= 1) & (hop <= a.near_hops), mal & (hop >= a.far_hops)
                r["near_malignant"], r["far_malignant"] = int(near.sum()), int(far.sum())
                for pn in P.columns:
                    if near.sum() >= 5 and far.sum() >= 5: r[f"Mal near-far | {pn}"] = P.loc[x.index[near], pn].mean() - P.loc[x.index[far], pn].mean()
        else: r["patch_share"] = 0.0
        for pn in P.columns:
            r[f"Mal | {pn}"] = P.loc[x.index[(x.state == "Mal").values], pn].mean(); r[f"T | {pn}"] = P.loc[x.index[x.state.isin(T_CELLS).values], pn].mean()
        rows.append(r)
    CG = pd.DataFrame(rows); t = []
    a_, b_, c_, d_ = a.category_a, a.category_b, a.category_c, a.category_d
    measures = ["cytotoxic_share", "patch_share"] + [c for c in CG.columns if c.startswith(("Mal |", "T |", "Mal near-far |"))]
    for m in measures:
        v = lambda cs: CG[m][CG.category.isin(cs)].dropna()
        for name, A_, B_ in [(f"{b_} vs {a_}", [b_], [a_]), (f"{d_} vs {c_}", [d_], [c_]), (f"{d_}+{c_} vs {b_}", [d_, c_], [b_]), (f"label 1 vs label 0", [c_, d_], [a_, b_])]:
            t.append({"measure": m, "test": name, "class_a": "+".join(A_), "class_b": "+".join(B_), "n_a": len(v(A_)), "n_b": len(v(B_)), "median_a": v(A_).median(), "median_b": v(B_).median(),
                      "delta": cliff(v(A_), v(B_)), "pvalue": mw(v(A_), v(B_))})
        if m.startswith("Mal near-far"):
            for k_ in (a_, b_, d_, c_):
                w = v([k_]); t.append({"measure": m, "test": f"{k_}: near vs far (Wilcoxon)", "n_a": len(w), "median_a": w.median(),
                                       "pvalue": stats.wilcoxon(w).pvalue if len(w) > 1 and (w != 0).any() else np.nan})
        t.append({"measure": m, "test": "Kruskal-Wallis, four classes", "n_a": int(CG[m].notna().sum()),
                  "pvalue": stats.kruskal(*[v([k_]) for k_ in (a_, b_, d_, c_)]).pvalue if all(len(v([k_])) > 1 for k_ in (a_, b_, d_, c_)) else np.nan})
    CT = pd.DataFrame(t); CT["q"] = np.nan
    for _, i in CT.groupby("test").groups.items(): CT.loc[i, "q"] = bh(CT.loc[i, "pvalue"])
    return CG, CT

def prediction_classes(a, G):
    """Part 0 (module docstring)"""
    rng = np.random.default_rng(a.seed); rows = []
    for x_, y_ in [(a.category_b, a.category_a), (a.category_c, a.category_d)]:
        A, B = G.prob[G.category == x_].values, G.prob[G.category == y_].values
        boot = [cliff(rng.choice(A, len(A)), rng.choice(B, len(B))) for _ in range(2000)]
        rows.append({"test": f"probability, {x_} vs {y_}", "class_a": x_, "class_b": y_, "n_a": len(A), "n_b": len(B), "median_a": np.median(A), "median_b": np.median(B),
                     "delta": cliff(A, B), "delta_lo": np.percentile(boot, 2.5), "delta_hi": np.percentile(boot, 97.5), "pvalue": mw(A, B)})
    for k in (a.category_a, a.category_b, a.category_d, a.category_c):
        rows.append({"test": f"mixing index, median {k}", "class_a": k, "n_a": int((G.category == k).sum()), "median_a": G.mixing[G.category == k].median()})
    return pd.DataFrame(rows)

def main(a):
    I, cells, G, ps, anchors = load(a)
    lab = G.label.reindex(anchors).values; cat = G.category.reindex(anchors).values
    a_, b_, c_, d_ = a.category_a, a.category_b, a.category_c, a.category_d
    tests, rows = [], []
    # part 1: same-label excess of the similarity mass (per p)
    for p in ps:
        S = I[f"share_p_{p}"]; n = len(anchors)
        same = (lab[None, :] == cells.label.values[:, None])
        cells[f"same_{p}"] = (S * same).sum(1) - (np.where(cells.label.values == 1, (lab == 1).sum(), (lab == 0).sum()) - 1) / (n - 1)
    # part 2: per graph summaries
    for g, x in cells.groupby("graph"):
        for p in ps:
            z = x[f"z_{p}"]; hi, lo = (z > a.z).mean(), (z < -a.z).mean()
            rows.append({"graph": g, "p": p, "label": int(G.label[g]), "category": G.category[g], "cells": len(x),
                         "same_label_excess": x[f"same_{p}"].mean(), "z_median": z.median(), "z_sd": z.std(),
                         "frac_hi": hi, "frac_lo": lo, "mixing": min(hi, lo)})
    D = pd.DataFrame(rows)
    for p in ps:
        d = D[D.p == p]
        for l in (0, 1):
            v = d.same_label_excess[d.label == l]
            tests.append({"part": "asymmetry", "measure": "same_label_excess", "p": p, "test": f"label {l} vs 0 (Wilcoxon)",
                          "n_a": len(v), "median_a": v.median(), "pvalue": stats.wilcoxon(v).pvalue})
        v1, v0 = d.same_label_excess[d.label == 1], d.same_label_excess[d.label == 0]
        tests.append({"part": "asymmetry", "measure": "same_label_excess", "p": p, "test": "label 1 vs label 0", "class_a": "label 1", "class_b": "label 0", "n_a": len(v1),
                      "n_b": len(v0), "median_a": v1.median(), "median_b": v0.median(), "delta": cliff(v1, v0), "pvalue": mw(v1, v0)})
        for m in ("z_sd", "mixing"):
            grp = lambda cs: d[m][d.category.isin(cs)]
            for name, A_, B_ in [(f"{b_} vs {a_}", [b_], [a_]), (f"{d_} vs {c_}", [d_], [c_]), (f"{b_}+{d_} vs {a_}+{c_}", [b_, d_], [a_, c_])]:
                tests.append({"part": "mixed evidence", "measure": m, "p": p, "test": name, "class_a": "+".join(A_), "class_b": "+".join(B_), "n_a": len(grp(A_)), "n_b": len(grp(B_)),
                              "median_a": grp(A_).median(), "median_b": grp(B_).median(), "delta": cliff(grp(A_), grp(B_)), "pvalue": mw(grp(A_), grp(B_))})
            tests.append({"part": "mixed evidence", "measure": m, "p": p, "test": "Kruskal-Wallis, four classes", "n_a": len(d),
                          "pvalue": stats.kruskal(*[grp([k]) for k in (a_, b_, d_, c_)]).pvalue})
    T = pd.DataFrame(tests)
    T["q_over_p"] = np.nan
    for _, i in T.groupby(["measure", "test"]).groups.items(): T.loc[i, "q_over_p"] = bh(T.loc[i, "pvalue"])
    st = cells.groupby(["state", "category"])[f"z_{a.p}"].median().unstack()[[a_, b_, d_, c_]]

    # part 3: islands
    zc = f"z_{a.p}"; S = I[f"share_p_{a.p}"]
    resp = lab == 1; is_pr = resp & (cat == d_); base = is_pr.sum() / resp.sum()
    def pr_share(mask, prm=is_pr):
        m = S[mask][:, resp]; tot = m.sum(1)
        return pd.Series(np.where(tot > 0, S[mask][:, prm].sum(1) / np.where(tot > 0, tot, 1), np.nan), index=cells.index[mask])
    cells["island"] = (cells.label == 0) & (cells[zc] > a.z)
    counts = cells[cells.island].groupby("graph").size(); ig = counts[counts >= a.min_region_cells].index
    Xs = expression(a, cells.index)
    P, used = program_scores(Xs) if Xs is not None else (pd.DataFrame(index=cells.index), {})
    imm = cells.state.isin(IMMUNE); tcell = cells.state.isin(T_CELLS); mal = cells.state == "Mal"
    gi, island_pr = [], {}
    for g in ig:
        x = cells[cells.graph == g]; inside = x.island.values
        hop = hops_from(x, inside, a.knn)
        near = (hop >= 1) & (hop <= a.near_hops) & (x.state.values == "Mal"); far = (hop >= a.far_hops) & (x.state.values == "Mal")
        m_isl = (cells.graph == g) & cells.island & imm; m_oth = (cells.graph == g) & ~cells.island & imm
        r = {"graph": g, "category": G.category[g], "cells": len(x), "island_cells": int(inside.sum()), "island_immune": int(m_isl.sum()),
             "island_malignant": int((cells.island & mal & (cells.graph == g)).sum()), "near_malignant": int(near.sum()), "far_malignant": int(far.sum()),
             "pr_share_island": pr_share(m_isl.values).mean(), "pr_share_other_immune": pr_share(m_oth.values).mean()}
        island_pr[g] = m_isl.values
        ti = (cells.graph == g) & cells.island & tcell; to = (cells.graph == g) & ~cells.island & tcell
        xi = x.index
        for pn in P.columns: # empty without --graphs_dir
            r[f"T island | {pn}"] = P.loc[ti, pn].mean(); r[f"T other | {pn}"] = P.loc[to, pn].mean()
            r[f"Mal near | {pn}"] = P.loc[xi[near], pn].mean(); r[f"Mal far | {pn}"] = P.loc[xi[far], pn].mean()
        for k_ in sorted(cells.niche.unique()):
            r[f"niche N{k_} island"] = (x.niche[inside] == k_).mean(); r[f"niche N{k_} other"] = (x.niche[~inside] == k_).mean()
        gi.append(r)
    GI = pd.DataFrame(gi); it = []
    # PR share: permutation null over the PR / CR categories of the label-1 graphs
    obs = GI.pr_share_island.mean(); rng = np.random.default_rng(a.seed); null = []
    ridx = np.where(resp)[0]; npr = is_pr.sum()
    for _ in range(a.n_perm):
        prm = np.zeros_like(is_pr); prm[rng.choice(ridx, npr, replace=False)] = True
        null.append(np.nanmean([pr_share(island_pr[g], prm).mean() for g in ig]))
    null = np.asarray(null)
    it.append({"test": f"island immune cells: share of label-1 similarity on {d_} graphs", "n": len(GI), "observed": obs, "expected": base,
               "null_mean": null.mean(), "null_sd": null.std(), "pvalue": (1 + (np.abs(null - null.mean()) >= abs(obs - null.mean())).sum()) / (1 + len(null))})
    w = GI.pr_share_island - GI.pr_share_other_immune
    it.append({"test": f"island vs other immune cells of the same graph: {d_} share", "n": len(GI), "observed": w.median(),
               "pvalue": stats.wilcoxon(w).pvalue if len(w) > 1 else np.nan})
    for pn in P.columns:
        for lab_, A_, B_ in [("T cells, island vs other", "T island", "T other"), ("malignant cells, near vs far", "Mal near", "Mal far")]:
            dd = (GI[f"{A_} | {pn}"] - GI[f"{B_} | {pn}"]).dropna()
            it.append({"test": f"{lab_}: {pn}", "n": len(dd), "observed": dd.median(), "genes": " ".join(used[pn][0]),
                       "pvalue": stats.wilcoxon(dd).pvalue if len(dd) > 1 and (dd != 0).any() else np.nan})
    for k_ in sorted(cells.niche.unique()):
        dd = GI[f"niche N{k_} island"] - GI[f"niche N{k_} other"]
        it.append({"test": f"niche N{k_}: share of island cells vs other cells", "n": len(dd), "observed": dd.median(),
                   "pvalue": stats.wilcoxon(dd).pvalue if (dd != 0).any() else np.nan})
    IT = pd.DataFrame(it)
    for prefix in ("T cells", "malignant", "niche"):
        m = IT.test.str.startswith(prefix); IT.loc[m, "q"] = bh(IT.loc[m, "pvalue"])
    # reference per class
    ref = []
    for k_ in (a_, b_, d_, c_):
        m = (cells.category == k_)
        rr = {"category": k_, "pr_share_immune": pr_share((m & imm).values).groupby(cells.graph[(m & imm).values]).mean().median()}
        for pn in P.columns:
            rr[f"T | {pn}"] = P.loc[m & tcell, pn].groupby(cells.graph[m & tcell]).mean().median()
            rr[f"Mal | {pn}"] = P.loc[m & mal, pn].groupby(cells.graph[m & mal]).mean().median()
        ref.append(rr)
    CG, CT = continuum(a, cells, P, G) if len(P.columns) else (None, None)
    out = a.out_dir; os.makedirs(out, exist_ok=True)
    PC = prediction_classes(a, G); PC.to_csv(os.path.join(out, "prediction_classes_tests.csv"), index=False, float_format="%.4g"); print(PC.round(3).to_string(index=False))
    if CG is not None:
        CG.to_csv(os.path.join(out, "continuum_graphs.csv"), index=False, float_format="%.4g")
        CT.to_csv(os.path.join(out, "continuum_tests.csv"), index=False, float_format="%.4g")
        with pd.option_context("display.width", 200, "display.max_columns", 30): print(CT.round(4).to_string(index=False))
    D.to_csv(os.path.join(out, "mixed_evidence_graphs.csv"), index=False, float_format="%.4g")
    T.to_csv(os.path.join(out, "mixed_evidence_tests.csv"), index=False, float_format="%.4g")
    st.to_csv(os.path.join(out, "mixed_evidence_states.csv"), float_format="%.4g")
    GI.to_csv(os.path.join(out, "islands_graphs.csv"), index=False, float_format="%.4g")
    IT.to_csv(os.path.join(out, "islands_tests.csv"), index=False, float_format="%.4g")
    pd.DataFrame(ref).to_csv(os.path.join(out, "islands_reference.csv"), index=False, float_format="%.4g")
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.max_colwidth", 70):
        print(T[T.p == a.p].round(4).to_string(index=False)); print(st.round(2)); print(IT.round(4).to_string(index=False))
        print(pd.DataFrame(ref).round(3).T)
    print("program genes (used / missing):", {k: v for k, v in used.items()})

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reasoning_dir"); p.add_argument("--heterogeneity_dir", required=True)
    p.add_argument("--p", type=lambda s: int(float(s)) if float(s).is_integer() else float(s), default=10, help="CPS exponent (one of 3_1's)")
    p.add_argument("--z", type=float, default=2.0)
    p.add_argument("--min_region_cells", type=int, default=20)
    p.add_argument("--category_a", default="PD"); p.add_argument("--category_b", default="SD")
    p.add_argument("--category_c", default="CR"); p.add_argument("--category_d", default="PR")
    p.add_argument("--knn", type=int, default=6); p.add_argument("--near_hops", type=int, default=2); p.add_argument("--far_hops", type=int, default=5)
    p.add_argument("--n_perm", type=int, default=10000); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--graphs_dir", default=None, help="OmicsGraph files (each cell's own expression): parts 3b and 4; skipped without")
    p.add_argument("--key", default="pearson_c5", help="Node data key of the expression (CosMx: the model's feature key)")
    p.add_argument("--cyto_quantile", type=float, default=0.1); p.add_argument("--patch_min", type=int, default=2)
    p.add_argument("--out_dir", default=None)
    a = p.parse_args(); a.out_dir = a.out_dir or os.path.join(a.reasoning_dir, "statistics")
    main(a)
