"""Where in the tissue the model reads the label: the out-of-fold subgraph scores of 1_7, by niche type and cell type.

Joins 1_7's per-cell out-of-fold logits (heterogeneity_cells.npz: each cell's subgraph logit, averaged over the seeds
and repeats; no model is refit) with the niche types and cell states of 4_1 (niches_types.npz). Per niche type and per
cell type it reports
    tissues           the tissues holding it (at least --min_cells of its cells; default 20, the rule of 3_1 and 4_2)
    auroc             AUROC of the label against its cells' mean out-of-fold logit per tissue
    signed            the mean over tissues of (its mean logit - the tissue's mean logit), signed by the tissue's label
                      (+1 for label 1, -1 for label 0): positive when it reads the tissue's own label more strongly
                      than the rest of the tissue
    signed_1, signed_0, p_1, p_0   the same per label (unsigned difference, Wilcoxon signed-rank p)
    frac_signed_pos   share of tissues with a positive signed difference
    p_signed          Wilcoxon signed-rank p over tissues (two-sided)
The core niche type is the one with the largest share of --core_state center cells. Its test is repeated on the niche
types of every k-means seed found (niches_types_seed<s>.npz; 4_1 --tag _seed<s>). The analysis is descriptive: the
niche types are label-free, but the comparison was chosen after the fit.

With the sCCA variates of 5_3 (statistics/scca_variates.npz), per component and side (u: the cell's own markers;
v: the subgraph representation):
    rho_1, rho_0      median over tissues of the within-tissue Spearman correlation of the variate with the cell's
                      out-of-fold logit, per label
    signed, p_signed  that correlation signed by the tissue's label, its median and Wilcoxon p over tissues: positive
                      when the component's positive pole carries the tissue's own label evidence
    p_label           Mann-Whitney p of rho between the labels
    core_auroc, core_p    AUROC (and Mann-Whitney p) of the label against the core niche's mean variate per tissue
    core_rho_score, core_p_score   Spearman correlation over tissues of the core's mean variate with its mean logit

Outputs (in <root>/reasoning/statistics/):
    evidence_by_niche_types.csv     scope niche | state | seed (the core niche type per seed), with the columns above
    evidence_scca_alignment.csv     with the sCCA variates only

Usage (from the repository root):
    python3 scripts/4_8_evidence_by_niche.py outputs/IMC [--core_state Tumour]
    python3 scripts/4_8_evidence_by_niche.py outputs/CosMx --core_state Mal
    python3 scripts/4_8_evidence_by_niche.py outputs/CODEX --core_state "tumor cells"
--heterogeneity_dir points at another 1_7 output with the same cells (e.g. of another run of the model).
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score


def load(root, het_dir, niche_file):
    """Per cell: graph, vertex, out-of-fold logit, cell state, niche type, label, signed difference from the tissue."""
    h = np.load(os.path.join(het_dir, "heterogeneity_cells.npz"), allow_pickle=True)
    n = np.load(os.path.join(root, "reasoning", "embeddings", niche_file), allow_pickle=True)
    c = pd.DataFrame({"graph": h["graph"].astype(str), "vertex": h["vertex"].astype(str), "logit": h["logit"]})
    m = pd.DataFrame({"graph": n["graphs"].astype(str), "vertex": n["vertices"].astype(str), "state": n["states"].astype(str),
                      "niche": n["niche"]})
    d = c.merge(m, on=["graph", "vertex"], how="inner")
    if len(d) != len(c):
        raise SystemExit(f"{len(c) - len(d)} cells of {het_dir} have no niche type in {niche_file}: not the same cells")
    labels = dict(zip(n["graph_ids"].astype(str), n["labels"].astype(int)))
    d["label"] = d.graph.map(labels)
    d["rel"] = d.logit - d.groupby("graph").logit.transform("mean")
    d["signed"] = np.where(d.label == 1, 1, -1) * d.rel
    return d, labels


def wilcoxon_p(x):
    x = np.asarray(x, float)
    return stats.wilcoxon(x).pvalue if len(x) > 5 and np.any(x != 0) else np.nan


def table(d, labels, key, min_cells=20):
    rows = []
    for k, g in d.groupby(key):
        n = g.groupby("graph").size()
        g = g[g.graph.isin(n.index[n >= min_cells])]
        if g.empty: continue
        mean = g.groupby("graph").logit.mean()
        rel = g.groupby("graph").rel.mean()
        signed = g.groupby("graph").signed.mean()
        y = np.array([labels[t] for t in mean.index])
        row = {"key": k, "tissues": len(mean),
               "auroc": roc_auc_score(y, mean) if len(set(y)) == 2 else np.nan,
               "signed": signed.mean(), "frac_signed_pos": (signed > 0).mean(), "p_signed": wilcoxon_p(signed)}
        for lab in (1, 0):
            r = rel[y == lab]
            row[f"tissues_{lab}"] = len(r)
            row[f"rel_{lab}"] = r.mean() if len(r) else np.nan
            row[f"p_{lab}"] = wilcoxon_p(r)
        rows.append(row)
    return pd.DataFrame(rows)


def core_niche(d, core_state):
    share = d.groupby("niche").state.apply(lambda s: (s == core_state).mean())
    if share.max() == 0:
        raise SystemExit(f"no center cell has the state {core_state!r} (states: {sorted(d.state.unique())})")
    return int(share.idxmax()), float(share.max())


def scca_alignment(root, d, labels, core, min_cells=20):
    f = os.path.join(root, "reasoning", "statistics", "scca_variates.npz")
    if not os.path.exists(f):
        return None
    z = np.load(f, allow_pickle=True)
    key = pd.DataFrame({"graph": z["graphs"].astype(str), "vertex": z["vertices"].astype(str)})
    rows = []
    for side in ("u", "v"):
        V = pd.concat([key, pd.DataFrame(z[side], columns=[f"C{i + 1}" for i in range(z[side].shape[1])])], axis=1)
        x = d.merge(V, on=["graph", "vertex"], how="inner")
        if len(x) != len(d):
            raise SystemExit(f"{len(d) - len(x)} cells have no sCCA variate: not the same cells")
        for comp in V.columns[2:]:
            r = x.groupby("graph").apply(lambda g: stats.spearmanr(g[comp], g.logit).correlation, include_groups=False).dropna()
            y = np.array([labels[t] for t in r.index])
            s = np.where(y == 1, 1, -1) * r.to_numpy()
            xc = x[x.niche == core]; nc = xc.groupby("graph").size()
            c = xc[xc.graph.isin(nc.index[nc >= min_cells])].groupby("graph")[[comp, "logit"]].mean()
            yc = np.array([labels[t] for t in c.index])
            rows.append({"component": comp, "side": side, "tissues": len(r),
                         "rho_1": np.median(r[y == 1]), "rho_0": np.median(r[y == 0]),
                         "signed": np.median(s), "p_signed": wilcoxon_p(s),
                         "p_label": stats.mannwhitneyu(r[y == 1], r[y == 0]).pvalue,
                         "core_tissues": len(c), "core_auroc": roc_auc_score(yc, c[comp]),
                         "core_p": stats.mannwhitneyu(c[comp][yc == 1], c[comp][yc == 0]).pvalue,
                         "core_rho_score": stats.spearmanr(c[comp], c.logit).correlation,
                         "core_p_score": stats.spearmanr(c[comp], c.logit).pvalue})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("root", help="outputs/<DATASET>")
    p.add_argument("--heterogeneity_dir", default=None, help="1_7 output (default <root>/heterogeneity)")
    p.add_argument("--core_state", default="Tumour", help="Cell state whose niche type is the core (largest share of center cells)")
    p.add_argument("--min_cells", type=int, default=20, help="Cells of a niche type or cell type for a tissue to hold it (as 3_1, 4_2)")
    a = p.parse_args()
    het = a.heterogeneity_dir or os.path.join(a.root, "heterogeneity")
    out = os.path.join(a.root, "reasoning", "statistics")

    d, labels = load(a.root, het, "niches_types.npz")
    tissue = d.groupby("graph").logit.mean()
    print(f"{len(d)} cells, {len(tissue)} tissues; AUROC of the tissue's mean cell logit "
          f"{roc_auc_score([labels[t] for t in tissue.index], tissue):.3f}")
    names = {}
    nt = os.path.join(out, "niche_types_types.csv")
    if os.path.exists(nt):
        names = pd.read_csv(nt).set_index("niche").top_center_states.to_dict()
    core, share = core_niche(d, a.core_state)
    parts = []
    t = table(d, labels, "niche", a.min_cells); t.insert(0, "scope", "niche"); t.insert(1, "seed", 0)
    t["name"] = t.key.map(names); t["core"] = t.key == core; parts.append(t)
    t = table(d, labels, "state", a.min_cells); t.insert(0, "scope", "state"); t.insert(1, "seed", 0); parts.append(t)
    seeds = sorted(int(re.search(r"_seed(\d+)\.npz$", f).group(1))
                   for f in glob.glob(os.path.join(a.root, "reasoning", "embeddings", "niches_types_seed*.npz")))
    for s in [0] + seeds:
        ds, _ = load(a.root, het, "niches_types.npz" if s == 0 else f"niches_types_seed{s}.npz")
        c, sh = core_niche(ds, a.core_state)
        t = table(ds, labels, "niche", a.min_cells); t = t[t.key == c].copy()
        t.insert(0, "scope", "seed"); t.insert(1, "seed", s); t["core_share"] = sh; parts.append(t)
    T = pd.concat(parts, ignore_index=True)
    T.to_csv(os.path.join(out, "evidence_by_niche_types.csv"), index=False, float_format="%.4g")
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(f"core niche type N{core} ({share:.2f} {a.core_state} centers)")
        print(T.drop(columns=["name"], errors="ignore").round(3).to_string(index=False))
    A = scca_alignment(a.root, d, labels, core, a.min_cells)
    if A is not None:
        A.to_csv(os.path.join(out, "evidence_scca_alignment.csv"), index=False, float_format="%.4g")
        with pd.option_context("display.width", 220):
            print(A.round(3).to_string(index=False))
    print(f"-> {out}/evidence_by_niche_types.csv" + ("" if A is None else ", evidence_scca_alignment.csv"))


if __name__ == "__main__":
    main()
