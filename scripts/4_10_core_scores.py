"""Per-core reading of tissues made of several cores (CODEX CRC): do the cores without the defining niche still read the label?

The cores of each patient are laid side by side along x (0_preprocess_codex_crc.py, --core_layout offset;
SORBET.data_handling.offset_cores): core k starts at k x stride (the widest core plus the gap). The stride is estimated
from the layout and checked: the split stops with an error when a cell lies in the gap between two cores. For each core: its cells, the share
of the defining niche type (the 4_1 niche type with the largest share of --niche_state center cells, e.g. the B-cell
follicle niche) and the mean out-of-fold probability and score (logit) of its cells (1_7; no model is refit). A core
is a "core without the niche" when that share is below --threshold.

Per patient, using only the cores without the niche (label 1 patients) against all cores of the label 0 patients
(--label0 all), or against their cores without the niche (--label0 without), the tests are grouped in families:
    score          AUROC of the label against the patients' mean out-of-fold probability (and the mean score)
    composition    cell-state shares (Mann-Whitney, BH over the states)
    state_score    per cell state, the mean out-of-fold score of its cells (AUROC, Mann-Whitney, BH over the states)
    marker         per column of the pooled niche representation (2_2 cell_embeddings.npz, standardized), the patient
                   mean (AUROC, Mann-Whitney, BH over the columns)
    marker_gap     per marker, its share of the label 1 - label 0 difference in the head-weighted representation
                   (summed over the blocks; descriptive, no test)
    contact        (all cores of every patient) contact between groups of niche types, as in the coupling analysis of
                   Schürch et al. 2020: a group is the niche types whose most common center state is the one named in
                   --contact_groups. For each ordered pair (A, B), the share of the --knn nearest neighbors of A's cells
                   that lie in B, against B's share of the tissue (log2 observed / expected, per patient); Mann-Whitney
                   between labels, BH over the pairs
The analysis is post hoc and descriptive. The marker family uses the combined model's pooled representation.

Outputs (in <reasoning_dir>/statistics/):
    core_scores.csv   per core: graph, label, core, cells, niche share, without the niche, mean probability and score
    core_tests.csv    family, feature, units per label, medians, AUROC, p, q (marker_gap: share of the difference)

Usage (from the repository root):
    python3 scripts/4_10_core_scores.py outputs/CODEX/reasoning/ --heterogeneity_dir outputs/CODEX/heterogeneity/ \\
        --niche_state "B cells" [--cores 4] [--threshold 0.05] [--label0 all] [--contact_groups "T_cell=CD4+ T cells CD45RO+" ...]
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score


def bh(p):
    p = np.asarray(p, float); q = np.full_like(p, np.nan); ok = ~np.isnan(p)
    if ok.any():
        pv = p[ok]; o = np.argsort(pv); r = pv[o] * len(pv) / np.arange(1, len(pv) + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]; out = np.empty_like(r); out[o] = np.minimum(r, 1); q[ok] = out
    return q


def core_stride(x_by_graph, cores):
    """The layout's stride: offset_cores places core k of every patient at k x (widest core + gap), so the left edge of
    core 1 is the stride. Estimated as the median, over patients, of the left edge after the largest gaps."""
    lefts = []
    for x in x_by_graph:
        xs = np.sort(x); gaps = np.diff(xs); o = np.argsort(gaps)[::-1][:cores - 1]
        lefts.append(np.sort(xs[1:][o])[0])
    return float(np.median(lefts))


def split_cores(x, stride, cores, gap, tol=1.0):
    """Core index per cell: floor(x / stride). Checks the offset layout: no cell lies in the gap that follows each core
    (from k x stride + (stride - gap) to (k + 1) x stride), within tol µm."""
    k = np.floor((x + tol) / stride).astype(int)
    if k.min() < 0 or k.max() >= cores:
        raise SystemExit(f"x beyond {cores} cores of stride {stride:.1f}")
    pos = x - k * stride
    if (pos > stride - gap + tol).any():
        raise SystemExit(f"{(pos > stride - gap + tol).sum()} cells in a gap between cores: not the offset layout (stride {stride:.1f}, gap {gap:.1f})")
    return k


def test(rows_by_patient, y, family):
    out = []
    for c in rows_by_patient.columns:
        v = rows_by_patient[c]; ok = v.notna().to_numpy()
        yy = y[ok]; vv = v[ok]
        if len(set(yy)) < 2 or len(vv) < 8:
            continue
        a, b = vv[yy == 1], vv[yy == 0]
        out.append({"family": family, "feature": c, "units_1": len(a), "units_0": len(b), "median_1": a.median(),
                    "median_0": b.median(), "auroc": roc_auc_score(yy, vv), "p": stats.mannwhitneyu(a, b).pvalue})
    T = pd.DataFrame(out)
    if len(T): T["q"] = bh(T.p)
    return T


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("reasoning_dir")
    p.add_argument("--heterogeneity_dir", required=True, help="1_7 output with heterogeneity_cells.npz")
    p.add_argument("--niche_state", default="B cells", help="Center-cell state that defines the niche type (largest share)")
    p.add_argument("--cores", type=int, default=4)
    p.add_argument("--gap", type=float, default=1000 * 0.377442, help="Gap between cores in µm (0_preprocess_codex_crc.py --core_gap 1000 px x 0.377442 µm)")
    p.add_argument("--threshold", type=float, default=0.05, help="Niche share below which a core is 'without the niche'")
    p.add_argument("--contact_groups", nargs="*", default=["T_cell=CD4+ T cells CD45RO+", "macrophage=CD68+CD163+ macrophages", "tumor=tumor cells"],
                   help="name=state: the niche types whose most common center state is <state> (none: no contact family)")
    p.add_argument("--knn", type=int, default=6, help="Neighbors per cell for the contact family")
    p.add_argument("--label0", default="all", choices=["all", "without"], help="Label 0 patients: all cores, or only cores without the niche")
    a = p.parse_args()
    S = os.path.join(a.reasoning_dir, "statistics")

    h = np.load(os.path.join(a.heterogeneity_dir, "heterogeneity_cells.npz"), allow_pickle=True)
    n = np.load(os.path.join(a.reasoning_dir, "embeddings", "niches_types.npz"), allow_pickle=True)
    d = pd.DataFrame({"graph": h["graph"].astype(str), "vertex": h["vertex"].astype(str), "x": h["xy"][:, 0], "y": h["xy"][:, 1],
                      "prob": h["prob"], "logit": h["logit"]})
    d = d.merge(pd.DataFrame({"graph": n["graphs"].astype(str), "vertex": n["vertices"].astype(str),
                              "niche": n["niche"], "state": n["states"].astype(str)}), on=["graph", "vertex"], how="inner")
    labels = dict(zip(n["graph_ids"].astype(str), n["labels"].astype(int)))
    d["label"] = d.graph.map(labels)
    share = d.groupby("niche").state.apply(lambda s: (s == a.niche_state).mean())
    if share.max() == 0:
        raise SystemExit(f"no center cell has the state {a.niche_state!r}")
    niche = int(share.idxmax())
    stride = core_stride([v.to_numpy() for _, v in d.groupby("graph").x], a.cores)
    d["core"] = 0
    for g, ix in d.groupby("graph").groups.items():
        d.loc[ix, "core"] = split_cores(d.loc[ix, "x"].to_numpy(), stride, a.cores, a.gap)
    C = d.groupby(["graph", "core"]).agg(label=("label", "first"), cells=("prob", "size"),
                                         niche_share=("niche", lambda v: (v == niche).mean()),
                                         prob=("prob", "mean"), logit=("logit", "mean")).reset_index()
    C["without_niche"] = C.niche_share < a.threshold
    C.to_csv(os.path.join(S, "core_scores.csv"), index=False, float_format="%.4g")

    keep = C[(C.label == 1) & C.without_niche]
    keep = pd.concat([keep, C[(C.label == 0) & (C.without_niche if a.label0 == "without" else True)]])
    sel = d.merge(keep[["graph", "core"]], on=["graph", "core"])
    pat = sel.groupby("graph").label.first(); y = pat.to_numpy()
    parts = [test(sel.groupby("graph")[["prob", "logit"]].mean().reindex(pat.index), y, "score")]
    comp = sel.groupby(["graph", "state"]).size().unstack(fill_value=0); comp = comp.div(comp.sum(1), axis=0).reindex(pat.index)
    parts.append(test(comp, y, "composition"))
    parts.append(test(sel.groupby(["graph", "state"]).logit.mean().unstack().reindex(pat.index), y, "state_score"))
    ef = os.path.join(a.reasoning_dir, "embeddings", "cell_embeddings.npz")
    if os.path.exists(ef):
        e = np.load(ef, allow_pickle=True); cols = [str(c) for c in e["columns"]]
        key = pd.DataFrame({"graph": e["graphs"].astype(str), "vertex": e["vertices"].astype(str)})
        ix = key.reset_index().merge(sel[["graph", "vertex"]], on=["graph", "vertex"])["index"].to_numpy()
        g = key.graph.to_numpy()[ix]
        Z = pd.DataFrame(e["standardized"][ix].astype(float), columns=cols); Z["graph"] = g
        parts.append(test(Z.groupby("graph")[cols].mean().reindex(pat.index), y, "marker"))
        H = pd.DataFrame(e["embeddings"][ix].astype(float), columns=cols); H["graph"] = g
        Hm = H.groupby("graph")[cols].mean().reindex(pat.index)
        marker = pd.Index(cols).str.split("|").str[0]
        M = Hm.T.groupby(marker.to_numpy()).sum().T
        gap = M[y == 1].mean() - M[y == 0].mean()
        parts.append(pd.DataFrame({"family": "marker_gap", "feature": gap.index, "median_1": M[y == 1].median().to_numpy(),
                                   "median_0": M[y == 0].median().to_numpy(), "share_of_gap": (gap / gap.sum()).to_numpy()}))
    if a.contact_groups:
        from scipy.spatial import cKDTree
        top = d.groupby("niche").state.agg(lambda v: v.value_counts().index[0])
        groups = {}
        for spec in a.contact_groups:
            name, state = spec.split("=", 1)
            groups[name] = set(top[top == state].index)
            if not groups[name]:
                raise SystemExit(f"no niche type has {state!r} as its most common center state")
        print("contact groups: " + "; ".join(f"{k} = N{', N'.join(map(str, sorted(v)))}" for k, v in groups.items()))
        rows = {}
        for g, sg in d.groupby("graph"):
            xy = sg[["x", "y"]].to_numpy(); ni = sg.niche.to_numpy()
            nb = cKDTree(xy).query(xy, k=a.knn + 1)[1][:, 1:]
            r = {}
            for A, sa in groups.items():
                ma = np.isin(ni, list(sa))
                if ma.sum() < 30: continue
                for Bn, sb in groups.items():
                    if A == Bn: continue
                    obs = np.isin(ni[nb[ma]], list(sb)).mean(); exp = np.isin(ni, list(sb)).mean()
                    r[f"{A}->{Bn}"] = np.log2((obs + 1e-3) / (exp + 1e-3))
            rows[g] = r
        K = pd.DataFrame.from_dict(rows, orient="index")
        yk = np.array([labels[g] for g in K.index])
        parts.append(test(K, yk, "contact"))
    T = pd.concat(parts, ignore_index=True)
    T.to_csv(os.path.join(S, "core_tests.csv"), index=False, float_format="%.4g")
    n1 = ((C.label == 1) & C.without_niche).sum(); n1all = (C.label == 1).sum()
    print(f"core stride {stride:.1f} um")
    print(f"defining niche N{niche} ({share.max():.2f} {a.niche_state} centers); label-1 cores without it: {n1} of {n1all}; "
          f"label-0 cores with it: {((C.label == 0) & ~C.without_niche).sum()} of {(C.label == 0).sum()}")
    print("mean probability: label-1 cores with the niche {:.2f}, without {:.2f}; label-0 cores {:.2f}".format(
        C[(C.label == 1) & ~C.without_niche].prob.mean(), C[(C.label == 1) & C.without_niche].prob.mean(), C[C.label == 0].prob.mean()))
    with pd.option_context("display.width", 200, "display.max_rows", 60):
        for fam in ["score", "composition", "state_score", "marker", "contact"]:
            t = T[T.family == fam].sort_values("p").head(8)
            if len(t): print(f"\n{fam}"); print(t.drop(columns=["family", "share_of_gap"], errors="ignore").round(3).to_string(index=False))
        print("\nmarker_gap (top)"); print(T[T.family == "marker_gap"].sort_values("share_of_gap", ascending=False).head(8)[["feature", "share_of_gap"]].round(3).to_string(index=False))
    print(f"-> {S}/core_scores.csv, core_tests.csv")


if __name__ == "__main__":
    main()
