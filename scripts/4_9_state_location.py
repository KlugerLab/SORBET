"""Where the cells of one cell state sit: their share in each niche type, per tissue, compared between the labels.

Reads 4_1's niche types (niches_types.npz; label-free). For each tissue with at least --min_cells cells of --state, the
share of those cells whose niche type is N<k> (center-cell assignment), for every niche type. Per niche type: the
median share per label, Cliff's delta (label 1 vs label 0), the Mann-Whitney p and Benjamini-Hochberg q over the niche
types. Also the pooled share of all cells of the state per label (descriptive, cells pooled over tissues). No model
output is used. The analysis is descriptive (one state chosen after the niche-composition tests of 4_2).

Outputs (in <reasoning_dir>/statistics/):
    state_location_<state>.csv           per niche type: tissues per label, median and pooled shares, delta, p, q
    state_location_<state>_tissues.csv   per tissue: label, cells of the state, share in each niche type

Usage (from the repository root):
    python3 scripts/4_9_state_location.py outputs/CosMx/reasoning/ --state NK [--min_cells 3]
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
from scipy import stats


def cliffs_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return (np.sign(a[:, None] - b[None, :])).mean() if len(a) and len(b) else np.nan


def bh(p):
    p = np.asarray(p, float); q = np.full_like(p, np.nan); ok = ~np.isnan(p)
    if ok.any():
        pv = p[ok]; o = np.argsort(pv); r = pv[o] * len(pv) / np.arange(1, len(pv) + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]; out = np.empty_like(r); out[o] = np.minimum(r, 1); q[ok] = out
    return q


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("reasoning_dir")
    p.add_argument("--state", required=True, help="Cell state as named in niches_types.npz (e.g. NK)")
    p.add_argument("--min_cells", type=int, default=3, help="Tissues with fewer cells of the state are left out")
    a = p.parse_args()
    n = np.load(os.path.join(a.reasoning_dir, "embeddings", "niches_types.npz"), allow_pickle=True)
    d = pd.DataFrame({"graph": n["graphs"].astype(str), "state": n["states"].astype(str), "niche": n["niche"]})
    if a.state not in set(d.state):
        raise SystemExit(f"state {a.state!r} not found (states: {sorted(set(d.state))})")
    labels = dict(zip(n["graph_ids"].astype(str), n["labels"].astype(int)))
    k = int(n["k"]) if "k" in n.files else int(d.niche.max()) + 1
    s = d[d.state == a.state]
    counts = s.groupby(["graph", "niche"]).size().unstack(fill_value=0).reindex(columns=range(k), fill_value=0)
    counts = counts[counts.sum(1) >= a.min_cells]
    share = counts.div(counts.sum(1), axis=0)
    share.insert(0, "cells", counts.sum(1)); share.insert(0, "label", [labels[g] for g in share.index])
    share.columns = [c if isinstance(c, str) else f"N{c}" for c in share.columns]
    y = share.label.to_numpy()
    rows = []
    for j in range(k):
        c = f"N{j}"; v1, v0 = share[c][y == 1], share[c][y == 0]
        pooled = {L: counts[y == L][j].sum() / max(counts[y == L].to_numpy().sum(), 1) for L in (0, 1)}
        rows.append({"niche": c, "tissues_1": len(v1), "tissues_0": len(v0), "median_1": v1.median(), "median_0": v0.median(),
                     "pooled_1": pooled[1], "pooled_0": pooled[0], "delta": cliffs_delta(v1, v0),
                     "p": stats.mannwhitneyu(v1, v0).pvalue if len(v1) and len(v0) else np.nan})
    T = pd.DataFrame(rows); T["q"] = bh(T.p)
    out = os.path.join(a.reasoning_dir, "statistics")
    tag = re.sub(r"[^A-Za-z0-9]+", "_", a.state).strip("_")
    T.to_csv(os.path.join(out, f"state_location_{tag}.csv"), index=False, float_format="%.4g")
    share.rename_axis("graph").reset_index().to_csv(os.path.join(out, f"state_location_{tag}_tissues.csv"), index=False, float_format="%.4g")
    print(f"{a.state}: {len(share)} tissues with >= {a.min_cells} cells (label 1: {(y == 1).sum()}, label 0: {(y == 0).sum()})")
    print(T.round(3).to_string(index=False))
    print(f"-> {out}/state_location_{tag}.csv, state_location_{tag}_tissues.csv")


if __name__ == "__main__":
    main()
