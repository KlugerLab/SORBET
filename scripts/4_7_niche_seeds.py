"""Niche analysis, seed robustness: the niche types of 4_1 refitted with other k-means seeds (4_1 --seed s --tag _seed<s>,
then 4_2 and optionally 4_3 with the same --tag), matched to the main fit and compared test by test.

The niche types of the main fit (niches_<states>.npz, seed 0) are the reference. For each other seed:
    matching   each of its niche types is assigned to one reference type by the Hungarian algorithm on the Euclidean
               distances between the centroids (the ring compositions); per pair the centroid distance and the
               Jaccard overlap of the cells (the same cells, assigned by both fits)
    agreement  adjusted Rand index of the cell assignments against the reference
    tests      4_2's niche_response_<states><tag>.csv (families abundance, oe, composition, cell_logit, readout) and
               niche_composition_<states><tag>.csv (the composition omnibus per niche type), and with --markers 4_3's
               niche_markers_<states><tag>_groups.csv (the marker omnibus per niche type and center state), with the
               niche names of each seed renamed to their reference match (N<j> -> N<i>)
    matched    the Hungarian assignment always pairs every niche type, also one that shares few cells with its
               reference. A seed's test of a niche type therefore counts as a test of the reference's niche type
               only where the pair's Jaccard is >= --min_jaccard (default 0.3): the summary gives, per test, the fits
               in which it exists, those in which its niche type is matched, and the fits with q < --q among each
The 4_2 / 4_3 tests use their own fixed seeds (--seed 0), so the comparison varies the clustering only.

Outputs (the reasoning directory, statistics/):
    niche_seeds_matching_<states>.csv   per seed and reference niche: the matched niche, centroid distance, Jaccard, cell fractions
    niche_seeds_tests_<states>.csv      per test (family, feature) and fit (reference, or seed with its number): delta, q
                                        (reference names), the Jaccard of the test's niche type in that fit (1 in the
                                        reference) and whether it is matched
    niche_seeds_summary_<states>.csv    per test: the reference delta and q; of_seeds (the fits made, the reference
                                        included), seeds (the fits in which the test exists: a group may not be testable
                                        in a fit), matched_fits (those in which its niche type is also matched),
                                        seeds_with_q (fits with q < --q, matched or not), matched_with_q (matched fits
                                        with q < --q), jaccard_min (over the fits in which the test exists), the delta
                                        range and the seeds whose sign differs (signed effects only: empty for the
                                        omnibus families, whose statistic has no sign)
and on stdout the reference's discoveries with their reproducibility and the ARI per seed.

Usage (from the repository root):
    python3 scripts/4_7_niche_seeds.py REASONING_DIR --seeds 1 2 3 4 [--states types] [--markers] [--q 0.05] [--min_jaccard 0.3]
"""
import os, argparse, re

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

def load_niches(st_dir: str, emb_dir: str, name: str) -> dict:
    Z = np.load(os.path.join(emb_dir, f'niches_{name}.npz'), allow_pickle=False)
    return {k: Z[k] for k in ("graphs", "vertices", "niche", "centroids", "seed", "k")}

def match(ref: dict, other: dict) -> dict:
    """other's niche index -> the reference niche index (Hungarian on centroid distances)"""
    D = np.linalg.norm(ref["centroids"][:, None, :] - other["centroids"][None, :, :], axis=2)
    r, c = linear_sum_assignment(D)
    return {int(j): int(i) for i, j in zip(r, c)}, D

_LEAD, _TRAIL = re.compile(r'^N(\d+)(?=$|:)'), re.compile(r'(?<= in )N(\d+)$')
UNSIGNED = ("composition_omnibus", "markers_omnibus") # pseudo-F and mean squared t: no direction

def niche_of(feature: str):
    """The niche index a test concerns: N<j>[: state] (4_2's families, 4_3's groups) or <state> in N<j> (4_2
    --conditional); None for a feature without one
    """
    m = _LEAD.search(str(feature)) or _TRAIL.search(str(feature))
    return int(m.group(1)) if m else None

def rename(feature: str, mapping: dict) -> str:
    """N<j>[: state] -> N<mapping[j]>[: state], <state> in N<j> -> <state> in N<mapping[j]> (the reference's name)"""
    sub = lambda m: f'N{mapping[int(m.group(1))]}'
    f = str(feature)
    return _LEAD.sub(sub, f) if _LEAD.search(f) else _TRAIL.sub(sub, f)

def tests(st_dir: str, name: str, markers: bool) -> pd.DataFrame:
    """The tests of one fit: family, feature, delta, q"""
    R = pd.read_csv(os.path.join(st_dir, f'niche_response_{name}.csv'))[["family", "feature", "delta", "q"]]
    C = pd.read_csv(os.path.join(st_dir, f'niche_composition_{name}.csv'))
    C = pd.DataFrame({"family": "composition_omnibus", "feature": C.niche, "delta": C.pseudo_F, "q": C.q})
    out = [R, C]
    if markers:
        fp = os.path.join(st_dir, f'niche_markers_{name}_groups.csv')
        if os.path.isfile(fp):
            G = pd.read_csv(fp)
            out.append(pd.DataFrame({"family": "markers_omnibus", "feature": G.group.str.replace(':', ': ', n=1, regex=False),
                                     "delta": G.omnibus_mean_t2, "q": G.omnibus_q}))
        else: print(f'no {fp}: no marker tests for this fit')
    T = pd.concat(out, ignore_index=True); T["feature"] = T.feature.astype(str)
    return T

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reasoning_dir")
    p.add_argument("--seeds", type=int, nargs='+', required=True, help="The other seeds (their files carry --tag _seed<s>)")
    p.add_argument("--states", default="types")
    p.add_argument("--markers", action="store_true", help="Also compare 4_3's marker omnibus per niche type and center state")
    p.add_argument("--q", type=float, default=0.05)
    p.add_argument("--min_jaccard", type=float, default=0.3, help="A seed's niche type is matched to its reference type at this cell overlap or more")
    a = p.parse_args()
    st, emb = os.path.join(a.reasoning_dir, 'statistics'), os.path.join(a.reasoning_dir, 'embeddings')
    ref = load_niches(st, emb, a.states)
    T0 = tests(st, a.states, a.markers).assign(seed=int(ref["seed"]), jaccard=1.0)
    rows_m, all_t = [], [T0]
    print(f'reference: niches_{a.states}.npz (seed {int(ref["seed"])}, k {int(ref["k"])}, {len(ref["niche"])} cells)')
    for s in a.seeds:
        name = f'{a.states}_seed{s}'
        o = load_niches(st, emb, name)
        assert int(o["seed"]) == s, f'niches_{name}.npz was fitted with seed {int(o["seed"])}, not {s}'
        assert int(o["k"]) == int(ref["k"]), f'niches_{name}.npz has k {int(o["k"])}, the reference {int(ref["k"])}'
        assert np.array_equal(o["graphs"], ref["graphs"]) and np.array_equal(o["vertices"], ref["vertices"]), f'{name}: other cells than the reference'
        mp, D = match(ref, o)
        ari = adjusted_rand_score(ref["niche"], o["niche"])
        for j, i in sorted(mp.items(), key=lambda t: t[1]):
            a_, b_ = ref["niche"] == i, o["niche"] == j
            rows_m.append({"seed": s, "ari": ari, "niche_ref": f'N{i}', "niche_seed": f'N{j}', "centroid_distance": D[i, j],
                           "jaccard": float((a_ & b_).sum() / max((a_ | b_).sum(), 1)), "fraction_ref": float(a_.mean()), "fraction_seed": float(b_.mean())})
        jac = {r["niche_ref"]: r["jaccard"] for r in rows_m if r["seed"] == s} # reference name -> the pair's Jaccard at this seed
        T = tests(st, name, a.markers); T["feature"] = T.feature.map(lambda f: rename(f, mp))
        # a feature without a niche type (none in the current families) concerns the whole fit: always matched
        T["jaccard"] = [1.0 if niche_of(f) is None else jac[f'N{niche_of(f)}'] for f in T.feature]
        all_t.append(T.assign(seed=s))
        print(f'seed {s}: ARI {ari:.3f} against the reference; matched Jaccard ' +
              ', '.join(f'{r["niche_ref"]} {r["jaccard"]:.2f}' for r in rows_m if r["seed"] == s))
    M = pd.DataFrame(rows_m)
    T0["fit"] = "reference"
    O = pd.concat(all_t[1:], ignore_index=True).assign(fit="seed") if len(all_t) > 1 else T0.iloc[:0].assign(fit="seed")
    A = pd.concat([T0, O], ignore_index=True)
    A["matched"] = A.jaccard >= a.min_jaccard
    seeds = [int(ref["seed"])] + list(a.seeds)
    R0 = T0.drop_duplicates(["family", "feature"]).set_index(["family", "feature"])
    summ = []
    for (fam, feat), g in A.groupby(["family", "feature"], sort=False):
        r0 = R0.loc[(fam, feat)] if (fam, feat) in R0.index else None
        d0 = float(r0["delta"]) if r0 is not None else np.nan
        go = g[g.fit == "seed"]
        flips = [] if fam in UNSIGNED else [int(s_) for s_, d in zip(go.seed, go.delta) if np.isfinite(d0) and np.isfinite(d) and np.sign(d) != np.sign(d0)]
        summ.append({"family": fam, "feature": feat, "delta_ref": d0, "q_ref": float(r0["q"]) if r0 is not None else np.nan,
                     "seeds_with_q": int((g.q < a.q).sum()), "seeds": len(g), "of_seeds": len(seeds),
                     "matched_fits": int(g.matched.sum()), "matched_with_q": int(((g.q < a.q) & g.matched).sum()),
                     "jaccard_min": float(g.jaccard.min()),
                     "delta_min": float(g.delta.min()), "delta_max": float(g.delta.max()), "sign_differs": " ".join(map(str, flips))})
    S = pd.DataFrame(summ)
    M.to_csv(os.path.join(st, f'niche_seeds_matching_{a.states}.csv'), index=False, float_format="%.4g")
    A[["fit", "seed", "family", "feature", "delta", "q", "jaccard", "matched"]].to_csv(os.path.join(st, f'niche_seeds_tests_{a.states}.csv'), index=False, float_format="%.4g")
    S.to_csv(os.path.join(st, f'niche_seeds_summary_{a.states}.csv'), index=False, float_format="%.4g")
    hits = S[S.q_ref < a.q]
    print(f'\nreference discoveries (q < {a.q}) and their reproducibility over the {len(seeds)} fits (seeds {", ".join(map(str, seeds))}; '
          f'a niche type is matched at Jaccard >= {a.min_jaccard:g}):')
    for _, r in hits.iterrows():
        print(f'  {r["family"]:20s} {r["feature"]:22s} delta {r["delta_ref"]:+.3f} q {r["q_ref"]:.3g} | q < {a.q} in {r["seeds_with_q"]} of {r["of_seeds"]} fits '
              f'(tested in {r["seeds"]}, matched in {r["matched_fits"]}, q < {a.q} and matched in {r["matched_with_q"]}; lowest Jaccard {r["jaccard_min"]:.2f}; '
              f'delta {r["delta_min"]:+.3f} to {r["delta_max"]:+.3f})' + (f'; sign differs at seed {r["sign_differs"]}' if r["sign_differs"] else ''))
    # not a reference discovery: q_ref at or above --q, or no reference test (nan: the group was not testable or not selected there)
    new = S[~(S.q_ref < a.q) & (S.seeds_with_q > 0)]
    if len(new): print(f'{len(new)} tests reach q < {a.q} at another seed only ({int((new.matched_with_q > 0).sum())} of them on a matched niche type; '
                       f'niche_seeds_summary_{a.states}.csv)')
    print(f'-> {st}/niche_seeds_{{matching,tests,summary}}_{a.states}.csv')
