"""Out-of-fold CPS: the tissue-level CPS tests of 3_1 recomputed so that no tissue is scored by a model that trained on
it, for comparison with the in-sample tests (descriptive; one table per cohort, no plots).

3_1 scores every cell with the combined model (fitted on all tissues with their labels) against the other tissues'
patches. Here each tissue's cells are scored by the fold models that held it out (the ladder's ref run, saved with
--save_models: <learning_dir>/repeat_<r>/models/<run>_s<seed>_C<C>/split_<k>.pt), against the patches of that fold's
training tissues only. Per fold model, as 2_2 / 2_3 / 3_1 do for the combined model:
    cells     each test cell's 2-hop niche pooled as a patch (--niche_hops 2), head-weighted (2_2 "embeddings")
    patches   the training tissues' patches of --draws partition draws (2_2)
    space     a PCA fitted on the draw-0 training patches (2_3's map), with the combined model's number of components
              (3_1's idw_scores.npz n_pcs); the test cells and every training patch projected onto it
    scores    3_1's CPS (SORBET.reasoning.cell_niche_idws) at the exponents of the combined run (idw_scores.npz p), the
              anchors the training tissues (labels), no per-cell null
Per test tissue and group of cells (all cells; each 4_0 cell type; each 4_1 niche type; tissues with at least
--min_cells cells of the group, as 3_1), the mean share of its cells' weight on each training tissue is kept. The shares
are averaged over the repeats (and --seeds), as the out-of-fold logits of 1_7 / 4_8 are.

Tests (SORBET.reasoning.cell_niche_significance.sample_level_test, as 3_1's sample_analysis and group_tests), with
--n_permutations label permutations of all tissues, the shares held fixed:
    absolute  excess = (M - A) u: the shares' label mean minus that of the anchors the tissue was compared with (A: its
              folds' training tissues, equal weight; in sample this is the mean over the other tissues), AUROC against
              the labels with its permutation p
    relative  (M_group - M_rest) u: the group's cells against the same tissue's other cells (the anchors cancel)
BH over the groups per exponent and test, as 3_1. The in-sample values are joined from 3_1's statistics files
(idws_sample_level.csv, idws_cell_types.csv, idws_niche_types.csv; untagged run).

Output (in <reasoning_dir>/statistics/): cps_out_of_fold.csv, one row per exponent and group: scope (tissue / type /
niche), group, tissues per label, and per test (abs, rel) the in-sample and out-of-fold AUROC, Cliff's delta, p and q.

Usage (from the repository root; after 1_3's ladder ref run and 3_1 with 4_0 / 4_1):
    python3 scripts/3_7_cps_out_of_fold.py outputs/CosMx/reasoning/ outputs/CosMx/learning/ --run abl_cosmx_ref [--seeds 0]
        [--repeats 0 1 ...] [--n_permutations 10000] [--min_cells 20] [--device cuda:0]
In parallel, one job per repeat, then one merge (no GPU):
    python3 scripts/3_7_cps_out_of_fold.py <R> <L> --run abl_cosmx_ref --repeats <r> --part      # per repeat; parts in statistics/cps_oof_parts/
    python3 scripts/3_7_cps_out_of_fold.py <R> <L> --run abl_cosmx_ref --merge --n_permutations 10000
A part holds the share sums of one (repeat, seed); the merge adds them, so its table equals that of one process.
"""
import csv
import glob
import os
import re

import numpy as np


def bh(p):
    p = np.asarray(p, float); q = np.full_like(p, np.nan); ok = ~np.isnan(p)
    if ok.any():
        pv = p[ok]; o = np.argsort(pv); r = pv[o] * len(pv) / np.arange(1, len(pv) + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]; out = np.empty_like(r); out[o] = np.minimum(r, 1); q[ok] = out
    return q


def fold_models(learning_dir, run, C, seeds, repeats):
    """{(repeat, seed): [split model paths]} of the run's saved per-split models."""
    out = {}
    pat = re.compile(rf'{re.escape(run)}_s(\d+)_C{re.escape(f"{C:g}")}$')
    for fp in sorted(glob.glob(os.path.join(learning_dir, 'repeat_*', 'models', f'{run}_s[0-9]*_C{C:g}', 'split_*.pt'))):
        m = pat.search(os.path.basename(os.path.dirname(fp)))
        if m is None: continue
        r, s = int(re.search(r'repeat_(\d+)', fp).group(1)), int(m.group(1))
        if s in seeds and (repeats is None or r in repeats):
            out.setdefault((r, s), []).append(fp)
    return out


class Accumulator:
    """Per group, the out-of-fold shares of every tissue on every tissue (G x G), summed over (repeat, seed) passes,
    with the anchor availability A (row: equal weight on the tissues of its fold's training set) and the cell counts."""

    def __init__(self, graphs, labels, groups, ps):
        self.graphs = list(graphs); self.index = {g: i for i, g in enumerate(self.graphs)}
        self.u = 2 * np.array([labels[g] for g in self.graphs], float) - 1
        self.groups, self.ps = groups, list(ps)
        G = len(self.graphs)
        self.M = {(p, k): np.zeros((G, G)) for p in self.ps for k in groups}
        self.R = {(p, k): np.zeros((G, G)) for p in self.ps for k in groups if k != 'all'} # the rest of the tissue's cells
        self.A, self.n_pass = np.zeros((G, G)), np.zeros(G)
        self.n, self.n_rest = {k: np.zeros(G) for k in groups}, {k: np.zeros(G) for k in groups}

    def add(self, share_by_p, cell_graphs, cell_groups, anchor_graphs):
        """One fold model: share_by_p[p] (test cells x anchors, anchor_graphs order), the cells' tissues and group
        labels {'type': array, 'niche': array}."""
        cols = np.array([self.index[a] for a in anchor_graphs])
        cg = np.array([self.index[g] for g in cell_graphs])
        for t in np.unique(cg):
            self.A[t, cols] += 1.0 / len(cols); self.n_pass[t] += 1
        masks = {'all': np.ones(len(cg), bool)}
        for kind, lab in cell_groups.items():
            for k in self.groups:
                if k != 'all' and k[0] == kind: masks[k] = lab == k[1]
        for k, m in masks.items():
            rest = (~m) & (cell_groups[k[0]] != 'unassigned') if k != 'all' else None
            for t in np.unique(cg):
                sel = (cg == t) & m
                if sel.any():
                    for p in self.ps: self.M[(p, k)][t, cols] += share_by_p[p][sel].mean(0)
                if rest is not None:
                    selr = (cg == t) & rest
                    if selr.any():
                        for p in self.ps: self.R[(p, k)][t, cols] += share_by_p[p][selr].mean(0)
        # cell counts do not depend on the fold model: set once per tissue (the first pass that tests it)
        for t in np.unique(cg):
            if self.n_pass[t] != 1: continue
            for k, m in masks.items():
                self.n[k][t] = int(((cg == t) & m).sum())
                if k != 'all': self.n_rest[k][t] = int(((cg == t) & (~m) & (cell_groups[k[0]] != 'unassigned')).sum())

    def _key(k): return 'all' if k == 'all' else f'{k[0]}::{k[1]}'
    _key = staticmethod(_key)

    def save(self, path):
        """One part file (e.g. one repeat): the sums, so that parts add up (merge)."""
        keys = [self._key(k) for k in self.groups]
        d = {"graphs": np.array(self.graphs), "u": self.u, "ps": np.array(self.ps), "groups": np.array(keys), "A": self.A, "n_pass": self.n_pass}
        for p in self.ps:
            d[f"M_{p:g}"] = np.stack([self.M[(p, k)] for k in self.groups])
            d[f"R_{p:g}"] = np.stack([self.R[(p, k)] if k != 'all' else np.zeros_like(self.A) for k in self.groups])
        d["n"] = np.stack([self.n[k] for k in self.groups]); d["n_rest"] = np.stack([self.n_rest[k] for k in self.groups])
        tmp = path + '.tmp.npz'; np.savez(tmp, **d); os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        groups = [('all' if g == 'all' else tuple(g.split('::', 1))) for g in z["groups"].astype(str)]
        graphs = list(z["graphs"].astype(str))
        acc = cls(graphs, {g: int(v > 0) for g, v in zip(graphs, z["u"])}, groups, [float(p) for p in z["ps"]])
        acc.A, acc.n_pass = z["A"].copy(), z["n_pass"].copy()
        for p in acc.ps:
            for i, k in enumerate(groups):
                acc.M[(p, k)] = z[f"M_{p:g}"][i].copy()
                if k != 'all': acc.R[(p, k)] = z[f"R_{p:g}"][i].copy()
        for i, k in enumerate(groups): acc.n[k], acc.n_rest[k] = z["n"][i].copy(), z["n_rest"][i].copy()
        return acc

    def merge(self, other):
        """Adds another part (same tissues, labels, groups and exponents). Cell counts do not depend on the model: kept
        where already set, taken from the other part where not."""
        assert self.graphs == other.graphs and np.array_equal(self.u, other.u) and self.groups == other.groups and self.ps == other.ps, \
            'parts of different runs (tissues, labels, groups or exponents differ)'
        for key in self.M: self.M[key] += other.M[key]
        for key in self.R: self.R[key] += other.R[key]
        new = (self.n_pass == 0) & (other.n_pass > 0)
        for k in self.groups:
            self.n[k] = np.where(new, other.n[k], self.n[k]); self.n_rest[k] = np.where(new, other.n_rest[k], self.n_rest[k])
        self.A += other.A; self.n_pass += other.n_pass
        return self

    def tests(self, min_cells, n_permutations, seed):
        """Rows of the absolute and relative tests per exponent and group (BH over groups per exponent and test)."""
        from SORBET.reasoning.cell_niche_significance import sample_level_test
        assert (self.n_pass > 0).all(), f'tissues never tested out of fold: {[g for g, c in zip(self.graphs, self.n_pass) if c == 0][:5]}'
        w = self.n_pass[:, None]
        A = self.A / w
        u = self.u
        rows = []
        for p in self.ps:
            part = []
            for k in self.groups:
                has = self.n[k] >= min_cells
                if min(int(((u > 0) & has).sum()), int(((u < 0) & has).sum())) < 3: continue
                M = self.M[(p, k)] / w
                ra = sample_level_test(M, has, u, False, n_permutations, seed, reference=A)
                row = {"p": p, "scope": "tissue" if k == 'all' else k[0], "group": "all cells" if k == 'all' else k[1],
                       "tissues_1": ra["n_1"], "tissues_0": ra["n_0"], "oof_auroc": ra["auroc"], "oof_delta": 2 * ra["auroc"] - 1, "oof_p": ra["p"]}
                if k != 'all':
                    both = has & (self.n_rest[k] >= min_cells)
                    if min(int(((u > 0) & both).sum()), int(((u < 0) & both).sum())) >= 3:
                        rr = sample_level_test(M, both, u, False, n_permutations, seed, reference=self.R[(p, k)] / w)
                        row.update({"rel_tissues": int(both.sum()), "oof_rel_auroc": rr["auroc"], "oof_rel_delta": 2 * rr["auroc"] - 1, "oof_rel_p": rr["p"]})
                part.append(row)
            for scope in ("type", "niche"):
                sub = [r for r in part if r["scope"] == scope]
                for key, qkey in (("oof_p", "oof_q"), ("oof_rel_p", "oof_rel_q")):
                    for r, q in zip(sub, bh([r.get(key, np.nan) for r in sub])): r[qkey] = q
            rows += part
        return rows


def in_sample(statistics_dir):
    """{(p, scope, group): in-sample values} from 3_1's statistics files (untagged run)."""
    out = {}
    def read(name):
        fp = os.path.join(statistics_dir, f'{name}.csv')
        return list(csv.DictReader(open(fp))) if os.path.exists(fp) else []
    f = lambda r, k: float(r[k]) if r.get(k, '') not in ('', None) else np.nan
    for r in read('idws_sample_level'):
        out[(float(r["p"]), "tissue", "all cells")] = {"in_auroc": f(r, "auroc"), "in_p": f(r, "permutation_p")}
    for name, scope in (('idws_cell_types', 'type'), ('idws_niche_types', 'niche')):
        for r in read(name):
            out[(float(r["p"]), scope, r[scope])] = {"in_auroc": f(r, "auroc"), "in_delta": f(r, "cliffs_delta"), "in_p": f(r, "permutation_p"),
                    "in_q": f(r, "q"), "in_rel_auroc": f(r, "rel_auroc"), "in_rel_delta": f(r, "rel_cliffs_delta"), "in_rel_q": f(r, "rel_q")}
    return out


def fit_parts(opts, record, fits, part_path):
    """Scores every (repeat, seed) of fits with its fold models; returns their merged accumulator. With --part, each
    (repeat, seed) is saved as a part file (an existing part is kept, unless --overwrite)."""
    import torch
    import SORBET.learning as learning
    import SORBET.reasoning as reasoning
    from SORBET.learning.data_loading import load_dataset
    from SORBET.reasoning import niches
    from SORBET.reasoning.cell_niche_significance import cell_niche_idws
    from sklearn.decomposition import PCA
    import types as _types

    device = torch.device(opts.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    sc = np.load(os.path.join(record.embeddings_dir, 'idw_scores.npz'), allow_pickle=False)
    ps, n_pcs = [float(p) for p in sc["p"]], int(sc["n_pcs"])
    assert str(sc["space"]) == "map" and bool(sc["exclude_own_graph"]), 'idw_scores.npz: expected 3_1\'s default run (map space, own graph excluded)'
    print(f'exponents {ps}; {n_pcs} PCs (the combined run\'s)')
    states_fp = os.path.join(record.statistics_dir, f'cell_states_{opts.states}.csv')
    states = niches.load_states(states_fp) if os.path.exists(states_fp) else {}
    nfp = os.path.join(record.embeddings_dir, f'niches_{opts.states}.npz')
    nk = {}
    if os.path.exists(nfp):
        Zn = np.load(nfp, allow_pickle=False)
        nk = {(g, v): f'N{n}' for g, v, n in zip(Zn["graphs"].astype(str), Zn["vertices"].astype(str), Zn["niche"])}
    print(f'cell types: {"yes" if states else "none"} ({states_fp}); niche types: {"yes" if nk else "none"} ({nfp})')

    dataset, total, make = None, None, None
    for (r, s), fps in sorted(fits.items()):
        assert len(fps) == 5 or opts.allow_partial, f'repeat {r} seed {s}: {len(fps)} split models (expected every fold)'
        if opts.part and os.path.exists(part_path(r, s)) and not opts.overwrite:
            print(f'repeat {r} seed {s}: part exists, kept ({part_path(r, s)})'); continue
        acc = make() if make is not None else None
        for fp in sorted(fps):
            model, info = learning.load_patch_model(fp, device)
            if dataset is None:
                over = {k: v for k, v in dict(graphs_dirpath=opts.graphs_dirpath, locations=opts.locations, learning_dirpath=opts.learning_dirpath).items() if v}
                dataset = load_dataset(_types.SimpleNamespace(**{**info["data_opts"], **over}))
                dataset.with_positions = info["model_type"].startswith("Kernel")
                gids = sorted(os.path.splitext(gf)[0] for gf in dataset.graphs)
                labels = {os.path.splitext(gf)[0]: int(dataset.graphs[gf].y.reshape(-1)[0]) for gf in dataset.graphs}
                type_names = sorted({t for d in states.values() for t in d.values()} - {'unassigned'})
                niche_names = sorted(set(nk.values()), key=lambda x: int(x[1:]))
                groups = ['all'] + [('type', t) for t in type_names] + [('niche', n) for n in niche_names]
                make = lambda: Accumulator(gids, labels, groups, ps)
                acc = make()
            assert dataset.markers == list(info["markers"]), f'{fp}: other markers than the dataset'
            dataset.seed = info["seed"]
            test, train = list(info["test_ids"]), list(info["train_ids"])
            assert not set(test) & set(train)
            # one pass over the fold's tissues, as 2_2: the test tissues' cell rows, the training tissues' patches
            cells, patches = reasoning.compute_patch_model_embeddings(model, dataset, dataset.vertex_ids, dataset.markers, ids=sorted(test + train),
                    draws=range(opts.draws), niche_hops=opts.niche_hops, device=device)
            test_g, train_g = {os.path.splitext(g)[0] for g in test}, {os.path.splitext(g)[0] for g in train}
            cg_all, pg_all = np.asarray(cells["graphs"]).astype(str), np.asarray(patches["graphs"]).astype(str)
            ci, pi = np.isin(cg_all, list(test_g)), np.isin(pg_all, list(train_g))
            Ce, Pe = np.asarray(cells["embeddings"], np.float64)[ci], np.asarray(patches["embeddings"], np.float64)[pi]
            d0 = np.asarray(patches["draws"])[pi] == 0
            # 2_3's map: the PCA fitted on the draw-0 patches (here the training tissues'), the combined run's components
            pca = PCA(n_components=min(n_pcs, int(d0.sum()), Pe.shape[1]), svd_solver='randomized', random_state=0).fit(Pe[d0])
            out, meta = cell_niche_idws(pca.transform(Ce), pca.transform(Pe), pg_all[pi], np.asarray(patches["labels"], float)[pi], p=ps,
                    n_pcs=None, n_permutations=0, seed=opts.seed, chunk=opts.chunk or None)
            cg = cg_all[ci]
            vk = [niches.vertex_key(v) for v in np.asarray(cells["vertices"])[ci]]
            cell_groups = {'type': np.array([states.get(g, {}).get(v, 'unassigned') for g, v in zip(cg, vk)]),
                           'niche': np.array([nk.get((g, v), 'unassigned') for g, v in zip(cg, vk)])}
            acc.add({p: out[p]["share"] for p in ps}, cg, cell_groups, [str(a) for a in meta["graphs"]])
            print(f'repeat {r} seed {s} {os.path.basename(fp)}: {len(test)} test / {len(train)} training tissues, {len(cg)} cells')
        if opts.part:
            os.makedirs(os.path.dirname(part_path(r, s)), exist_ok=True); acc.save(part_path(r, s))
        total = acc if total is None else total.merge(acc)
    return total


def main(opts):
    import SORBET.reasoning as reasoning
    record = reasoning.load_data_split_record(opts.reasoning_dir)
    parts_dir = opts.parts_dir or os.path.join(record.statistics_dir, 'cps_oof_parts')
    part_path = lambda r, s: os.path.join(parts_dir, f'{opts.run}_r{r}_s{s}.npz')
    fits = fold_models(opts.learning_dir, opts.run, opts.C, set(opts.seeds), set(opts.repeats) if opts.repeats else None)
    assert fits, f'no saved split models of {opts.run} (C {opts.C:g}, seeds {opts.seeds}) in {opts.learning_dir}'
    if opts.merge: # every (repeat, seed) of the run must have its part
        missing = [rs for rs in sorted(fits) if not os.path.exists(part_path(*rs))]
        assert not missing, f'--merge: no part for (repeat, seed) {missing[:5]} in {parts_dir} (run those with --part)'
        acc = None
        for rs in sorted(fits):
            part = Accumulator.load(part_path(*rs)); acc = part if acc is None else acc.merge(part)
        print(f'--merge: {len(fits)} parts ({opts.run}, seeds {opts.seeds}) from {parts_dir}')
    else:
        acc = fit_parts(opts, record, fits, part_path)
        if opts.part:
            print(f'--part: {len(fits)} parts in {parts_dir}; run --merge once every repeat is done'); return
    rows = acc.tests(opts.min_cells, opts.n_permutations, opts.seed)
    ins = in_sample(record.statistics_dir)
    for row in rows: row.update(ins.get((row["p"], row["scope"], row["group"]), {}))
    keys = ["p", "scope", "group", "tissues_1", "tissues_0", "in_auroc", "in_delta", "in_p", "in_q", "oof_auroc", "oof_delta", "oof_p", "oof_q",
            "rel_tissues", "in_rel_auroc", "in_rel_delta", "in_rel_q", "oof_rel_auroc", "oof_rel_delta", "oof_rel_p", "oof_rel_q"]
    ofp = os.path.join(record.statistics_dir, 'cps_out_of_fold.csv')
    with open(ofp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore'); w.writeheader()
        w.writerows([{k: (f'{v:.5g}' if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    for r in rows:
        if r["scope"] == "tissue":
            print(f'alpha {r["p"]:g}: tissue-level AUROC in sample {r.get("in_auroc", np.nan):.3f}, out of fold {r["oof_auroc"]:.3f} (p {r["oof_p"]:.3g})')
    print(f'-> {ofp}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reasoning_dir", type=str)
    parser.add_argument("learning_dir", type=str)
    parser.add_argument("--run", type=str, required=True, help="Run name of the per-split models (e.g. abl_cosmx_ref)")
    parser.add_argument("--C", type=float, default=0.1)
    parser.add_argument("--seeds", type=int, nargs='+', default=[0], help="Model seeds of the run to use (default 0)")
    parser.add_argument("--repeats", type=int, nargs='+', default=None, help="Repeats to use (default all)")
    parser.add_argument("--allow_partial", action="store_true", help="Accept a repeat with fewer than five split models")
    parser.add_argument("--part", action="store_true", help="Save one part per (repeat, seed) and stop (parallel jobs, e.g. one per repeat "
            "with --repeats r); then --merge")
    parser.add_argument("--merge", action="store_true", help="No models: add up the parts of every (repeat, seed) of the run, run the tests, write the table")
    parser.add_argument("--parts_dir", type=str, default=None, help="Part files (default <reasoning_dir>/statistics/cps_oof_parts)")
    parser.add_argument("--overwrite", action="store_true", help="--part: recompute parts that exist")
    parser.add_argument("--states", type=str, default="types", help="4_0 cell states and 4_1 niche types (as 3_1)")
    parser.add_argument("--min_cells", type=int, default=20, help="Cells of a tissue (of a group) for it to enter a test (as 3_1)")
    parser.add_argument("--n_permutations", type=int, default=10000, help="Label permutations of the tissue-level tests (as 3_1)")
    parser.add_argument("--draws", type=int, default=5, help="Partition draws of the training patches (as 2_2)")
    parser.add_argument("--niche_hops", type=int, default=2, help="Cell rows: the k-hop niche pooled as a patch (as 2_2)")
    parser.add_argument("--chunk", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--graphs_dirpath", type=str, default=None)
    parser.add_argument("--locations", type=str, default=None)
    parser.add_argument("--learning_dirpath", type=str, default=None)
    main(parser.parse_args())
