"""Sparse CCA, step 2: the components on all graphs at the chosen sparsity, and their permutation null.

Reads 5_1's per-fold statistics (models/scca_stats.npz) and chosen lambdax (models/scca_cv.json, or --lambdax). Fits C
components on all folds combined (deflation between components; SORBET.reasoning.cca_model.streaming), then compares
each component's held-out correlation (K-fold over the 5_1 folds, at the chosen lambdax) with the same quantity on
permuted data: per graph, the cells' profiles permuted within expression clusters (default; k-means of the profiles)
or annotated cell types (--cell_types), the patches recomputed by the model (SORBET.reasoning.patch_cca). X is 5_1's
(the markers saved in scca_stats.npz, technical channels possibly dropped), in the data and in the null. The null fits
only the leading stable components (Cnull; later ones cannot be kept; --null_components to set it): each permutation
costs one pass of the model over all graphs and draws plus K x Cnull + Cnull single-component fits; the ETA is printed
after the first.
Components kept (models/scca_selection.json; 5_3, 5_4, 5_5 and 5_6 read it): the leading components, in order, while
the permutation p < --alpha and the stability >= --stability (stopping at the first that fails; a component without a
permutation p, e.g. --n_null 0, is not kept). Stability: the median
over the K fold fits of |cos| between the fold's canonical vector and the all-graph fit's, the smaller of the X and Y
sides. The null similarity (the median |cos| between the data's X vector and the null fits') is reported alongside: the
null keeps composition and layout, so its components are reproducible too, and stability alone is not evidence of
coupling. Permutation i draws from its own generators (numpy (seed, i); torch for the fits' gate noise), so the null
does not depend on how it is split: --null_range START END computes permutations START..END-1 only (no fit, no other
outputs) into statistics/scca_null_parts/ (a part already there with the same settings is kept); the full run then reads
the parts that match its settings (lambdax, Cnull, the null's options and a fingerprint of 5_1's scca_stats.npz) and
computes only what is missing (scripts/5_2_null_parallel.sh: the parts on several GPUs, then the full run).

Outputs (the reasoning directory):
    models/scca_model.p             the fitted model (save_cca_model; components oriented so that b . w >= 0 on the
                                    patch columns, w the head weight (--y_key weighted in 5_1: w = 1, the logit being the
                                    columns' sum): a higher Y variate leans to a higher patch logit)
    statistics/scca_loadings_x.csv  marker x component (the cell's profile)
    statistics/scca_loadings_y.csv  patch column ("<marker>|<block>"; sgcproj's learned units "proj<k>|<u>": no
                                    marker, block proj<k>) x component, with the head weight
    statistics/scca_structure.npz   structure correlations (each variable with its side's variate; within graphs for
                                    the default centering): sx (C x markers), sy (C x patch columns), with the names
    statistics/scca_fold_loadings.npz   the K fold fits' canonical vectors at the chosen lambdax (a: K x C x markers,
                                    b: K x C x columns; selection frequency, 5_4)
    statistics/scca_null.csv        per component: observed held-out correlation, null mean / sd / 95%, permutation p
                                    ((1 + #null >= observed) / (1 + n_null): at least 1 / (n_null + 1)), stability (X,
                                    Y, the smaller), null similarity (X), kept
    models/scca_selection.json      the number of components kept and the rule
    statistics/scca_null.npz        the null draws: held-out correlations (permutations x components), and per
                                    permutation the all-graph fit's vectors and structure correlations (null_a, null_sx,
                                    null_sy; components matched by order, oriented as the data's); the observed values
    plots/scca_null (null histograms, observed dashed), plots/scca_model_fit (loss and correlation per epoch of the
                                    all-graph fit)

Usage (from the repository root):
    python3 scripts/5_2_fit_sparse_cca_combined.py REASONING_DIR [-C 7] [--n_null 1000] [--null_groups clusters|types|graph]
        [--stability 0.7] [--alpha 0.05]
    python3 scripts/5_2_fit_sparse_cca_combined.py REASONING_DIR [-C 7] --null_range 0 50   # one part of the null
"""
import os, json, csv, time, glob
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import SORBET.reasoning as reasoning
from SORBET.data_handling import file_digest
from SORBET.reasoning.marker_agreement import split_column
from _style import GDV, frame, refline, fmt_p, savefig

def heldout_correlations(fold_stats, lam, center, C, device, max_iters):
    """Mean over folds of each component's held-out correlation (C values; NaN if a component was not fitted), and the
    fold results (kfold_cv_from_statistics; None if invalid)
    """
    res = reasoning.kfold_cv_from_statistics(fold_stats, [lam], [0.0], center=center, C=C, dev=device, max_iters=max_iters)
    return (np.nanmean(res[(lam, 0.0)]["corr"], 0), res[(lam, 0.0)]) if res else (np.full(C, np.nan), None)

def fit_all(stats, lam, C, ds, device, max_iters, head_weight):
    """C components on the combined statistics, oriented (orient); None if nothing was fitted
    """
    cca = reasoning.StreamingL0SparseCCA(C=C, lambdas=[lam, 0.0], ds=ds, max_iters=max_iters, dev=device, display=False)
    try:
        cca.fit_statistics(stats)
    except ValueError:
        return None
    if cca.canonical_weight_vectors is None: return None
    orient(cca, head_weight)
    return cca

def null_settings(opts, lam, C, markers, stats_digest: str) -> dict:
    """What a part of the null must share with the run that reads it
    """
    settings = dict(lambdax=float(lam), C=int(C), null_groups=opts.null_groups, n_clusters=int(opts.n_clusters), seed=int(opts.seed),
                    max_iters=int(opts.max_iters), cell_types=opts.cell_types or "", markers="\t".join(markers), statistics=stats_digest)
    if opts.null_groups == "types":
        if not opts.cell_types:
            raise ValueError("--null_groups types requires --cell_types")
        settings["cell_types_sha256"] = file_digest(opts.cell_types)
    return settings


def matching_part(stored, requested):
    if "cell_types_sha256" in requested and "cell_types_sha256" not in stored and stored == {
            k: v for k, v in requested.items() if k != "cell_types_sha256"}:
        raise ValueError("Legacy type-grouped null part has no annotation fingerprint. "
                         "Use --null_parts_dir with a fresh directory to compute a new null.")
    return stored == requested

def part_done(fp: str, settings: dict) -> bool:
    """Whether a part file exists with these settings
    """
    if not os.path.exists(fp): return False
    with np.load(fp, allow_pickle=False) as z: return matching_part(json.loads(str(z["settings"])), settings)

def run_null(perms, model, graphs, ids, folds, K, draws, device, center, y_key, groups, x_index, lam, C, ds, opts, yw):
    """The permutations perms (each with its own generator, (seed, i)): held-out correlations (n x C) and the all-graph
    fits' X vectors and structure correlations
    """
    n = len(perms)
    null = np.full((n, C), np.nan)
    null_a, null_sx = np.full((n, C, ds[0]), np.nan), np.full((n, C, ds[0]), np.nan)
    null_sy = np.full((n, C, ds[1]), np.nan, dtype=np.float32)
    t0 = time.time()
    for j, bi in enumerate(perms):
        rng = np.random.default_rng([opts.seed, int(bi)])
        torch.manual_seed(1_000_003 * opts.seed + int(bi)) # the fits' gate noise
        fs = [s.select_x(x_index) for s in reasoning.fold_statistics(model, graphs, ids, folds, K, range(draws), device, center, y_key, groups, rng)]
        null[j] = heldout_correlations(fs, lam, center, C, device, opts.max_iters)[0]
        fs_all = reasoning.combine_statistics(fs, center)
        nm = fit_all(fs_all, lam, C, ds, device, opts.max_iters, yw)
        if nm is not None:
            na = nm.canonical_weight_vectors[0]
            nsx, nsy = reasoning.structure_correlations(nm.canonical_weight_vectors, fs_all)
            null_a[j, :len(na)], null_sx[j, :len(na)], null_sy[j, :len(na)] = na, nsx, nsy
        eta = (time.time() - t0) / (j + 1) * (n - j - 1)
        print(f'null {bi + 1} ({j + 1}/{n}): ' + ' '.join(f'{v:.3f}' for v in null[j]) + (f' (ETA {eta / 3600:.1f} h)' if j in (0, 9) or (j + 1) % 100 == 0 else ''), flush=True)
    return null, null_a, null_sx, null_sy

def load_parts(parts_dir: str, settings: dict, n_null: int, C: int):
    """The permutations < n_null found in matching parts: {index: (null, a, sx, sy)}; parts with other settings are
    skipped with a message
    """
    found = dict()
    for fp in sorted(glob.glob(os.path.join(parts_dir, 'perm_*.npz'))):
        z = np.load(fp, allow_pickle=False)
        if not matching_part(json.loads(str(z["settings"])), settings):
            print(f'(null part {os.path.basename(fp)}: other settings; skipped)'); continue
        for j, bi in enumerate(z["perms"]):
            if bi < n_null: found[int(bi)] = (z["null"][j, :C], z["null_a"][j, :C], z["null_sx"][j, :C], z["null_sy"][j, :C])
    return found

def abs_cos(u: np.ndarray, v: np.ndarray) -> float:
    """|cos| between two vectors (NaN if either is missing or zero)
    """
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    return float(abs(u @ v) / (nu * nv)) if np.all(np.isfinite(u)) and np.all(np.isfinite(v)) and nu > 0 and nv > 0 else np.nan

def stability(fold_vectors: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Per component, the median over folds of |cos| between the fold's vector and the all-graph one (folds x C x d,
    C x d; NaN for a component no fold fitted)
    """
    C = len(vectors)
    out = np.full(C, np.nan)
    for c in range(min(C, fold_vectors.shape[1])):
        v = [abs_cos(f[c], vectors[c]) for f in fold_vectors]
        if np.isfinite(v).any(): out[c] = np.nanmedian(v)
    return out

def keep_components(p: np.ndarray, stab: np.ndarray, alpha: float, threshold: float) -> int:
    """The leading components, in order, with p < alpha (p NaN: no null, not checked) and stability >= threshold
    """
    n = 0
    for pc, sc in zip(p, stab):
        if not (np.isfinite(sc) and sc >= threshold) or (np.isfinite(pc) and pc >= alpha): break
        n += 1
    return n

def orient(cca, head_weight: np.ndarray):
    """Flips each component (a and b together) so that b . w >= 0
    """
    a, b = cca.canonical_weight_vectors
    s = np.where(b @ head_weight < 0, -1.0, 1.0)[:, None]
    cca.canonical_weight_vectors = (a * s, b * s)

def plot_null(null: np.ndarray, observed: np.ndarray, fpath: str, n_kept: int = None):
    """Per component, the histogram of the null's held-out correlations, the observed value dashed and the permutation
    p (floor 1 / (n + 1)) in the title; components past n_kept marked "not kept"
    """
    Cn = null.shape[1]
    fig, axes = plt.subplots(1, Cn, figsize=(2.8 * Cn, 2.6), squeeze=False, constrained_layout=True)
    for c, ax in enumerate(axes[0]):
        nc = null[:, c][~np.isnan(null[:, c])]
        p = (1 + np.sum(nc >= observed[c])) / (1 + len(nc)) if len(nc) and np.isfinite(observed[c]) else np.nan
        ax.hist(nc, bins=20, color=GDV["grey"]); refline(ax, x=observed[c]); frame(ax)
        lo, hi = min(nc.min(initial=np.inf), observed[c]), max(nc.max(initial=-np.inf), observed[c])
        if np.isfinite(lo) and np.isfinite(hi): ax.set_xlim(lo - 0.08 * (hi - lo + 1e-3), hi + 0.08 * (hi - lo + 1e-3))
        ps = fmt_p(p, 1 / (len(nc) + 1))
        ax.set_title(f'C{c + 1}: p {ps if ps[0] in "<≤" else "= " + ps}' + (' (not kept)' if n_kept is not None and c >= n_kept else ''), fontsize=9)
        ax.set_xlabel('Held-out correlation')
        if c == 0: ax.set_ylabel('Permutations')
    savefig(fig, fpath)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reasoning_dir", type=str)
    parser.add_argument("--lambdax", type=float, default=None, help="Default: the 5_1 choice (models/scca_cv.json)")
    parser.add_argument("-C", "--components", type=int, default=7, help="Components fitted (the cap; --stability / --alpha choose the kept ones)")
    parser.add_argument("--stability", type=float, default=0.7, help="Kept components: median fold |cos| (smaller of X, Y) at least this")
    parser.add_argument("--alpha", type=float, default=0.05, help="Kept components: permutation p below this")
    parser.add_argument("-i", "--max_iters", type=int, default=60, help="Epochs per fit (each 50 full-data steps)")
    parser.add_argument("--n_null", type=int, default=1000, help="Permutations of the null (0: none, and no component kept); each = one "
            "pass + K x Cnull fits (folds) + Cnull (all graphs), Cnull the stable components; ~5 min at K 5, Cnull 5, 60 epochs: "
            "1000 take days on one GPU (scripts/5_2_null_parallel.sh)")
    parser.add_argument("--null_groups", type=str, default="clusters", choices=["clusters", "types", "graph"],
            help="Permute profiles within: expression clusters (default), cell types (--cell_types), or whole graphs")
    parser.add_argument("--n_clusters", type=int, default=15)
    parser.add_argument("--cell_types", type=str, default=None, help="CSV graph,vertex,type (--null_groups types)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--select_only", action="store_true", help="Fit the data and the folds, write the stability "
            "(models/scca_stability.json: how many components the null needs) and stop; run before --null_range")
    parser.add_argument("--null_components", type=int, default=None, help="Components in the null (default: the leading "
            "stable ones, the only ones that can be kept; e.g. 7 for p values of every component)")
    parser.add_argument("--null_parts_dir", help="Directory of permutation parts (default: statistics/scca_null_parts)")
    parser.add_argument("--null_range", type=int, nargs=2, default=None, metavar=("START", "END"), help="Only permutations "
            "START..END-1 of the null, into statistics/scca_null_parts/ (no fit, no other outputs; the full run merges them)")
    parser.add_argument("--graphs_dirpath", type=str, default=None)
    parser.add_argument("--locations", type=str, default=None)
    parser.add_argument("--learning_dirpath", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    opts = parser.parse_args()
    device = torch.device(opts.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    record = reasoning.load_data_split_record(opts.reasoning_dir)
    fold_stats, meta = reasoning.load_statistics(os.path.join(record.model_dir, 'scca_stats.npz'))
    center, draws, y_key = str(meta["center"]), int(meta["draws"]), str(meta["y_key"])
    markers, ycols = [str(m) for m in meta["markers"]], [str(c) for c in meta["ycols"]]
    x_index = np.asarray(meta["x_index"]) if "x_index" in meta else np.arange(len(markers)) # X columns of the model's input (5_1)
    lam = opts.lambdax
    if lam is None:
        with open(os.path.join(record.model_dir, 'scca_cv.json')) as f: lam = float(json.load(f)["lambdax"])
    K = len(fold_stats)
    print(f'{K} folds, centering {center}, {draws} draws, lambdax {lam:g}, {opts.components} components')
    stats_digest = file_digest(os.path.join(record.model_dir, 'scca_stats.npz'))
    parts_dir = opts.null_parts_dir or os.path.join(record.statistics_dir, 'scca_null_parts')
    if opts.null_groups == "types" and opts.n_null > 0 and not opts.select_only and opts.null_range is None:
        # Detect an unverifiable resume before fitting the observed model or replacing its outputs.
        requested = null_settings(opts, lam, 0, markers, stats_digest)
        for fp in glob.glob(os.path.join(parts_dir, 'perm_*.npz')):
            with np.load(fp, allow_pickle=False) as part:
                stored = json.loads(str(part["settings"]))
            if stored.get("null_groups") == "types" and "cell_types_sha256" not in stored:
                matching_part(stored, {**requested, "C": stored["C"]})
    stab_fp = os.path.join(record.model_dir, 'scca_stability.json')
    def null_components(n_stable: int, n_fitted: int) -> int:
        """The components the null needs: the leading stable ones (later ones cannot be kept), or --null_components
        """
        return min(opts.null_components, n_fitted) if opts.null_components is not None else n_stable
    if opts.null_range is not None: # one part of the null: checked before the model is loaded (a part done or not needed: stop)
        assert os.path.exists(stab_fp), f'--null_range: no {stab_fp} (run 5_2 --select_only first)'
        with open(stab_fp) as f: st = json.load(f)
        assert abs(st["lambdax"] - lam) < 1e-12 and st["threshold"] == opts.stability and st["seed"] == opts.seed, \
                f'{stab_fp}: other lambdax / threshold / seed (rerun 5_2 --select_only)'
        Cnull = null_components(st["n_stable"], st["n_fitted"])
        if Cnull == 0: print('no stable component: the null is not needed'); raise SystemExit(0)
        start, end = opts.null_range
        part_fp = os.path.join(parts_dir, f'perm_{start:05d}_{end:05d}.npz')
        part_settings = null_settings(opts, lam, Cnull, markers, stats_digest)
        if part_done(part_fp, part_settings): print(f'{part_fp} exists with these settings; nothing to do'); raise SystemExit(0)

    model, graphs, info, _ = reasoning.load_combined(opts.reasoning_dir, device, dict(graphs_dirpath=opts.graphs_dirpath,
            locations=opts.locations, learning_dirpath=opts.learning_dirpath))
    model = model.to(device).eval()
    assert [str(graphs.markers[j]) for j in x_index] == markers and reasoning.column_names(model, graphs.markers) == ycols, 'model / statistics mismatch (rerun 5_1)'
    hw = model.head.weight[0].detach().cpu().numpy()
    yw = hw if y_key == 'standardized' else np.ones_like(hw) # weighted: the logit is the sum of the columns
    ds = [len(markers), len(ycols)]
    ids, folds = [str(g) for g in meta["graphs"]], np.asarray(meta["folds"])
    def null_groups():
        if opts.null_groups == "clusters":
            return reasoning.expression_clusters(model, graphs, ids, opts.n_clusters, seed=opts.seed)
        if opts.null_groups == "types":
            assert opts.cell_types, '--null_groups types needs --cell_types'
            groups = reasoning.load_cell_types(opts.cell_types, graphs, ids)
            if file_digest(opts.cell_types) != part_settings["cell_types_sha256"]:
                raise ValueError("Cell-type annotations changed while preparing the null")
            return groups
        return {gf: np.zeros(graphs.graphs[gf].x.shape[0], dtype=int) for gf in ids}
    if opts.null_range is not None: # one part of the null only
        out = run_null(range(start, end), model, graphs, ids, folds, K, draws, device, center, y_key, null_groups(), x_index,
                       lam, Cnull, ds, opts, yw)
        os.makedirs(parts_dir, exist_ok=True)
        with NamedTemporaryFile(dir=parts_dir, suffix='.npz', delete=False) as tmp:
            try:
                np.savez(tmp, perms=np.arange(start, end), null=out[0], null_a=out[1], null_sx=out[2], null_sy=out[3], settings=json.dumps(part_settings))
                tmp.flush()
                umask = os.umask(0); os.umask(umask); os.chmod(tmp.name, 0o666 & ~umask) # as an ordinary new file
                os.replace(tmp.name, part_fp)
            finally:
                if os.path.exists(tmp.name): os.unlink(tmp.name)
        print(f'saved {part_fp}'); raise SystemExit(0)

    # the fit on all graphs (seeded: --select_only and the full run fit the same components)
    torch.manual_seed(opts.seed)
    all_stats = reasoning.combine_statistics(fold_stats, center)
    cca = fit_all(all_stats, lam, opts.components, ds, device, opts.max_iters, yw)
    assert cca is not None, 'no component fitted'
    a, b = cca.canonical_weight_vectors
    Cn = len(a)
    fitted = cca.correlation(all_stats)
    sx, sy = reasoning.structure_correlations(cca.canonical_weight_vectors, all_stats)
    np.savez(os.path.join(record.statistics_dir, 'scca_structure.npz'), sx=sx, sy=sy, markers=np.array(markers), ycols=np.array(ycols))
    print('in-sample correlations: ' + ' '.join(f'{r:.3f}' for r in fitted) + '; nonzero X loadings: ' + ' '.join(str(int(np.count_nonzero(r))) for r in a))
    reasoning.save_cca_model(cca, os.path.join(record.model_dir, 'scca_model.p'))
    savefig(cca.plot_fit(), os.path.join(record.plots_dir, 'scca_model_fit'))

    with open(os.path.join(record.statistics_dir, 'scca_loadings_x.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(["marker"] + [f'C{c + 1}' for c in range(Cn)])
        for j, mk in enumerate(markers): w.writerow([mk] + [f'{a[c, j]:.6g}' for c in range(Cn)])
    with open(os.path.join(record.statistics_dir, 'scca_loadings_y.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(["column", "marker", "block", "head_weight"] + [f'C{c + 1}' for c in range(Cn)])
        for j, col in enumerate(ycols):
            mk, blk = split_column(col) # learned units (sgcproj proj<k>|<u>): no marker, block proj<k>
            w.writerow([col, mk or '', blk, f'{hw[j]:.6g}'] + [f'{b[c, j]:.6g}' for c in range(Cn)])

    # held-out correlations and the stability of each component across the folds (the data only)
    torch.manual_seed(opts.seed + 1)
    observed, fold_res = heldout_correlations(fold_stats, lam, center, Cn, device, opts.max_iters)
    if fold_res is not None:
        np.savez(os.path.join(record.statistics_dir, 'scca_fold_loadings.npz'), a=fold_res["a"], b=fold_res["b"], corr=fold_res["corr"],
                markers=np.array(markers), ycols=np.array(ycols))
        stab_x, stab_y = stability(np.asarray(fold_res["a"]), a), stability(np.asarray(fold_res["b"]), b)
    else:
        stab_x = stab_y = np.full(Cn, np.nan)
    stab = np.where(np.isfinite(stab_x) & np.isfinite(stab_y), np.fmin(stab_x, stab_y), np.nan) # both sides must be defined
    n_stable = keep_components(np.full(Cn, np.nan), stab, opts.alpha, opts.stability)
    Cnull = null_components(n_stable, Cn)
    if os.path.exists(stab_fp) and not opts.select_only:
        with open(stab_fp) as f: st = json.load(f)
        if st["n_stable"] != n_stable or abs(st["lambdax"] - lam) > 1e-12:
            print(f'WARNING: {n_stable} stable components here, {st["n_stable"]} in {stab_fp} (the parts of the null used that; '
                  'parts with another number of components are skipped and recomputed)')
    with open(stab_fp, 'w') as f:
        json.dump(dict(n_stable=n_stable, n_fitted=Cn, threshold=opts.stability, lambdax=lam, seed=opts.seed,
                       stability_x=[float(v) for v in stab_x], stability_y=[float(v) for v in stab_y]), f, indent=1)
    print('stability (median fold |cos|, X / Y): ' + ' '.join(f'C{c + 1} {stab_x[c]:.2f}/{stab_y[c]:.2f}' for c in range(Cn))
          + f'; {n_stable} leading stable (>= {opts.stability:g}): the null fits {Cnull} components')
    if opts.select_only: raise SystemExit(0)

    # the permutation null (Cnull components)
    rows = [[f'C{c + 1}', f'{observed[c]:.4f}', f'{fitted[c]:.4f}', '', '', '', '', 0] for c in range(Cn)]
    pvals, null_sim = np.full(Cn, np.nan), np.full(Cn, np.nan)
    if opts.n_null > 0 and Cnull > 0:
        null = np.full((opts.n_null, Cnull), np.nan)
        null_a, null_sx = np.full((opts.n_null, Cnull, ds[0]), np.nan), np.full((opts.n_null, Cnull, ds[0]), np.nan)
        null_sy = np.full((opts.n_null, Cnull, ds[1]), np.nan, dtype=np.float32)
        part_settings = null_settings(opts, lam, Cnull, markers, stats_digest)
        found = load_parts(parts_dir, part_settings, opts.n_null, Cnull)
        for bi, v in found.items(): null[bi], null_a[bi], null_sx[bi], null_sy[bi] = v
        missing = [bi for bi in range(opts.n_null) if bi not in found]
        print(f'null: {len(found)} permutations from {parts_dir}, {len(missing)} to compute')
        if missing:
            out = run_null(missing, model, graphs, ids, folds, K, draws, device, center, y_key, null_groups(), x_index, lam, Cnull, ds, opts, yw)
            null[missing], null_a[missing], null_sx[missing], null_sy[missing] = out
        np.savez(os.path.join(record.statistics_dir, 'scca_null.npz'), null=null, observed=observed[:Cnull], lambdax=lam,
                null_a=null_a, null_sx=null_sx, null_sy=null_sy, observed_sx=sx[:Cnull], observed_sy=sy[:Cnull],
                null_groups=np.array(opts.null_groups), n_clusters=opts.n_clusters, seed=opts.seed, markers=np.array(markers))
        for c in range(Cnull):
            nc = null[:, c][~np.isnan(null[:, c])]
            p = (1 + np.sum(nc >= observed[c])) / (1 + len(nc)) if len(nc) and np.isfinite(observed[c]) else np.nan # no held-out fit: no p
            pvals[c] = p
            sim = [abs_cos(v, a[c]) for v in null_a[:, c]]
            if np.isfinite(sim).any(): null_sim[c] = np.nanmedian(sim)
            rows[c] = [f'C{c + 1}', f'{observed[c]:.4f}', f'{fitted[c]:.4f}', f'{nc.mean():.4f}' if len(nc) else '', f'{nc.std(ddof=1):.4f}' if len(nc) > 1 else '',
                       f'{np.quantile(nc, 0.95):.4f}' if len(nc) else '', f'{p:.4g}', len(nc)]

    # the kept components: stable across the folds and p < alpha, in order; without a permutation p (no null, a component
    # past Cnull, or no finite null draw) a component is not kept
    p_rule = np.where(np.isfinite(pvals[:n_stable]), pvals[:n_stable], 1.0)
    n_kept = keep_components(p_rule, stab[:n_stable], opts.alpha, opts.stability)
    if opts.n_null == 0: print('--n_null 0: no permutation p, so no component is kept (downstream: --all_components)')
    if opts.n_null > 0 and Cnull > 0: plot_null(null, observed[:Cnull], os.path.join(record.plots_dir, 'scca_null'), n_kept)
    for c, r in enumerate(rows):
        r += [f'{stab_x[c]:.3f}', f'{stab_y[c]:.3f}', f'{stab[c]:.3f}', f'{null_sim[c]:.3f}' if np.isfinite(null_sim[c]) else '', int(c < n_kept)]
    with open(os.path.join(record.model_dir, 'scca_selection.json'), 'w') as f:
        json.dump(dict(n_kept=n_kept, n_stable=n_stable, n_fitted=Cn, n_null_components=Cnull, stability=opts.stability, alpha=opts.alpha,
                       n_null=opts.n_null, rule="leading components, in order, with stability (median fold |cos|, the smaller of X and Y) "
                       ">= threshold and permutation p < alpha"), f, indent=1)
    with open(os.path.join(record.statistics_dir, 'scca_null.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(["component", "heldout_corr", "insample_corr", "null_mean", "null_sd", "null_q95", "p", "n_null",
                                       "stability_x", "stability_y", "stability", "null_similarity_x", "kept"]); w.writerows(rows)
    for r in rows: print(f'{r[0]}: held-out {r[1]} (in-sample {r[2]}); null mean {r[3] or "-"}, q95 {r[5] or "-"}, p {r[6] or "-"}; '
                         f'stability X {r[8]} Y {r[9]}; null similarity {r[11] or "-"}{"; kept" if r[12] else ""}')
    print(f'{n_kept} of {Cn} components kept (stability >= {opts.stability:g}, p < {opts.alpha:g}) -> models/scca_selection.json')
