"""Tissue heterogeneity of the model's evidence, from the cross-validation runs (no fitting): how much the out-of-fold
patch logits of one tissue disagree, where in the tissue they do, and whether that relates to the label, the
prediction or its errors; and how concentrated the readout weights are on few cells.

Input: the reference's _p runs (1_1_fit_sgc_model.py; per test graph the logit of every patch of --test_draws
partition draws, out-of-fold: the model never saw the graph) and its _f runs (the graph probabilities). The patches
are mapped back to their cells with the run's own partition bank: the dataset is rebuilt from the run's args.json
(the cached banks of the fit; --graphs_dirpath / --locations override saved paths).

Per graph (each draw of each run, then the mean over draws and runs; each graph is tested once per repeat and seed):
    mean_logit      readout-weighted mean patch logit (weights a: the patch's share of the anchor mass, as the readout)
    sd_logit        readout-weighted SD of the patch logits: the spread of the local evidence
    iqr_logit       interquartile range of the patch logits (unweighted)
    frac_pos        readout-weighted share of patches whose calibrated probability (below) is >= --threshold
                    (label-1-like evidence; the same scale as the maps)
    mixing          1 - |2 frac_pos - 1|: 0 all patches on one side, 1 half and half
    moran_i         Moran's I of the patch logits over adjacent patches: spatial clustering of the evidence (1:
                    contiguous regions, 0: salt and pepper)
    neff_patches    effective number of patches of the readout (1 / sum a^2) / patches: 1 equal weights
    neff_cells      effective number of cells of the readout (each cell's weight: the mean over draws of its patch's
                    a / its cells) / cells; gini_cells: the Gini coefficient of the cell weights
    prob, correct   the graph's out-of-fold probability (_f runs, mean over runs) and whether it is on the label's side
                    of --threshold
Units: graphs, or --groups groups (the mean of their graphs).

Tests (units): each metric by label (Mann-Whitney, Cliff's delta with bootstrap CI; BH over the heterogeneity metrics:
mean_logit and frac_pos are the prediction itself, significant whenever the model works, and two such tests in the
family would loosen the others' q, so they get no q); permuted-label count of
discoveries in that family; SORBET.reasoning.niches.patient_tests), Spearman with the probability and with the confidence
|prob - 0.5|, misclassified vs correct units (Mann-Whitney, Cliff's delta), and with --categories (e.g. the CosMx best
response, 1_8_clinical_confounding.py's clinical CSV) Kruskal-Wallis across the categories.

Outputs (--out_dir, default <learning_dirpath>/../heterogeneity/):
    heterogeneity_graphs.csv, heterogeneity_units.csv   the metrics per graph / unit, with label, probability, category
    heterogeneity_tests.csv                             the tests above
    heterogeneity_cells.npz                             per cell: graph, vertex, x, y (um), logit (the mean logit of its
                                                        patches over draws and runs), prob (the mean over draws and runs of
                                                        its patch's calibrated probability), weight (its readout weight)
    plots/heterogeneity_patches     per graph (rows, ordered by probability), the readout-weighted distribution of its
                                    patch logits, with label and probability
    plots/heterogeneity_scatter     sd_logit, mixing and moran_i against the probability (misclassified: crosses)
    plots/heterogeneity_by_label    the metrics by label, or by category (--category_order, else by label then median
                                    probability); points coloured by label (--replot_by_label: only this chart, from the CSVs)
    plots/heterogeneity_maps        the tissue: cells at their positions coloured by their probability (below), for --maps
                                    graphs (per label the most and the least mixed), with their readout weight maps (log2
                                    weight relative to uniform; the weights' Gini in the titles)
    plots/heterogeneity_grid_<label>  per label, every graph ordered by probability: its probability map above its
                                    readout weight map (--grid_cols graphs per row)
    plots/maps_probability/<graph>.png         each graph's probability map without annotation
    plots/maps_weight_vs_uniform/<graph>.png   each graph's readout weight map (log2 relative to uniform) without annotation
    plots/maps/<graph>              each graph's annotated probability and readout weight maps (--all_maps)
    Every tissue map draws the cells' outlines when the locations file has them (CosMx polygons; --polygons), else
    the centroids.
A cell's probability: in each partition draw of each run, the run's own calibration (alpha, beta, scale of the split,
the _f run's selection_<i>.json) applied to the logit of the cell's patch, sigmoid(alpha * logit / scale + beta) - the
graph probability if every patch scored as this one - averaged over the draws and runs (checked: the calibrated
readout reproduces the _f probabilities). Colours: GeoDataViz palette (probability blue 0 - grey 0.5 - red 1; weights
green below - purple above uniform; label 1 red, label 0 blue); --label_names names the labels.

Usage (from the repository root):
    python3 scripts/1_7_tissue_heterogeneity.py outputs/CosMx/learning/ --run "abl_cosmx_ref_p_s{seed}_C0.1" \\
        [--categories outputs/report/clinical_cosmx.csv --category_column best_response] [--groups groups.csv] [--maps 8] [--all_maps]
        [--label_names Non-responder Responder] [--grid_cols 6] [--category_order PD SD PR CR] [--replot_by_label]
"""
import os, sys, csv, json, glob, argparse, importlib.util
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS = ["mean_logit", "sd_logit", "iqr_logit", "frac_pos", "mixing", "moran_i", "neff_patches", "neff_cells", "gini_cells"]
METRIC_NAMES = {"mean_logit": "Mean subgraph\nlogit", "sd_logit": "s.d. of\nsubgraph logits", "iqr_logit": "IQR of\nsubgraph logits",
                "frac_pos": "Proportion of\npositive subgraphs", "mixing": "Mixing index", "moran_i": "Moran's I",
                "neff_patches": "Effective proportion\nof subgraphs", "neff_cells": "Effective proportion\nof cells",
                "gini_cells": "Gini index of\ncell weights"} # figure titles (the SI tables' names)
PREDICTION = ["mean_logit", "frac_pos"] # the prediction itself: they differ by label whenever the model works, so they are
                                        # described (delta, CI, p) but left out of the BH family of the tests by label
BINS = np.linspace(-8, 8, 65)

def load_fit_module():
    spec = importlib.util.spec_from_file_location("fit_sgc", os.path.join(HERE, "1_1_fit_sgc_model.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def run_options(fit, args: dict, overrides: dict):
    """The fit's options from a run's args.json (parser defaults for options recorded later), with overrides
    """
    opts = fit.build_parser().parse_args([args["learning_dirpath"], args["graphs_dirpath"], args["normalization_key"], args["output_dirname"],
                                          "--locations", str(args.get("locations"))])
    legacy = {"standardize": "all", "rewire_swaps": 1} # as 1_3_summarize_ablation.LEGACY_SETTINGS: the values of runs
    # recorded before the option existed (its default has since changed)
    for k, v in {**{k: v for k, v in legacy.items() if k not in args}, **args, **{k: v for k, v in overrides.items() if v is not None}}.items():
        if hasattr(opts, k): setattr(opts, k, v)
    return opts

def fold_checker():
    spec = importlib.util.spec_from_file_location("summarize_ablation", os.path.join(os.path.dirname(os.path.abspath(__file__)), "1_3_summarize_ablation.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def read_patch_run(run, checker):
    """Read matching patch and graph predictions, draw indices and the saved outer-fold calibration."""
    import re
    run = Path(run)
    frun = run.with_name('_f_s'.join(run.name.rsplit('_p_s', 1)))
    if frun == run: raise ValueError(f'{run}: expected a patch (_p_s) run')
    with checker.reading_run(run):
        args = checker.read_settings(run)
        if args is None or args != checker.read_settings(frun):
            raise ValueError(f'{run}: missing or incompatible settings for the full-model companion {frun}')
        draws = set(range(json.loads(args.get('test_draws', '20'))))
        calibration = json.loads(args.get('calibration', '"crossfit"'))
        full = checker.load_splits(frun)
        splits, probs, labels, pscore, calib, split = {}, {}, {}, {}, {}, {}
        patches = defaultdict(lambda: defaultdict(dict))
        for fp in run.glob('split_*.json'):
            i = int(fp.stem.removeprefix('split_'))
            (ids, ys, ps, _), (pids, py, pp, _) = json.loads(fp.read_text())
            if i in splits: raise ValueError(f'{fp}: duplicate fold index')
            ys, ps = checker.prediction_arrays(ids, ys, ps, fp)
            splits[i] = (ids, ys, ps)
            by_id = dict(zip(ids, ys))
            py, pp = checker.prediction_arrays(pids, py, pp, fp)
            for (gf, key), label, prob in zip(pids, py, pp):
                match = re.fullmatch(r'd(\d+)p(\d+)', key)
                if gf not in by_id or by_id[gf] != label or not match:
                    raise ValueError(f'{fp}: invalid patch patient, label or identifier {gf}, {key}')
                d, j = map(int, match.groups())
                if j in patches[gf][d]: raise ValueError(f'{fp}: duplicate patch {gf}, {key}')
                patches[gf][d][j] = float(prob)
            sf = frun / f'selection_{i}.json'
            if not sf.is_file(): raise ValueError(f'{frun}: missing {sf.name}')
            c, = json.loads(sf.read_text())['chosen']
            if c.get('calibration', calibration) != calibration: raise ValueError(f'{sf}: wrong calibration mode')
            cal = None
            if calibration != 'none':
                values = [c.get(k) for k in ('alpha', 'beta', 'scale')]
                if None in values or not np.isfinite(values).all() or values[2] <= 0:
                    raise ValueError(f'{sf}: incomplete or invalid calibration for {calibration}')
                cal = tuple(values)
            for gf, y, prob in zip(ids, ys, ps):
                if set(patches[gf]) != draws or any(set(v) != set(range(len(v))) for v in patches[gf].values()):
                    raise ValueError(f'{fp}: incomplete draws or patch indices for {gf}')
                labels[gf], pscore[gf], split[gf], calib[gf] = int(y), float(prob), i, cal
        checker.check_folds(run.parent.parent, run, splits, full, frun)
        for i, (ids, _, _) in splits.items():
            full_ids, _, full_probs = full[i]
            by_id = dict(zip(full_ids, full_probs))
            probs.update({g: float(by_id[checker.graph_id(g)]) for g in ids})
        return patches, probs, labels, pscore, calib, split


def collect_runs(L: str, pattern: str, with_splits=False):
    checker = fold_checker()
    out, settings = {}, {}
    for seed, repeat, _, run in checker.iter_runs(L, pattern, required=True):
        settings[seed, repeat] = {"run_dir": run, "settings": checker.read_settings(run)}
        data = read_patch_run(run, checker)
        out[seed, repeat] = data if with_splits else data[:-1]
    checker.check_guarded_settings('ref', settings, settings)
    return out

def moran(values: np.ndarray, edges: np.ndarray) -> float:
    """Moran's I of values over undirected edges (2 x m, each pair once or twice)
    """
    if edges.size == 0 or len(values) < 3: return np.nan
    e = np.unique(np.sort(edges, axis=0), axis=1); e = e[:, e[0] != e[1]]
    z = values - values.mean(); den = (z ** 2).sum()
    if e.shape[1] == 0 or den <= 0: return np.nan
    return float(len(values) / (2 * e.shape[1]) * 2 * (z[e[0]] * z[e[1]]).sum() / den)

def gini(w: np.ndarray) -> float:
    w = np.sort(w); n = len(w)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(w) / (n * w.sum())) if n and w.sum() > 0 else np.nan

def draw_metrics(logit: np.ndarray, a: np.ndarray, edges: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    """One draw's metrics (module docstring): logit, a (readout weights), the patch adjacency, the patches' calibrated
    probabilities (frac_pos, mixing: the weighted share of patches at or above threshold)
    """
    mu = float((a * logit).sum()); fp = float(a[prob >= threshold].sum())
    return {"mean_logit": mu, "sd_logit": float(np.sqrt((a * (logit - mu) ** 2).sum())), "iqr_logit": float(np.subtract(*np.percentile(logit, [75, 25]))),
            "frac_pos": fp, "mixing": max(0.0, 1 - abs(2 * fp - 1)), "moran_i": moran(logit, edges), "neff_patches": float(1 / (a ** 2).sum() / len(a))}

sys.path.insert(0, HERE)
from _style import GDV, COLOR, frame, savefig, tissue_map, Outlines, safe as SAFE, LABEL_CMAP as PROB_CMAP, SIGNED_CMAP as WEIGHT_CMAP, tissue_name # the figures' shared style
LABELS = {0: "label 0", 1: "label 1"} # --label_names

def plot_by_label(urows, q, out, category_order=None):
    """plots/heterogeneity_by_label: each metric per category (with --categories; ordered by --category_order, else by
    label and then median probability, e.g. PD, SD, PR, CR) or per label; points coloured by their label; q(label) from
    the tests (q: one per METRICS)
    """
    name = lambda l: LABELS[int(l)]
    cats = {r["category"] for r in urows if r["category"]}
    if cats:
        med = lambda c: (np.mean([r["label"] for r in urows if r["category"] == c]), np.median([r["prob"] for r in urows if r["category"] == c]))
        cats = [c for c in category_order if c in cats] + sorted(cats - set(category_order), key=med) if category_order else sorted(cats, key=med)
        groups_of = lambda m: [(c, [r for r in urows if r["category"] == c]) for c in cats]
    else:
        groups_of = lambda m: [(name(l), [r for r in urows if r["label"] == l]) for l in (0, 1)]
    fig, axes = plt.subplots(1, len(METRICS), figsize=(1.6 * len(METRICS) + 1, 3), squeeze=False)
    for ax, (j, m) in zip(axes[0], enumerate(METRICS)):
        groups = groups_of(m)
        ax.boxplot([[r[m] for r in g] for _, g in groups], widths=0.6, showfliers=False, medianprops=dict(color='k'))
        ax.set_xticks(range(1, len(groups) + 1))
        ax.set_xticklabels([n for n, _ in groups], rotation=45, ha='right')
        for i, (_, g) in enumerate(groups):
            ax.scatter(np.full(len(g), i + 1) + np.random.default_rng(i).uniform(-0.15, 0.15, len(g)), [r[m] for r in g], s=7,
                       color=[COLOR[int(r["label"])] for r in g], alpha=0.8, linewidths=0, zorder=3)
        ax.set_title(f'{METRIC_NAMES.get(m, m)}\n' + (f'q(label) {q[j]:.2g}' if np.isfinite(q[j]) else 'the prediction (no test)'), fontsize=7); ax.tick_params(labelsize=6)
        frame(ax)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker='o', ls='', color=COLOR[l], markersize=4, label=name(l)) for l in (0, 1)], fontsize=7,
               frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
    savefig(fig, os.path.join(out, 'plots', 'heterogeneity_by_label'))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("learning_dirpath")
    p.add_argument("--run", required=True, help="The reference's _p runs, with {seed} (e.g. abl_cosmx_ref_p_s{seed}_C0.1)")
    p.add_argument("--groups", default=None, help="CSV graph,group: units = groups (e.g. the ROIs of one patient)")
    p.add_argument("--categories", default=None, help="CSV with a graph column and --category_column (e.g. 1_8's clinical CSV)")
    p.add_argument("--category_column", default="best_response")
    p.add_argument("--category_order", nargs='+', default=None, help="Order of the categories in the charts (default: by label, then "
                   "median probability)")
    p.add_argument("--replot_by_label", action="store_true", help="Only redraw plots/heterogeneity_by_label from the saved "
                   "heterogeneity_units.csv and heterogeneity_tests.csv (no runs or dataset)")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--maps", type=int, default=8, help="Graphs in the map gallery (per label, half the most and half the least mixed)")
    p.add_argument("--all_maps", action="store_true", help="Also each graph's annotated maps (plots/maps/)")
    p.add_argument("--grid_cols", type=int, default=6, help="Graphs per row of the per-label grids")
    p.add_argument("--polygons", default="auto", choices=["auto", "on", "off"], help="Every tissue map with the cells' outlines "
                   "when the locations file has them (auto: CosMx), else centroids")
    p.add_argument("--label_names", nargs=2, default=None, metavar=("LABEL0", "LABEL1"), help="Names of labels 0 and 1 (e.g. "
                   "Non-responder Responder)")
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--n_perm", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--graphs_dirpath", default=None)
    p.add_argument("--locations", default=None)
    p.add_argument("--partition_cache", default=None)
    p.add_argument("--out_dir", default=None)
    a = p.parse_args()
    if a.label_names: LABELS.update({0: a.label_names[0], 1: a.label_names[1]})
    out = a.out_dir or os.path.join(os.path.dirname(os.path.normpath(a.learning_dirpath)), 'heterogeneity')
    os.makedirs(os.path.join(out, 'plots'), exist_ok=True)
    if a.replot_by_label:
        with open(os.path.join(out, 'heterogeneity_units.csv')) as f:
            urows = [{k: (v if k in ("unit", "category") else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]
        with open(os.path.join(out, 'heterogeneity_tests.csv')) as f: qs = {r["metric"]: float(r["q_label"]) for r in csv.DictReader(f)}
        plot_by_label(urows, [qs[m] for m in METRICS], out, a.category_order)
        print(f'redrew {os.path.join(out, "plots", "heterogeneity_by_label")}'); sys.exit()

    runs = collect_runs(a.learning_dirpath, a.run)
    assert runs, f'no runs {a.run} in {a.learning_dirpath}'
    seeds = sorted({s for s, _ in runs})
    first = next(d for d in glob.glob(os.path.join(a.learning_dirpath, 'repeat_*', 'perf', a.run.replace('{seed}', '*'))) if os.path.exists(os.path.join(d, 'args.json')))
    fit = load_fit_module()
    opts = run_options(fit, json.load(open(os.path.join(first, 'args.json'))),
                       dict(graphs_dirpath=a.graphs_dirpath, locations=a.locations, partition_cache=a.partition_cache))
    from SORBET.learning.data_loading import load_dataset
    from SORBET.reasoning import niches
    dataset = load_dataset(opts)
    print(f'{len(runs)} runs (seeds {seeds}, {len({r for _, r in runs})} repeats); dataset rebuilt from {first}/args.json')

    per_graph = defaultdict(lambda: defaultdict(list)) # graph -> metric -> values (one per run)
    cell_logit, cell_prob, cell_weight, cell_n = dict(), dict(), dict(), defaultdict(int)
    max_dev_f, uncalibrated = 0.0, 0 # the _f graph probabilities recomputed from the calibrated readout; runs without a calibration
    hist = defaultdict(lambda: np.zeros(len(BINS) - 1))
    max_dev = 0.0 # the _p runs' graph scores recomputed from the patches and the rebuilt banks' weights
    probs, labels = defaultdict(list), dict()
    for seed in seeds:
        dataset.seed = seed # the run's banks (cached per settings and seed)
        parts = dict()
        for (s, r), (patches, gprobs, glabels, pscore, gcal) in runs.items():
            if s != seed: continue
            labels.update(glabels)
            for gf, pr in gprobs.items(): probs[gf].append(pr)
            for gf, draws in patches.items():
                n = dataset.graphs[gf].x.shape[0]
                if gf not in cell_logit: cell_logit[gf], cell_prob[gf], cell_weight[gf] = np.zeros(n), np.zeros(n), np.zeros(n)
                ms, score, fprob = defaultdict(list), [], []
                cal = gcal.get(gf)
                if cal is None: uncalibrated += 1
                # the run's calibration applied to a patch logit: the graph probability if every patch scored as this one
                calibrate = (lambda z: 1 / (1 + np.exp(-(cal[0] * z / cal[2] + cal[1])))) if cal is not None else (lambda z: 1 / (1 + np.exp(-z)))
                for d, pj in draws.items():
                    if (gf, d) not in parts:
                        h = dataset.get(gf, d)
                        parts[(gf, d)] = (h.assign_1.numpy(), h.patch_mass.numpy().astype(float), h.edge_index_1.numpy())
                    assign, mass, edges = parts[(gf, d)]
                    assert len(pj) == len(mass), f'{gf} draw {d}: {len(pj)} patch predictions, {len(mass)} patches (other banks than the fit?)'
                    pv = np.clip(np.array([pj[j] for j in range(len(mass))]), 1e-7, 1 - 1e-7)
                    logit, w = np.log(pv / (1 - pv)), mass / mass.sum()
                    score.append(float((w * pv).sum())); fprob.append(float(calibrate((w * logit).sum())))
                    cp = calibrate(logit)
                    for k, v in draw_metrics(logit, w, edges, cp, a.threshold).items(): ms[k].append(v)
                    size = np.bincount(assign, minlength=len(w))
                    cell_logit[gf] += logit[assign]; cell_prob[gf] += cp[assign]; cell_weight[gf] += (w / np.maximum(size, 1))[assign]; cell_n[gf] += 1
                    hist[gf] += np.histogram(np.clip(logit, BINS[0], BINS[-1] - 1e-9), BINS, weights=w)[0]
                for k, v in ms.items(): per_graph[gf][k].append(float(np.nanmean(v)))
                if gf in pscore: max_dev = max(max_dev, abs(np.mean(score) - pscore[gf]))
                if gf in gprobs and cal is not None: max_dev_f = max(max_dev_f, abs(np.mean(fprob) - gprobs[gf]))
    print(f'bank check: the _p graph scores recomputed from the patch predictions and the rebuilt partitions differ by at most {max_dev:.1e}')
    assert max_dev < 1e-3, 'the rebuilt partition banks do not match the fit\'s (other settings, graphs or cache?)'
    print(f'calibration check: the _f graph probabilities recomputed from the calibrated readout differ by at most {max_dev_f:.1e}'
          + (f'; {uncalibrated} graph x run without a calibration (cells: the uncalibrated sigmoid)' if uncalibrated else ''))
    if max_dev_f > 1e-3: print('warning: the calibrated readout does not reproduce the _f probabilities (pool_stats other than the mean?); '
                               'the cell probabilities apply the calibration to single patches regardless')
    graphs = sorted(per_graph)
    for gf in graphs:
        cell_logit[gf] /= cell_n[gf]; cell_prob[gf] /= cell_n[gf]; cell_weight[gf] /= cell_n[gf]
        w = cell_weight[gf] / cell_weight[gf].sum()
        per_graph[gf]["neff_cells"] = [float(1 / (w ** 2).sum() / len(w))]; per_graph[gf]["gini_cells"] = [gini(w)]

    cat = dict()
    if a.categories:
        with open(a.categories) as f:
            cat = {r["graph"]: r.get(a.category_column, '') for r in csv.DictReader(f)}
    gid = lambda gf: gf[:-3] if gf.endswith('.pt') else gf
    rows = []
    for gf in graphs:
        pr = float(np.mean(probs[gf])) if probs[gf] else np.nan
        rows.append({"graph": gid(gf), "label": labels[gf], "prob": pr, "correct": int((pr >= a.threshold) == bool(labels[gf])) if np.isfinite(pr) else '',
                     "n_cells": len(cell_logit[gf]), "runs": len(per_graph[gf]["sd_logit"]), "category": cat.get(gid(gf), ''),
                     **{m: float(np.nanmean(per_graph[gf][m])) for m in METRICS}})
    with open(os.path.join(out, 'heterogeneity_graphs.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # units
    unit_of = niches.units([r["graph"] for r in rows], a.groups)
    members = defaultdict(list)
    for r in rows: members[unit_of[r["graph"]]].append(r)
    U = sorted(members)
    assert all(len({r["label"] for r in members[u]}) == 1 for u in U), 'labels differ within a group'
    urows = [{"unit": u, "graphs": len(members[u]), "label": members[u][0]["label"], "category": members[u][0]["category"],
              **{k: float(np.nanmean([r[k] for r in members[u]])) for k in ["prob"] + METRICS}} for u in U]
    for r in urows: r["correct"] = int((r["prob"] >= a.threshold) == bool(r["label"])) if np.isfinite(r["prob"]) else -1
    with open(os.path.join(out, 'heterogeneity_units.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(urows[0])); w.writeheader(); w.writerows(urows)
    y = np.array([r["label"] for r in urows]); X = np.array([[r[m] for m in METRICS] for r in urows])
    prob = np.array([r["prob"] for r in urows]); correct = np.array([r["correct"] for r in urows])

    res = niches.patient_tests(X, y, a.n_boot, 0, seed=a.seed) # deltas, CIs and p of every metric
    het = [j for j, m in enumerate(METRICS) if m not in PREDICTION] # the BH family (module docstring)
    fam = niches.patient_tests(X[:, het], y, 0, a.n_perm, seed=a.seed) # its q and permuted-label discoveries
    res["q"] = np.full(len(METRICS), np.nan); res["q"][het] = fam["q"]
    for k in ("discoveries", "null_discoveries_mean", "null_discoveries_q95"): res[k] = fam[k]
    tests = []
    for j, m in enumerate(METRICS):
        ok = np.isfinite(X[:, j]) & np.isfinite(prob)
        t = {"metric": m, "units": int(ok.sum()), "mean_label0": res["mean_0"][j], "mean_label1": res["mean_1"][j], "delta_label": res["delta"][j],
             "delta_label_lo": res["delta_lo"][j], "delta_label_hi": res["delta_hi"][j], "p_label": res["p"][j], "q_label": res["q"][j]}
        t["rho_prob"], t["p_rho_prob"] = stats.spearmanr(X[ok, j], prob[ok]) if ok.sum() > 2 else (np.nan, np.nan)
        t["rho_confidence"], t["p_rho_confidence"] = stats.spearmanr(X[ok, j], np.abs(prob[ok] - 0.5)) if ok.sum() > 2 else (np.nan, np.nan)
        wr, ri = X[ok & (correct == 0), j], X[ok & (correct == 1), j]
        t["n_wrong"], t["mean_wrong"], t["mean_correct"] = len(wr), wr.mean() if len(wr) else np.nan, ri.mean() if len(ri) else np.nan
        t["delta_wrong"] = niches.cliffs_delta(wr, ri)
        t["p_wrong"] = stats.mannwhitneyu(wr, ri).pvalue if len(wr) >= 2 and len(ri) >= 2 else np.nan
        groups = defaultdict(list)
        for r in urows:
            if r["category"] and np.isfinite(r[m]): groups[r["category"]].append(r[m])
        g = [v for v in groups.values() if len(v) >= 2]
        t["p_category"] = stats.kruskal(*g).pvalue if len(g) >= 2 else np.nan
        tests.append(t)
    with open(os.path.join(out, 'heterogeneity_tests.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(tests[0])); w.writeheader()
        w.writerows([{k: (f'{v:.4g}' if isinstance(v, float) else v) for k, v in t.items()} for t in tests])
    print(f'{len(urows)} units ({int(y.sum())} label 1), {int((correct == 0).sum())} misclassified at {a.threshold:g}; permuted-label discoveries '
          f'(q < 0.05, the {len(het)} heterogeneity metrics): observed {res["discoveries"]}, expected {res["null_discoveries_mean"]:.2f}')
    for t in tests:
        print(f'  {t["metric"]:12s} label: delta {t["delta_label"]:+.2f} [{t["delta_label_lo"]:+.2f}, {t["delta_label_hi"]:+.2f}] q {t["q_label"]:.3g}; '
              f'rho(prob) {t["rho_prob"]:+.2f}, rho(confidence) {t["rho_confidence"]:+.2f}; misclassified vs correct: delta {t["delta_wrong"]:+.2f} p {t["p_wrong"]:.3g}'
              + (f'; categories p {t["p_category"]:.3g}' if np.isfinite(t["p_category"]) else ''))

    ids = sorted(cell_logit)
    np.savez_compressed(os.path.join(out, 'heterogeneity_cells.npz'), graph=np.concatenate([np.full(len(cell_logit[g]), gid(g)) for g in ids]),
                        vertex=np.concatenate([np.asarray(dataset.vertex_ids[g]).astype(str) for g in ids]),
                        xy=np.vstack([np.asarray(dataset.coords[g]) for g in ids]), logit=np.concatenate([cell_logit[g] for g in ids]),
                        prob=np.concatenate([cell_prob[g] for g in ids]),
                        weight=np.concatenate([cell_weight[g] for g in ids]))

    # charts (GeoDataViz palette: label 1 red, label 0 blue)
    name = lambda l: LABELS[int(l)]
    order = sorted(rows, key=lambda r: r["prob"])
    H = np.array([hist[r["graph"] + '.pt'] / max(hist[r["graph"] + '.pt'].sum(), 1e-12) for r in order])
    fig, (ax, axl) = plt.subplots(1, 2, figsize=(7, 0.16 * len(order) + 1.5), gridspec_kw=dict(width_ratios=[5, 1.2]), sharey=True)
    vmax = float(np.percentile(H[:, 1:-1], 99)) if H.shape[1] > 2 and np.any(H[:, 1:-1] > 0) else None # interior bins set the scale; the clipped edge bins saturate
    im = ax.imshow(H, aspect='auto', cmap='Greys', vmin=0, vmax=vmax, extent=[BINS[0], BINS[-1], len(order) - 0.5, -0.5], interpolation='nearest')
    cax = ax.inset_axes([0.3, 1.0 + 0.25 / fig.get_figheight(), 0.4, 0.08 / fig.get_figheight()]) # above the panel; keeps its rows aligned with the bars
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', extend='max' if vmax is not None else 'neither')
    cb.ax.xaxis.set_ticks_position('top'); cb.ax.xaxis.set_label_position('top')
    cb.set_label('Proportion of subgraph weight', fontsize=7); cb.ax.tick_params(labelsize=6)
    ax.axvline(0, color='k', lw=0.8, ls='--')
    ax.set(xlabel='Subgraph score (out-of-fold logit)', yticks=range(len(order)))
    ax.set_yticklabels([tissue_name(r["graph"]) for r in order], fontsize=max(3, min(7, 400 / len(order))))
    axl.barh(range(len(order)), [r["prob"] for r in order], color=[COLOR[r["label"]] for r in order])
    axl.axvline(a.threshold, color='k', lw=0.8, ls='--'); axl.set(xlim=(0, 1), xlabel='Out-of-fold probability')
    from matplotlib.patches import Patch
    axl.legend(handles=[Patch(color=COLOR[1], label=name(1)), Patch(color=COLOR[0], label=name(0))], fontsize=6, frameon=False,
               loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
    for x in (ax, axl): frame(x)
    savefig(fig, os.path.join(out, 'plots', 'heterogeneity_patches'))

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), layout='constrained') # constrained: the y labels clear the neighbor panel
    for ax, m in zip(axes, ("sd_logit", "mixing", "moran_i")):
        for lab in (1, 0):
            for ok, mk in ((1, 'o'), (0, 'x')):
                sel = [r for r in urows if r["label"] == lab and r["correct"] == ok]
                ax.scatter([r["prob"] for r in sel], [r[m] for r in sel], c=COLOR[lab], marker=mk, s=22 if mk == 'o' else 30, alpha=0.85,
                           label=name(lab) + ('' if ok else ', misclassified'))
        t = next(t for t in tests if t["metric"] == m)
        ax.axvline(a.threshold, color='k', lw=0.8, ls='--')
        ax.set(xlabel='Out-of-fold probability', ylabel=METRIC_NAMES.get(m, m), title=f'ρ (confidence) {t["rho_confidence"]:+.2f}')
        frame(ax)
    axes[0].legend(fontsize=6, frameon=True, framealpha=0.85, edgecolor='0.8')
    savefig(fig, os.path.join(out, 'plots', 'heterogeneity_scatter'))

    plot_by_label(urows, res["q"], out, a.category_order)

    # tissue maps: each cell's probability (mean over draws and runs of its patch's calibrated probability) and its
    # readout weight (log2 of the weight relative to uniform; the weights' Gini in the titles)
    wl = float(np.percentile(np.abs(np.concatenate([np.log2(np.maximum(cell_weight[g] * len(cell_weight[g]), 1e-3)) for g in ids])), 99)) or 1.0
    outlines_of = Outlines(opts.locations, opts.px_size, a.polygons) # the cells' outlines (um; CosMx), else centroids
    def cell_map(ax, gf, values, title, cmap, vmin, vmax, outlines):
        polys = outlines_of.get(gf, dataset.vertex_ids[gf]) if outlines else None
        return tissue_map(ax, values, cmap, vmin, vmax, xy=None if polys is not None else np.asarray(dataset.coords[gf]), polys=polys, title=title)
    def prob_map(ax, gf, title=None, outlines=True):
        return cell_map(ax, gf, cell_prob[gf], title, PROB_CMAP, 0, 1, outlines)
    def weight_map(ax, gf, title=None, outlines=True):
        return cell_map(ax, gf, np.log2(np.maximum(cell_weight[gf] * len(cell_weight[gf]), 1e-3)), title, WEIGHT_CMAP, -wl, wl, outlines)
    head = lambda r: f'{r["graph"]}\n{name(r["label"])}, p {r["prob"]:.2f}'
    def bars(fig, sc, sw, axes_p, axes_w):
        fig.colorbar(sc, ax=axes_p, shrink=0.6, label='probability (mean, out of fold)')
        fig.colorbar(sw, ax=axes_w, shrink=0.6, label='log2 weight / uniform')
    # the gallery: per label, the most and the least mixed graphs
    k = max(1, a.maps // 4)
    chosen = []
    for lab in (1, 0):
        rs = sorted([r for r in rows if r["label"] == lab], key=lambda r: -r["mixing"])
        chosen += rs[:k] + [r for r in rs[::-1][:k] if r not in rs[:k]]
    if chosen:
        fig, axes = plt.subplots(2, len(chosen), figsize=(2.4 * len(chosen), 5.6), squeeze=False)
        for j, r in enumerate(chosen):
            sc = prob_map(axes[0, j], r["graph"] + '.pt', head(r) + f'\nmixing {r["mixing"]:.2f}, I {r["moran_i"]:.2f}')
            sw = weight_map(axes[1, j], r["graph"] + '.pt', f'Gini {r["gini_cells"]:.2f}')
        bars(fig, sc, sw, axes[0].tolist(), axes[1].tolist())
        savefig(fig, os.path.join(out, 'plots', 'heterogeneity_maps'))
    # per label, every graph (ordered by probability): its probability map above its readout-weight map
    for lab in (1, 0):
        rs = sorted([r for r in rows if r["label"] == lab], key=lambda r: -r["prob"])
        if not rs: continue
        nc = min(a.grid_cols, len(rs)); nr = -(-len(rs) // nc)
        fig, axes = plt.subplots(2 * nr, nc, figsize=(2.1 * nc + 1.2, 4.3 * nr), squeeze=False)
        for ax in axes.ravel(): ax.set_visible(False)
        for i, r in enumerate(rs):
            q, c = divmod(i, nc)
            axes[2 * q, c].set_visible(True); axes[2 * q + 1, c].set_visible(True)
            sc = prob_map(axes[2 * q, c], r["graph"] + '.pt', f'{r["graph"]}\np {r["prob"]:.2f}')
            sw = weight_map(axes[2 * q + 1, c], r["graph"] + '.pt', f'Gini {r["gini_cells"]:.2f}')
        height = 4.3 * nr
        fig.suptitle(f'{name(lab)} ({len(rs)}), by probability: probability (upper) and subgraph weight (lower)', fontsize=9, y=1 - 0.1 / height)
        fig.subplots_adjust(right=0.86, top=1 - 0.75 / height, hspace=0.25, wspace=0.08) # the two colour bars, one above the other
        fig.colorbar(sc, cax=fig.add_axes([0.89, 0.55, 0.015, 0.3]), label='probability (mean, out of fold)')
        fig.colorbar(sw, cax=fig.add_axes([0.89, 0.15, 0.015, 0.3]), label='log2 weight / uniform')
        savefig(fig, os.path.join(out, 'plots', f'heterogeneity_grid_{SAFE(name(lab))}'))
    # every graph alone, without annotation: its probability map and its readout weight relative to uniform (cell
    # outlines where the locations have them)
    for sub, draw in (('maps_probability', prob_map), ('maps_weight_vs_uniform', weight_map)):
        os.makedirs(os.path.join(out, 'plots', sub), exist_ok=True)
        for r in rows:
            fig, ax = plt.subplots(figsize=(3, 3)); draw(ax, r["graph"] + '.pt', outlines=True)
            for sp in ax.spines.values(): sp.set_visible(False)
            fig.savefig(os.path.join(out, 'plots', sub, f'{r["graph"]}.png'), bbox_inches='tight', pad_inches=0.02, dpi=300)
            plt.close(fig)
    if a.all_maps:
        for r in rows:
            fig, axes = plt.subplots(1, 2, figsize=(7, 3.8))
            sc = prob_map(axes[0], r["graph"] + '.pt', f'{name(r["label"])}, p {r["prob"]:.2f}\nsd {r["sd_logit"]:.2f}, mixing {r["mixing"]:.2f}, I {r["moran_i"]:.2f}', outlines=True) # the tissue ID is the SI tile label
            sw = weight_map(axes[1], r["graph"] + '.pt', f'Subgraph weight\nneff {r["neff_cells"]:.2f}, Gini {r["gini_cells"]:.2f}', outlines=True)
            fig.colorbar(sc, ax=axes[0], shrink=0.7, label='Out-of-fold probability'); fig.colorbar(sw, ax=axes[1], shrink=0.7, label='log$_2$ weight / uniform')
            savefig(fig, os.path.join(out, 'plots', 'maps', r["graph"]))
    print(f'-> {out}: heterogeneity_graphs.csv, heterogeneity_units.csv, heterogeneity_tests.csv, heterogeneity_cells.npz, plots/')
