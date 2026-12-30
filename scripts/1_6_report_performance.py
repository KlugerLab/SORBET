"""Performance report: the reference model (SORBET) against the published methods on each dataset, as a CSV, LaTeX tables
and ROC curves. The statistics are those of the ablation summary (1_3_summarize_ablation.py: its functions are used),
so the numbers match its tables.

Rows: SORBET (the reference runs, default abl_<dataset>_ref_f_s{seed}_C0.1), the published methods (1_2_fit_published_
baselines.sh: SPACE-GM, S3-CIMA, CytoCommunity, HEIST, NePSTA, CellCnn, CITRUS, and Augur read by its top-ranked
cell type, _top; its _augur (AUC-weighted), _mean and _cells combinations are supplementary; HEIST's CosMx run reads the raw counts, so its
name carries "counts" in place of the key), SORBET without graph columns (--graph_ablation, the ladder's base row:
table_graph_contribution.tex, the CSV and the supplementary table), and with --include the generic baselines (C 0.1)
and the clinical biomarkers (generic display names in GENERIC_NAMES: the tissue mean and tissue summed counts are the
runs bl_pseudobulk_mean / bl_pseudobulk_counts). Each method is compared with SORBET on the graphs, repeats and seeds both have (the summary's pairing).

Outputs (--out_dir, default outputs/report/):
    performance.csv                     every row: split-mean AUROC (mean over the test splits, then seeds and repeats)
                                        and its SE over repeats; pooled AUROC (out-of-fold predictions of all graphs per
                                        repeat) with its bootstrap 95% CI over graphs; the split-mean average precision (ap: the
                                        average precision of each test split, averaged as the AUROC) and the SD / SE across
                                        repeats of both (auroc_sd, ap_sd, ap_se: the SDs of the ROC / PR legends); the pooled
                                        average precision (boot_ap: per run on the out-of-fold predictions of all graphs,
                                        averaged over seeds and repeats) with its bootstrap 95% CI over graphs (boot_ap_lo,
                                        boot_ap_hi; the AUROC's draws: each drawn graph carries its predictions of every seed
                                        and repeat, the fitted models fixed) and its paired difference to SORBET (boot_d_ap*);
                                        balanced accuracy, Brier, log
                                        loss, calibration slope / intercept, ECE5; dAUROC vs SORBET with the corrected
                                        resampled t-test (SE, p) and the paired bootstrap CI of the pooled-AUROC difference;
                                        SORBET: its label-permutation p (below)
    table_performance.tex               SORBET and the published methods: AUROC (mean +- SE), pooled AUROC [95% CI],
                                        average precision (split mean; pooled [95% CI]), balanced accuracy; the best per
                                        dataset in bold
    table_uncertainty_calibration.tex   dAUROC, p, the bootstrap CI of the difference; Brier, calibration slope /
                                        intercept, ECE5
    table_supplementary.tex             the performance table with every row (Augur's other combinations, --include)
    table_graph_contribution.tex        SORBET against SORBET without graph columns (--graph_ablation, the ladder's base
                                        row: refitted with 0 hops): both AUROCs, dAUROC with the corrected resampled t 95%
                                        interval and p, the paired bootstrap CI of the pooled-AUROC difference, and SORBET's
                                        f - a (the same fitted model with its graph-derived columns removed at prediction)
    table_operating_points.tex          SORBET and the published methods: sensitivity / specificity, PPV / NPV, macro and micro F1
                                        at --threshold, and at the Youden-J threshold chosen per test split: on the split's training
                                        graphs (their inner out-of-fold predictions; SORBET, marked) or, for methods without
                                        them, on the other splits' out-of-fold predictions (1_3_summarize_ablation.py, yj_*,
                                        yj_source). The report stops if any run of SORBET's reference lacks the inner files
                                        (no silent mix of the two rules; --allow_youden_fallback: a warning), and warns
                                        for SORBET's other rows (no graph columns, nulls)
    pr_curves.{pdf,svg,png}             per dataset (CosMx, IMC, CODEX), the precision-recall curve of each method: the
                                        average of the test folds' precision-recall step curves on a 101-point recall grid
                                        (averaged as the ROC), band +- 1 SD across repeats; the legend gives the
                                        split-mean average precision (per test fold) and its SD across repeats;
                                        dashed black: the prevalence (no skill)
    calibration_curves_bins<n>[_sorbet].{pdf,svg,png}   per n of --cal_bins (default 5, 10, 20) and dataset, reliability
                                        diagrams (n equal-width bins of the pooled
                                        out-of-fold probabilities of all runs: mean predicted vs observed fraction, with
                                        Wilson 95% intervals on the graphs per bin; _sorbet: SORBET's intervals only) with
                                        ECE5, slope and intercept; line styles as the ROC curves
    table_roc_comparison.tex            SORBET against each published method (the family: the main table's published rows,
                                        per dataset; not the supplementary, generic or clinical rows): dAUROC (split-mean)
                                        with the corrected resampled t-test p, dAUROC (pooled) with its bootstrap CI and the
                                        paired DeLong test (delong_paired), each p also Holm-adjusted over the family
    controls.csv, table_controls.tex    SORBET against each null of the ladder (below): per null, the fits, the null
                                        AUROC (mean, 2.5-97.5th percentiles), SORBET minus the null mean, the permutation p
                                        (split-mean and pooled AUROC)
    roc_curves.{pdf,svg,png}            per dataset, the ROC curve of each method and of the label-permutation null (dashed;
                                        --null; scored against each run's own permuted labels): the vertical average of the
                                        test folds' ROC curves on a 101-point false-positive grid (curve_stats; averaged
                                        over folds, seeds, then repeats), band +- 1 SD across repeats; the legend gives the
                                        split-mean AUROC (as the tables; = the area under the drawn curve) and its SD
                                        across repeats; dashed black: no skill
    roc_pr_grid.{pdf,svg,png}           ROC (top row) and PR (bottom row) curves of every dataset (columns CosMx, IMC,
                                        CODEX), with the bands
    roc_<dataset>, pr_<dataset>, roc_pr_<dataset> .{pdf,svg,png}   per dataset: the ROC curve, the PR curve, and the two
                                        side by side, without bands (the SD in the legend)
ROC comparison of SORBET with the published methods (table_roc_comparison.tex; CSV: delong_*, p_auroc_holm):
    corrected t   the split-mean AUROC difference over the paired test splits (1_3_summarize_ablation.py): the models'
                  training variability included, conservative
    DeLong        the paired DeLong test (DeLong et al. 1988) of the pooled AUROC difference on the graphs: per run, each
                  graph's placement value (a positive graph's fraction of negatives scored below it, ties 1/2, and the
                  converse for a negative graph), averaged over the runs of each method (seeds and repeats); the
                  difference of the averages over the graphs is the pooled AUROC difference (= the bootstrap's point
                  estimate), its variance var(D10) / n1 + var(D01) / n0 of the paired placement differences, z two-sided
                  normal. The graphs are the random unit and the fitted models fixed (as the bootstrap)
    Holm          per dataset over the published methods (Augur: its main read-out, the top-ranked cell type), for each test
The dagger of the performance table marks Holm-adjusted corrected-t p < --alpha.
Curve style (ROC, PR, calibration): the MetBrewer Egypt palette (_style.EGYPT): SORBET red; the spatial published methods
developed for spatial proteomics (SPACE-GM, S3-CIMA, CytoCommunity) gold, those developed for spatial transcriptomics
(HEIST, NePSTA) blue, the non-spatial ones (CellCnn, CITRUS, Augur) green, told apart within a colour by line style; the
permuted-label null dark grey, dashed; anything else purple; legends in two columns; framed axes with a grey grid.
Permutation tests of SORBET against the ladder's null rows (1_3_ablation_study.sh, NULL_PERMUTATIONS randomizations
per repeat, each a seed):
    --null     null_labels   labels permuted within each test fold    H0: no signal
    --shuffle  null_shuffle  features permuted across each graph's    H0: the spatial arrangement carries nothing beyond
                             cells                                    the graph's composition
    --rewire   null_rewire   the model's cell graph rewired (same     H0: the cell neighbourhoods carry nothing beyond
                             degrees)                                 the patch-scale layout
p = (1 + #{null draws >= SORBET}) / (1 + N), for the split-mean and the pooled AUROC, SORBET's value being its mean over
seeds and repeats; its floor is 1 / (1 + N). The draws:
    labels            each null run (one permutation of one repeat): the permutation is redrawn per repeat (it depends on
                      the folds). The add-one tail fraction describes individual null fits relative to the reference mean. N = repeats x permutations (10 x 10: floor 0.0099)
    shuffle, rewire   each seed's mean over the repeats SORBET has: a seed's randomization is the same in every repeat (it
                      does not depend on the folds), so each seed is one randomized dataset fitted on SORBET's splits,
                      exchangeable with the real data under H0 (a Monte-Carlo test; SORBET's mean over its seeds makes
                      it slightly conservative). The split-to-split variation cancels, but N = seeds (1_3's default
                      SPATIAL_NULL_PERMUTATIONS 20: floor 0.048; p < 0.05 needs at least 20, p < 0.01 at least 100) Runs of an earlier null are left out with a warning: null_labels
without null_permutation in args.json (the global permutation), null_rewire without rewire_swaps (one swap per edge,
~13% of the edges kept). Only the label null is drawn in the ROC figure; the others are rows of the CSV, the
supplementary table and the controls table.
The LaTeX tables need \\usepackage{booktabs, multirow}.

Usage (from the repository root):
    python3 scripts/1_6_report_performance.py [--datasets imc cosmx codex] [--include generic clinical]
"""
import os, json, importlib.util
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("summarize_ablation", os.path.join(HERE, "1_3_summarize_ablation.py"))
S = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(S)

DATASETS = {"imc": ("IMC (NSCLC)", "outputs/IMC/learning/", "asinh_c5_rq995"), # name, learning directory, the baselines' key (presets.sh BKEY: in the run names of the generic and published baselines)
            "cosmx": ("CosMx (melanoma)", "outputs/CosMx/learning/", "pearson_c5"),
            "codex": ("CODEX (CRC)", "outputs/CODEX/learning/", "log_p100_zc4")}
PUBLISHED = [("SPACE-GM", "ext_spacegm_{key}{tag}"), ("S3-CIMA", "ext_s3cima_{key}_BG{tag}"), ("CytoCommunity", "ext_cytocommunity_{key}_kmeans10{tag}"),
             ("HEIST", "ext_heist_nonmarker_all_{heist_input}{tag}"), ("NePSTA", "ext_nepsta_{key}{tag}"),
             ("CellCnn", "ext_cellcnn_{key}{tag}"), ("CITRUS", "ext_citrus_{key}{tag}"), ("Augur", "ext_augur_{key}_kmeans10{tag}_top")]
SUPPLEMENTARY = [("Augur (AUC-weighted)", "ext_augur_{key}_kmeans10{tag}_augur"), ("Augur (mean)", "ext_augur_{key}_kmeans10{tag}_mean"),
                 ("Augur (cells)", "ext_augur_{key}_kmeans10{tag}_cells")]
GENERIC = ["prior", "pseudobulk_mean", "pseudobulk_counts", "subgraph_mean", "subgraph_mean_shuffled", "cell_mil", "attention_mil", "composition",
           "cellular_neighborhoods"]
GENERIC_NAMES = {"pseudobulk_mean": "tissue mean", "pseudobulk_counts": "tissue summed counts"} # display names (others: _ -> space)
METRICS = ["auroc"] + S.POOLED + S.YOUDEN
PLOT_ORDER = ["cosmx", "imc", "codex"] # the order of the datasets in the figures

# MetBrewer Egypt for the method curves (also 1_9_overfitting.py), the GeoDataViz qualitative palette otherwise
import sys; sys.path.insert(0, HERE)
from _style import GDV, EGYPT, DARK_GREY, frame # the figures' shared style
SPATIAL, SPATIAL_ST, NON_SPATIAL = ["SPACE-GM", "S3-CIMA", "CytoCommunity"], ["HEIST", "NePSTA"], ["CellCnn", "CITRUS", "Augur"]
_GROUP_LS = ['-', '--', '-.']

def line_style(m: str) -> dict:
    """Plot style of a method (Egypt palette): SORBET red and thick; spatial published methods for proteomics gold, for
    transcriptomics blue, non-spatial green (line style per method within its group); the permuted-label null dark grey,
    dashed; anything else purple
    """
    if m == "SORBET": return dict(color=EGYPT["red"], lw=2.4, ls='-', zorder=4)
    if m == "Permuted labels": return dict(color=DARK_GREY, lw=1.3, ls='--', zorder=2)
    for group, color in ((SPATIAL, EGYPT["gold"]), (SPATIAL_ST, EGYPT["blue"]), (NON_SPATIAL, EGYPT["green"])):
        if m in group: return dict(color=color, lw=1.4, ls=_GROUP_LS[group.index(m)], zorder=3)
    return dict(color=GDV["purple"], lw=1.2, ls='-', zorder=2)

def legend_two_columns(ax, **kwargs):
    """The legend in two columns, column 1: SORBET, the gold (spatial, proteomics) methods and the permuted-label null;
    column 2: the blue (spatial, transcriptomics) and green (non-spatial) methods, then anything else; a blank entry pads
    column 1 when the counts differ, so a colour group never splits across the columns (matplotlib fills column-wise)
    """
    from matplotlib.lines import Line2D
    h, l = ax.get_legend_handles_labels()
    rank = {m: i for i, m in enumerate(["SORBET", *SPATIAL, "Permuted labels", *SPATIAL_ST, *NON_SPATIAL])}
    method = lambda lab: next((m for m in sorted(rank, key=len, reverse=True) if lab == m or lab.startswith(m + ' ')), None)
    order = sorted(range(len(l)), key=lambda i: rank.get(method(l[i]), len(rank)))
    first = [i for i in order if rank.get(method(l[i]), len(rank)) <= rank["Permuted labels"]]
    second = [i for i in order if i not in first]
    blank = Line2D([], [], alpha=0)
    hs = [h[i] for i in first] + [blank] * max(0, len(second) - len(first)) + [h[i] for i in second]
    ls = [l[i] for i in first] + [''] * max(0, len(second) - len(first)) + [l[i] for i in second]
    ax.legend(hs, ls, ncol=2, **kwargs)

def candidates(L, key, tag, include, ds):
    """(name, role, pattern) of the rows present in the learning directory (in any repeat) of dataset ds
    """
    present = set()
    for perf in (os.path.join(L, d, 'perf') for d in os.listdir(L) if d.startswith('repeat_')):
        if os.path.isdir(perf): present |= set(os.listdir(perf))
    heist_input = 'counts' if ds == 'cosmx' else key # HEIST's CosMx input: the raw counts (its own normalization)
    out = [(n, "published", p.format(key=key, tag=tag, heist_input=heist_input)) for n, p in PUBLISHED] + [(n, "supplementary", p.format(key=key, tag=tag)) for n, p in SUPPLEMENTARY]
    if "generic" in include:
        for b in GENERIC:
            run = next((r for r in (f'bl_{b}_{key}', f'bl_{b}_{key}_C0.1') if r in present), None)
            if run: out.append((GENERIC_NAMES.get(b, b.replace('_', ' ')), "generic", run))
    if "clinical" in include:
        out += [(r[3:].replace('_', ' '), "clinical", r) for r in sorted(present) if r.startswith('cb_')]
    missing = [n for n, _, p in out if p not in present]
    if missing: print(f'  not found (left out): {", ".join(missing)}')
    return [x for x in out if x[2] in present]

def curve_stats(data, repeats, graphs, grid, rgrid):
    """ROC and PR curves of a method.
    ROC (vertical averaging, Fawcett 2006): per test fold of every run, its ROC curve linearly interpolated onto the
    false-positive grid (folds with one class left out); averaged over the folds of a run, the seeds of a repeat, then
    mean and SD across repeats. The area under the mean curve equals the split-mean AUROC (up to the grid).
    PR: per test fold likewise, on the recall grid the precision at the threshold where recall first reaches r (the step
    function the average precision integrates, so the area under the mean curve is the split-mean AUPR up to the grid)
    and the average precision; averaged as the ROC. Ties in the scores (a tie of positives and negatives) make a
    diagonal ROC segment: the expected curve under random tie-breaking, consistent with the AUROC counting ties as 1/2
    """
    P, Y = S.run_matrix(data, repeats, graphs), S.run_labels(data, repeats, graphs)
    keys = [k for k in sorted(data, key=lambda k: (k[1], str(k[0]))) if k[1] in repeats]
    def roc(p, y):
        fpr, tpr, _ = roc_curve(y, p); return np.interp(grid, fpr, tpr)
    def pr(p, y): # the step function average precision integrates: at recall r, the precision where recall first reaches r
        prec, rec, _ = precision_recall_curve(y, p)
        out = []
        for g in rgrid:
            rv = rec[rec >= g].min()
            out.append(prec[rec == rv].max())
        return np.array(out)
    def per_fold(v, fn, n): # a run's mean over its test folds (each against its own labels; folds with one label left out)
        cs = [fn(np.asarray(p_), np.asarray(y_)) for _, y_, p_ in v["raw"].values() if len(set(np.asarray(y_).tolist())) > 1]
        return np.mean(cs, 0) if cs else np.full(n, np.nan)
    per_run = {"roc": np.array([per_fold(data[k], roc, len(grid)) for k in keys]), "pr": np.array([per_fold(data[k], pr, len(rgrid)) for k in keys]),
               "ap": np.array([per_fold(data[k], lambda p, y: np.array([average_precision_score(y, p)]), 1)[0] for k in keys])}
    reps = sorted({k[1] for k in keys})
    out = {"prevalence": float(Y.mean())}
    for name, v in per_run.items():
        per_rep = np.array([np.nanmean(v[[i for i, k in enumerate(keys) if k[1] == r]], 0) for r in reps])
        out[name] = per_rep.mean(0)
        out[f'{name}_sd'] = per_rep.std(0, ddof=1) if len(reps) > 1 else np.zeros_like(out[name])
    return out

def delong_paired(row: dict, ref: dict) -> dict:
    """The paired DeLong test of the pooled AUROC difference row - reference on the graphs every run of both has, the
    placement values averaged over each side's runs (module docstring); {} if the runs' labels differ or a class has
    fewer than 2 graphs
    """
    repeats = {r for _, r in row} & {r for _, r in ref}
    graphs = sorted(set.intersection(*[set(v["oof"]) for d in (row, ref) for (_, r), v in d.items() if r in repeats]))
    Yr, Yf = S.run_labels(row, repeats, graphs), S.run_labels(ref, repeats, graphs)
    if not (Yr == Yr[0]).all() or not (Yf == Yr[0]).all(): return {}
    y = Yr[0].astype(bool); n1, n0 = int(y.sum()), int((~y).sum())
    if n1 < 2 or n0 < 2: return {}
    def placements(P): # runs x graphs -> the run-averaged placement values of the positives (V10) and negatives (V01)
        psi = np.stack([(p[y][:, None] > p[~y][None, :]) + 0.5 * (p[y][:, None] == p[~y][None, :]) for p in P]).mean(0)
        return psi.mean(1), psi.mean(0)
    (r10, r01), (f10, f01) = placements(S.run_matrix(row, repeats, graphs)), placements(S.run_matrix(ref, repeats, graphs))
    d10, d01 = r10 - f10, r01 - f01
    d = float(d10.mean()); se = float(np.sqrt(np.var(d10, ddof=1) / n1 + np.var(d01, ddof=1) / n0))
    z = d / se if se > 0 else np.nan
    return {"delong_graphs": len(graphs), "delong_d_auroc": d, "delong_se": se, "delong_z": float(z),
            "delong_p": float(2 * S.stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan}

def holm(p: list) -> list:
    """Holm-adjusted p-values (nan kept, not counted)
    """
    p = np.asarray(p, float); out = np.full(len(p), np.nan)
    idx = [i for i in np.argsort(p) if np.isfinite(p[i])]
    run = 0.0
    for k, i in enumerate(idx):
        run = max(run, min(1.0, (len(idx) - k) * p[i])); out[i] = run
    return out.tolist()

def null_draws(null: dict, ref: dict, m: str, per_seed: bool):
    """The null draws of a metric and SORBET's value (see module docstring): per run (per_seed False), or per seed the
    mean over SORBET's repeats (seeds without all of them left out)
    """
    reps = sorted({r for _, r in ref})
    obs = float(np.mean([np.mean([v[m] for (s, rr), v in ref.items() if rr == r]) for r in reps]))
    if not per_seed: return np.array([x[m] for x in null.values() if np.isfinite(x[m])]), obs
    seeds = sorted({s for s, _ in null}, key=str)
    return np.array([np.mean([null[(s, r)][m] for r in reps]) for s in seeds if all((s, r) in null for r in reps)]), obs

def permutation_test(null: dict, ref: dict, per_seed: bool) -> dict:
    """SORBET's split-mean and pooled AUROC against the null draws (see module docstring)
    """
    out = {"perm_n": 0, "perm_unit": "seed" if per_seed else "run"}
    for m in ("auroc", "auroc_pooled"):
        v, obs = null_draws(null, ref, m, per_seed)
        v = v[np.isfinite(v)]
        if m == "auroc": out["perm_n"] = len(v) # the draws in the denominator of perm_p_auroc (non-finite draws left out)
        if not len(v) or not np.isfinite(obs): continue
        out[f'perm_p_{m}'] = float((1 + np.sum(v >= obs - 1e-12)) / (1 + len(v)))
        out[f'null_{m}_mean'], out[f'null_{m}_q95'] = float(v.mean()), float(np.quantile(v, 0.95))
        out[f'null_{m}_lo'], out[f'null_{m}_hi'], out[f'sorbet_{m}'] = float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)), obs
    return out

# kind: (name, current runs (from their recorded settings), what earlier runs lack)
NULLS = {"labels": ("Permuted labels", lambda st: st.get("null_permutation") == '"test_folds"', "the within-fold permutation"),
         "shuffle": ("Shuffled cells", lambda st: True, ""),
         "rewire": ("Rewired graph", lambda st: float(json.loads(st.get("rewire_swaps", "1"))) > 1, "more than one swap per edge (--rewire_swaps)")}

def current_null_runs(data: dict, kind: str) -> dict:
    """The null runs of the current version of the null (NULLS); warns about the others
    """
    _, ok, lacks = NULLS[kind]
    keep = {k: v for k, v in data.items() if ok(v.get("settings") or {})}
    if len(keep) < len(data):
        print(f'  warning: {len(data) - len(keep)} of {len(data)} {kind} null runs without {lacks} (fitted before it; refit the '
              f'null_{kind} row) left out')
    return keep

def control_row(null: dict, ref: dict, kind: str) -> dict:
    """The controls table's numbers of one null (see module docstring)
    """
    out = permutation_test(null, ref, per_seed=kind != "labels")
    out["d_null"] = out.get("sorbet_auroc", np.nan) - out.get("null_auroc_mean", np.nan)
    return out

def reliability(data, repeats, graphs, bins):
    """Per equal-width bin of the pooled probabilities of all runs: mean predicted, observed fraction, its Wilson 95%
    interval on the graphs per bin (the run-pooled count divided by the runs: a run does not add graphs), graphs per bin
    """
    P, Y = S.run_matrix(data, repeats, graphs), S.run_labels(data, repeats, graphs)
    p, y = P.ravel(), Y.ravel()
    ok = np.isfinite(p) # a missing prediction (NaN) would otherwise fall in no bin through a negative index
    p, y = p[ok], y[ok]
    b = np.minimum((p * bins).astype(int), bins - 1)
    out = []
    for k in range(bins):
        m = b == k
        if not m.any(): continue
        n, f = m.sum() / len(P), y[m].mean()
        z, d = 1.96, 1 + 1.96 ** 2 / n
        c, h = (f + z ** 2 / (2 * n)) / d, z * np.sqrt(f * (1 - f) / n + z ** 2 / (4 * n ** 2)) / d
        out.append((p[m].mean(), f, max(c - h, 0), min(c + h, 1), n))
    return np.array(out).reshape(-1, 5) # (0, 5) when no probability is finite

def fmt(v, d=3, sign=False):
    return '--' if v is None or (isinstance(v, float) and not np.isfinite(v)) else (f'{v:+.{d}f}' if sign else f'{v:.{d}f}')

def pfmt(p, d=3):
    """A p-value at d decimals; below the smallest value d decimals can show, '$<$0.001' (d 3), not '0.000'"""
    floor = 10.0 ** -d
    return f'$<${floor:.{d}f}' if isinstance(p, (int, float)) and np.isfinite(p) and p < floor else fmt(p, d)

def latex_table(rows, datasets, cols, caption, label, notes):
    """rows: dicts; cols: (header, function(row) -> str, bold key or None)
    """
    lines = ['\\begin{table}[ht]', '\\centering', '\\small', f'\\caption{{{caption}}}', f'\\label{{{label}}}',
             '\\begin{tabular}{ll' + 'c' * len(cols) + '}', '\\toprule', 'Dataset & Method & ' + ' & '.join(h for h, _, _ in cols) + ' \\\\', '\\midrule']
    for di, ds in enumerate(datasets):
        rs = [r for r in rows if r["dataset_key"] == ds]
        if not rs: continue
        best = {b: max((r[b] for r in rs if np.isfinite(r.get(b, np.nan))), default=None) for _, _, b in cols if b}
        for i, r in enumerate(rs):
            cells = []
            for h, fn, b in cols:
                c = fn(r)
                if b and best.get(b) is not None and np.isfinite(r.get(b, np.nan)) and abs(r[b] - best[b]) < 5e-4: c = f'\\textbf{{{c}}}'
                cells.append(c)
            first = f'\\multirow{{{len(rs)}}}{{*}}{{{rs[0]["dataset"]}}}' if i == 0 else ''
            lines.append(f'{first} & {r["method"]} & ' + ' & '.join(cells) + ' \\\\')
        if di < len(datasets) - 1: lines.append('\\midrule')
    lines += ['\\bottomrule', '\\end{tabular}', '', '\\par\\footnotesize ' + notes, '\\end{table}']
    return '\n'.join(lines) + '\n'

SORBET_ROLES = ("reference", "graph_ablation", "null", "control") # rows fitted by 1_1 (inner out-of-fold files expected)

def check_youden_source(mname: str, role: str, data: dict, allow_fallback: bool = False):
    """SORBET's rows must take their Youden thresholds from the inner out-of-fold files (yj_source inner; 1_3_summarize_
    ablation.py): the reference row stops the report otherwise, also for runs with a reweighted read-out (allow_fallback:
    a warning); the other SORBET rows warn, except for reweighted rows, which have no inner predictions by design.
    The published, generic and clinical rows have no such files (other_folds, as stated in the table note)
    """
    if role not in SORBET_ROLES: return
    bad = S.yj_fallback(data)
    if role == "reference": # the headline row: every run inner. A reweighted read-out has no inner predictions (its
        # thresholds come from the other splits), which is accepted for an ablation row but not for the reference
        bad = sorted(((s, r, v.get("yj_source", "other_folds"), v.get("run_dir")) for (s, r), v in data.items()
                      if v.get("yj_source", "other_folds") != "inner"), key=lambda t: (str(t[0]), t[1]))
    if not bad: return
    by = defaultdict(int)
    for _, _, src, _ in bad: by[src] += 1
    msg = (f'{mname}: Youden thresholds not from the inner out-of-fold files in {len(bad)} of {len(data)} runs ('
           + ', '.join(f'{n} {k}' for k, n in sorted(by.items())) + f'; e.g. {bad[0][3]}): no or incomplete oof_<split>.json '
           '(fitted under earlier defaults, or --calibration other than crossfit); refit them with the current 1_1_fit_sgc_model.py')
    if role == "reference" and not allow_fallback:
        raise SystemExit(msg + ' (--allow_youden_fallback: report anyway)')
    print('  WARNING ' + msg)

if __name__ == '__main__':
    import argparse, csv
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs='+', default=list(DATASETS), choices=list(DATASETS))
    p.add_argument("--learning_dir", nargs='*', default=[], help="DATASET=PATH overrides of the learning directories")
    p.add_argument("--reference_seeds", nargs='+', type=int, help="Require these seeds in each reference repeat (default: all discovered)")
    p.add_argument("--repeats", nargs='+', type=int, help="Require these repeat indices (default: every recorded repeat)")
    p.add_argument("--reference", default="abl_{dataset}_ref_f_s{{seed}}_C0.1", help="Reference run pattern ({dataset}: imc, cosmx, codex)")
    p.add_argument("--tag", default="", help="TAG of the published runs (1_2_fit_published_baselines.sh)")
    p.add_argument("--null", default="abl_{dataset}_null_labels_f_s{{seed}}_C0.1", help="Runs of the label-permutation null (the ladder's "
                   "null_labels row; '' to leave it out): drawn in the ROC figure and listed in the supplementary table / CSV")
    p.add_argument("--shuffle", default="abl_{dataset}_null_shuffle_f_s{{seed}}_C0.1", help="Runs of the cell-shuffling null ('' to leave it out)")
    p.add_argument("--rewire", default="abl_{dataset}_null_rewire_f_s{{seed}}_C0.1", help="Runs of the rewiring null ('' to leave it out)")
    p.add_argument("--graph_ablation", default="abl_{dataset}_base_f_s{{seed}}_C0.1", help="Runs of SORBET without graph columns (the "
                   "ladder's base row; '' to leave it out): table_graph_contribution.tex, the CSV and the supplementary table")
    p.add_argument("--include", nargs='*', default=[], choices=["generic", "clinical"], help="Also these rows (supplementary table, CSV)")
    p.add_argument("--n_boot", type=int, default=2000, help="Bootstrap draws of the pooled-AUROC CIs")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--allow_youden_fallback", action="store_true", help="Report even if SORBET's reference runs lack inner "
                   "out-of-fold files (their Youden thresholds then come from the other splits; default: stop)")
    p.add_argument("--cal_bins", type=int, nargs='+', default=[5, 10, 20], help="Bins of the reliability diagrams (one pair of figures each)")
    p.add_argument("--alpha", type=float, default=0.05, help="Marks methods with corrected-t p < alpha in the tables")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", default="outputs/report/")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    over = dict(x.split('=', 1) for x in a.learning_dir)
    rng = np.random.default_rng(a.seed)
    rows, curves, controls, curve_data = [], {}, [], {}
    for ds in a.datasets:
        name, L, key = DATASETS[ds]; L = over.get(ds, L)
        print(f'== {name}: {L}')
        ref = S.collect(L, a.reference.format(dataset=ds), a.reference_seeds, a.threshold, repeats=a.repeats, required=True)
        ref_boot, grid, rgrid = dict(), np.linspace(0, 1, 101), np.linspace(0, 1, 101)
        nulls = {kind: (pat.format(dataset=ds), current_null_runs(S.collect(L, pat.format(dataset=ds), None, a.threshold, repeats=a.repeats), kind))
                 for kind, pat in (("labels", a.null), ("shuffle", a.shuffle), ("rewire", a.rewire)) if pat}
        nulls = {k: v for k, v in nulls.items() if v[1]}
        null = nulls.get("labels", (None, {}))[1]
        extra = [(NULLS[k][0], "null" if k == "labels" else "control", pat) for k, (pat, _) in nulls.items()]
        if a.graph_ablation: extra = [("Without graph columns", "graph_ablation", a.graph_ablation.format(dataset=ds))] + extra
        for mname, role, pattern in [("SORBET", "reference", a.reference.format(dataset=ds))] + candidates(L, key, a.tag, a.include, ds) + extra:
            data = ref if role == "reference" else (next((d for p_, d in nulls.values() if p_ == pattern), None) if role in ("null", "control")
                    else S.collect(L, pattern, None, a.threshold, repeats=a.repeats))
            rdata, rref, note = S.pair(data, ref, a.threshold)
            if not rdata: print(f'  {mname}: {note}; left out'); continue
            check_youden_source(mname, role, data, a.allow_youden_fallback)
            if role in SORBET_ROLES: S.check_guarded_settings(mname, data, ref) # standardize / correct as the reference's
            if role == "clinical": S.check_clinical_runs(mname, data) # 1_4's current convention (no run of an earlier one)
            res = S.summarize(rdata, rref, METRICS)
            boot = S.bootstrap(rdata, rref, a.n_boot, a.seed, ref_boot)
            pr = list(S.per_repeat(rdata, "auroc").values())
            pa = list(S.per_repeat(rdata, "aupr").values()) # split-mean average precision per repeat (seeds averaged), as the PR legends
            row = {"dataset_key": ds, "dataset": name, "method": mname, "role": role, "run": pattern, **res, **boot,
                   "auroc_se": float(np.std(pr, ddof=1) / np.sqrt(len(pr))) if len(pr) > 1 else np.nan,
                   "auroc_sd": float(np.std(pr, ddof=1)) if len(pr) > 1 else np.nan,
                   "yj_source": S.yj_source(rdata), "ap": res["aupr"], "ap_se": float(np.std(pa, ddof=1) / np.sqrt(len(pa))) if len(pa) > 1 else np.nan,
                   "ap_sd": float(np.std(pa, ddof=1)) if len(pa) > 1 else np.nan, "pairing_note": note}
            J_, se_ = int(row.get("n_split_diffs", 0) or 0), row.get("sec_auroc", np.nan) # the corrected t 95% CI of d_auroc_split (its p_auroc)
            h_ = S.stats.t.ppf(0.975, J_ - 1) * se_ if role != "reference" and J_ > 1 and np.isfinite(se_) else np.nan
            row["d_auroc_split_lo"], row["d_auroc_split_hi"] = row.get("d_auroc_split", np.nan) - h_, row.get("d_auroc_split", np.nan) + h_
            if role == "reference" and null: row.update(permutation_test(null, rref, per_seed=False))
            if role == "published": row.update(delong_paired(rdata, rref))
            if role == "reference":
                for k, (pat, d) in nulls.items():
                    controls.append({"dataset_key": ds, "dataset": name, "method": NULLS[k][0], "null": k, "run": pat, **control_row(d, rref, k)})
                    c = controls[-1]
                    print(f'  {"":16s} vs {NULLS[k][0].lower()}: null AUROC {fmt(c.get("null_auroc_mean"))} [{fmt(c.get("null_auroc_lo"))}, '
                          f'{fmt(c.get("null_auroc_hi"))}], SORBET - null {fmt(c["d_null"], sign=True)}, null tail fraction {fmt(c.get("perm_p_auroc"))} '
                          f'(pooled {fmt(c.get("perm_p_auroc_pooled"))}; {c["perm_n"]} {c["perm_unit"]}s)')
            rows.append(row)
            if role in ("reference", "published", "null"):
                repeats = {r for _, r in rdata}
                graphs = sorted(set.intersection(*[set(v["oof"]) for v in rdata.values()]))
                curves[(ds, mname)] = (curve_stats(rdata, repeats, graphs, grid, rgrid), row)
                area = float(getattr(np, "trapezoid", getattr(np, "trapz", None))(curves[(ds, mname)][0]["roc"], grid))
                if abs(area - row["auroc"]) > 0.01: print(f'  {mname}: area under the mean ROC {area:.3f} vs split-mean AUROC {row["auroc"]:.3f}')
                if role != "null": curve_data[(ds, mname)] = (rdata, repeats, graphs, row)
            print(f'  {mname:16s} AUROC {fmt(row["auroc"])} +- {fmt(row["auroc_se"])}, pooled {fmt(row.get("boot_auroc"))} '
                  f'[{fmt(row.get("boot_auroc_lo"))}, {fmt(row.get("boot_auroc_hi"))}]' + (f'; d {fmt(row["d_auroc"], sign=True)} p {fmt(row["p_auroc"])}' if role != "reference" else '')
                  + (f' ({note})' if note else ''))

    for ds in a.datasets: # Holm over the published methods of each dataset
        fam = [r for r in rows if r["dataset_key"] == ds and r["role"] == "published"]
        for k in ("p_auroc", "delong_p"):
            for r, q in zip(fam, holm([r.get(k, np.nan) for r in fam])): r[f'{k}_holm'] = q
        for r in fam:
            print(f'  {r["dataset"][:6]:6s} {r["method"]:14s} vs SORBET: split-mean d {fmt(r["d_auroc"], sign=True)} p {fmt(r["p_auroc"])} '
                  f'(Holm {fmt(r["p_auroc_holm"])}); pooled d {fmt(r.get("delong_d_auroc"), sign=True)} DeLong z {fmt(r.get("delong_z"), 2, sign=True)} '
                  f'p {fmt(r.get("delong_p"), 4)} (Holm {fmt(r["delong_p_holm"], 4)})')

    keys = ["dataset", "method", "role", "run", "seeds", "repeats", "auroc", "auroc_se", "auroc_sd", "boot_graphs", "boot_auroc", "boot_auroc_lo", "boot_auroc_hi",
            "ap", "ap_se", "ap_sd", "boot_ap", "boot_ap_lo", "boot_ap_hi", "boot_d_ap", "boot_d_ap_lo", "boot_d_ap_hi", "balanced_accuracy", "f1", "f1_macro", "f1_micro", "sensitivity", "specificity", "ppv", "npv", "brier", "logloss",
            "cal_slope", "cal_intercept", "ece5", *S.YOUDEN, "yj_source",
            "f_minus_a", "d_auroc", "d_auroc_split", "d_auroc_split_lo", "d_auroc_split_hi", "se_auroc", "sec_auroc", "p_auroc", "p_auroc_holm", "n_split_diffs", "boot_d_auroc", "boot_d_auroc_lo", "boot_d_auroc_hi",
            "delong_graphs", "delong_d_auroc", "delong_se", "delong_z", "delong_p", "delong_p_holm",
            "perm_p_auroc", "perm_p_auroc_pooled", "perm_n", "null_auroc_mean", "null_auroc_q95", "null_auroc_pooled_mean", "null_auroc_pooled_q95", "pairing_note"]
    with open(os.path.join(a.out_dir, 'performance.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    ckeys = ["dataset", "null", "method", "run", "perm_unit", "perm_n", "sorbet_auroc", "null_auroc_mean", "null_auroc_lo", "null_auroc_hi", "d_null",
             "perm_p_auroc", "sorbet_auroc_pooled", "null_auroc_pooled_mean", "perm_p_auroc_pooled"]
    with open(os.path.join(a.out_dir, 'controls.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=ckeys, extrasaction='ignore'); w.writeheader(); w.writerows(controls)

    sig = lambda r: '$^{\\dagger}$' if r["role"] == "published" and np.isfinite(r.get("p_auroc_holm", np.nan)) and r["p_auroc_holm"] < a.alpha else ''
    perf_cols = [("AUROC", lambda r: f'{fmt(r["auroc"])} $\\pm$ {fmt(r["auroc_se"])}{sig(r)}', "auroc"),
                 ("Pooled AUROC [95\\% CI]", lambda r: f'{fmt(r.get("boot_auroc"))} [{fmt(r.get("boot_auroc_lo"))}, {fmt(r.get("boot_auroc_hi"))}]', "boot_auroc"),
                 ("Average precision", lambda r: fmt(r["ap"]), "ap"),
                 ("Pooled AP [95\\% CI]", lambda r: f'{fmt(r.get("boot_ap"))} [{fmt(r.get("boot_ap_lo"))}, {fmt(r.get("boot_ap_hi"))}]', "boot_ap"),
                 ("Bal. acc.", lambda r: fmt(r["balanced_accuracy"]), "balanced_accuracy")]
    notes = ('AUROC: mean over the test splits of 5-fold cross-validation, then seeds and repeats, $\\pm$ s.e. over repeats; pooled '
             'AUROC: on the out-of-fold predictions of all graphs per repeat, with a bootstrap 95\\% CI over graphs. Average precision: the mean '
             'over the test splits (as the AUROC); pooled AP: the average precision on the out-of-fold predictions of all graphs per repeat, '
             'averaged over seeds and repeats, with a bootstrap 95\\% CI over graphs (each drawn graph carries its predictions of every seed '
             f'and repeat; the fitted models are fixed); balanced accuracy (threshold {a.threshold:g}) on the pooled predictions. Bold: the best per dataset. '
             f'$^{{\\dagger}}$: AUROC differs from SORBET (corrected resampled $t$-test, Holm-adjusted over the published methods, $p < {a.alpha:g}$; Table '
             '\\ref{tab:roc_comparison}). Each method is compared on the graphs, repeats and seeds it shares with SORBET.')
    perm = [r for r in rows if r["role"] == "reference" and "perm_p_auroc" in r]
    if perm:
        notes += (" Label-null tail fractions compare each individual refit's split-mean AUROC with the reference "
                  "mean over seeds and repeats. For each cohort the fraction is $(1+k)/(1+N)$, where $k$ of $N$ refits "
                  "reach or exceed that mean. " + "; ".join(f'{r["dataset"]} {fmt(r["perm_p_auroc"])} ($N = {r["perm_n"]}$)'
                                                           for r in perm) + ".")
    main = [r for r in rows if r["role"] in ("reference", "published")]
    with open(os.path.join(a.out_dir, 'table_performance.tex'), 'w') as f:
        f.write(latex_table(main, a.datasets, perf_cols, 'Classification performance of SORBET and published methods.', 'tab:performance', notes))
    unc_cols = [("$\\Delta$AUROC", lambda r: 'ref' if r["role"] == "reference" else fmt(r["d_auroc"], sign=True), None),
                ("$p$", lambda r: '' if r["role"] == "reference" else pfmt(r["p_auroc"]), None),
                ("$\\Delta$ pooled AUROC [95\\% CI]", lambda r: '' if r["role"] == "reference" else
                    f'{fmt(r.get("boot_d_auroc"), sign=True)} [{fmt(r.get("boot_d_auroc_lo"), sign=True)}, {fmt(r.get("boot_d_auroc_hi"), sign=True)}]', None),
                ("Brier", lambda r: fmt(r["brier"]), None), ("Slope", lambda r: fmt(r["cal_slope"], 2), None),
                ("Intercept", lambda r: fmt(r["cal_intercept"], 2, sign=True), None), ("ECE", lambda r: fmt(r["ece5"]), None)]
    unc_notes = ('$\\Delta$AUROC: method minus SORBET, split-mean AUROC paired by split, seeds averaged; $p$: corrected resampled '
                 '$t$-test (Nadeau \\& Bengio 2003; variance scaled by $1/J + n_\\mathrm{test}/n_\\mathrm{train}$, $J-1$ df). '
                 '$\\Delta$ pooled AUROC: paired bootstrap over graphs (the same draws for both). Calibration on the pooled '
                 'predictions: slope (1 is ideal; $<1$: too extreme) and intercept (0 is ideal) of a logistic recalibration, '
                 'ECE over 5 bins. Brier: mean squared error of the probabilities.')
    with open(os.path.join(a.out_dir, 'table_uncertainty_calibration.tex'), 'w') as f:
        f.write(latex_table(main, a.datasets, unc_cols, 'Differences to SORBET, their uncertainty, and calibration.', 'tab:uncertainty_calibration', unc_notes))
    pub = [r for r in rows if r["role"] == "published"]
    roc_cols = [("$\\Delta$AUROC", lambda r: fmt(r["d_auroc"], sign=True), None),
                ("$p_t$ (Holm)", lambda r: f'{pfmt(r["p_auroc"])} ({pfmt(r.get("p_auroc_holm"))})', None),
                ("$\\Delta$ pooled AUROC [95\\% CI]", lambda r: f'{fmt(r.get("boot_d_auroc"), sign=True)} [{fmt(r.get("boot_d_auroc_lo"), sign=True)}, '
                                                       f'{fmt(r.get("boot_d_auroc_hi"), sign=True)}]', None),
                ("DeLong $z$", lambda r: fmt(r.get("delong_z"), 2, sign=True), None),
                ("$p_{\\mathrm{DeLong}}$ (Holm)", lambda r: f'{pfmt(r.get("delong_p"), 4)} ({pfmt(r.get("delong_p_holm"), 4)})', None)]
    roc_notes = ('Each published method minus SORBET. $\\Delta$AUROC: split-mean AUROC, paired by test split (seeds averaged); '
                 '$p_t$: corrected resampled $t$-test (Nadeau \\& Bengio 2003; the variability of the fitted models included). '
                 '$\\Delta$ pooled AUROC: on the out-of-fold predictions of all graphs per repeat, averaged over runs, with the '
                 'paired bootstrap 95\\% CI over graphs; $z$, $p_{\\mathrm{DeLong}}$: paired DeLong test (DeLong et al.\\ 1988) '
                 'of the same difference, the placement values averaged over each method\'s runs (graphs random, the fitted models '
                 'fixed). Holm: adjusted over the published methods of each data set, per test.')
    with open(os.path.join(a.out_dir, 'table_roc_comparison.tex'), 'w') as f:
        f.write(latex_table(pub, a.datasets, roc_cols, 'ROC comparison of SORBET with the published methods.', 'tab:roc_comparison', roc_notes))
    pair_ = lambda r, a_, b_: f'{fmt(r.get(a_), 2)} / {fmt(r.get(b_), 2)}'
    op_cols = [(f"Sens / Spec ({a.threshold:g})", lambda r: pair_(r, "sensitivity", "specificity"), None),
               (f"PPV / NPV ({a.threshold:g})", lambda r: pair_(r, "ppv", "npv"), None),
               (f"Macro F1 ({a.threshold:g})", lambda r: fmt(r.get("f1_macro"), 2), "f1_macro"),
               (f"Micro F1 ({a.threshold:g})", lambda r: fmt(r.get("f1_micro"), 2), None),
               ("Youden $t$", lambda r: fmt(r.get("yj_threshold"), 2) + ('$^{\\ddagger}$' if r.get("yj_source") == "inner" else ''), None),
               ("Sens / Spec (YJ)", lambda r: pair_(r, "yj_sensitivity", "yj_specificity"), None),
               ("PPV / NPV (YJ)", lambda r: pair_(r, "yj_ppv", "yj_npv"), None),
               ("Macro F1 (YJ)", lambda r: fmt(r.get("yj_f1_macro"), 2), None),
               ("Bal. acc. (YJ)", lambda r: fmt(r.get("yj_balanced_accuracy"), 2), "yj_balanced_accuracy")]
    op_notes = (f'Operating points on the pooled out-of-fold predictions per repeat, averaged over seeds and repeats: at the '
                f'probability threshold {a.threshold:g} (the calibrated probabilities), and at the threshold maximizing Youden\'s $J$ '
                '(sensitivity + specificity $-$ 1), chosen for each test split (YJ; $t$: the mean threshold). $^{\\ddagger}$: chosen on the '
                'training graphs of the split, from their inner out-of-fold predictions (each training graph predicted by the inner '
                'model that did not train on it, through the split\'s calibration); no test graph of the split enters its threshold. '
                'Otherwise: chosen on the out-of-fold predictions of the other '
                'splits of its repeat: a graph\'s prediction does not set its own threshold, its label enters only through the '
                'other splits\' models. Macro F1: the '
                'mean of the F1 scores with either class as the positive one (micro F1 equals the accuracy here). Bold: the best per dataset.')
    with open(os.path.join(a.out_dir, 'table_operating_points.tex'), 'w') as f:
        f.write(latex_table(main, a.datasets, op_cols, 'Operating points of SORBET and published methods.', 'tab:operating_points', op_notes))
    supp = [r for r in rows if r["role"] not in ("null", "control")] + [r for r in rows if r["role"] in ("null", "control")] # the nulls last per dataset
    supp = sorted(supp, key=lambda r: a.datasets.index(r["dataset_key"]))
    with open(os.path.join(a.out_dir, 'table_supplementary.tex'), 'w') as f:
        pfmt_ = pfmt
        delta_ = lambda r: ('ref' if r["role"] == "reference" else '--' if r["role"] in ("null", "control") or not (isinstance(r.get("sec_auroc"), (int, float)) and np.isfinite(r["sec_auroc"]))
                            else f'{fmt(r.get("d_auroc_split", r["d_auroc"]), sign=True)} [{fmt(r.get("sec_auroc"))}], {pfmt_(r.get("p_auroc"))}')
        supp_cols = perf_cols + [("$\\Delta$AUROC [s.e.], $p$", delta_, None)] # Table 5 only; table_performance keeps perf_cols
        f.write(latex_table(supp, a.datasets, supp_cols, 'Classification performance of every method, including Augur\'s combinations over cell types'
                            + (' and the ' + ' and '.join(a.include) + ' baselines' if a.include else '') + '.', 'tab:performance_supplementary',
                            notes + ' Augur (AUC-weighted / mean / cells): its cell-type predictions combined, weighted by the training Augur AUC '
                            'above chance / unweighted / weighted by the cells of each type (main tables: the cell type with the highest '
                            'training Augur AUC). Tissue mean: the mean of the standardized cell profiles over the tissue; tissue summed '
                            'counts: the raw counts summed over the tissue, log2 CPM. Permuted labels: SORBET refitted on permuted graph labels '
                            '(each run scored against its own labels): the performance expected without signal. Shuffled cells: '
                            'refitted with the features permuted across each graph\'s cells (composition kept). Rewired graph: refitted '
                            'with the cell graph rewired at random, degrees kept (the patches unchanged). $\\Delta$AUROC: the method minus '
                            'SORBET on the split-mean AUROC, paired by split, with the corrected resampled $t$-test s.e. (Nadeau \\& Bengio '
                            '2003) and its unadjusted $p$ (ref: SORBET; --: nulls and controls).'))
    ctrl_cols = [("$N$", lambda r: f'{r["perm_n"]} {r["perm_unit"]}s', None),
                 ("Null AUROC [2.5, 97.5\\%]", lambda r: f'{fmt(r.get("null_auroc_mean"))} [{fmt(r.get("null_auroc_lo"))}, {fmt(r.get("null_auroc_hi"))}]', None),
                 ("SORBET $-$ null", lambda r: fmt(r["d_null"], sign=True), None),
                 ("Tail fraction", lambda r: fmt(r.get("perm_p_auroc")), None), ("Tail fraction (pooled)", lambda r: fmt(r.get("perm_p_auroc_pooled")), None)]
    ctrl_notes = ('SORBET refitted under three nulls: permuted labels (randomized per repeat and seed, within each test fold; '
                  'H$_0$: no signal), shuffled cells (randomized per seed: features permuted across each graph\'s cells, positions and patches kept; '
                  'H$_0$: the spatial arrangement adds nothing to the composition), rewired graph (randomized per seed: the cell graph rewired at random '
                  'with the same degrees, the patches kept; H$_0$: the cell neighbourhoods add nothing to the patch-scale layout). '
                  'Null draws: for permuted labels, each fit (the permutation depends on the folds, so it is redrawn per repeat); '
                  'for shuffled cells and the rewired graph, each randomization seed, as the mean of its split-mean AUROC over the '
                  'repeats (the same randomization in every repeat, fitted on SORBET\'s splits). Null AUROC: mean [2.5th, 97.5th '
                  'percentile] of the draws. Tail fraction: $(1 + \\#\\{\\text{draws} \\geq \\text{SORBET}\\}) / (1 + N)$, SORBET\'s AUROC being '
                  'its mean over seeds and repeats. For permuted labels this describes individual refits relative to that mean.')
    with open(os.path.join(a.out_dir, 'table_controls.tex'), 'w') as f:
        f.write(latex_table(controls, a.datasets, ctrl_cols, 'SORBET against permutation nulls.', 'tab:controls', ctrl_notes))

    graph = [r for r in rows if r["role"] == "graph_ablation"]
    if graph: # what the neighbourhood adds: refitted without graph columns, and the fitted model with them removed
        ref_of = {r["dataset_key"]: r for r in rows if r["role"] == "reference"}
        def interval(r):
            J, se, d = int(r.get("n_split_diffs", 0) or 0), r.get("sec_auroc", np.nan), r.get("d_auroc_split", r["d_auroc"])
            h = S.stats.t.ppf(0.975, J - 1) * se if J > 1 and np.isfinite(se) else np.nan
            return f'{fmt(d, sign=True)} [{fmt(d - h, sign=True)}, {fmt(d + h, sign=True)}]'
        g_cols = [("SORBET", lambda r: f'{fmt(ref_of[r["dataset_key"]]["auroc"])} $\\pm$ {fmt(ref_of[r["dataset_key"]]["auroc_se"])}', None),
                  ("Without graph columns", lambda r: f'{fmt(r["auroc"])} $\\pm$ {fmt(r["auroc_se"])}', None),
                  ("$\\Delta$AUROC [95\\% CI]", interval, None), ("$p$", lambda r: fmt(r["p_auroc"]), None),
                  ("$\\Delta$ pooled AUROC [95\\% CI]", lambda r: f'{fmt(r.get("boot_d_auroc"), sign=True)} [{fmt(r.get("boot_d_auroc_lo"), sign=True)}, '
                                                         f'{fmt(r.get("boot_d_auroc_hi"), sign=True)}]', None),
                  ("$f - a$", lambda r: fmt(ref_of[r["dataset_key"]].get("f_minus_a"), sign=True), None)]
        g_notes = ('SORBET refitted without its graph-derived columns (0 propagation hops: each cell represented by its own profile '
                   'only, patches, statistics, readout and calibration unchanged) on the same splits and seeds. AUROC: split-mean, '
                   '$\\pm$ s.e. over repeats. $\\Delta$AUROC: without minus with, paired by split (seeds averaged), with the 95\\% '
                   'interval of the corrected resampled $t$-test ($\\Delta \\pm t_{0.975,J-1}\\,\\mathrm{s.e.}_c$; Nadeau \\& Bengio '
                   '2003) and its $p$. $\\Delta$ pooled AUROC: on the out-of-fold predictions of all graphs per repeat, paired bootstrap '
                   '95\\% CI over graphs. $f - a$: the AUROC of SORBET minus that of the same fitted models with the graph-derived '
                   'columns removed at prediction (not refitted): what the neighbourhood columns contribute within the model.')
        with open(os.path.join(a.out_dir, 'table_graph_contribution.tex'), 'w') as f:
            f.write(latex_table(graph, a.datasets, g_cols, 'What the cell neighbourhoods add: SORBET with and without graph columns.',
                                'tab:graph_contribution', g_notes))

    shown = [ds for ds in PLOT_ORDER if ds in a.datasets and any(k[0] == ds for k in curves)]
    if shown:
        grid, rgrid = np.linspace(0, 1, 101), np.linspace(0, 1, 101)
        def draw(ax, ds, kind, band):
            """The ROC (kind roc) or PR (kind pr) curves of a dataset on ax: every method of curves, SORBET on top
            """
            x = rgrid
            prev = None
            for m in sorted((m for (d, m) in curves if d == ds), key=lambda m: m == "SORBET"):
                st, row = curves[(ds, m)]; prev = st["prevalence"]
                y, sd = st[kind], st[f'{kind}_sd']
                if kind == "roc": x, y, sd = np.r_[0.0, grid], np.r_[0.0, y], np.r_[0.0, sd] # the curve starts at (0, 0) (drawing only)
                # ROC: the split-mean AUROC (the tables' AUROC), SD across repeats; PR: the split-mean average precision
                v, vsd = (row["auroc"], row["auroc_sd"]) if kind == "roc" else (st["ap"], st["ap_sd"])
                ax.plot(x, y, label=f'{m} {v:.2f} ({vsd:.2f})', **line_style(m))
                if band: ax.fill_between(x, np.clip(y - sd, 0, 1), np.clip(y + sd, 0, 1), color=line_style(m)["color"],
                                         alpha=0.15 if m == "SORBET" else 0.07, lw=0)
            if kind == "roc":
                ax.plot([0, 1], [0, 1], color='k', lw=1.4, ls='--', zorder=1) # no skill
                ax.set(xlabel='False positive rate', ylabel='True positive rate')
                loc = 'lower right'
            else:
                if prev is not None: ax.axhline(prev, color='k', lw=1.4, ls='--', zorder=1) # no skill: the prevalence
                ax.set(xlabel='Recall', ylabel='Precision')
                loc = 'lower left'
            ax.set(xlim=(0, 1), ylim=(0, 1.01), aspect='equal', title=DATASETS[ds][0])
            frame(ax)
            legend_two_columns(ax, fontsize=6.5, loc=loc, frameon=True, framealpha=0.85, edgecolor='0.8') # SORBET first (drawn last, on top)
        def save(fig, name):
            for ext in ('pdf', 'svg', 'png'): fig.savefig(os.path.join(a.out_dir, f'{name}.{ext}'), bbox_inches='tight', dpi=300)
            plt.close(fig)
        note = {"roc": 'Vertical average of the test folds\' ROC curves; band: $\\pm$1 s.d. across repeats; legend: split-mean AUROC, mean (s.d. across repeats); dashed: no skill',
                "pr": 'Average of the test folds\' precision-recall curves; band: $\\pm$1 s.d. across repeats; legend: split-mean average precision, mean (s.d. across repeats); dashed: prevalence (no skill)'}
        for kind, name in (("roc", "roc_curves"), ("pr", "pr_curves")): # one row, bands
            fig, axes = plt.subplots(1, len(shown), figsize=(4.4 * len(shown), 4.4), squeeze=False)
            for ax, ds in zip(axes[0], shown): draw(ax, ds, kind, band=True)
            fig.text(0.5, -0.02, note[kind], ha='center', fontsize=7)
            save(fig, name)
        fig, axes = plt.subplots(2, len(shown), figsize=(4.4 * len(shown), 9.2), squeeze=False) # the grid: ROC, PR
        fig.subplots_adjust(hspace=0.3)
        for c, ds in enumerate(shown):
            draw(axes[0, c], ds, "roc", band=True); draw(axes[1, c], ds, "pr", band=True)
        fig.text(0.5, 0.0, 'Averages of the test folds\' ROC / PR curves; bands: $\\pm$1 s.d. across repeats; legends: split-mean AUROC / average precision, mean (s.d. across repeats); black dashed: no skill', ha='center', fontsize=7)
        save(fig, 'roc_pr_grid')
        for ds in shown: # per dataset, no bands
            for kind in ("roc", "pr"):
                fig, ax = plt.subplots(figsize=(4.6, 4.6)); draw(ax, ds, kind, band=False); save(fig, f'{kind}_{ds}')
            fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6)); draw(axes[0], ds, "roc", band=False); draw(axes[1], ds, "pr", band=False)
            save(fig, f'roc_pr_{ds}')
        # reliability: per number of bins, every method's Wilson intervals, and SORBET's only
        for bins in a.cal_bins:
            for flavour in ("all", "sorbet"):
                fig, axes = plt.subplots(1, len(shown), figsize=(4.4 * len(shown), 5.4), squeeze=False)
                for ax, ds in zip(axes[0], shown):
                    for (d, m), (rdata, reps, graphs, r) in sorted(curve_data.items(), key=lambda kv: kv[0][1] == "SORBET"):
                        if d != ds: continue
                        rel = reliability(rdata, reps, graphs, bins)
                        if not len(rel):
                            print(f'reliability ({bins} bins): {m} on {ds} has no finite probability; not drawn'); continue
                        st = line_style(m)
                        bars = flavour == "all" or m == "SORBET"
                        ax.errorbar(rel[:, 0], rel[:, 1], yerr=np.maximum([rel[:, 1] - rel[:, 2], rel[:, 3] - rel[:, 1]], 0) if bars else None,
                                    marker='o', ms=3.5 if m == "SORBET" else 2.5, capsize=2 if bars else 0, elinewidth=0.8,
                                    alpha=1 if m == "SORBET" else 0.75, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["zorder"],
                                    label=f'{m} ECE5 {fmt(r.get("ece5"), 2)}, slope {fmt(r.get("cal_slope"), 2)}')
                    ax.plot([0, 1], [0, 1], color='k', lw=1.4, ls='--', zorder=1) # perfect calibration
                    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='Predicted probability', ylabel='Observed fraction', title=DATASETS[ds][0], aspect='equal')
                    frame(ax)
                    legend_two_columns(ax, fontsize=6, loc='upper center', bbox_to_anchor=(0.5, -0.17), frameon=False) # below the axes: inside, it covers the curves
                fig.text(0.5, -0.06, f'{bins} equal-width bins of the out-of-fold probabilities of all runs; bars: Wilson 95% intervals (on the graphs '
                         f'per bin){"" if flavour == "all" else ", SORBET only"}; dashed: perfect calibration', ha='center', fontsize=7)
                name = f'calibration_curves_bins{bins}' + ('' if flavour == "all" else '_sorbet')
                for ext in ('pdf', 'svg', 'png'): fig.savefig(os.path.join(a.out_dir, f'{name}.{ext}'), bbox_inches='tight', dpi=300)
                plt.close(fig)
    print(f'-> {a.out_dir}: performance.csv, controls.csv, table_controls.tex, table_roc_comparison.tex, table_operating_points.tex, table_performance.tex, '
          f'table_uncertainty_calibration.tex, table_supplementary.tex, table_graph_contribution.tex, roc_curves.*, pr_curves.*, roc_pr_grid.*, roc_*/pr_*/roc_pr_<dataset>.*, calibration_curves_bins<n>[_sorbet].*')
