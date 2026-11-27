"""Variance of the tissue prediction across partition draws, from the saved cross-validation runs (no fitting).

Question: how much does a tissue's out-of-fold prediction depend on the particular partition drawn, and how much of
that dependence does averaging over the bank of 20 partitions remove? The answer describes how much the bank of partitions
stabilizes the prediction, from the results already saved.

Input, as 1_7_tissue_heterogeneity.py: the reference's _p runs (per test graph, the probability of every patch of each
of the --test_draws partition draws, out of fold) and its _f runs (the graph probabilities and the split's
calibration). Per draw, the graph's readout is the mass-weighted mean of the patch logits (the masses from the run's
own partition bank, rebuilt from args.json), and the run's calibration maps it to the probability the model would
report from that draw alone (1_7 checks that the mean over draws reproduces the _f probabilities).

Per graph x run (one run = one seed x one repeat; each graph is tested once per run):
    prob_mean           the reported probability (mean over the D draws)
    sd_draw_prob        sample SD over draws of the single-draw probability (undefined for one draw)
    range_draw_prob     max - min over draws
    sd_draw_logit       SD over draws of the single-draw readout (logit scale, before calibration)
    flip_draws          share of draws whose single-draw probability lies on the other side of --threshold than
                        prob_mean (a single partition would change the call)
Per graph (over runs):
    sd_within           square root of the mean within-run population variance across observed draws
    sd_between_mean     population SD of prob_mean across observed runs (training split and seed)
    sd_between_single   sample SD over runs of the draw-0 probability
    var_share_partition sd_within^2 / (sd_within^2 + sd_between_mean^2): the share of a single-draw prediction's
                        variance that comes from the partition, choosing a run and then a draw uniformly
    any_flip            share of runs with flip_draws > 0
The summary's sd_single_draw_expected and sd_bank_mean_expected are the square roots of the median per-graph
variances for a single draw and for the observed bank mean, respectively. The latter uses only the between-run term.
AUROC (per split, then the split mean, the headline metric): the reported D-draw probabilities against each single
draw d (each draw's AUROC; mean and SD over draws); the paired difference D-draw minus the single-draw mean.

Outputs (--out_dir, default <learning_dirpath>/../heterogeneity/variance/):
    variance_runs.csv       per graph x run
    variance_graphs.csv     per graph
    variance_summary.csv    the dataset summary (medians over graphs; AUROCs)

Usage (from the repository root):
    python3 scripts/1_13_partition_variance.py outputs/CosMx/learning/ --run "abl_cosmx_ref_p_s{seed}_C0.1"
    python3 scripts/1_13_partition_variance.py outputs/IMC/learning/   --run "abl_imc_ref_p_s{seed}_C0.1"
    python3 scripts/1_13_partition_variance.py outputs/CODEX/learning/ --run "abl_codex_ref_p_s{seed}_C0.1"
"""
import os, sys, csv, json, glob, argparse, importlib.util
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))

def load_module(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def collect_runs(L: str, pattern: str):
    het = load_module("het", "1_7_tissue_heterogeneity.py")
    return het.collect_runs(L, pattern, with_splits=True)

def auroc(y, p):
    y = np.asarray(y); return float(roc_auc_score(y, p)) if len(set(y.tolist())) > 1 else np.nan

def partition_components(rows):
    """Decompose single-draw probability variance over the observed fits and draws of one tissue."""
    # The saved per-fit SD uses D - 1. Each observed draw has weight 1/D within its fit.
    within = np.mean([row["sd_draw_prob"] ** 2 * (row["draws"] - 1) / row["draws"]
                      if row["draws"] > 1 else 0.0 for row in rows])
    means = np.array([row["prob_mean"] for row in rows])
    between = np.var(means - means[0])
    total = within + between
    draw0 = np.array([row["prob_draw0"] for row in rows])
    return {"sd_within": float(np.sqrt(within)), "sd_between_mean": float(np.sqrt(between)),
            "sd_between_single": float(draw0.std(ddof=1)) if len(draw0) > 1 else np.nan,
            "var_share_partition": float(within / total) if total > 0 else np.nan}

def summarize_variances(graph_rows):
    sd_within = np.array([g["sd_within"] for g in graph_rows])
    sd_between = np.array([g["sd_between_mean"] for g in graph_rows])
    shares = [g["var_share_partition"] for g in graph_rows if np.isfinite(g["var_share_partition"])]
    return {
        "median_sd_within_draws": float(np.median(sd_within)),
        "iqr_sd_within_draws": f'{np.percentile(sd_within, 25):.3f}-{np.percentile(sd_within, 75):.3f}',
        "max_sd_within_draws": float(np.max(sd_within)),
        "median_sd_between_runs": float(np.median(sd_between)),
        "median_var_share_partition": float(np.median(shares)) if shares else np.nan,
        "sd_single_draw_expected": float(np.sqrt(np.median(sd_within ** 2 + sd_between ** 2))),
        "sd_bank_mean_expected": float(np.sqrt(np.median(sd_between ** 2))),
    }

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("learning_dirpath")
    p.add_argument("--run", required=True, help="The reference's _p runs, with {seed} (e.g. abl_cosmx_ref_p_s{seed}_C0.1)")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--graphs_dirpath", default=None)
    p.add_argument("--locations", default=None)
    p.add_argument("--partition_cache", default=None)
    p.add_argument("--out_dir", default=None)
    a = p.parse_args()
    out = a.out_dir or os.path.join(os.path.dirname(os.path.normpath(a.learning_dirpath)), 'heterogeneity', 'variance')
    os.makedirs(out, exist_ok=True)

    runs = collect_runs(a.learning_dirpath, a.run)
    assert runs, f'no runs {a.run} in {a.learning_dirpath}'
    seeds = sorted({s for s, _ in runs})
    first = next(d for d in glob.glob(os.path.join(a.learning_dirpath, 'repeat_*', 'perf', a.run.replace('{seed}', '*')))
                 if os.path.exists(os.path.join(d, 'args.json')))
    het = load_module("het", "1_7_tissue_heterogeneity.py")
    fit = het.load_fit_module()
    opts = het.run_options(fit, json.load(open(os.path.join(first, 'args.json'))),
                           dict(graphs_dirpath=a.graphs_dirpath, locations=a.locations, partition_cache=a.partition_cache))
    sys.path.insert(0, os.path.dirname(HERE))
    from SORBET.learning.data_loading import load_dataset
    dataset = load_dataset(opts)
    print(f'{len(runs)} runs (seeds {seeds}, {len({r for _, r in runs})} repeats); dataset rebuilt from {first}/args.json')

    # per graph x run: the single-draw probabilities and readouts
    rows, per_graph = list(), defaultdict(list)
    split_probs = defaultdict(lambda: defaultdict(list)) # (seed, repeat, split) -> graph -> [draw probabilities]
    labels = dict()
    max_dev, max_dev_f, uncalibrated, D = 0.0, 0.0, 0, None
    for seed in seeds:
        dataset.seed = seed # the run's banks (cached per settings and seed)
        masses = dict()
        for (s, r), (patches, gprobs, glabels, pscore, gcal, gsplit) in runs.items():
            if s != seed: continue
            labels.update(glabels)
            for gf, draws in patches.items():
                cal = gcal.get(gf)
                if cal is None: uncalibrated += 1
                calibrate = (lambda z: 1 / (1 + np.exp(-(cal[0] * z / cal[2] + cal[1])))) if cal is not None else (lambda z: 1 / (1 + np.exp(-z)))
                score, readout = list(), list()
                for d in sorted(draws):
                    pj = draws[d]
                    if (gf, d) not in masses: masses[(gf, d)] = dataset.get(gf, d).patch_mass.numpy().astype(float)
                    mass = masses[(gf, d)]
                    assert len(pj) == len(mass), f'{gf} draw {d}: {len(pj)} patch predictions, {len(mass)} patches (other banks than the fit?)'
                    pv = np.clip(np.array([pj[j] for j in range(len(mass))]), 1e-7, 1 - 1e-7)
                    logit, w = np.log(pv / (1 - pv)), mass / mass.sum()
                    score.append(float((w * pv).sum())); readout.append(float((w * logit).sum()))
                readout = np.array(readout); prob = calibrate(readout)
                if D is None:
                    D = len(prob)
                elif len(prob) != D:
                    raise ValueError(f'{gf} seed {seed} repeat {r} has {len(prob)} draws, expected {D} for this analysis')
                if gf in pscore: max_dev = max(max_dev, abs(np.mean(score) - pscore[gf]))
                if gf in gprobs and cal is not None: max_dev_f = max(max_dev_f, abs(np.mean(prob) - gprobs[gf]))
                pm = float(prob.mean())
                flips = float(np.mean((prob >= a.threshold) != (pm >= a.threshold)))
                row = {"graph": gf, "label": glabels[gf], "seed": seed, "repeat": r, "split": gsplit.get(gf, -1), "draws": len(prob),
                       "prob_mean": pm, "prob_draw0": float(prob[0]), "sd_draw_prob": float((prob - prob[0]).std(ddof=1)) if len(prob) > 1 else np.nan,
                       "range_draw_prob": float(prob.max() - prob.min()), "sd_draw_logit": float(readout.std(ddof=1)) if len(prob) > 1 else np.nan,
                       "flip_draws": flips, "correct_mean": int((pm >= a.threshold) == bool(glabels[gf]))}
                rows.append(row); per_graph[gf].append(row)
                split_probs[(seed, r, gsplit.get(gf, -1))][gf] = prob
    print(f'bank check: the _p graph scores recomputed from the patch predictions and the rebuilt partitions differ by at most {max_dev:.1e}')
    assert max_dev < 1e-3, 'the rebuilt partition banks do not match the fit\'s (other settings, graphs or cache?)'
    print(f'calibration check: the _f graph probabilities recomputed from the calibrated readout differ by at most {max_dev_f:.1e}'
          + (f'; {uncalibrated} graph x run without a calibration (uncalibrated sigmoid used)' if uncalibrated else ''))
    if max_dev_f > 1e-3: print('warning: the calibrated readout does not reproduce the _f probabilities (pool_stats other than the mean?)')

    # per graph over runs
    graph_rows = list()
    for gf in sorted(per_graph):
        rs = per_graph[gf]
        pm = np.array([x["prob_mean"] for x in rs])
        graph_rows.append({"graph": gf, "label": labels[gf], "runs": len(rs), "prob": float(pm.mean()), **partition_components(rs),
                           "mean_flip_draws": float(np.mean([x["flip_draws"] for x in rs])), "any_flip": float(np.mean([x["flip_draws"] > 0 for x in rs])),
                           "mean_range_draw_prob": float(np.mean([x["range_draw_prob"] for x in rs]))})

    # AUROC: the D-draw probability against single draws, per split, split mean
    au_mean, au_single, au_draw0 = list(), list(), list()
    for key, gp in split_probs.items():
        gs = sorted(gp); y = [labels[g] for g in gs]
        if len(set(y)) < 2: continue
        P = np.array([gp[g] for g in gs]) # graphs x draws
        au_mean.append(auroc(y, P.mean(axis=1)))
        au_single.append(np.nanmean([auroc(y, P[:, d]) for d in range(P.shape[1])]))
        au_draw0.append(auroc(y, P[:, 0]))
    au_mean, au_single, au_draw0 = map(np.array, (au_mean, au_single, au_draw0))
    summary = {
        "dataset": os.path.basename(os.path.dirname(os.path.normpath(a.learning_dirpath))), "run": a.run, "graphs": len(graph_rows),
        "runs": len(runs), "draws": D,
        **summarize_variances(graph_rows),
        "graphs_any_flip_share": float(np.mean([g["any_flip"] > 0 for g in graph_rows])),
        "median_any_flip": float(np.median([g["any_flip"] for g in graph_rows])),
        "mean_flip_draws": float(np.mean([g["mean_flip_draws"] for g in graph_rows])),
        "auroc_bank_mean": float(np.nanmean(au_mean)), "auroc_single_draw": float(np.nanmean(au_single)), "auroc_draw0": float(np.nanmean(au_draw0)),
        "d_auroc_bank_minus_single": float(np.nanmean(au_mean - au_single)), "splits": int(len(au_mean)),
        "sd_auroc_over_draws_mean": float(np.nanmean([np.nanstd([auroc([labels[g] for g in sorted(gp)], np.array([gp[g] for g in sorted(gp)])[:, d])
                                                                 for d in range(D)]) for gp in split_probs.values() if len({labels[g] for g in gp}) > 1])),
    }
    with open(os.path.join(out, 'variance_runs.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(os.path.join(out, 'variance_graphs.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(graph_rows[0])); w.writeheader(); w.writerows(graph_rows)
    with open(os.path.join(out, 'variance_summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary)); w.writeheader(); w.writerow(summary)
    print('\n== prediction variance across partition draws ==')
    print(f'  graphs {summary["graphs"]}, runs {summary["runs"]} (seed x repeat), draws per run {D}')
    print(f'  single-draw probability, square root of mean within-run variance: median {summary["median_sd_within_draws"]:.3f} '
          f'(IQR {summary["iqr_sd_within_draws"]}, max {summary["max_sd_within_draws"]:.3f})')
    print(f'  reported probability (mean over draws), SD over runs: median {summary["median_sd_between_runs"]:.3f}')
    print(f'  share of a single-draw prediction\'s variance due to the partition: median {summary["median_var_share_partition"]:.2%}')
    print(f'  prediction SD for the observed runs and draws: single draw {summary["sd_single_draw_expected"]:.3f}, bank mean {summary["sd_bank_mean_expected"]:.3f}')
    print(f'  graphs with at least one run in which some draw crosses the threshold against the reported call: {100 * summary["graphs_any_flip_share"]:.0f}%; '
          f'mean share of such draws {100 * summary["mean_flip_draws"]:.1f}%')
    print(f'  split-mean AUROC: bank mean {summary["auroc_bank_mean"]:.3f}; single draw {summary["auroc_single_draw"]:.3f} '
          f'(draw 0: {summary["auroc_draw0"]:.3f}; SD over draws within a split {summary["sd_auroc_over_draws_mean"]:.3f}); '
          f'paired difference {summary["d_auroc_bank_minus_single"]:+.3f} over {summary["splits"]} splits')
    print(f'-> {out}/variance_{{runs,graphs,summary}}.csv')

if __name__ == '__main__':
    main()
