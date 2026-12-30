"""Stability of the model's marker attributions across the cross-validation fits: do the models fitted on different
training sets (and seeds) weight the same markers as the combined model that the interpretation analyses explain?

Per model (the combined model, models/combined_model.pt, and every saved per-split model of a run: 1_1_fit_sgc_model.py
--save_models, <learning_dir>/repeat_<r>/models/<run>_s<seed>_C<C>/split_<i>.pt; the ladder's ref row saves them), each
marker's score is its head weight per SD summed over its column blocks (own, hop1, hop2; signed, positive toward label 1)
and its importance the sum of the absolute weights (SORBET/reasoning/marker_agreement.py head_marker_scores; the head is
linear in the standardized patch columns, so these are the model's own per-marker weights, as in 3_4's
attribution_markers.csv).

Comparisons (each a set of model pairs):
    split_vs_combined       each per-split model against the combined model
    same_training_set       pairs of per-split models with the same training graphs (repeat and split), other seeds:
                            the fitting noise alone
    different_training_sets all other pairs of per-split models: data and fitting noise (models of one repeat share 3 of 5
                            folds' graphs; models of different repeats are re-drawn splits)
Agreement per pair: rho, the Spearman correlation of the signed scores; rho_abs, of the importances; jaccard, of the
top-k markers by importance (k: --top_k, default 10% of the markers, at least 5), with jaccard_random the expectation for
two random k-sets. Per marker: its combined-model score, importance and rank, and over the per-split models the fraction
with the marker in their top k, the fraction with the combined model's sign, and its median rank (IQR). Descriptive:
the fits share graphs, so the pairs are not independent (no p values).

Outputs (the reasoning directory):
    statistics/attribution_stability.csv          per comparison and metric (rho, rho_abs, jaccard): pairs, median, 25th
                                                  and 75th percentiles; jaccard_random
    statistics/attribution_stability_markers.csv  per marker (by combined-model importance): the per-marker values above
    plots/attribution_stability                   (a) the agreement of each comparison (box per metric; same training set
                                                  purple, different training sets green, against the combined model
                                                  grey; dashed: the random top-k Jaccard); (b) the --top_n most important
                                                  markers of the combined model: the fraction of per-split models with
                                                  the marker in their top k (bar colour: the combined model's direction,
                                                  label 1 red, label 0 blue) and the fraction with the same sign (text)

Usage (from the repository root; the run's models must exist, e.g. the ladder's ref row):
    python3 scripts/3_5_attribution_stability.py outputs/CosMx/reasoning/ outputs/CosMx/learning/ --run abl_cosmx_ref [--C 0.1]
"""
import os, sys, re, csv, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from scipy.stats import rankdata

import SORBET.learning as learning
import SORBET.reasoning as reasoning
from SORBET.reasoning import marker_agreement as MA
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _style import GDV, DARK_GREY, COLOR, frame, refline, marker_name, add_label_args, label_names, savefig

COMPARISONS = [("same_training_set", "Same training set\n(other seed)", GDV["purple"]),
               ("different_training_sets", "Different\ntraining sets", GDV["green"]),
               ("split_vs_combined", "Against the\ncombined model", DARK_GREY)]
METRICS = [("rho", "Spearman, signed"), ("rho_abs", "Spearman, importance"), ("jaccard", "Top-k Jaccard")]

def model_scores(fpath: str, markers=None):
    """(signed, importance, markers) of a saved patch model
    """
    model, info = learning.load_patch_model(fpath, torch.device('cpu'))
    mk = [str(m) for m in info["markers"]]
    if markers is not None: assert mk == list(markers), f'{fpath}: other markers than the combined model'
    cols = reasoning.column_names(model, mk)
    s, a = MA.head_marker_scores(model.head.weight[0].detach().numpy(), cols, mk)
    return s, a, mk

def split_models(learning_dir: str, run: str, C: float):
    """[(repeat, seed, split, path)] of the run's saved per-split models
    """
    out = []
    pat = re.compile(rf'{re.escape(run)}_s(\d+)_C{re.escape(f"{C:g}")}$')
    for fp in sorted(glob.glob(os.path.join(learning_dir, 'repeat_*', 'models', f'{run}_s[0-9]*_C{C:g}', 'split_*.pt'))):
        m = pat.search(os.path.basename(os.path.dirname(fp)))
        if m is None: continue # another run sharing the prefix (e.g. <run>_seeds_s5_...)
        r = int(re.search(r'repeat_(\d+)', fp).group(1))
        s = int(m.group(1))
        i = int(re.search(r'split_(\d+)\.pt$', fp).group(1))
        out.append((r, s, i, fp))
    return out

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reasoning_dir", type=str)
    parser.add_argument("learning_dir", type=str)
    parser.add_argument("--run", type=str, required=True, help="Run name of the per-split models (e.g. abl_cosmx_ref)")
    parser.add_argument("--C", type=float, default=0.1)
    parser.add_argument("--top_k", type=int, default=0, help="Top-k size (0: 10%% of the markers, at least 5)")
    parser.add_argument("--top_n", type=int, default=25, help="Markers in panel (b)")
    add_label_args(parser)
    opts = parser.parse_args()
    names = label_names(opts.label_names, opts.reasoning_dir)
    record = reasoning.load_data_split_record(opts.reasoning_dir)

    s0, a0, markers = model_scores(os.path.join(record.model_dir, 'combined_model.pt'))
    fits = split_models(opts.learning_dir, opts.run, opts.C)
    if len(fits) < 2:
        raise SystemExit(f'{len(fits)} saved per-split models of {opts.run} (C {opts.C:g}) in {opts.learning_dir}: fit the run with '
                         f'1_1_fit_sgc_model.py --save_models (the ladder ref row does)')
    S, A = np.zeros((len(fits), len(markers))), np.zeros((len(fits), len(markers)))
    for m, (_, _, _, fp) in enumerate(fits): S[m], A[m], _ = model_scores(fp, markers)
    n, M = len(markers), len(fits)
    k = opts.top_k or MA.default_top_k(n)
    jr = MA.expected_jaccard(n, k)
    print(f'{M} per-split models of {opts.run} ({len({(r, i) for r, _, i, _ in fits})} training sets, '
          f'{len({s for _, s, _, _ in fits})} seeds), {n} markers, top {k} (random Jaccard {jr:.3f})')

    # agreement matrices over the per-split models and the combined model (last row)
    SS, AA = np.vstack([S, s0]), np.vstack([A, a0])
    mats = {"rho": MA.spearman_matrix(SS), "rho_abs": MA.spearman_matrix(AA), "jaccard": MA.jaccard_matrix(MA.top_k_sets(AA, k))}
    key = [(r, i) for r, _, i, _ in fits]
    iu, ju = np.triu_indices(M, 1)
    same = np.array([key[a] == key[b] for a, b in zip(iu, ju)], dtype=bool)
    pairs = {"same_training_set": (iu[same], ju[same]), "different_training_sets": (iu[~same], ju[~same]),
             "split_vs_combined": (np.arange(M), np.full(M, M))}
    rows = []
    for comp, _, _ in COMPARISONS:
        a, b = pairs[comp]
        for met, _ in METRICS:
            v = mats[met][a, b] if len(a) else np.array([])
            rows.append(dict(comparison=comp, metric=met, **MA.summarize(v), jaccard_random=jr if met == "jaccard" else np.nan))
            print(f'  {comp:24s} {met:8s} pairs {rows[-1]["n"]:6d}  median {rows[-1]["median"]:.3f} '
                  f'[{rows[-1]["q25"]:.3f}, {rows[-1]["q75"]:.3f}]')
    os.makedirs(record.statistics_dir, exist_ok=True)
    with open(os.path.join(record.statistics_dir, 'attribution_stability.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        for r in rows: w.writerow({k_: (f'{v:.4g}' if isinstance(v, float) else v) for k_, v in r.items()})

    # per marker
    top = MA.top_k_sets(A, k)
    rank = np.apply_along_axis(lambda v: rankdata(-v, method='average'), 1, A) # 1 = most important
    rank0 = rankdata(-a0, method='average')
    nz = S != 0
    with np.errstate(invalid='ignore'):
        same_sign = np.where(nz.any(0), ((np.sign(S) == np.sign(s0)[None]) & nz).sum(0) / np.maximum(nz.sum(0), 1), np.nan)
    order = np.argsort(rank0, kind='stable')
    with open(os.path.join(record.statistics_dir, 'attribution_stability_markers.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['marker', 'combined_score', 'combined_importance', 'combined_rank', 'top_k_fraction', 'same_sign_fraction',
                    'median_rank', 'rank_q25', 'rank_q75', 'k', 'n_models'])
        for j in order:
            w.writerow([markers[j], f'{s0[j]:.5g}', f'{a0[j]:.5g}', f'{rank0[j]:g}', f'{top[:, j].mean():.4f}', f'{same_sign[j]:.4f}',
                        f'{np.median(rank[:, j]):g}', f'{np.percentile(rank[:, j], 25):g}', f'{np.percentile(rank[:, j], 75):g}', k, M])

    # figure
    tn = order[:min(opts.top_n, n)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, max(3.6, 0.2 * len(tn) + 1.4)), gridspec_kw=dict(width_ratios=[1.2, 1]))
    width = 0.24
    for c, (comp, lab, col) in enumerate(COMPARISONS):
        a, b = pairs[comp]
        data = [mats[met][a, b] if len(a) else np.array([np.nan]) for met, _ in METRICS]
        pos = np.arange(len(METRICS)) + (c - 1) * width
        bp = ax.boxplot([d[np.isfinite(d)] if np.isfinite(d).any() else [np.nan] for d in data], positions=pos, widths=width * 0.85,
                        patch_artist=True, showfliers=False, medianprops=dict(color='black', lw=1))
        for p in bp['boxes']: p.set_facecolor(col); p.set_alpha(0.75); p.set_edgecolor(col)
        for part in ('whiskers', 'caps'):
            for l in bp[part]: l.set_color(col)
        ax.plot([], [], 's', color=col, label=lab.replace('\n', ' '))
    ax.hlines(jr, 2 - 1.5 * width, 2 + 1.5 * width, colors='black', linestyles='--', lw=0.8)
    ax.set_xticks(range(len(METRICS))); ax.set_xticklabels([m[1] for m in METRICS], fontsize=8)
    ax.set_ylim(min(-0.05, np.nanmin([np.nanmin(m) for m in mats.values()]) - 0.05), 1.02); refline(ax, y=0)
    ax.set_ylabel('Agreement between model pairs'); ax.legend(frameon=False, fontsize=7, loc='lower left')
    ax.set_title(f'{M} cross-validation models (top {k} of {n} markers)', fontsize=9); frame(ax)
    y = np.arange(len(tn))
    bx.barh(y, top[:, tn].mean(0), color=[COLOR[1] if s0[j] > 0 else COLOR[0] if s0[j] < 0 else DARK_GREY for j in tn], height=0.7)
    for yy, j in zip(y, tn): bx.text(1.02, yy, f'{same_sign[j]:.2f}', va='center', fontsize=6.5, color=DARK_GREY)
    bx.text(1.02, -1.1, 'same\nsign', fontsize=6.5, color=DARK_GREY, va='bottom')
    bx.set_yticks(y); bx.set_yticklabels([marker_name(markers[j]) for j in tn], fontsize=7); bx.set_ylim(len(tn) + 1.5, -0.6) # room below the bars for the legend
    bx.set_xlim(0, 1); bx.set_xlabel(f'Fraction of models with the marker in their top {k}')
    bx.plot([], [], 's', color=COLOR[1], label=f'Toward {names[1]}'); bx.plot([], [], 's', color=COLOR[0], label=f'Toward {names[0]}')
    bx.legend(frameon=False, fontsize=7, loc='lower right')
    bx.set_title(f'The combined model\'s {len(tn)} most important markers', fontsize=9); frame(bx)
    fig.tight_layout()
    savefig(fig, os.path.join(record.plots_dir, 'attribution_stability'))
    print(f'-> {record.statistics_dir}: attribution_stability.csv, attribution_stability_markers.csv; plots/attribution_stability')
