"""Sparse CCA, step 9: the classifier refitted on the genes the sCCA selects (the submission's Fig. 4d: SORBET retrained on
the markers with a non-zero weight in any component), against random gene sets of the same size, a control the
submission did not have. Do the genes the sCCA components select carry more of the response signal than any
genes of that number?

Models (genes: the cell side of the kept components, 5_2; --exclude leaves components out, e.g. a technical one):
    every gene      the reference model, refit under the same prefix and seeds (not the ablation ladder's runs)
    selected        the union of the genes with a non-zero X weight in any component
    random_<i>      --random draws (default 10) of as many panel genes as selected (one seeded stream: draw i is the same
                    whatever --random, so draws can be added later)
    unselected      (--with_unselected) the rest of the panel; the submission's comparison, but with the sCCA
                    selecting about half the panel it is a second large gene set rather than a contrast
The sCCA fit uses no labels directly, but its Y block is the patch representation of the combined model, whose per-column
statistic mixture was trained on the labels of all graphs, including each refit's test graphs (SORBET/reasoning/patch_cca.py).
The selected genes can therefore carry some test-fold label information that the random draws do not, so the selected-
versus-random contrast may be slightly optimistic.

Comparison: the selected genes' split-mean AUROC against the random draws': its rank among them, the one-sided empirical
p (1 + #draws >= selected) / (1 + draws) (floor 1 / (draws + 1): descriptive with 10), and the difference from the draws'
mean in units of their SD. Each draw's split-mean AUROC and its difference from every gene (paired, corrected resampled t:
1_3's summary) are in the table.

Two steps:
    prepare     writes <out_dir>/only_<subset>.txt (the genes to DROP: the panel minus the subset, one per line, for
                1_1's --drop_markers_file) and <out_dir>/subsets.csv (subset, genes kept, genes), and prints the
                1_3_ablation_study.sh command: rows drop_only_<subset> (MARKER_GROUPS) and their own ref row, refit on
                seeds 0 1 2 under --prefix (default scca_subsets_<dataset>), so these runs stay apart from the
                ablation ladder (abl_<dataset>_*: 1_6, 1_10, 1_11 never read them); FIT holds only the rows without a complete
                set of runs in --learning_dir (every repeat, seed and fold; complete rows are compared, not refit); the summary written to <out_dir>/ablation/.
                1_3 and 1_1 are used as they are (MARKER_GROUPS, --drop_markers_file)
    summarize   reads the runs (<learning_dir>/repeat_*/perf/<PREFIX>_<row>_f_s<seed>_C*, 1_3_summarize_ablation.py's
                loader) and <out_dir>/ablation/<PREFIX>_summary.csv, and writes <out_dir>/scca_gene_subsets.csv (per
                model: genes, split-mean AUROC (mean over a run's test folds, the seeds of a repeat, then across
                repeats, as 1_6) and its SD across repeats; dAUROC against every gene with the corrected resampled t p;
                the pooled AUROC with its bootstrap CI for reference), <out_dir>/scca_gene_subsets_vs_random.csv (the
                comparison above) and plots/scca_gene_subsets: left the split-mean ROC curves (vertical averaging, as
                1_6's roc_curves; every gene and selected with their SD band over repeats, each random draw thin and
                their mean bold), right the split-mean AUROC (every gene and selected +- SD over repeats; the random
                draws as points, their mean +- SD over draws)
Columns the sCCA did not see (e.g. CosMx's protein channels, if the classifier has them) are kept in every row: check the
"dropped N markers" lines in the jobs' logs (in LOGDIR, not the tee'd log).

Usage (from the repository root):
    python3 scripts/5_9_scca_gene_subsets.py prepare REASONING_DIR [--exclude C5] [--random 10] [--with_unselected] [--dataset cosmx]
    (run the printed 1_3 command)
    python3 scripts/5_9_scca_gene_subsets.py summarize REASONING_DIR [--summary test_summary.csv --tag _test]
Quick test before the full run: the printed command with REPEATS=0 and LOGDIR=<out_dir>/test, then summarize --summary
<out_dir>/test/<PREFIX>_summary.csv --tag _test.
"""
import os, csv, json, glob, argparse, importlib.util

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from SORBET.reasoning import kept_components
from _style import POS, NEG, DARK_GREY, frame, refline, savefig

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = (0, 1, 2) # the printed 1_3 command's seeds
NAMES = {"every gene": "Every\ngene", "selected": "sCCA-selected\n(any component)", "unselected": "Not\nselected", "random": "Random\n(same number)"}
COLORS = {"every gene": DARK_GREY, "selected": POS, "unselected": NEG, "random": '#9AA5AB'}

def summarizer():
    """1_3_summarize_ablation.py as a module (its run loader, as 1_6 uses it)
    """
    spec = importlib.util.spec_from_file_location("summarize_ablation", os.path.join(HERE, "1_3_summarize_ablation.py"))
    S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S); return S

def split_mean_roc(data: dict, grid: np.ndarray) -> dict:
    """Split-mean AUROC and ROC curve of one model, as 1_6: per run (seed, repeat) the mean over its test folds (AUROC;
    curve: each fold's ROC linearly interpolated onto the false-positive grid, vertical averaging), then the mean over
    the seeds of a repeat; mean and SD across repeats (folds with one label left out)
    """
    from sklearn.metrics import roc_curve
    per_run = {}
    for k, v in data.items():
        folds = [(np.asarray(y), np.asarray(p)) for _, y, p in v["raw"].values() if len(set(np.asarray(y).tolist())) > 1]
        if not folds: continue
        per_run[k] = (v["auroc"], np.mean([np.interp(grid, *roc_curve(y, p)[:2]) for y, p in folds], 0))
    reps = sorted({k[1] for k in per_run})
    au = np.array([np.mean([per_run[k][0] for k in per_run if k[1] == r]) for r in reps])
    cu = np.array([np.mean([per_run[k][1] for k in per_run if k[1] == r], 0) for r in reps])
    return {"auroc": float(au.mean()), "auroc_sd": float(au.std(ddof=1)) if len(reps) > 1 else np.nan, "repeats": len(reps),
            "runs": len(per_run), "tpr": cu.mean(0), "tpr_sd": cu.std(0, ddof=1) if len(reps) > 1 else np.zeros(len(grid))}

def subsets(rd: str, exclude, with_unselected: bool):
    """{selected: genes[, unselected: genes]}, the panel and the components counted
    """
    X = pd.read_csv(os.path.join(rd, 'statistics', 'scca_loadings_x.csv')).set_index('marker')
    Cn = kept_components(os.path.join(rd, 'models'), int(X.columns.str.fullmatch(r'C\d+').sum()))
    cols = [f'C{c + 1}' for c in range(Cn) if f'C{c + 1}' not in set(exclude)]
    sel = (X[cols] != 0).any(axis=1)
    out = {"selected": list(X.index[sel])}
    if with_unselected: out["unselected"] = list(X.index[~sel])
    return out, list(X.index), cols

def row_complete(learning_dir: str, prefix: str, row: str) -> bool:
    """Whether every repeat of learning_dir has this row's run for every seed, with a result for every fold
    """
    repeats = glob.glob(os.path.join(learning_dir, 'repeat_*'))
    for rd in repeats:
        with open(os.path.join(rd, 'data_split.json')) as f: n_folds = len(json.load(f))
        for s in SEEDS:
            runs = glob.glob(os.path.join(rd, 'perf', f'{prefix}_{row}_f_s{s}_C*'))
            if not any(all(os.path.exists(os.path.join(run, f'split_{i}.json')) for i in range(n_folds)) for run in runs): return False
    return bool(repeats)

def prepare(a):
    sub, panel, cols = subsets(a.reasoning_dir, a.exclude, a.with_unselected)
    out = a.out_dir; os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(a.seed) # one stream: draw i does not depend on --random
    for i in range(a.random): sub[f'random_{i}'] = list(rng.choice(panel, len(sub["selected"]), replace=False))
    rows, groups = [], []
    for s, keep in sub.items():
        assert 0 < len(keep) < len(panel), f'subset {s}: {len(keep)} of {len(panel)} genes'
        fp = os.path.abspath(os.path.join(out, f'only_{s}.txt'))
        text = '\n'.join(g for g in panel if g not in set(keep)) + '\n'
        if os.path.exists(fp): assert open(fp).read() == text, f'{fp} exists with other genes: the runs fitted on it would not match'
        with open(fp, 'w') as f: f.write(text)
        rows.append({"subset": s, "kept": len(keep), "dropped": len(panel) - len(keep), "genes": " ".join(keep)}); groups.append(f'only_{s}:{fp}')
    with open(os.path.join(out, 'subsets.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    all_rows = ["ref"] + [f'drop_only_{r["subset"]}' for r in rows]
    fit = [r for r in all_rows if not row_complete(a.learning_dir, a.prefix, r)]
    print(f'components counted: {", ".join(cols)}; panel {len(panel)} genes')
    for r in rows: print(f'  only_{r["subset"]}: keeps {r["kept"]}, drops {r["dropped"]}' + ('' if f'drop_only_{r["subset"]}' in fit else ' (complete runs found: compared, not refit)'))
    if "ref" not in fit: print('  ref: complete runs found (compared, not refit)')
    if not fit: print('\nevery row has runs: nothing to fit; summarize directly'); return
    print('\nOn the server (inside the Docker image), from the repository root:\n'
          f'DATASET={a.dataset} PREFIX={a.prefix} SEEDS="{" ".join(map(str, SEEDS))}" SEEDS_HEADLINE="{" ".join(map(str, SEEDS))}" ROWS="{" ".join(all_rows)}" FIT="{" ".join(fit)}" \\\n'
          f'    MARKER_GROUPS="{" ".join(groups)}" \\\n'
          f'    LOGDIR={os.path.abspath(os.path.join(out, "ablation"))} GPUS="0 0 1 1 2 2 3 3" bash scripts/1_3_ablation_study.sh 2>&1 | tee logs/scca_subsets_{a.dataset}.log\n'
          f'(runs named {a.prefix}_*, apart from the ablation ladder (abl_{a.dataset}_*), with their own reference refit on the same seeds; '
          f'then: python3 scripts/5_9_scca_gene_subsets.py summarize {a.reasoning_dir})')

def summarize(a):
    """The headline numbers and figure (module docstring)
    """
    fp = a.summary or os.path.join(a.out_dir, 'ablation', f'{a.prefix}_summary.csv')
    T = pd.read_csv(fp).set_index('row') if os.path.exists(fp) else None
    if T is None: print(f'(no 1_3 summary {fp}: the dAUROC and pooled columns are left out)')
    Sb = pd.read_csv(os.path.join(a.out_dir, 'subsets.csv')).set_index('subset')
    panel = int(Sb.kept.iloc[0] + Sb.dropped.iloc[0])
    S = summarizer(); grid = np.linspace(0, 1, 101)
    rows, curves = [], {}
    for row in ["ref"] + [f'drop_only_{s}' for s in Sb.index]:
        s = "every gene" if row == "ref" else row.replace('drop_only_', '')
        data = S.collect(a.learning_dir, f'{a.prefix}_{row}_f_s{{seed}}_C*', None, 0.5)
        if not data: print(f'(no runs of {row} in {a.learning_dir})'); continue
        st = split_mean_roc(data, grid)
        r = {"model": "random" if s.startswith("random") else s, "subset": s, "genes": panel if row == "ref" else int(Sb.loc[s, "kept"]),
             "auroc": st["auroc"], "auroc_sd": st["auroc_sd"], "repeats": st["repeats"], "runs": st["runs"]}
        if T is not None and row in T.index and row != "ref":
            r.update({"d_auroc": T.loc[row, "d_auroc"], "p_vs_every_gene": T.loc[row, "p_auroc"]})
        if T is not None and row in T.index:
            r.update({"pooled_auroc": T.loc[row, "boot_auroc"], "pooled_lo": T.loc[row, "boot_auroc_lo"], "pooled_hi": T.loc[row, "boot_auroc_hi"]})
        rows.append(r); curves[s] = st
    assert rows, f'no runs {a.prefix}_* in {a.learning_dir}'
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(a.out_dir, f'scca_gene_subsets{a.tag}.csv'), index=False, float_format='%.4g')
    print(d.round(3).to_string(index=False))
    rnd = d[d.model == "random"]; sel = d[d.model == "selected"]
    if len(rnd) and len(sel):
        x = float(sel.auroc.iloc[0]); m, sd = rnd.auroc.mean(), rnd.auroc.std(ddof=1) if len(rnd) > 1 else np.nan
        cmp = {"selected_auroc": x, "random_draws": len(rnd), "random_mean": m, "random_sd": sd, "random_min": rnd.auroc.min(),
               "random_max": rnd.auroc.max(), "draws_at_or_above_selected": int((rnd.auroc >= x).sum()),
               "rank_of_selected": int(1 + (rnd.auroc > x).sum()), "p_empirical": (1 + (rnd.auroc >= x).sum()) / (1 + len(rnd)),
               "difference_from_random_mean": x - m, "difference_in_random_sd": (x - m) / sd if sd and sd > 0 else np.nan}
        pd.DataFrame([cmp]).to_csv(os.path.join(a.out_dir, f'scca_gene_subsets_vs_random{a.tag}.csv'), index=False, float_format='%.4g')
        print(f'selected {x:.3f} vs {len(rnd)} random draws {m:.3f} +- {sd:.3f} [{cmp["random_min"]:.3f}, {cmp["random_max"]:.3f}]: '
              f'rank {cmp["rank_of_selected"]} of {len(rnd) + 1}, empirical p {cmp["p_empirical"]:.3g}, difference {x - m:+.3f} ({cmp["difference_in_random_sd"]:+.1f} SD)')

    shown = [m_ for m_ in ["every gene", "selected", "unselected", "random"] if m_ in set(d.model)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw={"width_ratios": [1.1, 1]})
    for m_ in shown:
        g = d[d.model == m_]
        if m_ == "random":
            for s in g.subset: ax.plot(grid, curves[s]["tpr"], color=COLORS[m_], lw=0.5, alpha=0.6)
            mc = np.mean([curves[s]["tpr"] for s in g.subset], 0)
            ax.plot(grid, mc, color=COLORS[m_], lw=1.6, label=f'Random, {len(g)} draws ({g.genes.iloc[0]}): {g.auroc.mean():.2f} ± {g.auroc.std(ddof=1) if len(g) > 1 else np.nan:.2f}')
            continue
        r = g.iloc[0]; c = curves[r.subset]
        ax.plot(grid, c["tpr"], color=COLORS[m_], lw=1.6, label=f'{NAMES[m_].replace(chr(10), " ")} ({r.genes}): {r.auroc:.2f} ± {r.auroc_sd:.2f}')
        ax.fill_between(grid, np.clip(c["tpr"] - c["tpr_sd"], 0, 1), np.clip(c["tpr"] + c["tpr_sd"], 0, 1), color=COLORS[m_], alpha=0.12, lw=0)
    ax.plot([0, 1], [0, 1], color=DARK_GREY, lw=0.6, ls='--')
    ax.set(xlim=(0, 1), ylim=(0, 1.01)); ax.set_aspect('equal')
    ax.set_xlabel('False positive rate', fontsize=8); ax.set_ylabel('True positive rate', fontsize=8); ax.tick_params(labelsize=7)
    ax.legend(fontsize=5.5, frameon=False, loc='lower right', title='split-mean AUROC ± SD', title_fontsize=6); frame(ax)
    rng = np.random.default_rng(0)
    for j, m_ in enumerate(shown):
        g = d[d.model == m_]
        y = g.auroc.mean(); sd = g.auroc_sd.iloc[0] if len(g) == 1 else g.auroc.std(ddof=1)
        ax2.errorbar(j, y, yerr=sd, fmt='o' if m_ != "random" else 'D', color=COLORS[m_] if m_ != "random" else DARK_GREY, ms=6, capsize=3, lw=1.2, zorder=3)
        if len(g) > 1: ax2.scatter(j + rng.uniform(0.12, 0.28, len(g)), g.auroc, s=12, color=COLORS[m_], zorder=2)
        ax2.text(j, y + sd + 0.012, f'{y:.2f}', ha='center', va='bottom', fontsize=6.5, color=DARK_GREY)
    ax2.set_xticks(range(len(shown)))
    ax2.set_xticklabels([f'{NAMES[m_]}\n({int(d[d.model == m_].genes.iloc[0])} genes)' for m_ in shown], fontsize=6.5)
    ax2.set_ylabel('Split-mean AUROC\n(± SD over repeats; random: over draws)', fontsize=7.5); ax2.set_ylim(0.4, 1.0); ax2.tick_params(axis='y', labelsize=7)
    refline(ax2, y=0.5, color=DARK_GREY, lw=0.6); frame(ax2)
    fig.suptitle('SORBET refitted on the sCCA-selected genes', fontsize=8.5)
    fig.tight_layout(); savefig(fig, os.path.join(a.reasoning_dir, 'plots', f'scca_gene_subsets{a.tag}'))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["prepare", "summarize"])
    p.add_argument("reasoning_dir")
    p.add_argument("--exclude", nargs='*', default=[], help="Components not counted (e.g. C5, technical); default every kept component, as the submission")
    p.add_argument("--random", type=int, default=10, help="Random draws of as many genes as selected (draw i is the same whatever this number)")
    p.add_argument("--with_unselected", action="store_true", help="Also the genes no component selects (the submission's contrast)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dataset", default="cosmx", help="DATASET of the printed 1_3 command")
    p.add_argument("--prefix", default=None, help="Run-name prefix of the printed 1_3 command (default scca_subsets_<dataset>): kept apart "
                   "from the ablation ladder's abl_<dataset>_*")
    p.add_argument("--out_dir", default=None, help="Default <reasoning_dir>/scca_subsets/")
    p.add_argument("--learning_dir", default=None, help="The runs' learning directory (default <reasoning_dir>/../learning/): prepare fits "
                   "only rows without a complete set of runs there; summarize reads them")
    p.add_argument("--summary", default=None, help="summarize: this 1_3 summary CSV instead of <out_dir>/ablation/<PREFIX>_summary.csv (e.g. a test run)")
    p.add_argument("--tag", default="", help="summarize: appended to the output names (e.g. _test)")
    a = p.parse_args()
    a.out_dir = a.out_dir or os.path.join(a.reasoning_dir, 'scca_subsets')
    a.prefix = a.prefix or f'scca_subsets_{a.dataset}'
    a.learning_dir = a.learning_dir or os.path.join(os.path.dirname(os.path.normpath(a.reasoning_dir)), 'learning')
    prepare(a) if a.step == "prepare" else summarize(a)
