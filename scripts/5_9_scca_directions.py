"""Sparse CCA, step 9: SORBET refitted on the sCCA directions, against PCA directions and random directions, compared with
the reference model on every marker. Do the programmes the sCCA finds (5_2) carry the response signal better than the
main axes of variation or arbitrary directions of the same number and sparsity?

Models (each cell's inputs: its markers z-scored over all cells, then projected onto k directions; 1_1 --project_file,
SORBET.learning.data_loading.project_inputs; the graph columns, patches and readout as the reference):
    ref        the reference model on every marker, refit under the same prefix and seeds (not the ablation ladder's runs)
    scca       the k cell-side (X) loadings of the kept components (5_2; --exclude leaves components out, e.g. a technical one)
    pca        the top k principal components of the z-scored markers over all cells (label-free)
    random_<i> --random draws (default 10) of k directions, each with its sCCA component's number of non-zero markers, on
               random markers, N(0, 1) weights (one seeded stream: draw i does not depend on --random)
The sCCA directions were fitted without labels, but against the combined model's patch representation, whose statistic
mixture was trained on all labels (SORBET/reasoning/patch_cca.py); PCA and random directions use no labels. A bias from
that would favour the sCCA.

Two steps:
    prepare     (on the server: needs the graphs) writes <out_dir>/proj_<model>.csv (marker x direction weights) and
                <out_dir>/directions.csv (model, kind, directions, non-zero markers), checks that the z-scored markers match
                the model's input standardization (the space of the sCCA's X), and prints the 1_3_ablation_study.sh command:
                rows proj_<model> (PROJECTIONS) and their own ref row, seeds 0 1 2, under --prefix (default
                scca_directions_<dataset>), apart from the ablation ladder (abl_<dataset>_*); FIT holds only the rows
                without runs in --learning_dir; the summary written to <out_dir>/ablation/
    summarize   reads the runs (1_3_summarize_ablation.py's loader) and 1_3's summary, and writes <out_dir>/scca_directions.csv
                (per model: inputs, split-mean AUROC (mean over a run's test folds, the seeds of a repeat, then across
                repeats, as 1_6) and its SD across repeats; dAUROC against every marker with the corrected resampled t p;
                pooled AUROC with its bootstrap CI), <out_dir>/scca_directions_comparison.csv (sCCA against PCA, and against
                the random draws: rank 1 + #draws above sCCA, empirical p (1 + #draws at or above sCCA) / (1 + draws), at
                least 1 / (draws + 1), so 10 draws cannot give p < 0.05, difference in SDs of the draws) and
                plots/scca_directions: left the
                split-mean ROC curves (vertical averaging; every marker, sCCA and PCA with their SD band over repeats, each
                random draw thin and their mean bold), right the split-mean AUROC (+- SD over repeats; random: the draws as
                points, their mean +- SD over draws)

Usage (from the repository root, in the Docker image):
    python3 scripts/5_9_scca_directions.py prepare REASONING_DIR --exclude C5 [--random 10] [--dataset cosmx]
    (run the printed 1_3 command)
    python3 scripts/5_9_scca_directions.py summarize REASONING_DIR
Replaces the gene-subset version of 5_9 (the sCCA-selected genes against random gene sets: null, 2026-11-11; its runs are
scca_subsets_<dataset>_*).
"""
import os, csv, json, glob, argparse, importlib.util

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _style import POS, NEG, DARK_GREY, frame, refline, savefig

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {"every marker": "Every\nmarker", "scca": "sCCA\ndirections", "pca": "PCA\ndirections", "random": "Random\ndirections"}
COLORS = {"every marker": DARK_GREY, "scca": POS, "pca": NEG, "random": '#9AA5AB'}

def summarizer():
    """1_3_summarize_ablation.py as a module (its run loader, as 1_6 uses it)
    """
    spec = importlib.util.spec_from_file_location("summarize_ablation", os.path.join(HERE, "1_3_summarize_ablation.py"))
    S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S); return S

def split_mean_roc(data: dict, grid: np.ndarray) -> dict:
    """Split-mean AUROC and ROC curve of one model, as 1_6: per run (seed, repeat) the mean over its test folds (AUROC;
    curve: each fold's ROC interpolated onto the false-positive grid, vertical averaging), then the mean over the seeds of
    a repeat; mean and SD across repeats (folds with one label left out)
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

def prepare(a):
    import torch
    import SORBET.reasoning as reasoning
    from SORBET.reasoning.patch_cca import standardized_inputs
    from sklearn.decomposition import PCA
    rd = a.reasoning_dir; out = a.out_dir; os.makedirs(out, exist_ok=True)
    with open(os.path.join(rd, 'models', 'scca_selection.json')) as f: Cn = int(json.load(f)["n_kept"])
    comps = [f'C{c + 1}' for c in range(Cn) if f'C{c + 1}' not in set(a.exclude)]; k = len(comps)
    model, graphs, info, _ = reasoning.load_combined(rd, torch.device('cpu'), dict(graphs_dirpath=a.graphs_dirpath, locations=a.locations))
    markers = [str(m) for m in graphs.markers]
    raw = np.vstack([graphs.graphs[gf].x[:, :len(markers)].numpy().astype(np.float64) for gf in sorted(graphs.graphs)])
    mu, sd = raw.mean(0), raw.std(0); sd[sd == 0] = 1.0; Z = (raw - mu) / sd # as project_inputs
    Xm = np.vstack([standardized_inputs(model, graphs.graphs[gf].x[:, :len(markers)]).numpy() for gf in sorted(graphs.graphs)])
    agree = np.median([abs(np.corrcoef(Z[:, j], Xm[:, j])[0, 1]) for j in range(0, len(markers), max(1, len(markers) // 50))])
    print(f'{len(markers)} markers, {len(Z)} cells; z-scored markers vs the model input standardization: median |corr| {agree:.4f} (1: the same space as the sCCA X)')
    LX = pd.read_csv(os.path.join(rd, 'statistics', 'scca_loadings_x.csv')).set_index('marker')
    pool = np.flatnonzero(np.isin(markers, LX.index)) # the markers the sCCA could use (5_1 may drop some, e.g. IMC technical channels)
    assert len(pool), 'no marker of scca_loadings_x.csv among the model inputs'
    L = LX.reindex(markers)[comps].fillna(0).values
    nnz = (L != 0).sum(0)
    rng = np.random.default_rng(a.seed)
    sub = rng.choice(len(Z), min(100000, len(Z)), replace=False)
    pca = PCA(n_components=k, random_state=a.seed).fit(Z[sub][:, pool]) # PCA and the random draws on the same marker pool as the sCCA
    P = np.zeros((len(markers), k)); P[pool] = pca.components_.T
    D = {"scca": L, "pca": P}
    for i in range(a.random):
        R = np.zeros((len(markers), k))
        for j in range(k):
            idx = rng.choice(pool, nnz[j], replace=False); R[idx, j] = rng.normal(size=nnz[j])
        D[f'random_{i}'] = R
    rows, groups = [], []
    for name, W in D.items():
        W = W / np.maximum(np.linalg.norm(W, axis=0, keepdims=True), 1e-12) # unit directions (the model re-standardizes its inputs)
        cols = [f'{name}_{c}' for c in (comps if name == "scca" else [f'd{j + 1}' for j in range(k)])]
        fp = os.path.abspath(os.path.join(out, f'proj_{name}.csv'))
        df = pd.DataFrame(W, columns=cols); df.insert(0, "marker", markers)
        if os.path.exists(fp):
            old = pd.read_csv(fp)
            assert list(old.columns) == list(df.columns) and np.allclose(old[cols].values, df[cols].values, atol=1e-6), f'{fp} exists with other directions: the runs fitted on it would not match'
        df.to_csv(fp, index=False, float_format='%.8g')
        rows.append({"model": name, "kind": "random" if name.startswith("random") else name, "directions": k, "nonzero_markers": " ".join(str(int(x)) for x in (W != 0).sum(0))})
        groups.append(f'{name}:{fp}')
    with open(os.path.join(out, 'directions.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    has_runs = lambda row: bool(glob.glob(os.path.join(a.learning_dir, 'repeat_*', 'perf', f'{a.prefix}_{row}_f_s*')))
    all_rows = ["ref"] + [f'proj_{r["model"]}' for r in rows]
    fit = [r for r in all_rows if not has_runs(r)]
    print(f'components {comps} (k = {k}); sCCA non-zero markers {nnz.tolist()}; PCA explained variance {np.round(pca.explained_variance_ratio_, 3).tolist()}')
    for r in all_rows: print(f'  {r}' + ('' if r in fit else ' (runs found: compared, not refit)'))
    if not fit: print('\nevery row has runs: nothing to fit; summarize directly'); return
    print('\nOn the server (inside the Docker image), from the repository root:\n'
          f'DATASET={a.dataset} PREFIX={a.prefix} SEEDS="0 1 2" SEEDS_HEADLINE="0 1 2" ROWS="{" ".join(all_rows)}" FIT="{" ".join(fit)}" \\\n'
          f'    PROJECTIONS="{" ".join(groups)}" \\\n'
          f'    LOGDIR={os.path.abspath(os.path.join(out, "ablation"))} GPUS="0 0 1 1 2 2 3 3" bash scripts/1_3_ablation_study.sh 2>&1 | tee logs/scca_directions_{a.dataset}.log\n'
          f'(runs named {a.prefix}_*, apart from the ablation ladder (abl_{a.dataset}_*), with their own reference refit on the same seeds; '
          f'then: python3 scripts/5_9_scca_directions.py summarize {a.reasoning_dir})')

def summarize(a):
    fs = [a.summary] if a.summary else sorted(glob.glob(os.path.join(a.out_dir, 'ablation', '*_summary.csv')))
    T = pd.read_csv(fs[-1]).set_index('row') if fs else None
    Dd = pd.read_csv(os.path.join(a.out_dir, 'directions.csv')).set_index('model')
    S = summarizer(); grid = np.linspace(0, 1, 101)
    rows, curves = [], {}
    for row in ["ref"] + [f'proj_{m}' for m in Dd.index]:
        m = "every marker" if row == "ref" else row.replace('proj_', '')
        data = S.collect(a.learning_dir, f'{a.prefix}_{row}_f_s{{seed}}_C*', None, 0.5)
        if not data: print(f'(no runs of {row} in {a.learning_dir})'); continue
        st = split_mean_roc(data, grid)
        r = {"kind": "every marker" if row == "ref" else Dd.loc[m, "kind"], "model": m, "inputs": "every marker" if row == "ref" else f'{int(Dd.loc[m, "directions"])} directions',
             "auroc": st["auroc"], "auroc_sd": st["auroc_sd"], "repeats": st["repeats"], "runs": st["runs"]}
        if T is not None and row in T.index:
            if row != "ref": r.update({"d_auroc": T.loc[row, "d_auroc"], "p_vs_every_marker": T.loc[row, "p_auroc"]})
            r.update({"pooled_auroc": T.loc[row, "boot_auroc"], "pooled_lo": T.loc[row, "boot_auroc_lo"], "pooled_hi": T.loc[row, "boot_auroc_hi"]})
        rows.append(r); curves[m] = st
    assert rows, f'no runs {a.prefix}_* in {a.learning_dir}'
    d = pd.DataFrame(rows); d.to_csv(os.path.join(a.out_dir, f'scca_directions{a.tag}.csv'), index=False, float_format='%.4g')
    print(d.round(3).to_string(index=False))
    sc, pc, rnd = d[d.kind == "scca"], d[d.kind == "pca"], d[d.kind == "random"]
    if len(sc):
        x = float(sc.auroc.iloc[0]); cmp = {"scca_auroc": x}
        if len(pc): cmp.update({"pca_auroc": float(pc.auroc.iloc[0]), "scca_minus_pca": x - float(pc.auroc.iloc[0])})
        if len(rnd):
            m_, s_ = rnd.auroc.mean(), rnd.auroc.std(ddof=1) if len(rnd) > 1 else np.nan
            cmp.update({"random_draws": len(rnd), "random_mean": m_, "random_sd": s_, "random_min": rnd.auroc.min(), "random_max": rnd.auroc.max(),
                        "rank_of_scca": int(1 + (rnd.auroc > x).sum()), "p_empirical": (1 + (rnd.auroc >= x).sum()) / (1 + len(rnd)),
                        "scca_minus_random_mean": x - m_, "in_random_sd": (x - m_) / s_ if s_ and s_ > 0 else np.nan})
        pd.DataFrame([cmp]).to_csv(os.path.join(a.out_dir, f'scca_directions_comparison{a.tag}.csv'), index=False, float_format='%.4g')
        print(', '.join(f'{k_} {v:.3g}' if isinstance(v, float) else f'{k_} {v}' for k_, v in cmp.items()))

    shown = [m_ for m_ in ["every marker", "scca", "pca", "random"] if m_ in set(d.kind)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw={"width_ratios": [1.1, 1]})
    for kd in shown:
        g = d[d.kind == kd]
        if kd == "random":
            for m_ in g.model: ax.plot(grid, curves[m_]["tpr"], color=COLORS[kd], lw=0.5, alpha=0.6)
            ax.plot(grid, np.mean([curves[m_]["tpr"] for m_ in g.model], 0), color=COLORS[kd], lw=1.6,
                    label=f'Random, {len(g)} draws: {g.auroc.mean():.2f} ± {g.auroc.std(ddof=1) if len(g) > 1 else np.nan:.2f} (SD over draws)')
            continue
        r = g.iloc[0]; c = curves[r.model]
        ax.plot(grid, c["tpr"], color=COLORS[kd], lw=1.6, label=f'{NAMES[kd].replace(chr(10), " ")}{"" if r.inputs == kd else f" ({r.inputs})"}: {r.auroc:.2f} ± {r.auroc_sd:.2f}')
        ax.fill_between(grid, np.clip(c["tpr"] - c["tpr_sd"], 0, 1), np.clip(c["tpr"] + c["tpr_sd"], 0, 1), color=COLORS[kd], alpha=0.12, lw=0)
    ax.plot([0, 1], [0, 1], color=DARK_GREY, lw=0.6, ls='--'); ax.set(xlim=(0, 1), ylim=(0, 1.01)); ax.set_aspect('equal')
    ax.set_xlabel('False positive rate', fontsize=8); ax.set_ylabel('True positive rate', fontsize=8); ax.tick_params(labelsize=7)
    ax.legend(fontsize=5.5, frameon=False, loc='lower right', title='split-mean AUROC ± SD', title_fontsize=6); frame(ax)
    rng = np.random.default_rng(0)
    for j, kd in enumerate(shown):
        g = d[d.kind == kd]; y = g.auroc.mean(); sd = g.auroc_sd.iloc[0] if len(g) == 1 else g.auroc.std(ddof=1)
        ax2.errorbar(j, y, yerr=sd, fmt='o' if kd != "random" else 'D', color=COLORS[kd] if kd != "random" else DARK_GREY, ms=6, capsize=3, lw=1.2, zorder=3)
        if len(g) > 1: ax2.scatter(j + rng.uniform(0.12, 0.28, len(g)), g.auroc, s=12, color=COLORS[kd], zorder=2)
        ax2.text(j, y + sd + 0.012, f'{y:.2f}', ha='center', va='bottom', fontsize=6.5, color=DARK_GREY)
    ax2.set_xticks(range(len(shown))); ax2.set_xticklabels([NAMES[kd] + ('' if d[d.kind == kd].inputs.iloc[0] == kd else f'\n({d[d.kind == kd].inputs.iloc[0]})') for kd in shown], fontsize=6.5)
    ax2.set_ylabel('Split-mean AUROC\n(± SD over repeats; random: over draws)', fontsize=7.5); ax2.set_ylim(min(0.4, float(d.auroc.min()) - 0.03), 1.0); ax2.tick_params(axis='y', labelsize=7)
    refline(ax2, y=0.5, color=DARK_GREY, lw=0.6); frame(ax2)
    fig.suptitle('SORBET refitted on k directions of the markers', fontsize=8.5)
    fig.tight_layout(); savefig(fig, os.path.join(a.reasoning_dir, 'plots', f'scca_directions{a.tag}'))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["prepare", "summarize"])
    p.add_argument("reasoning_dir")
    p.add_argument("--exclude", nargs='*', default=[], help="Components not used (e.g. C5, technical)")
    p.add_argument("--random", type=int, default=10, help="Random draws of k directions (draw i is the same whatever this number)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dataset", default="cosmx", help="DATASET of the printed 1_3 command")
    p.add_argument("--prefix", default=None, help="Run-name prefix (default scca_directions_<dataset>): apart from the ablation ladder's abl_<dataset>_*")
    p.add_argument("--out_dir", default=None, help="Default <reasoning_dir>/scca_directions/")
    p.add_argument("--learning_dir", default=None, help="The runs' learning directory (default <reasoning_dir>/../learning/)")
    p.add_argument("--graphs_dirpath", default=None); p.add_argument("--locations", default=None)
    p.add_argument("--summary", default=None, help="summarize: this 1_3 summary CSV instead of <out_dir>/ablation/*_summary.csv (e.g. a test run)")
    p.add_argument("--tag", default="", help="summarize: appended to the output names (e.g. _test)")
    a = p.parse_args()
    a.out_dir = a.out_dir or os.path.join(a.reasoning_dir, 'scca_directions')
    a.prefix = a.prefix or f'scca_directions_{a.dataset}'
    a.learning_dir = a.learning_dir or os.path.join(os.path.dirname(os.path.normpath(a.reasoning_dir)), 'learning')
    prepare(a) if a.step == "prepare" else summarize(a)
