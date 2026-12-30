"""Overfitting of the patch models and baselines (supplementary): how the fit to the training graphs, the number of
learned parameters and the epoch selection relate to the held-out performance. Reads the runs only (no fitting).

Rows (each found in the dataset's learning directory; missing rows left out):
    patch models   the ladder rows (1_3_ablation_study.sh, abl_<dataset>_<row>_f_s<seed>_C0.1): ref (SORBET), base (no
                   graph columns), pool_softmax and pool_attn (the read-out weights reweighted per patch), sgcproj
                   (learned per-hop projections) and the learned convolutions sage, gcn, gin, gat, gatv2
    generic        with --include generic: the generic baselines (1_2_fit_generic_baselines.py, bl_<name>_<key>[_C0.1]),
                   from their train_<fold>.json (refit runs without it)
Per test split (repeat, split, seed) of a run:
    test           AUROC and log loss of the split's test graphs (split_<i>.json)
    train          in-sample AUROC and log loss of the fitted model on its training graphs (train_<i>.json: the patch
                   models' calibrated probabilities on their first partition draw; the baselines' probabilities)
    gap            train - test AUROC; test - train log loss (the log loss also moves once the training AUROC is 1)
    parameters     the trainable parameters (patch models: the mixture, head and the learned layers, + the read-out
                   reweighting of pool_softmax / pool_attn, readout_parameters; baselines: the
                   logistic coefficients and intercepts, MIL networks; clusterings not counted)
    selection      models fitted with epoch selection (the learned ones): the chosen epoch, the inner folds' best
                   checkpoints and held-out log-loss curves (selection_<i>.json; checkpoints every eval_step epochs,
                   args.json); the fixed models train --epochs (300)
Per row: means over seeds within each (repeat, split), then over the splits of a repeat; mean and SD across repeats.
Seed SD: per (repeat, split), the SD of the test AUROC across seeds, averaged over the splits (how much a refit with
another seed moves the result; needs >= 2 seeds).

Outputs (--out_dir, default outputs/report/):
    overfitting.csv               per dataset and row: parameters, train / test AUROC and log loss (mean, SD across
                                  repeats), the gaps, seed SD, chosen epochs (median, IQR), runs
    table_overfitting.tex         the same, in short (needs booktabs, multirow)
    overfitting.{pdf,svg,png}     columns: the datasets (CosMx, IMC, CODEX); rows:
                                  (a) train (open) and test (filled) AUROC per row, mean +- SD across repeats
                                  (b) log-loss gap against trainable parameters (log scale)
                                  (c) inner-fold held-out log loss against epoch, the models with epoch selection:
                                      the median over all inner folds of all runs, band the IQR, drawn while at least
                                      half the curves continue (early stopping ends them); ticks: the median chosen epoch
                                  (d) seed SD of the test AUROC per row
                                  colours as 1_6 (GeoDataViz red / amber / green): SORBET red; the models that use the
                                  cell graph (sgcproj, the learned convolutions; the generic subgraph mean and cellular
                                  neighborhoods) amber; the rest (SORBET without graph columns, the other generic
                                  baselines) green; marker and line style tell the rows of a colour apart
    overfitting_<dataset>.{pdf,svg,png}   one dataset's column

Usage (from the repository root):
    python3 scripts/1_9_overfitting.py [--datasets cosmx imc codex] [--include generic] [--rows ref base sgcproj sage gcn]
"""
import os, json, glob, importlib.util
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("report_performance", os.path.join(HERE, "1_6_report_performance.py"))
R = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(R) # DATASETS, PLOT_ORDER, EGYPT, frame, fmt, latex_table, GENERIC
S = R.S # 1_3_summarize_ablation.py: find_run, load_splits, discover_seeds

PATCH_ROWS = ["ref", "base", "pool_softmax", "pool_attn", "sgcproj", "sage", "gcn", "gin", "gat", "gatv2"]
NAMES = {"ref": "SORBET", "base": "SORBET (no graph)", "pool_softmax": "Softmax subgraph attention", "pool_attn": "Gated subgraph attention",
         "sgcproj": "SGC + projections", "sage": "SAGE", "gcn": "GCN", "gin": "GIN", "gat": "GAT", "gatv2": "GATv2"}

def readout_parameters(args: dict, n_parameters):
    """The read-out reweighting's fitted parameters (--reweight; stored as buffers, so not in train_<i>.json's
    n_parameters): softmax 1 (tau); gated h (2F + 3) (V and U h x F, bV, bU and w of length h; h = --reweight_hidden).
    F is the head's input width. The trainable layers of the fixed-propagation models (sgc, kern) are the head (F + 1)
    and, unless --fixed_mixture, the per-column mixture of the patch statistics (F x the number of --stats), so
    F = (n_parameters - 1) / (1 + number of --stats), or n_parameters - 1 with --fixed_mixture. A count that does not
    divide stops the script: the model then has trainable layers this does not know
    """
    kind = args.get("reweight", "none") or "none"
    if kind == "none" or not n_parameters: return 0
    if kind == "softmax": return 1
    assert args.get("model", "sgc") in ("sgc", "kern"), f'gated read-out on {args.get("model")}: F unknown'
    per_column = 1 if args.get("fixed_mixture") else 1 + len(args.get("stats") or ["max", "mean", "q90", "q75"])
    F, rest = divmod(int(n_parameters) - 1, per_column)
    assert rest == 0 and F > 0, (f'gated read-out: {n_parameters} trainable parameters are not 1 + {per_column} per head column '
                                 f'(stats {args.get("stats")}, fixed_mixture {args.get("fixed_mixture")}): F unknown')
    return int(args.get("reweight_hidden", 8)) * (2 * F + 3)
# colours as 1_6's method curves (MetBrewer Egypt): SORBET red, the other spatial models gold, the non-spatial ones green;
# within a colour told apart by marker (a, b) and line style (c)
SPATIAL_ROWS = ["sgcproj", "sage", "gcn", "gin", "gat", "gatv2", "subgraph_mean", "cellular_neighborhoods"] # use the cell graph
_MARKERS, _LINES = ['o', 's', '^', 'D', 'v', 'P', 'X', '*', 'h', '<'], ['-', '--', '-.', ':', (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1))]

def row_style(row: str, order: list) -> dict:
    """color, marker, ls of a row: ref red; SPATIAL_ROWS gold; the rest (base: SORBET without graph columns; the
    non-spatial generic baselines) green; marker and line style by the row's position within its colour (order: every
    row shown, so a row keeps its style across datasets)
    """
    if row == "ref": return dict(color=R.EGYPT["red"], marker='o', ls='-')
    group = [r for r in order if r != "ref" and (r in SPATIAL_ROWS) == (row in SPATIAL_ROWS)]
    i = group.index(row) if row in group else 0
    return dict(color=R.EGYPT["gold"] if row in SPATIAL_ROWS else R.EGYPT["green"], marker=_MARKERS[i % len(_MARKERS)], ls=_LINES[i % len(_LINES)])

def runs_of(L: str, pattern: str):
    """(seed, repeat, run directory) of a run pattern ({seed}: every seed found; else seed None)
    """
    return [(s, r, run) for s, r, _, run in S.iter_runs(L, pattern)]

def logloss(y, p):
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

def run_settings(L: str, pattern: str) -> dict:
    """{(seed, repeat): {"settings", "run_dir"}} of a run pattern, as S.check_guarded_settings reads a row"""
    return {(s, r): {"settings": S.read_settings(run), "run_dir": run} for s, r, run in runs_of(L, pattern)}

def split_records(L: str, pattern: str) -> list:
    """Per (seed, repeat, split) with a train file: the test and train metrics, parameters and selection (module docstring)
    """
    out = []
    for s, r, rd, run in S.iter_runs(L, pattern):
        args = json.load(open(os.path.join(run, 'args.json'))) if os.path.exists(os.path.join(run, 'args.json')) else {}
        splits = S.load_splits(run)
        S.check_folds(os.path.join(L, f'repeat_{r}'), run, splits) # a complete set of folds of the repeat's splits (1_3_summarize_ablation.py)
        for i, (_, y, p) in splits.items():
            tf = os.path.join(run, f'train_{i}.json')
            if not len(y): continue  # a recorded fold with zero eligible patients
            if not os.path.exists(tf): raise ValueError(f'{run}: missing train_{i}.json')
            if S.run_state_path(run) and not os.path.isfile(os.path.join(run, f'selection_{i}.json')):
                raise ValueError(f'{run}: missing selection_{i}.json')
            if len(set(y.tolist())) < 2: continue
            t = json.load(open(tf))
            rec = {"seed": s, "repeat": r, "split": i, "test_auroc": float(roc_auc_score(y, p)), "test_logloss": logloss(y, p),
                   "train_auroc": t.get("train_auroc"), "train_logloss": t.get("train_data_loss"),
                   "n_parameters": (t.get("n_parameters") or 0) + readout_parameters(args, t.get("n_parameters")) or t.get("n_parameters"),
                   "epoch": None, "fold_best": [], "curves": [], "eval_step": int(args.get("eval_step", 5))}
            sf = os.path.join(run, f'selection_{i}.json')
            if os.path.exists(sf):
                ch = json.load(open(sf))["chosen"][0]
                if ch.get("fold_oof_loss"): # with epoch selection
                    rec.update(epoch=ch["epoch"], fold_best=ch.get("fold_best") or [], curves=ch["fold_oof_loss"])
            out.append(rec)
    return out

def summarize(recs: list) -> dict:
    """The row's numbers (module docstring)
    """
    nan = lambda v: np.nan if v is None else float(v)
    cell = defaultdict(list) # (repeat, split) -> records of its seeds
    for x in recs: cell[(x["repeat"], x["split"])].append(x)
    keys = ("train_auroc", "test_auroc", "train_logloss", "test_logloss")
    per_split = {k: {c: np.nanmean([nan(x[k]) for x in v]) for c, v in cell.items()} for k in keys}
    out = {"runs": len({(x["seed"], x["repeat"]) for x in recs}), "seeds": len({x["seed"] for x in recs}), "splits": len(cell)}
    reps = sorted({c[0] for c in cell})
    for k in keys + ("gap_auroc", "gap_logloss"):
        if k == "gap_auroc": v = {c: per_split["train_auroc"][c] - per_split["test_auroc"][c] for c in cell}
        elif k == "gap_logloss": v = {c: per_split["test_logloss"][c] - per_split["train_logloss"][c] for c in cell}
        else: v = per_split[k]
        pr = np.array([np.nanmean([v[c] for c in cell if c[0] == r]) for r in reps])
        out[k], out[f'{k}_sd'] = float(np.nanmean(pr)), float(np.nanstd(pr, ddof=1)) if len(pr) > 1 else np.nan
    sds = [np.std([x["test_auroc"] for x in v], ddof=1) for v in cell.values() if len(v) > 1]
    out["seed_sd_auroc"] = float(np.mean(sds)) if sds else np.nan
    npar = [x["n_parameters"] for x in recs if x["n_parameters"]]
    out["n_parameters"] = float(np.median(npar)) if npar else np.nan
    ep = [x["epoch"] for x in recs if x["epoch"] is not None]
    out["selected"] = bool(ep)
    out["epoch_median"], out["epoch_q25"], out["epoch_q75"] = (float(np.median(ep)), *map(float, np.percentile(ep, [25, 75]))) if ep else (np.nan,) * 3
    return out

def curve_band(recs: list):
    """Epochs, median, quartiles of the inner folds' held-out loss curves while at least half continue; None without
    """
    curves = [(np.asarray(c, float), x["eval_step"]) for x in recs for c in x["curves"] if c]
    if not curves: return None
    step = curves[0][1]
    n = max(len(c) for c, _ in curves)
    M = np.full((len(curves), n), np.nan)
    for j, (c, _) in enumerate(curves): M[j, :len(c)] = c
    keep = np.sum(np.isfinite(M), 0) >= len(curves) / 2
    M = M[:, keep]
    return step * (np.arange(M.shape[1]) + 1), np.nanmedian(M, 0), np.nanpercentile(M, 25, 0), np.nanpercentile(M, 75, 0)

if __name__ == '__main__':
    import argparse, csv
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs='+', default=list(R.PLOT_ORDER), choices=list(R.DATASETS))
    p.add_argument("--learning_dir", nargs='*', default=[], help="DATASET=PATH overrides of the learning directories")
    p.add_argument("--rows", nargs='+', default=None, help="Ladder rows (abl_<dataset>_<row>_f_s{seed}_C0.1)")
    p.add_argument("--prefix", default="abl_{dataset}", help="Ladder run prefix")
    p.add_argument("--include", nargs='*', default=[], choices=["generic"], help="Also the generic baselines")
    p.add_argument("--out_dir", default="outputs/report/")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    over = dict(x.split('=', 1) for x in a.learning_dir)

    rows, data = [], {}
    for ds in a.datasets:
        name, L, key = R.DATASETS[ds]; L = over.get(ds, L)
        if not os.path.isdir(L): raise ValueError(f'{name}: no learning directory {L}')
        print(f'== {name}: {L}')
        cands = [(r, NAMES.get(r, r), "patch", f'{a.prefix.format(dataset=ds)}_{r}_f_s{{seed}}_C0.1') for r in (a.rows or PATCH_ROWS)]
        if "generic" in a.include:
            for g in R.GENERIC:
                pat = next((pt for pt in (f'bl_{g}_{key}_C0.1', f'bl_{g}_{key}') if runs_of(L, pt)), None)
                if pat: cands.append((g, R.GENERIC_NAMES.get(g, g.replace('_', ' ')), "generic", pat)) # 1_6's display names
        ref_settings = run_settings(L, f'{a.prefix.format(dataset=ds)}_ref_f_s{{seed}}_C0.1') # the guard's reference (1_3, 1_6, 1_10)
        for row, label, kind, pattern in cands:
            # the model rows must share the reference's standardize / correct (learned convolutions are not invariant
            # to the standardization): stops on a row left from earlier defaults
            if kind == "patch":
                if not ref_settings: raise ValueError(f'{L}: no reference settings for the overfitting comparison')
                settings = run_settings(L, pattern)
                if a.rows is not None and not settings: raise ValueError(f'{L}: no runs for requested row {row}')
                S.check_guarded_settings(row, settings, ref_settings)
            recs = split_records(L, pattern)
            if not recs:
                if runs_of(L, pattern): print(f'  {label}: runs without train_<i>.json (fitted before they were written); left out')
                continue
            res = summarize(recs)
            rows.append({"dataset_key": ds, "dataset": name, "row": row, "method": label, "kind": kind, "run": pattern, **res})
            data[(ds, row)] = recs
            print(f'  {label:20s} params {R.fmt(res["n_parameters"], 0)}; AUROC train {R.fmt(res["train_auroc"])} test {R.fmt(res["test_auroc"])} '
                  f'(gap {R.fmt(res["gap_auroc"], sign=True)}); log loss train {R.fmt(res["train_logloss"])} test {R.fmt(res["test_logloss"])} '
                  f'(gap {R.fmt(res["gap_logloss"], sign=True)}); seed s.d. {R.fmt(res["seed_sd_auroc"])}'
                  + (f'; epochs {R.fmt(res["epoch_median"], 0)} [{R.fmt(res["epoch_q25"], 0)}, {R.fmt(res["epoch_q75"], 0)}]' if res["selected"] else '')
                  + f' ({res["runs"]} runs)')
    if not rows: raise SystemExit('no rows found')

    keys = ["dataset", "method", "row", "kind", "run", "runs", "seeds", "splits", "n_parameters", "train_auroc", "train_auroc_sd", "test_auroc",
            "test_auroc_sd", "gap_auroc", "gap_auroc_sd", "train_logloss", "train_logloss_sd", "test_logloss", "test_logloss_sd", "gap_logloss",
            "gap_logloss_sd", "seed_sd_auroc", "selected", "epoch_median", "epoch_q25", "epoch_q75"]
    with open(os.path.join(a.out_dir, 'overfitting.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    cols = [("Parameters", lambda r: R.fmt(r["n_parameters"], 0), None),
            ("AUROC train / test", lambda r: f'{R.fmt(r["train_auroc"])} / {R.fmt(r["test_auroc"])}', None),
            ("Log loss train / test", lambda r: f'{R.fmt(r["train_logloss"])} / {R.fmt(r["test_logloss"])}', None),
            ("Seed s.d.", lambda r: R.fmt(r["seed_sd_auroc"]), None),
            ("Epochs", lambda r: f'{R.fmt(r["epoch_median"], 0)} [{R.fmt(r["epoch_q25"], 0)}, {R.fmt(r["epoch_q75"], 0)}]' if r["selected"] else '300 (fixed)'
                if r["kind"] == "patch" else '--', None)]
    notes = ('Train: in-sample, the fitted model on its training graphs; test: the held-out split; both averaged over seeds, splits and '
             'repeats. Parameters: trainable parameters (median over fits; patch models: statistic mixture, head and learned layers; '
             'baselines: logistic coefficients and intercepts, MIL networks). Seed s.d.: s.d. of the test AUROC across seeds within a '
             'split, averaged over splits. Epochs: the epochs chosen on the inner folds, median [IQR] (fixed: no selection).')
    with open(os.path.join(a.out_dir, 'table_overfitting.tex'), 'w') as f:
        f.write(R.latex_table(rows, a.datasets, cols, 'Fit to the training graphs, model size and held-out performance.', 'tab:overfitting', notes))

    shown = [ds for ds in R.PLOT_ORDER if ds in a.datasets and any(r["dataset_key"] == ds for r in rows)]
    order = list(dict.fromkeys(r["row"] for r in rows))
    st = lambda r: row_style(r["row"], order)
    color = lambda r: st(r)["color"]
    def draw(axes, ds):
        rs = [r for r in rows if r["dataset_key"] == ds]
        ax = axes[0] # (a) train vs test AUROC
        for i, r in enumerate(rs):
            ax.plot([r["test_auroc"], r["train_auroc"]], [i, i], color='0.6', lw=1, zorder=1)
            ax.errorbar(r["test_auroc"], i, xerr=r["test_auroc_sd"], fmt=st(r)["marker"], color=color(r), ms=6, capsize=2, zorder=3)
            ax.errorbar(r["train_auroc"], i, xerr=r["train_auroc_sd"], fmt=st(r)["marker"], mfc='white', mec=color(r), ecolor=color(r), ms=6, capsize=2, zorder=3)
        ax.set_yticks(range(len(rs))); ax.set_yticklabels([r["method"] for r in rs], fontsize=7); ax.invert_yaxis()
        ax.axvline(0.5, color='k', ls='--', lw=0.8); ax.set(xlabel='AUROC (open: train, filled: test)', title=R.DATASETS[ds][0])
        ax = axes[1] # (b) log-loss gap vs parameters
        for r in rs:
            if not np.isfinite(r["n_parameters"]): continue
            ax.errorbar(r["n_parameters"], r["gap_logloss"], yerr=r["gap_logloss_sd"], fmt=st(r)["marker"], color=color(r), ms=6, capsize=2)
            ax.annotate(r["method"], (r["n_parameters"], r["gap_logloss"]), fontsize=6, xytext=(4, 3), textcoords='offset points')
        ax.set_xscale('log'); ax.axhline(0, color='k', ls='--', lw=0.8)
        ax.set(xlabel='trainable parameters', ylabel='log loss, test - train')
        ax = axes[2] # (c) inner-fold held-out loss curves
        any_curve = False
        for r in rs:
            band = curve_band(data[(ds, r["row"])])
            if band is None: continue
            e, med, lo, hi = band; any_curve = True
            ax.plot(e, med, color=color(r), ls=st(r)["ls"], lw=1.4, label=f'{r["method"]} (epoch {R.fmt(r["epoch_median"], 0)})')
            ax.fill_between(e, lo, hi, color=color(r), alpha=0.15, lw=0)
            if np.isfinite(r["epoch_median"]): ax.axvline(r["epoch_median"], color=color(r), lw=0.8, ls=':')
        ax.set(xlabel='epoch', ylabel='held-out log loss (inner folds)')
        if any_curve: ax.legend(fontsize=6, frameon=True, framealpha=0.85, edgecolor='0.8')
        else: ax.text(0.5, 0.5, 'no runs with epoch selection', ha='center', va='center', transform=ax.transAxes, fontsize=7)
        ax = axes[3] # (d) seed SD
        ax.barh(range(len(rs)), [r["seed_sd_auroc"] for r in rs], color=[color(r) for r in rs])
        for i, r in enumerate(rs):
            if not np.isfinite(r["seed_sd_auroc"]): ax.text(0.002, i, 'one seed', va='center', fontsize=6, color='0.4')
        ax.set_yticks(range(len(rs))); ax.set_yticklabels([r["method"] for r in rs], fontsize=7); ax.invert_yaxis()
        ax.set(xlabel='s.d. of test AUROC across seeds (per split)')
        for x in axes: R.frame(x)
    def save(fig, name):
        for ext in ('pdf', 'svg', 'png'): fig.savefig(os.path.join(a.out_dir, f'{name}.{ext}'), bbox_inches='tight', dpi=300)
        plt.close(fig)
    fig, axes = plt.subplots(4, len(shown), figsize=(4.6 * len(shown), 15), squeeze=False)
    for j, ds in enumerate(shown): draw(axes[:, j], ds)
    for i, lab in enumerate('abcd'): axes[i, 0].text(-0.38, 1.02, f'{lab}', transform=axes[i, 0].transAxes, fontsize=10, fontweight='bold')
    fig.tight_layout(); save(fig, 'overfitting')
    for ds in shown:
        fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
        draw(axes, ds); fig.tight_layout(); save(fig, f'overfitting_{ds}')
    print(f'-> {a.out_dir}: overfitting.csv, table_overfitting.tex, overfitting.{{pdf,svg,png}}, overfitting_<dataset>.{{pdf,svg,png}}')
