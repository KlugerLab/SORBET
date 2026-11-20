"""Summary of an ablation / sensitivity study or any set of runs in the perf format
(<learning_dirpath>/repeat_*/perf/<run>/split_<fold>.json): per row, metrics and paired differences to a reference.

Rows are given as "label|tier|pattern": pattern is a run (perf directory) name with {seed} for the seed (e.g.
abl_imc_ref_f_s{seed}_C0.1) and may contain glob characters (e.g. abl_imc_C1_f_s{seed}_C*); a pattern without {seed} is
one run (e.g. a SORBET/baselines or external/ run), compared with the reference averaged over its seeds.

Metrics (of the model's probabilities, the _f runs):
    AUROC         mean over the test splits of each repeat (as all earlier comparisons), then over seeds and repeats
    split-mean AUPR  (aupr) the average precision of each test split, averaged as the AUROC
    pooled metrics  per repeat, on the out-of-fold predictions of all graphs (every graph is tested once per repeat;
                  splits of a few graphs are too small for threshold metrics): pooled AUROC, pooled AUPR (aupr_pooled),
                  Brier score, log loss, and at --threshold (default 0.5; the calibrated probabilities) F1, sensitivity
                  (recall), specificity, PPV (precision), NPV, accuracy and balanced accuracy (undefined values, e.g. PPV
                  with no predicted positives, are left out of the means); macro F1 (the mean of the F1 of either class
                  as the positive one) and micro F1 (= accuracy for one label per graph)
    operating point  (yj_*) the threshold maximizing Youden's J (sensitivity + specificity - 1) chosen for each test
                  split and applied to it; then pooled per repeat as above: sensitivity, specificity, PPV, NPV,
                  balanced accuracy, F1, macro F1, and the mean threshold. The threshold is chosen (yj_source)
                    inner        on the split's training graphs: their inner out-of-fold predictions (oof_<split>.json,
                                 written by 1_1_fit_sgc_model.py with --calibration crossfit: each training graph
                                 predicted by the inner model that did not train on it, through the split's
                                 calibration). No test graph of the split, label or prediction, enters its threshold
                    other_folds  without those files (the baselines, earlier runs): on the test predictions of the
                                 repeat's other splits (a test graph's prediction does not set its threshold; its
                                 label enters through the other splits' models, which trained on it)
    f-a           split-mean AUROC of the model minus the model with its graph-derived columns ablated (the _a runs;
                  what the graph adds within the model)
    calibration   also pooled per repeat: calibration slope (logistic regression of the label on logit(p); 1 is ideal,
                  < 1: too extreme predictions; undefined when the predictions separate the classes) and intercept
                  (calibration-in-the-large: the intercept with logit(p) as offset; 0 is ideal, > 0: underpredicts),
                  and ECE5 (expected calibration error over 5 equal-width bins; noisy at these sample sizes)
Paired differences (row - reference): per repeat, the mean over the seeds both have (a single run: minus the reference's
seed mean; rows on other seeds than the reference, e.g. ref_seeds, likewise); the difference is the mean over repeats, SE its standard error over repeats. w/t/l: splits (seed-averaged)
where the row's AUROC is higher / equal / lower.

Row means and differences use the repeats the row and the reference both have; --seeds restricts the seeds (default:
all seeds found for each row's pattern). Pairing: within each repeat, the seeds both have (a failed job drops that seed
from both sides there); a row and a reference on different graphs (e.g. a biomarker defined for some patients) are both
recomputed on the graphs they share, per repeat. What a pairing left out is listed under the first table (and in the
CSV: unpaired_runs, pairing_note). Graph ids: the patch models' "<id>.pt" and the baselines' "<id>" are the same graph.
Settings: the patch-model runs record their options (args.json); listed under the table: runs without them (fitted
before they were recorded: check they are current, e.g. after a preset change), a row whose runs differ from each other
(a partial refit), and the options in which a row differs from the reference (expected for ablation rows).

Uncertainty (the second table):
    SEc, p        the corrected resampled t-test of dAUROC (Nadeau & Bengio 2003; Bouckaert & Frank 2004): the J paired
                  per-split differences (seed-averaged, as w/t/l) overlap in their training graphs, so their variance
                  is scaled by (1/J + n_test/n_train) instead of 1/J; p two-sided, t with J - 1 df. Defined with one
                  repeat too (J = the splits). Learning-curve rows (train_fraction < 1 in their recorded settings) use
                  n_test / (fraction x n_train)
    bootstrap     graphs resampled with replacement (--n_boot, default 2000; the same draws for the row and the
                  reference): per draw the pooled AUROC of every run (seed, repeat), averaged; percentile 95% CIs of
                  the row's pooled AUROC and of its difference to the reference, and likewise of the pooled average
                  precision (boot_ap*, boot_d_ap*; CSV only). The graphs are the resampled unit: each drawn graph
                  carries its predictions of every seed and repeat, and the fitted models are fixed (the intervals
                  condition on the existing fits). The CI reflects the number of
                  patients, the main source of uncertainty; graphs missing from any run of the row or reference are
                  left out; each run is scored against the labels it recorded (null_labels rows: their permuted ones)

Output: the tables (stdout) and every metric with its difference and SE, the corrected SE and p, and the bootstrap
CIs (--csv).

Usage: python3 scripts/1_3_summarize_ablation.py <learning_dirpath> --reference "ref|core|abl_imc_ref_f_s{seed}_C0.1" \\
           --rows "base|core|abl_imc_base_f_s{seed}_C0.1" ... [--seeds 0 1 2] [--csv out.csv] [--threshold 0.5]
"""
import os, glob, json, fnmatch, csv
from collections import defaultdict
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score

POOLED = ["auroc_pooled", "aupr", "aupr_pooled", "brier", "logloss", "f1", "sensitivity", "specificity", "ppv", "npv", "accuracy", "balanced_accuracy",
          "f1_macro", "f1_micro", "cal_slope", "cal_intercept", "ece5"]
YOUDEN = ["yj_threshold", "yj_sensitivity", "yj_specificity", "yj_ppv", "yj_npv", "yj_balanced_accuracy", "yj_f1", "yj_f1_macro"]
LOWER_IS_BETTER = {"brier", "logloss"}

def find_run(perf_dir: str, pattern: str):
    """The perf directory of a run name pattern (glob), or None
    """
    if not os.path.isdir(perf_dir): return None
    hits = sorted(d for d in os.listdir(perf_dir) if fnmatch.fnmatch(d, pattern))
    assert len(hits) <= 1, f'{pattern}: several runs match ({hits[:3]})'
    return os.path.join(perf_dir, hits[0]) if hits else None

def graph_id(gi) -> str:
    """The graph id of a perf file entry: the patch models write the graph file name (<id>.pt), the baselines the id
    """
    gi = str(gi)
    return gi[:-3] if gi.endswith('.pt') else gi

def load_splits(run_dir: str):
    """split index -> (graph ids, labels, probabilities)
    """
    out = dict()
    for fp in glob.glob(os.path.join(run_dir, 'split_*.json')):
        ids, y, p, _ = json.load(open(fp))[0]
        out[int(os.path.basename(fp)[len('split_'):-len('.json')])] = ([graph_id(g) for g in ids], np.asarray(y, int), np.asarray(p, float))
    return out

def load_inner(run_dir: str, splits: dict):
    """split index -> (labels, probabilities) of the split's training graphs' inner out-of-fold predictions
    (oof_<split>.json); None unless every split of splits has one
    """
    out = dict()
    for k in splits:
        fp = os.path.join(run_dir, f'oof_{k}.json')
        if not os.path.isfile(fp): return None
        _, y, p = json.load(open(fp))
        out[k] = (np.asarray(y, int), np.asarray(p, float))
    return out or None

_GRAPH_EXTENSIONS = ('.pt', '.h5py', '.hdf5', '.h5')
def _stem(gi) -> str:
    gi = str(gi)
    for ext in _GRAPH_EXTENSIONS:
        if gi.endswith(ext): return gi[:-len(ext)]
    return gi

def check_folds(repeat_dir: str, run_dir: str, splits: dict):
    """Stops if a run's fold holds a graph that is not in that fold's test set of the repeat's data_split.json (a run
    left over from other splits would otherwise be paired fold by fold with current ones). A run may hold fewer graphs
    than the fold (a biomarker defined for some patients, excluded graphs). Skipped without a split file, or with
    SORBET_SKIP_FOLD_CHECK=1 in the environment
    """
    fp = os.path.join(repeat_dir, 'data_split.json')
    if os.environ.get('SORBET_SKIP_FOLD_CHECK') or not os.path.isfile(fp): return
    record = json.load(open(fp))
    for i, (ids, _, _) in splits.items():
        assert 0 <= i < len(record), f'{run_dir}: split_{i}.json, but {fp} has {len(record)} folds'
        test = {_stem(g) for g in record[i][-1]}
        other = sorted({_stem(g) for g in ids} - test)
        assert not other, (f'{run_dir}: split_{i}.json holds {len(other)} graphs outside fold {i} of {fp} (e.g. {other[:3]}): the run '
                           f'was fitted on other splits; refit it (SORBET_SKIP_FOLD_CHECK=1 skips this check)')

def safe_div(a, b):
    return a / b if b > 0 else np.nan

def logistic_newton(X: np.ndarray, y: np.ndarray, offset: np.ndarray, iters: int = 100, max_coef: float = 10.0) -> np.ndarray:
    """Unpenalized logistic regression coefficients (Newton), or nans without convergence or with a coefficient beyond
    max_coef (a calibration intercept or slope of > 10 logits: the run's probabilities are saturated at 0 / 1, e.g. some
    published methods, and the fit diverges instead of measuring calibration)
    """
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-np.clip(X @ beta + offset, -35, 35)))
        H = X.T @ (X * (mu * (1 - mu))[:, None])
        step = np.linalg.lstsq(H, X.T @ (y - mu), rcond=None)[0]
        beta += step
        if not np.all(np.isfinite(beta)) or np.max(np.abs(beta)) > max_coef: break
        if np.max(np.abs(step)) < 1e-8: return beta
    return np.full(X.shape[1], np.nan)

def calibration(y: np.ndarray, p: np.ndarray) -> dict:
    """Calibration slope, intercept (in the large) and ECE5 (module docstring)
    """
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    out = {"cal_slope": np.nan, "cal_intercept": np.nan}
    if len(set(y.tolist())) > 1:
        out["cal_intercept"] = float(logistic_newton(np.ones((len(y), 1)), y, lp)[0])
        if lp[y == 1].min() < lp[y == 0].max(): # the classes overlap: the slope's MLE exists
            out["cal_slope"] = float(logistic_newton(np.column_stack([np.ones(len(y)), lp]), y, np.zeros(len(y)))[1])
    bins = np.minimum((p * 5).astype(int), 4)
    out["ece5"] = float(sum(np.sum(bins == b) / len(y) * abs(p[bins == b].mean() - y[bins == b].mean()) for b in range(5) if np.any(bins == b)))
    return out

def threshold_metrics(y: np.ndarray, yhat: np.ndarray) -> dict:
    """Sensitivity, specificity, PPV, NPV, accuracy, balanced accuracy, F1, macro and micro F1 of 0 / 1 predictions
    """
    tp, fp = int(np.sum(yhat & (y == 1))), int(np.sum(yhat & (y == 0)))
    fn, tn = int(np.sum(~yhat & (y == 1))), int(np.sum(~yhat & (y == 0)))
    sens, spec = safe_div(tp, tp + fn), safe_div(tn, tn + fp)
    ppv, npv = safe_div(tp, tp + fp), safe_div(tn, tn + fn)
    f1, f1_0 = safe_div(2 * tp, 2 * tp + fp + fn), safe_div(2 * tn, 2 * tn + fn + fp)
    return {"f1": f1, "sensitivity": sens, "specificity": spec, "ppv": ppv, "npv": npv, "accuracy": (tp + tn) / len(y),
            "balanced_accuracy": np.nanmean([sens, spec]) if not (np.isnan(sens) and np.isnan(spec)) else np.nan,
            "f1_macro": np.nanmean([f1, f1_0]) if not (np.isnan(f1) and np.isnan(f1_0)) else np.nan, "f1_micro": (tp + tn) / len(y)}

def pooled_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    """The pooled metrics of the module docstring
    """
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    both = len(set(y.tolist())) > 1
    return {"auroc_pooled": roc_auc_score(y, p) if both else np.nan, "aupr_pooled": average_precision_score(y, p) if both else np.nan,
            "brier": float(np.mean((p - y) ** 2)), "logloss": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
            **threshold_metrics(y, p >= threshold), **calibration(y, p)}

def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """The threshold (predicted positive: p >= t) maximizing sensitivity + specificity - 1, midway between the
    chosen prediction and the next lower one (of tied optima the middle one; of two, the lower threshold); nan with one class
    """
    if len(set(y.tolist())) < 2: return np.nan
    u = np.unique(p)[::-1] # candidate thresholds, high to low
    j = np.array([np.mean(p[y == 1] >= t) + np.mean(p[y == 0] < t) - 1 for t in u])
    best = np.flatnonzero(j >= j.max() - 1e-12)
    k = best[len(best) // 2]
    return float((u[k] + u[k + 1]) / 2) if k + 1 < len(u) else float(u[k] / 2)

def youden_metrics(splits: dict, inner=None) -> dict:
    """The operating-point metrics of the module docstring (yj_*) of one run's splits {split: (ids, y, p)}; inner:
    {split: (labels, probabilities)} of the training graphs' inner out-of-fold predictions (load_inner), or None
    """
    ys, hats, ts = [], [], []
    for k, (_, y, p) in splits.items():
        if inner is not None: t = youden_threshold(*inner[k])
        else:
            rest = [v for kk, v in splits.items() if kk != k]
            if not rest: continue
            t = youden_threshold(np.concatenate([v[1] for v in rest]), np.concatenate([v[2] for v in rest]))
        if np.isnan(t): continue
        ys.append(y); hats.append(p >= t); ts.append(t)
    if not ys: return {k: np.nan for k in YOUDEN}
    m = threshold_metrics(np.concatenate(ys), np.concatenate(hats))
    return {"yj_threshold": float(np.mean(ts)), **{f'yj_{k}': m[k] for k in ("sensitivity", "specificity", "ppv", "npv", "balanced_accuracy", "f1", "f1_macro")}}

def discover_seeds(learning_dirpath: str, pattern: str) -> list:
    """The seeds of the runs matching a pattern with {seed} (in any repeat)
    """
    import re
    rx = re.compile('^' + re.escape(pattern).replace(re.escape('{seed}'), r'(\d+)').replace(r'\*', '.*').replace(r'\?', '.') + '$')
    found = set()
    for perf in glob.glob(os.path.join(learning_dirpath, 'repeat_*', 'perf')):
        for d in os.listdir(perf):
            m = rx.match(d)
            if m: found.add(int(m.group(1)))
    return sorted(found)

def collect(learning_dirpath: str, pattern: str, seeds: list, threshold: float):
    """Per (seed, repeat): split AUROCs {split: auroc}, pooled metrics, the ablated split-mean AUROC (or nan), the
    out-of-fold predictions {graph: (label, probability)} and the mean n_test / n_train of the splits. seed None for
    patterns without {seed}
    """
    out = dict()
    for rd in sorted(glob.glob(os.path.join(learning_dirpath, 'repeat_*')), key=lambda d: int(d.rsplit('_', 1)[-1])):
        r = int(rd.rsplit('_', 1)[-1])
        perf = os.path.join(rd, 'perf')
        for s in ((seeds if seeds is not None else discover_seeds(learning_dirpath, pattern)) if '{seed}' in pattern else [None]):
            run = find_run(perf, pattern.format(seed=s) if s is not None else pattern)
            if run is None: continue
            splits = load_splits(run)
            if not splits: continue
            check_folds(rd, run, splits)
            asp = None
            base = os.path.basename(run)
            if '_f_' in base:
                arun = os.path.join(perf, base.replace('_f_', '_a_', 1))
                if os.path.isdir(arun): asp = load_splits(arun)
            out[(s, r)] = entry(splits, asp, threshold, load_inner(run, splits))
            out[(s, r)]["settings"] = read_settings(run)
    return out

IGNORED_SETTINGS = {"seed", "null_seed", "repeats", "split_idx", "output_dirname", "run_seed", "run_C", "C", "device", "threads",
                    "cache_store", "partition_cache", "save_models", "models_dir", "slow", "learning_dirpath", "backfilled_from"}

# options whose default changed: runs recorded before the option existed used these values
LEGACY_SETTINGS = {"rewire_swaps": 1}
_DEFAULTS = None

def option_defaults() -> dict:
    """1_1_fit_sgc_model.py's option defaults (its build_parser, without importing the script's modules), with
    LEGACY_SETTINGS: the values of options a run recorded before they existed
    """
    global _DEFAULTS
    if _DEFAULTS is None:
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "1_1_fit_sgc_model.py")).read()
        ns = {"__doc__": ""}
        exec(src[src.index("def build_parser():"):src.index("if __name__ == '__main__':")], ns)
        d = vars(ns["build_parser"]().parse_args(['L', 'G', 'K', 'N', '--locations', 'X']))
        _DEFAULTS = {k: json.dumps(v, sort_keys=True) for k, v in {**d, **LEGACY_SETTINGS}.items() if k not in IGNORED_SETTINGS}
    return _DEFAULTS

def read_settings(run_dir: str):
    """The run's recorded settings (args.json, written by 1_1_fit_sgc_model.py), without the per-run ones
    (IGNORED_SETTINGS); options it predates (added to 1_1 later) at the values it used (option_defaults); None for runs
    without (fitted before settings were recorded, or baselines)
    """
    fp = os.path.join(run_dir, 'args.json')
    if not os.path.exists(fp): return None
    with open(fp) as f: s = json.load(f)
    rec = {k: json.dumps(v, sort_keys=True) for k, v in s.items() if k not in IGNORED_SETTINGS}
    if "learning_dirpath" not in s: return rec # not a 1_1 run
    out = {**{k: v for k, v in option_defaults().items() if k not in rec}, **rec}
    if s.get("null") != "rewire": out.pop("rewire_swaps", None) # it only means something for the rewiring null
    return out

def settings_note(row: dict, ref: dict, is_ref: bool) -> str:
    """What the recorded settings say about a row: runs without settings, runs of the row that differ from each other
    (e.g. a partial refit), and the settings in which the row differs from the reference ('' if nothing)
    """
    rs = [v.get("settings") for v in row.values()]
    fs = [v.get("settings") for v in ref.values()]
    if all(s is None for s in rs): return '' if all(s is None for s in fs) else 'no recorded settings (fitted before args.json; check it is current)'
    notes = []
    if any(s is None for s in rs): notes.append(f'{sum(s is None for s in rs)} of {len(rs)} runs without recorded settings (stale?)')
    known = [s for s in rs if s is not None]
    mixed = sorted(k for k in set().union(*known) if len({s.get(k) for s in known}) > 1)
    if mixed: notes.append('runs differ in ' + ', '.join(mixed) + ' (partial refit?)')
    fk = [s for s in fs if s is not None]
    if not is_ref and fk:
        a, b = known[0], fk[0]
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        if diff: notes.append('differs from the reference in ' + ', '.join(f'{k}={a.get(k, "-")} (ref {b.get(k, "-")})' for k in diff[:4])
                              + (' ...' if len(diff) > 4 else ''))
    return '; '.join(notes)

def entry(splits: dict, asplits, threshold: float, inner=None) -> dict:
    """One run's metrics (see collect) from its splits (and its ablated run's, or None; inner: load_inner's, for the
    Youden thresholds); keeps the splits ("raw", "raw_a", "raw_inner") so that restrict can recompute them on fewer
    graphs
    """
    if inner is not None and not all(k in inner for k in splits): inner = None
    aucs = {k: roc_auc_score(y, p) for k, (_, y, p) in splits.items() if len(set(y.tolist())) > 1}
    aps = [average_precision_score(y, p) for _, y, p in splits.values() if len(set(y.tolist())) > 1] # split-mean AUPR
    y = np.concatenate([v[1] for v in splits.values()]); p = np.concatenate([v[2] for v in splits.values()])
    abl = np.nan
    if asplits:
        aa = [roc_auc_score(y_, p_) for _, y_, p_ in asplits.values() if len(set(y_.tolist())) > 1]
        abl = float(np.mean(aa)) if aa else np.nan
    n_test = [len(v[0]) for v in splits.values()]
    return {"splits": aucs, "auroc": float(np.mean(list(aucs.values()))) if aucs else np.nan,
            "ablated": abl, **pooled_metrics(y, p, threshold), "aupr": float(np.mean(aps)) if aps else np.nan, **youden_metrics(splits, inner),
            "yj_source": "inner" if inner is not None else "other_folds", "raw_inner": inner,
            "oof": {gi: (yi, pi) for v in splits.values() for gi, yi, pi in zip(v[0], v[1], v[2])},
            "test_train_ratio": float(np.mean([n / (sum(n_test) - n) for n in n_test])) if len(n_test) > 1 else np.nan,
            "raw": splits, "raw_a": asplits}

def graphs_by_repeat(data: dict) -> dict:
    """repeat -> the graphs every run of that repeat has
    """
    out = dict()
    for (s, r), v in data.items():
        out[r] = set(v["oof"]) if r not in out else out[r] & set(v["oof"])
    return out

def restrict(data: dict, keep: dict, threshold: float) -> dict:
    """The runs recomputed on the graphs keep[repeat] (every metric: split AUROCs, pooled, ablated)
    """
    sub = lambda sp: {k: tuple(np.asarray(a)[m] if i else [g for g, mi in zip(a, m) if mi] for i, a in enumerate(v))
                      for k, v in sp.items() for m in [np.array([g in keep[r] for g in v[0]])] if m.any()}
    out = dict()
    for (s, r), v in data.items():
        if r not in keep: continue
        sp = sub(v["raw"])
        # the thresholds of the kept splits stay those of their training graphs (raw_inner is not restricted)
        if sp: out[(s, r)] = {**entry(sp, sub(v["raw_a"]) if v["raw_a"] else None, threshold, v.get("raw_inner")), "settings": v.get("settings")}
    return out

def pair(row: dict, ref: dict, threshold: float):
    """The row and the reference on the graphs both have (per repeat; recomputed when either has graphs the other
    lacks, e.g. a biomarker defined for some patients) and a note of what the pairing left out ('' if nothing)
    """
    gr, gf = graphs_by_repeat(row), graphs_by_repeat(ref)
    keep = {r: gr[r] & gf[r] for r in gr if r in gf}
    if not keep: return {}, {}, 'no repeat shared with the reference'
    if set(gr) == set(gf) and all(keep[r] == gr[r] == gf[r] for r in keep): return row, ref, ''
    n = sum(len(k) for k in keep.values())
    n_row, n_ref = sum(len(v) for v in gr.values()), sum(len(v) for v in gf.values())
    notes = [f'on the {n} graph-repeats both have (row {n_row}, reference {n_ref})']
    if set(gr) != set(gf): notes.append(f'repeats {sorted(keep)} of row {sorted(gr)} / reference {sorted(gf)}')
    return restrict(row, keep, threshold), restrict(ref, keep, threshold), '; '.join(notes)


def yj_source(data: dict) -> str:
    """How the Youden thresholds of a row's runs were chosen (module docstring): inner, other_folds, or mixed
    """
    src = {v.get("yj_source", "other_folds") for v in data.values()}
    return src.pop() if len(src) == 1 else "mixed"

def per_repeat(data: dict, key: str, seeds=None) -> dict:
    """repeat -> the mean over seeds of a metric (seeds: None, all; or repeat -> the seeds to use)
    """
    acc = defaultdict(list)
    for (s, r), v in data.items():
        if seeds is None or s is None or s in seeds.get(r, ()):
            if not np.isnan(v[key]): acc[r].append(v[key])
    return {r: float(np.mean(x)) for r, x in acc.items() if x}

def summarize(row: dict, ref: dict, metrics: list) -> dict:
    """Means of the row's metrics and their paired differences to the reference (see module docstring)
    """
    row_seeds = {s for s, _ in row}
    single = row_seeds == {None} or not (row_seeds & {s for s, _ in ref}) # one run, or other seeds than the reference
    common = None                                                          # (e.g. the noise floor): each side's seed mean
    res = {"seeds": 'single run' if row_seeds == {None} else len(row_seeds), "repeats": len({r for _, r in row}), "unpaired_runs": 0}
    if not single: # paired per repeat on the seeds both have there (a failed job drops that seed from both sides)
        common = {r: {s for s, rr in row if rr == r} & {s for s, rr in ref if rr == r} for r in {r for _, r in row}}
        both = row_seeds & {s for s, _ in ref} # seeds of both sides (the reference's extra headline seeds are not missing partners)
        res["unpaired_runs"] = sum(1 for d in (row, ref) for s, r in d if s in both and s not in common.get(r, ()))
    shared = {r for _, r in row} & {r for _, r in ref} # means and differences over the repeats both have
    for m in metrics:
        rv = {r: v for r, v in per_repeat(row, m).items() if r in shared}
        res[m] = float(np.mean(list(rv.values()))) if rv else np.nan
        a, b = per_repeat(row, m, common), per_repeat(ref, m, common)
        d = [a[r] - b[r] for r in sorted(set(a) & set(b))]
        res[f'd_{m}'] = float(np.mean(d)) if d else np.nan
        res[f'se_{m}'] = float(np.std(d, ddof=1) / np.sqrt(len(d))) if len(d) > 1 else np.nan
    fa = per_repeat({k: {"x": v["auroc"] - v["ablated"]} for k, v in row.items()}, "x")
    res["f_minus_a"] = float(np.mean(list(fa.values()))) if fa else np.nan
    # w/t/l over (repeat, split), seed-averaged; the same differences give the corrected resampled t-test
    w = t = l = 0; diffs = []
    for r in sorted({r for _, r in row} & {r for _, r in ref}):
        rs = [v["splits"] for (s, rr), v in row.items() if rr == r and (single or s in common.get(r, ()))]
        fs = [v["splits"] for (s, rr), v in ref.items() if rr == r and (single or s in common.get(r, ()))]
        for k in set.intersection(*[set(x) for x in rs + fs]) if rs and fs else []:
            dk = np.mean([x[k] for x in rs]) - np.mean([x[k] for x in fs])
            diffs.append(dk)
            if abs(dk) < 1e-9: t += 1
            elif dk > 0: w += 1
            else: l += 1
    res["wtl"] = f'{w}/{t}/{l}'
    rho = np.nanmean([v["test_train_ratio"] for v in ref.values()])
    frac = [json.loads(v["settings"].get("train_fraction", "1")) for v in row.values() if v.get("settings")]
    if frac and min(frac) < 1: rho = rho / float(np.mean(frac)) # frac rows: n_test / (fraction x n_train)
    res["n_split_diffs"] = len(diffs)
    res["d_auroc_split"] = float(np.mean(diffs)) if diffs else np.nan # the mean the corrected t tests (= d_auroc when every repeat has every split)
    res["sec_auroc"] = res["p_auroc"] = np.nan
    if len(diffs) > 1 and np.isfinite(rho):
        res["sec_auroc"] = float(np.sqrt((1 / len(diffs) + rho) * np.var(diffs, ddof=1)))
        tstat = np.mean(diffs) / res["sec_auroc"] if res["sec_auroc"] > 0 else np.nan
        res["p_auroc"] = float(2 * stats.t.sf(abs(tstat), len(diffs) - 1)) if np.isfinite(tstat) else np.nan
    return res

def run_matrix(data: dict, repeats: set, graphs: list) -> np.ndarray:
    """runs x graphs out-of-fold probabilities (the runs of the given repeats)
    """
    return np.array([[v["oof"][gi][1] for gi in graphs] for (s, r), v in sorted(data.items(), key=lambda kv: (kv[0][1], str(kv[0][0]))) if r in repeats])

def boot_aurocs(P: np.ndarray, Ys: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Per bootstrap draw (rows of idx), the mean over runs (rows of P; their labels: rows of Ys) of the AUROC on the
    drawn graphs (Mann-Whitney with average ranks); nan for draws with one class
    """
    out = np.zeros(len(idx))
    for p, y in zip(P, Ys):
        Y = y[idx]; n1 = Y.sum(axis=1); n0 = Y.shape[1] - n1
        ranks = stats.rankdata(p[idx], axis=1)
        out += ((ranks * Y).sum(axis=1) - n1 * (n1 + 1) / 2) / np.where(n1 * n0 > 0, n1 * n0, np.nan)
    return out / len(P)

def boot_aps(P: np.ndarray, Ys: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Per bootstrap draw (rows of idx), the mean over runs (rows of P; their labels: rows of Ys) of the average
    precision on the drawn graphs (sklearn's average_precision_score: the precision at every distinct prediction,
    weighted by the recall gained there; tied predictions enter together); nan for draws without a positive
    """
    out = np.zeros(len(idx))
    for p, y in zip(P, Ys):
        ps, Y = p[idx], y[idx]
        order = np.argsort(-ps, axis=1, kind='stable')
        ps, Y = np.take_along_axis(ps, order, axis=1), np.take_along_axis(Y, order, axis=1)
        tp = np.cumsum(Y, axis=1); n1 = tp[:, -1]
        last = np.ones(ps.shape, bool); last[:, :-1] = ps[:, :-1] != ps[:, 1:] # the last graph of each group of tied predictions
        ends = np.where(last, tp, 0) # positives at or above each distinct prediction (non-decreasing)
        before = np.zeros_like(ends); before[:, 1:] = np.maximum.accumulate(ends, axis=1)[:, :-1] # ... above the previous one
        precision = tp / np.arange(1, ps.shape[1] + 1)
        out += np.where(last, (tp - before) * precision, 0.0).sum(axis=1) / np.where(n1 > 0, n1, np.nan)
    return out / len(P)

def run_labels(data: dict, repeats: set, graphs: list) -> np.ndarray:
    """runs x graphs labels as each run recorded them (the order of run_matrix)
    """
    return np.array([[v["oof"][gi][0] for gi in graphs] for (s, r), v in sorted(data.items(), key=lambda kv: (kv[0][1], str(kv[0][0]))) if r in repeats], dtype=int)

def bootstrap(row: dict, ref: dict, n_boot: int, seed: int, ref_boot: dict) -> dict:
    """Bootstrap CIs of the row's pooled AUROC and pooled average precision (boot_ap*) and of their differences to
    the reference (module docstring)
    """
    repeats = {r for _, r in row} & {r for _, r in ref}
    if not repeats: return {}
    graphs = sorted(set.intersection(*[set(v["oof"]) for d in (row, ref) for (_, r), v in d.items() if r in repeats]))
    if n_boot <= 0 or len(graphs) < 4: return {}
    Yf, Yr = run_labels(ref, repeats, graphs), run_labels(row, repeats, graphs) # each run against its own labels (null_labels)
    key = (tuple(graphs), tuple(sorted(repeats))) # the reference's draws, shared by the rows on the same graphs
    if key not in ref_boot:
        idx = np.random.default_rng(seed).integers(0, len(graphs), (n_boot, len(graphs)))
        Pf = run_matrix(ref, repeats, graphs)
        ref_boot[key] = (idx, boot_aurocs(Pf, Yf, idx), boot_aps(Pf, Yf, idx))
    idx, ref_auc, ref_ap = ref_boot[key]
    Pr = run_matrix(row, repeats, graphs)
    row_auc, row_ap = boot_aurocs(Pr, Yr, idx), boot_aps(Pr, Yr, idx)
    ok = np.isfinite(row_auc) & np.isfinite(ref_auc) # the draws with both labels (the same draws for both metrics)
    if not ok.any(): return {}
    lo, hi = np.percentile(row_auc[ok], [2.5, 97.5]); dlo, dhi = np.percentile((row_auc - ref_auc)[ok], [2.5, 97.5])
    alo, ahi = np.percentile(row_ap[ok], [2.5, 97.5]); adlo, adhi = np.percentile((row_ap - ref_ap)[ok], [2.5, 97.5])
    point = lambda d, Y, fn=roc_auc_score: np.mean([fn(y, p) for p, y in zip(run_matrix(d, repeats, graphs), Y)])
    ap, ap_ref = point(row, Yr, average_precision_score), point(ref, Yf, average_precision_score)
    return {"boot_graphs": len(graphs), "boot_auroc": point(row, Yr), "boot_auroc_lo": lo, "boot_auroc_hi": hi,
            "boot_d_auroc": point(row, Yr) - point(ref, Yf), "boot_d_auroc_lo": dlo, "boot_d_auroc_hi": dhi,
            "boot_ap": ap, "boot_ap_lo": alo, "boot_ap_hi": ahi, "boot_d_ap": ap - ap_ref, "boot_d_ap_lo": adlo, "boot_d_ap_hi": adhi}

def parse_row(spec: str):
    parts = spec.split('|')
    assert len(parts) == 3, f'row "{spec}": label|tier|pattern'
    return parts

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("learning_dirpath")
    parser.add_argument("--reference", required=True, help="label|tier|pattern of the reference")
    parser.add_argument("--rows", nargs='+', default=[], help="label|tier|pattern per row")
    parser.add_argument("--seeds", type=int, nargs='+', default=None, help="Seeds to use (default: all found per row)")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--csv", default=None)
    parser.add_argument("--title", default="")
    parser.add_argument("--n_boot", type=int, default=2000, help="Bootstrap draws over graphs (0: no bootstrap)")
    parser.add_argument("--boot_seed", type=int, default=0)
    opts = parser.parse_args()
    metrics = ["auroc"] + POOLED + YOUDEN
    rl, rt, rp = parse_row(opts.reference)
    ref = collect(opts.learning_dirpath, rp, opts.seeds, opts.threshold)
    assert ref, f'reference {rp}: no runs found in {opts.learning_dirpath}'
    rows = [(rl, rt, rp, ref)] + [(l, t, p, collect(opts.learning_dirpath, p, opts.seeds, opts.threshold)) for l, t, p in map(parse_row, opts.rows)]
    table, ref_boot = list(), dict()
    notes, settings_notes = list(), list()
    for l, t, p, data in rows:
        if not data:
            print(f'(no runs for {l}: {p})'); continue
        rdata, rref, note = pair(data, ref, opts.threshold)
        if not rdata:
            print(f'(no graphs shared by {l} and the reference{": " + note if note else ""})'); continue
        res = summarize(rdata, rref, metrics)
        if res["unpaired_runs"]:
            note = '; '.join(x for x in (note, f'{res["unpaired_runs"]} runs without a partner (seed, repeat) left out of the differences') if x)
        # baselines record no settings (only the patch-model runs write args.json): no note for them
        snote = '' if t in ("base", "clinical", "published") else settings_note(data, ref, l == rl and p == rp)
        if note: notes.append(f'{l}: {note}')
        if snote: settings_notes.append(f'{l}: {snote}')
        table.append({"row": l, "tier": t, "pattern": p, **res, "yj_source": yj_source(rdata), "pairing_note": note, "settings_note": snote,
                      **bootstrap(rdata, rref, opts.n_boot, opts.boot_seed, ref_boot)})
    print(f'\n== {opts.title or "ablation"}: reference {rl}; per row mean over seeds and repeats, d = row - reference (paired), '
          f'SE over repeats; threshold metrics at {opts.threshold:g} ==')
    lw = max([16] + [len(r["row"]) for r in table]) # row label width
    hdr = (f'{"row":{lw}s} {"tier":8s} {"seeds":>5s} | {"AUROC":>6s} {"dAUROC":>7s} {"SE":>6s} {"w/t/l":>9s} {"f-a":>6s} | '
           f'{"AUPR":>5s} {"F1":>5s} {"Sens":>5s} {"Spec":>5s} {"PPV":>5s} {"NPV":>5s} | {"Brier":>6s} {"dBrier":>7s} {"LL":>6s} {"dLL":>7s}')
    print(hdr); print('-' * len(hdr))
    f = lambda v, w=6, d=3, sign=False: (f'{v:+{w}.{d}f}' if sign else f'{v:{w}.{d}f}') if v is not None and not (isinstance(v, float) and np.isnan(v)) else f'{"-":>{w}s}'
    for r in table:
        isref = r["row"] == rl and r["pattern"] == rp
        print(f'{r["row"]:{lw}s} {r["tier"]:8s} {"run" if r["seeds"] == "single run" else str(r["seeds"]):>5s} | {f(r["auroc"])} {"ref" if isref else f(r["d_auroc"], 7, 3, True):>7s} '
              f'{"" if isref else f(r["se_auroc"]):>6s} {"" if isref else r["wtl"]:>9s} {f(r["f_minus_a"], 6, 3, True)} | '
              f'{f(r["aupr"], 5)} {f(r["f1"], 5)} {f(r["sensitivity"], 5)} {f(r["specificity"], 5)} {f(r["ppv"], 5)} {f(r["npv"], 5)} | '
              f'{f(r["brier"])} {"" if isref else f(r["d_brier"], 7, 3, True):>7s} {f(r["logloss"])} {"" if isref else f(r["d_logloss"], 7, 3, True):>7s}')
    print('(AUROC, AUPR: split mean; F1 ... NPV, Brier, LL: pooled per repeat; f-a: AUROC of the model minus its graph-ablated version; '
          'lower Brier / LL is better)')
    if notes:
        print('pairing (row and reference compared on what both have):'); [print(f'  {x}') for x in notes]
    if settings_notes:
        print('settings (args.json of the runs; anchor_* and other ablation rows differ from the reference by design):')
        [print(f'  {x}') for x in settings_notes]

    print(f'\n== uncertainty and calibration: dAUROC with the corrected resampled t-test; pooled AUROC with bootstrap 95% CIs '
          f'over graphs ({opts.n_boot} draws); calibration pooled per repeat ==')
    ci = lambda r, k: f'[{r[k + "_lo"]:.3f}, {r[k + "_hi"]:.3f}]' if k + "_lo" in r else f'{"-":>14s}'
    hdr = (f'{"row":{lw}s} | {"dAUROC":>7s} {"SEc":>6s} {"p":>6s} {"J":>3s} | {"n":>3s} {"pAUROC":>6s} {"95% CI":>14s} '
           f'{"dpAUROC":>7s} {"95% CI":>16s} | {"slope":>6s} {"intcpt":>6s} {"ECE5":>5s}')
    print(hdr); print('-' * len(hdr))
    for r in table:
        isref = r["row"] == rl and r["pattern"] == rp
        dci = f'[{r["boot_d_auroc_lo"]:+.3f}, {r["boot_d_auroc_hi"]:+.3f}]' if "boot_d_auroc_lo" in r and not isref else ''
        print(f'{r["row"]:{lw}s} | {"ref" if isref else f(r["d_auroc"], 7, 3, True):>7s} {"" if isref else f(r["sec_auroc"]):>6s} '
              f'{"" if isref else f(r["p_auroc"]):>6s} {"" if isref else str(r["n_split_diffs"]):>3s} | '
              f'{r.get("boot_graphs", "-"):>3} {f(r.get("boot_auroc", np.nan))} {ci(r, "boot_auroc")} '
              f'{"" if isref else f(r.get("boot_d_auroc", np.nan), 7, 3, True):>7s} {dci:>16s} | '
              f'{f(r["cal_slope"])} {f(r["cal_intercept"], 6, 3, True)} {f(r["ece5"], 5)}')
    print('(SEc, p: corrected resampled t over the J paired split differences; pAUROC: pooled AUROC on the n graphs every run '
          'has, mean over runs; slope 1 / intercept 0: calibrated; -: not estimable, e.g. p when every split difference is 0 '
          '(SEc 0: the row ranks the graphs as the reference does) or probabilities saturated at 0 / 1)')
    if opts.csv:
        keys = (["row", "tier", "pattern", "seeds", "repeats", "wtl", "f_minus_a"] + [k for m in metrics for k in (m, f'd_{m}', f'se_{m}')]
                + ["d_auroc_split", "sec_auroc", "p_auroc", "n_split_diffs", "boot_graphs", "boot_auroc", "boot_auroc_lo", "boot_auroc_hi",
                   "boot_d_auroc", "boot_d_auroc_lo", "boot_d_auroc_hi",
                   "boot_ap", "boot_ap_lo", "boot_ap_hi", "boot_d_ap", "boot_d_ap_lo", "boot_d_ap_hi", "yj_source", "unpaired_runs", "pairing_note", "settings_note"])
        with open(opts.csv, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore'); w.writeheader(); w.writerows(table)
        print(f'-> {opts.csv}')
