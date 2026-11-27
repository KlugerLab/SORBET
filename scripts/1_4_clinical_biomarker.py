"""Clinical biomarker baselines: per graph, one established immunotherapy biomarker score, evaluated on the same graphs and
splits as the models. No marker selection on the labels: the biomarkers are fixed in advance, and so is the direction of
every AUROC (higher -> label 1: DCB on IMC, PR / CR on CosMx, CLR on CODEX): the per-split logistic regressions keep it
(--direction fixed, the default; a biomarker associated with the other label in a cohort then scores below 0.5).
--direction learned lets each regression learn its sign from its training graphs: a
biomarker at chance then scores below 0.5 (the sign learned on the training graphs is wrong on the test graphs more
often than not) and one associated with the other label above it, so the row is a one-feature model, not the biomarker.

Biomarkers (per dataset; a missing marker is skipped with a message):
    imc     CD8, CD3, PD-L1 (if in the panel)                 protein: <name>_frac and <name>_mean
    codex   CD8, CD3, PD-L1                                   protein: <name>_frac and <name>_mean
    cosmx   CD3 (the cell-level stain Mean.CD3)               protein: cd3_frac and cd3_mean
            CD8A, CD274 (PD-L1) genes                         gene: log CPM of the FOV's summed counts
            ifng6: IFN-gamma 6-gene score, gep18: the T-cell-inflamed 18-gene expression profile (Ayers et al. 2017)
                                                              signature: each gene's log CPM z-scored across graphs,
                                                              then the mean over the genes (genes missing from the panel left out; genes
                                                              and panel names matched as HGNC symbols, resources/gene_sets/
                                                              hgnc_symbol_map.tsv, as the enrichment scripts)
Scores:
    protein _frac  share of the graph's cells above a positivity threshold: Otsu's threshold of the transformed values
                   over the cells of the fitting graphs (below)
    protein _mean  mean transformed value per cell
    transforms     raw values (not the per-graph scaled keys of the models, which remove abundance differences between
                   graphs): IMC asinh(x / 5), CODEX log(max(x, 0) + 100), CosMx stains log(1 + max(x, 0))
    fitting graphs the cohort-level steps (the Otsu threshold of _frac; each signature gene's mean and SD across graphs)
                   are label-free but use the graphs they are estimated on. In the per-split regressions (2. below) they
                   are refit in every fold on its train + val graphs and applied to its test graphs, so no test graph
                   enters its own score (RefitScore). The AUROC on all graphs (1. below) is descriptive and fits them on
                   every graph. The other scores use only the graph they score.
Evaluation:
    1. the score itself on all graphs: AUROC (direction fixed), with a bootstrap 95% CI over graphs
    2. per split record (repeat_*/data_split.json), a one-feature logistic regression (standardized, C 1) fit on each
       fold's train + val graphs (the score's cohort-level step refit on them), predicting its test graphs, with the
       slope kept positive (--direction fixed: a fit
       with a slope below SLOPE_FLOOR gets that slope and the training label rate as its intercept, the constrained
       optimum up to the floor; the test graphs are then ranked by the score itself in every fold, and the probabilities
       are near the label rate): written as run <prefix>_<biomarker> in the perf format, so
       1_3_summarize_ablation.py compares it with the models (calibrated probabilities: threshold metrics, Brier, log loss)

Usage (from the repository root):
    python3 scripts/1_4_clinical_biomarker.py imc
    python3 scripts/1_4_clinical_biomarker.py cosmx
    python3 scripts/1_4_clinical_biomarker.py cosmx --learning_dir outputs/CosMx/learning_slides/   # other splits
"""
import argparse
import glob
import json
import os

import h5py
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from SORBET.baselines.evaluation import write_perf, clear_run
from SORBET.data_handling import load_symbol_map, harmonize, graph_files # biomarker genes and panel names both read as HGNC symbols

IFNG6 = ["IFNG", "STAT1", "IDO1", "CXCL9", "CXCL10", "HLA-DRA"]
# the 18 genes of the T-cell-inflamed GEP (Ayers et al. 2017): scored as the unweighted mean of the per-gene z-scores
# (the published GEP uses fixed weights), as IFNG6
GEP18 = ["CCL5", "CD27", "CD274", "CD276", "CD8A", "CMKLR1", "CXCL9", "CXCR6", "HLA-DQA1", "HLA-DRB1", "HLA-E", "IDO1",
         "LAG3", "NKG7", "PDCD1LG2", "PSMB10", "STAT1", "TIGIT"]
NON_GENES = ("NegPrb", "Negative", "SystemControl", "Blank") # CosMx control probes: left out of the library size

DATASETS = {
    "imc": dict(graphs="data/IMC/graphs/", learning="outputs/IMC/learning/",
                transform=lambda x: np.arcsinh(x / 5.0),
                protein=[("cd8", ["Cell_162Dy_CD8"]), ("cd3", ["Cell_170Er_CD3"]), ("pdl1", ["PDL1", "PD-L1", "PD_L1", "CD274"])]),
    "codex": dict(graphs="data/CODEX/graphs/", learning="outputs/CODEX/learning/",
                  transform=lambda x: np.log(np.maximum(x, 0) + 100.0),
                  protein=[("cd8", ["CD8"]), ("cd3", ["CD3"]), ("pdl1", ["PD-L1"])]),
    "cosmx": dict(graphs="data/CosMx/graphs/", learning="outputs/CosMx/learning/",
                  transform=lambda x: np.log1p(np.maximum(x, 0)),
                  protein=[("cd3", ["Mean.CD3"])],
                  genes=[("cd8a", "CD8A"), ("cd274", "CD274")],
                  signatures=[("ifng6", IFNG6), ("gep18", GEP18)]),
}

def read_graph(fpath: str) -> dict:
    """Label and the raw / metadata blocks (markers, cells x markers) of an OmicsGraph file"""
    out = dict()
    with h5py.File(fpath, 'r') as f:
        out['label'] = int(np.ravel(f['graph_label'][:])[0])
        for key in ['non_normalized', 'metadata']:
            if f'node_data/{key}' in f:
                markers = [m.decode() if isinstance(m, bytes) else str(m) for m in f[f'node_data/{key}/markers'][:]]
                out[key] = (markers, f[f'node_data/{key}/data'][:])
    return out

def find_marker(graph: dict, candidates: list):
    """(block, column) of the first candidate: an exact name, else the suffix after the last '_' (case-insensitive)"""
    for c in candidates:
        for key in ['non_normalized', 'metadata']:
            if key in graph and c in graph[key][0]: return key, graph[key][0].index(c)
    for c in candidates:
        for key in ['non_normalized', 'metadata']:
            if key not in graph: continue
            hits = [i for i, m in enumerate(graph[key][0]) if m.rsplit('_', 1)[-1].lower() == c.lower()]
            if hits: return key, hits[0]
    return None

def otsu(values: np.ndarray, bins: int = 256) -> float:
    """Otsu's threshold (maximal between-class variance) of a histogram of the values: the midpoint of the last bin of
    the lower class (256 bins, so within half of 1 / 256 of the range of the bin's upper edge)"""
    hist, edges = np.histogram(values, bins=bins)
    mids = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist); w1 = w0[-1] - w0
    m0 = np.cumsum(hist * mids) / np.maximum(w0, 1); m1 = (np.sum(hist * mids) - np.cumsum(hist * mids)) / np.maximum(w1, 1)
    return float(mids[np.argmax(w0 * w1 * (m0 - m1) ** 2)])

class RefitScore:
    """A score with a cohort-level step (module docstring, fitting graphs): score(fit_ids) -> {graph: score} for every
    graph, the step estimated on the graphs fit_ids only. fit(data, fit_ids) -> ({graph: score}, the fitted step's value
    for the log); the steps of every call are kept in .steps (the first call of main: all graphs)
    """
    def __init__(self, data: dict, fit, step_name: str):
        self.data, self.fit, self.step_name, self.steps = data, fit, step_name, []
        self.graphs = sorted(data)

    def __call__(self, fit_ids) -> dict:
        assert fit_ids, 'no fitting graphs'
        values, step = self.fit(self.data, list(fit_ids))
        self.steps.append(step)
        return values

def score_on(score, fit_ids) -> dict:
    """{graph: value} of a score: a RefitScore fitted on fit_ids, or a fixed {graph: value} as it is"""
    return score(fit_ids) if isinstance(score, RefitScore) else score

def score_graphs(score) -> list:
    """The graphs a score is defined for"""
    return score.graphs if isinstance(score, RefitScore) else sorted(score)

def fit_frac(values: dict, fit_ids: list) -> tuple:
    """Share of each graph's cells above Otsu's threshold of the cells of the graphs fit_ids; and the threshold"""
    t = otsu(np.concatenate([values[gi] for gi in fit_ids]))
    return {gi: float(np.mean(v > t)) for gi, v in values.items()}, t

def protein_scores(graphs: dict, name: str, candidates: list, transform) -> dict:
    """{name_frac: RefitScore (the Otsu threshold), name_mean: {graph: score}} (see module docstring)"""
    loc = {gi: find_marker(g, candidates) for gi, g in graphs.items()}
    if any(v is None for v in loc.values()):
        print(f'{name}: no marker matches {candidates} in {sum(v is None for v in loc.values())} graphs; skipped'); return {}
    values = {gi: transform(np.asarray(g[loc[gi][0]][1][:, loc[gi][1]], dtype=np.float64)) for gi, g in graphs.items()}
    frac, t = fit_frac(values, list(values)) # all graphs: for the log only (the splits refit it, RefitScore)
    g0 = next(iter(graphs)); marker = graphs[g0][loc[g0][0]][0][loc[g0][1]]
    print(f'{name}: {marker}; positivity threshold on all graphs {t:.3g} (transformed; refit per fold), positive cells overall '
          f'{np.mean(np.concatenate(list(values.values())) > t):.3f}, per graph {np.min(list(frac.values())):.3f}-{np.max(list(frac.values())):.3f}')
    return {f'{name}_frac': RefitScore(values, fit_frac, 'Otsu threshold'), f'{name}_mean': {gi: float(np.mean(v)) for gi, v in values.items()}}

def log_cpm(graphs: dict) -> tuple:
    """Genes and graphs x genes log CPM of the summed counts (control probes out of the library size)"""
    markers = graphs[next(iter(graphs))]['non_normalized'][0]
    genes = [i for i, m in enumerate(markers) if not m.startswith(NON_GENES)]
    out = dict()
    for gi, g in graphs.items():
        assert g['non_normalized'][0] == markers, f'{gi}: other genes than the first graph'
        counts = np.asarray(g['non_normalized'][1], dtype=np.float64)[:, genes].sum(axis=0)
        out[gi] = np.log1p(1e6 * counts / counts.sum())
    return [markers[i] for i in genes], out

def gene_scores(graphs: dict, spec: dict, symbol_map: dict) -> dict:
    """Gene and signature scores; the panel's names and the biomarker genes are matched as HGNC symbols (symbol_map:
    previous / alias -> approved symbol, as the enrichment scripts), so a renamed gene on either side still matches
    """
    panel, cpm = log_cpm(graphs)
    names = harmonize(panel, symbol_map) # index i: panel gene i as its HGNC symbol
    moved = [f'{p} -> {h}' for p, h in zip(panel, names) if p.upper() != h]
    if moved: print(f'{len(moved)} panel names read as their HGNC symbol: {", ".join(moved)}')
    out = dict()
    for name, gene in spec.get('genes', []):
        hg = harmonize([gene], symbol_map)[0]
        if hg not in names: print(f'{name}: {gene} not in the panel; skipped'); continue
        out[name] = {gi: float(v[names.index(hg)]) for gi, v in cpm.items()}
    ids = sorted(cpm)
    for name, genes in spec.get('signatures', []):
        hgenes = harmonize(genes, symbol_map)
        present = [h for h in hgenes if h in names]
        missing = [g for g, h in zip(genes, hgenes) if h not in names]
        print(f'{name}: {len(present)} of {len(genes)} genes in the panel' + (f' (missing: {", ".join(sorted(missing))})' if missing else ''))
        if len(present) < len(genes) / 2: print(f'{name}: fewer than half of the genes; skipped'); continue
        X = {gi: np.array([cpm[gi][names.index(h)] for h in present]) for gi in ids}
        out[name] = RefitScore(X, fit_signature, 'gene SD (median)')
    return out

def fit_signature(X: dict, fit_ids: list) -> tuple:
    """Signature score: each gene's log CPM z-scored with its mean and SD over the graphs fit_ids, then the mean over
    the genes; and the median gene SD (for the log)"""
    F = np.array([X[gi] for gi in fit_ids])
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return {gi: float(np.mean((x - mu) / sd)) for gi, x in X.items()}, float(np.median(sd))

def bootstrap_auroc(y: np.ndarray, s: np.ndarray, n: int, seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) > 1: vals.append(roc_auc_score(y[idx], s[idx]))
    return tuple(np.percentile(vals, [2.5, 97.5]))

SLOPE_FLOOR = 1e-6 # --direction fixed: the smallest slope (per SD of the score), so the ranks are always the score's

def fit_predict(x_train, y_train, x_test, direction: str) -> np.ndarray:
    """P(label 1) of the test graphs from the one-feature logistic regression (module docstring)"""
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    model.fit(np.asarray(x_train, float)[:, None], y_train)
    lr = model.steps[-1][1]
    if direction == 'fixed' and lr.coef_[0, 0] < SLOPE_FLOOR:
        rate = float(np.mean(y_train))
        lr.coef_[0, 0] = SLOPE_FLOOR; lr.intercept_[0] = np.log(rate / (1 - rate))
    return model.predict_proba(np.asarray(x_test, float)[:, None])[:, 1]

RUN_RECORD = {"method": "clinical_biomarker", "cohort_step": "fold", "regression_C": 1.0} # with the direction: args.json of every run
# (1_3_summarize_ablation.CLINICAL_RECORD is what the reports require: change both together)

def run_splits(score, labels: dict, learning_dir: str, run: str, repeats: list, direction: str = 'fixed') -> tuple:
    """Per fold, the one-feature logistic regression (module docstring) on the score (a fixed {graph: value}, or a
    RefitScore, refit on the fold's train + val graphs); returns the split-mean AUROC per repeat and the pooled
    out-of-fold AUROC per repeat. Per repeat, the run's fold files of an earlier fit are removed first and args.json
    records how the run was made (RUN_RECORD and the direction): runs of this name written by an earlier version of the
    code used other conventions (a learned direction; thresholds and signature statistics from all graphs), and the
    reports stop on a run without the current record"""
    split_mean, pooled = [], []
    avail = set(score_graphs(score))
    for rd in sorted(glob.glob(os.path.join(learning_dir, 'repeat_*')), key=lambda d: int(d.rsplit('_', 1)[-1])):
        if repeats is not None and int(rd.rsplit('_', 1)[-1]) not in repeats: continue
        split = json.load(open(os.path.join(rd, 'data_split.json')))
        perf = os.path.join(rd, 'perf', run)
        clear_run(perf); os.makedirs(perf, exist_ok=True)
        with open(os.path.join(perf, 'args.json'), 'w') as ofile: json.dump({**RUN_RECORD, "direction": direction, "run": run, "eligible_graphs": sorted(avail)}, ofile, indent=1)
        aucs, ys, ps = [], [], []
        for fold, (train, val, test) in enumerate(split):
            train = [gi for gi in [*train, *val] if gi in avail]
            test = sorted(gi for gi in test if gi in avail)
            if not test:
                write_perf(perf, fold, [], [], [])
                continue
            assert not set(train) & set(test), f'{rd}: fold {fold} has graphs in both train + val and test'
            scores = score_on(score, train) # the cohort-level step on the training graphs only
            p = fit_predict([scores[gi] for gi in train], [labels[gi] for gi in train], [scores[gi] for gi in test], direction)
            y = [labels[gi] for gi in test]
            write_perf(perf, fold, test, y, p, test, y, p)
            if len(set(y)) > 1: aucs.append(roc_auc_score(y, p))
            ys += y; ps += list(p)
        if aucs: split_mean.append(np.mean(aucs))
        if len(set(ys)) > 1: pooled.append(roc_auc_score(ys, ps))
    return split_mean, pooled

def main(opts):
    spec = DATASETS[opts.dataset]
    graphs_dir = opts.graphs or spec['graphs']; learning_dir = opts.learning_dir or spec['learning']
    files = [os.path.join(graphs_dir, f) for f in graph_files(graphs_dir)]
    graphs = {os.path.splitext(os.path.basename(f))[0]: read_graph(f) for f in files}
    labels = {gi: g['label'] for gi, g in graphs.items()}
    print(f'{opts.dataset}: {len(graphs)} graphs ({sum(labels.values())} label 1) from {graphs_dir}; splits {learning_dir}\n')

    scores = dict()
    for name, candidates in spec['protein']: scores.update(protein_scores(graphs, name, candidates, spec['transform']))
    if 'genes' in spec or 'signatures' in spec: scores.update(gene_scores(graphs, spec, load_symbol_map(opts.gene_sets)))

    print(f'\n== {opts.dataset}: clinical biomarkers (higher -> label 1; per-split regressions: direction {opts.direction}) ==')
    print(f'{"biomarker":12s} {"run":24s} {"n":>3s} | {"AUROC":>6s} {"95% CI":>13s} | {"LR split":>8s} {"LR pooled":>9s} {"repeats":>7s}')
    refit = []
    for name, sc in scores.items():
        ids = score_graphs(sc); full = score_on(sc, ids) # all graphs: the descriptive AUROC
        y = np.array([labels[gi] for gi in ids]); s = np.array([full[gi] for gi in ids])
        auc = roc_auc_score(y, s); lo, hi = bootstrap_auroc(y, s, opts.n_boot, opts.seed)
        run = f'{opts.prefix}_{name}'
        split_mean, pooled = run_splits(sc, labels, learning_dir, run, opts.repeats, opts.direction)
        f = lambda v: f'{np.mean(v):.3f}' if v else '-'
        print(f'{name:12s} {run:24s} {len(ids):3d} | {auc:6.3f} [{lo:.3f}, {hi:.3f}] | {f(split_mean):>8s} {f(pooled):>9s} {len(split_mean):7d}')
        if isinstance(sc, RefitScore) and len(sc.steps) > 1:
            folds = sc.steps[1:]
            refit.append(f'{name}: {sc.step_name} {sc.steps[0]:.3g} on all graphs, {min(folds):.3g}-{max(folds):.3g} over {len(folds)} folds')
    print(f'(AUROC: the score on all graphs; LR: the one-feature logistic regression per split, mean over repeats; runs in '
          f'{learning_dir}repeat_*/perf/)')
    if refit: print('Cohort-level steps refit on each fold\'s train + val graphs:\n  ' + '\n  '.join(refit))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', choices=sorted(DATASETS))
    parser.add_argument('--graphs', type=str, default=None, help='OmicsGraph directory (default: the dataset\'s)')
    parser.add_argument('--learning_dir', type=str, default=None, help='Split records (default: the dataset\'s)')
    parser.add_argument('--repeats', type=int, nargs='+', default=None, help='Repeats (default: all)')
    parser.add_argument('--prefix', type=str, default='cb', help='Run name prefix')
    parser.add_argument('--n_boot', type=int, default=2000)
    parser.add_argument('--direction', default='fixed', choices=['fixed', 'learned'], help='Per-split regressions: the slope kept positive '
                        '(default) or learned from each training set')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--gene_sets', type=str, default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'resources', 'gene_sets'),
                        help='Directory of hgnc_symbol_map.tsv (gene symbols matched as HGNC symbols; without the file, as written)')
    main(parser.parse_args())
