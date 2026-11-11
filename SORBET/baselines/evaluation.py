"""Runs a baseline on the saved repeat_* data splits and writes test predictions in the perf format of the model runs
(perf/<output_dirname>/split_<fold>.json), so baselines compare directly with them.

Each fold trains a fresh clone of the baseline on train + val and predicts test. The second (instance-level) entry of the
perf JSON holds subgraph predictions for baselines that have them (SubgraphLinear), else the graph predictions. Each fold
also writes perf/<output_dirname>/train_<fold>.json: the in-sample AUROC and log loss of the fitted baseline on its
training graphs and its learned parameters (n_parameters; 1_10_overfitting.py), as the patch-model runs do.

Example:
    from SORBET.baselines import Pseudobulk, SubgraphLinear, ShuffledCells, run_splits, load_graphs
    graphs = load_graphs('data/IMC/graphs/')
    run_splits(Pseudobulk('asinh_c5_rq995', C=0.1), graphs, 'outputs/IMC/learning/', 'bl_pseudobulk_mean_asinh_c5_rq995_C0.1', repeats=[0, 2, 5])
    run_splits(ShuffledCells(SubgraphLinear('asinh_c5_rq995')), graphs, 'outputs/IMC/learning/', 'bl_subgraph_mean_shuffled_asinh_c5_rq995_C0.1')
"""
import os, glob, json
from typing import Dict, List

import numpy as np
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

def load_graphs(graphs_dirpath: str, graph_ids: List[str] = None) -> Dict[str, object]:
    """OmicsGraphs of a directory by graph id (file name without extension); all graphs, or those of graph_ids
    """
    from ..data_handling import load_omicsgraph
    fnames = {os.path.splitext(f)[0]: f for f in sorted(os.listdir(graphs_dirpath))}
    graph_ids = sorted(fnames) if graph_ids is None else graph_ids
    return {gi: load_omicsgraph(os.path.join(graphs_dirpath, fnames[gi])) for gi in graph_ids}

def n_parameters(model):
    """The learned parameters of a fitted baseline: the coefficients and intercepts of its logistic regressions and the
    parameters of its torch networks, in its fitted attributes (name ending in _; a wrapped baseline's counted);
    clusterings and standardizations not counted; None if it has none (e.g. Prior)
    """
    import torch
    from sklearn.pipeline import Pipeline
    n, found = 0, False
    for k, v in vars(model).items():
        if not k.endswith('_') or k.startswith('_'): continue
        est = v.steps[-1][1] if isinstance(v, Pipeline) else v
        if hasattr(est, 'coef_'):
            n += int(np.size(est.coef_) + np.size(getattr(est, 'intercept_', 0))); found = True
        elif isinstance(est, torch.nn.Module):
            n += sum(p.numel() for p in est.parameters() if p.requires_grad); found = True
        elif hasattr(est, 'predict_proba_samples'): # a wrapped baseline (ShuffledCells)
            m = n_parameters(est)
            if m is not None: n += m; found = True
    return n if found else None

def write_train(perf_dirpath: str, fold: int, labs, preds, model):
    """The fitted baseline on its training graphs (perf/<run>/train_<fold>.json): in-sample AUROC, log loss, n_parameters
    """
    y, p = np.asarray(labs, int), np.clip(np.asarray(preds, float), 1e-6, 1 - 1e-6)
    with open(os.path.join(perf_dirpath, f'train_{fold}.json'), 'w') as ofile:
        json.dump({"train_auroc": auroc(y, p), "train_data_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
                   "n_parameters": n_parameters(model), "solver": type(model).__name__}, ofile)

def auroc(labels, probs):
    """roc_auc_score, or None when the labels have one class (e.g. a small test fold)
    """
    return float(roc_auc_score(labels, probs)) if len(set(map(int, labels))) > 1 else None

def write_perf(perf_dirpath: str, fold: int, graph_ids, labs, preds, sub_ids=(), sub_labs=(), sub_probs=()):
    """Writes one fold's predictions, perf/<run>/split_<fold>.json: [[graph ids, labels, probabilities, AUROC],
    [instance ids, labels, probabilities, AUROC]] (instances: subgraphs / patches / cells; the AUROC None with one class).
    The format every SORBET run, baseline and summary uses
    """
    os.makedirs(perf_dirpath, exist_ok=True)
    with open(os.path.join(perf_dirpath, f'split_{fold}.json'), 'w') as ofile:
        json.dump([[list(map(str, graph_ids)), list(map(int, labs)), list(map(float, preds)), auroc(labs, preds)],
            [[list(si) if isinstance(si, (tuple, list)) else si for si in sub_ids], list(map(int, sub_labs)),
                list(map(float, sub_probs)), auroc(sub_labs, sub_probs)]], ofile)

def run_splits(baseline, graphs: Dict[str, object], learning_dirpath: str, output_dirname: str, repeats: List[int] = None,
        exclude_graphs: List[str] = (), verbose: bool = True) -> Dict[int, List[float]]:
    """Fits and scores the baseline on every fold of the repeat_* split records of learning_dirpath; returns the test
    AUROC per fold, by repeat

    Args:
        baseline: unfitted baseline (cloned per fold)
        graphs: graph id -> graph (see load_graphs)
        output_dirname: run name; predictions go to <repeat>/perf/<output_dirname>/
        repeats: repeat indices (None: all)
        exclude_graphs: graph ids dropped from all sets
    """
    from ..learning import load_data_split_record
    repeat_dirpaths = sorted(glob.glob(os.path.join(learning_dirpath, 'repeat_*')), key=lambda d: int(d.rsplit('_', 1)[-1]))
    if repeats is not None:
        repeat_dirpaths = [d for d in repeat_dirpaths if int(d.rsplit('_', 1)[-1]) in repeats]

    aurocs = dict()
    for repeat_dirpath in repeat_dirpaths:
        r = int(repeat_dirpath.rsplit('_', 1)[-1])
        split, split_record = load_data_split_record(repeat_dirpath)
        aurocs[r] = list()
        for fold, (train, val, test) in enumerate(split):
            train = [gi for gi in [*train, *val] if gi not in exclude_graphs]
            test = sorted(gi for gi in test if gi not in exclude_graphs)
            model = clone(baseline).fit([graphs[gi] for gi in train])
            test_samples = model._samples([graphs[gi] for gi in test])
            labs = [s.label for s in test_samples]
            preds = model.predict_proba_samples(test_samples)[:, 1]
            if hasattr(model, 'predict_instances_samples'):
                instances = model.predict_instances_samples(test_samples)
                sub_ids = [[f'{gi}.pt', int(a)] for gi, (anchors, _) in zip(test, instances) for a in anchors]
                sub_labs = np.concatenate([[li] * len(anchors) for li, (anchors, _) in zip(labs, instances)])
                sub_probs = np.concatenate([probs for _, probs in instances])
            else:
                sub_ids, sub_labs, sub_probs = list(test), labs, preds
            write_perf(os.path.join(split_record.perf_dir, output_dirname), fold, test, labs, preds, sub_ids, sub_labs, sub_probs)
            train_samples = model._samples([graphs[gi] for gi in train])
            write_train(os.path.join(split_record.perf_dir, output_dirname), fold, [s.label for s in train_samples],
                        model.predict_proba_samples(train_samples)[:, 1], model)
            aurocs[r].append(np.nan if auroc(labs, preds) is None else auroc(labs, preds))
        if verbose:
            print(f'{output_dirname}, {os.path.basename(repeat_dirpath)}: mean split AUROC {np.nanmean(aurocs[r]):.3f}')
    if verbose:
        print(f'{output_dirname}: mean split AUROC {np.nanmean([a for v in aurocs.values() for a in v]):.3f}')
    return aurocs
