"""Evaluate baselines on saved cross-validation splits.

run_splits fits a baseline on every fold of the split records found in the
repeat_<index> subdirectories of a learning directory (see
SORBET.learning.load_data_split_record). It writes the test predictions of each
fold to <repeat>/perf/<output_dirname>/split_<fold>.json (see write_perf), so
that estimators evaluated on the same splits can be compared directly.

Each fold trains a fresh clone of the baseline on the training and validation
graphs and predicts the test graphs. The second (instance-level) entry of the
JSON file holds subgraph predictions for baselines that have them
(SubgraphLinear), and the graph predictions otherwise. Each fold also writes
train_<fold>.json to the same directory (see write_train). It holds the
in-sample AUROC and log loss of the fitted baseline on its training graphs, the
number of learned parameters (n_parameters) and the class name of the estimator
(solver).

Example:
    from SORBET.baselines import Pseudobulk, SubgraphLinear
    from SORBET.baselines import ShuffledCells, load_graphs, run_splits
    graphs = load_graphs('path/to/graphs/')
    learning_dir = 'path/to/learning/'
    key = 'asinh'  # any node data key stored in the graphs
    run_splits(Pseudobulk(key, C=0.1), graphs, learning_dir,
               'pseudobulk_mean', repeats=[0, 2, 5])
    run_splits(ShuffledCells(SubgraphLinear(key)), graphs, learning_dir,
               'subgraph_mean_shuffled')
"""
import os, glob, json
from typing import Dict, List, Optional

import numpy as np
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

def load_graphs(graphs_dirpath: str, graph_ids: Optional[List[str]] = None) -> Dict[str, object]:
    """Load the OmicsGraph files of a directory by graph ID.

    Args:
        graphs_dirpath: Directory of OmicsGraph files (see
            SORBET.data_handling.graph_files).
        graph_ids: Graph IDs (file names without extension) to load. By
            default, all graphs of the directory.

    Returns:
        Dictionary from graph ID to OmicsGraph, in graph_ids order (sorted by
        default).

    Raises:
        AssertionError: If graph_files rejects the directory.
        KeyError: If a requested graph ID has no file.
    """
    from ..data_handling import load_omicsgraph, graph_files
    fnames = {os.path.splitext(f)[0]: f for f in graph_files(graphs_dirpath)}
    graph_ids = sorted(fnames) if graph_ids is None else graph_ids
    return {gi: load_omicsgraph(os.path.join(graphs_dirpath, fnames[gi])) for gi in graph_ids}

def n_parameters(model):
    """Count the learned parameters of a fitted baseline.

    The count covers the coefficients and intercepts of logistic regressions
    and the trainable parameters of torch networks. They are looked up in the
    fitted attributes (names ending in an underscore), and those of a wrapped
    baseline are included. Clusterings and standardizations are not counted.

    Args:
        model: Fitted baseline.

    Returns:
        The number of parameters, or None if the baseline has none (for example
        Prior).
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
        # A wrapped baseline (ShuffledCells).
        elif hasattr(est, 'predict_proba_samples'):
            m = n_parameters(est)
            if m is not None: n += m; found = True
    return n if found else None

def write_train(perf_dirpath: str, fold: int, labs, preds, model):
    """Write the in-sample fit of one fold to train_<fold>.json.

    The JSON object has the keys train_auroc (None with a single class),
    train_data_loss (the mean log loss, with probabilities clipped to [1e-6, 1
    - 1e-6]), n_parameters (see n_parameters) and solver (the class name of the
    estimator).

    Args:
        perf_dirpath: Existing output directory.
        fold: Fold index.
        labs: Binary labels of the training graphs.
        preds: P(label 1) of the same graphs.
        model: Fitted baseline.
    """
    y, p = np.asarray(labs, int), np.clip(np.asarray(preds, float), 1e-6, 1 - 1e-6)
    with open(os.path.join(perf_dirpath, f'train_{fold}.json'), 'w') as ofile:
        json.dump({"train_auroc": auroc(y, p), "train_data_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
                   "n_parameters": n_parameters(model), "solver": type(model).__name__}, ofile)

def auroc(labels, probs):
    """Return the AUROC, or None when the labels have a single class.

    A single class can occur, for example, in a small test fold.

    Args:
        labels: Binary labels.
        probs: Scores or probabilities in the same order.
    """
    return float(roc_auc_score(labels, probs)) if len(set(map(int, labels))) > 1 else None

def fold_auroc(labels, probs) -> float:
    """Return the AUROC of one fold, or nan when the labels have a single class.

    The nan form of auroc, for lists of fold values that are averaged with
    numpy.nanmean.

    Args:
        labels: Binary labels.
        probs: Scores or probabilities in the same order.
    """
    value = auroc(labels, probs)
    return float("nan") if value is None else value

def clear_run(perf_dirpath: str, patterns=("split_*.json", "train_*.json"), *, exclude_graphs=()) -> int:
    """Remove the fold files of an earlier fit of a run.

    Call it once before the folds of a run are written. A fit that stops
    part-way then leaves fewer folds than the split has, which the readers
    report as an incomplete run. Without it the remaining folds of an
    earlier fit of the same name would be read as part of the new one.
    Other files of the directory (args.json and others) are kept.

    Args:
        perf_dirpath: The run directory (<repeat>/perf/<run>). It may not
            exist yet.
        patterns: Glob patterns of the files to remove.

    Returns:
        The number of files removed.
    """
    eligibility = os.path.join(perf_dirpath, 'eligibility.json')
    if exclude_graphs:
        from ..learning.experiment_management import atomic_json
        os.makedirs(perf_dirpath, exist_ok=True)
        atomic_json(eligibility, {"excluded": sorted(exclude_graphs)})
    elif os.path.exists(eligibility):
        os.remove(eligibility)
    removed = 0
    for pattern in patterns:
        for fpath in glob.glob(os.path.join(perf_dirpath, pattern)):
            os.remove(fpath); removed += 1
    return removed

def write_perf(perf_dirpath: str, fold: int, graph_ids, labs, preds, sub_ids=(), sub_labs=(), sub_probs=()):
    """Write the predictions of one fold to split_<fold>.json.

    The file holds a list of two entries:

        [[graph IDs, labels, probabilities, AUROC],
         [instance IDs, labels, probabilities, AUROC]]

    Instances are subgraphs, patches or cells. An AUROC is None (null in the
    file) when its labels have a single class. run_splits writes this layout
    for every baseline.

    Args:
        perf_dirpath: Output directory, created if missing.
        fold: Fold index.
        graph_ids: Graph IDs, written as strings.
        labs: Binary graph labels.
        preds: P(label 1) per graph.
        sub_ids: Instance IDs. Tuples are written as lists.
        sub_labs: Binary instance labels.
        sub_probs: P(label 1) per instance.
    """
    os.makedirs(perf_dirpath, exist_ok=True)
    with open(os.path.join(perf_dirpath, f'split_{fold}.json'), 'w') as ofile:
        json.dump([[list(map(str, graph_ids)), list(map(int, labs)), list(map(float, preds)), auroc(labs, preds)],
            [[list(si) if isinstance(si, (tuple, list)) else si for si in sub_ids], list(map(int, sub_labs)),
                list(map(float, sub_probs)), auroc(sub_labs, sub_probs)]], ofile)

def run_splits(baseline, graphs: Dict[str, object], learning_dirpath: str, output_dirname: str, repeats: Optional[List[int]] = None,
        exclude_graphs: List[str] = (), verbose: bool = True) -> Dict[int, List[float]]:
    """Fit and score a baseline on every fold of the saved splits.

    See the module docstring for the files written. For baselines with instance
    predictions, an instance ID is a pair ['<graph ID>.pt', anchor cell index].

    Args:
        baseline: Unfitted baseline, cloned for each fold.
        graphs: Dictionary from graph ID to graph (see load_graphs).
        learning_dirpath: Directory whose subdirectories named repeat_<index>
            each hold a split record (see
            SORBET.learning.load_data_split_record).
        output_dirname: Name of the output directory. Files are written to
            <repeat>/perf/<output_dirname>/.
        repeats: Repeat indices to run. By default, all.
        exclude_graphs: Graph IDs dropped from the training, validation and
            test sets.
        verbose: Whether to print the mean test AUROC of each repeat and of all
            folds.

    Returns:
        Dictionary from repeat index to a list with the test AUROC of each
        fold. A test fold with a single class gives nan (None in its JSON
        file). The printed means ignore nan.

    Raises:
        KeyError: If a split names a graph ID that is not in graphs.
    """
    from ..learning import load_data_split_record
    repeat_dirpaths = sorted(glob.glob(os.path.join(learning_dirpath, 'repeat_*')), key=lambda d: int(d.rsplit('_', 1)[-1]))
    if repeats is not None:
        repeat_dirpaths = [d for d in repeat_dirpaths if int(d.rsplit('_', 1)[-1]) in repeats]

    aurocs = dict()
    for repeat_dirpath in repeat_dirpaths:
        r = int(repeat_dirpath.rsplit('_', 1)[-1])
        split, split_record = load_data_split_record(repeat_dirpath)
        # The folds of an earlier fit of this run (see clear_run).
        clear_run(os.path.join(split_record.perf_dir, output_dirname), exclude_graphs=exclude_graphs)
        aurocs[r] = list()
        for fold, (train, val, test) in enumerate(split):
            train = [gi for gi in [*train, *val] if gi not in exclude_graphs]
            test = sorted(gi for gi in test if gi not in exclude_graphs)
            if not test:
                write_perf(os.path.join(split_record.perf_dir, output_dirname), fold, [], [], [])
                aurocs[r].append(np.nan)
                continue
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
