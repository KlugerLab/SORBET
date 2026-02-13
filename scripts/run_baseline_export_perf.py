#!/usr/bin/env python3
"""
Run baseline model for CosMx and export per-split predictions for fail-case analysis.

Usage:
  # From repo root, with data already at data/CosMx/graphs and subgraph masks present:
  python scripts/run_baseline_export_perf.py \
    --graphs_dir data/CosMx/graphs \
    --output_dir outputs/cosmx_training \
    --subgraph_masks data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p \
    --normalization_key mnn \
    --n_evals 8 \
    --splits 0

  # Run all splits for one repeat (longer); stage-2 KNeighbors runs only when >= 2 splits:
  python scripts/run_baseline_export_perf.py \
    --graphs_dir data/CosMx/graphs \
    --output_dir outputs/cosmx_training \
    --subgraph_masks data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p \
    --normalization_key mnn

  Optional: pip install torch-scatter (matching your PyTorch/CUDA) to speed up pooling and remove the fallback warning.
"""
import os
import sys
import json
import argparse

# Run from project root
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import importlib.util
import warnings

import numpy as np
import SORBET.data_handling as data_handling
import SORBET.learning as learning

# Suppress torch-scatter fallback warning (PyG uses slower path if torch-scatter not installed)
warnings.filterwarnings("ignore", message=".*torch-scatter.*")


def extract_model_hyperparam_space(parameters_file):
    """Mirror of 1_1_fit_model.extract_model_hyperparam_space."""
    params = json.load(open(parameters_file))
    hyperparams = {
        "epochs": params.get("epochs", np.linspace(5, 100, 20, dtype=int).tolist()),
        "learning_rate": params.get("learning_rate", [1e-3]),
        "batch_size": params.get("batch_size", [64]),
        "restarts": params.get("restarts", [1]),
        "in_linear_channels": params.get("in_linear_channels", [32]),
        "conv_channels": params.get("conv_channels", [32, 32, 32]),
        "embedding_linear_channels": params.get("embedding_linear_channels", [32]),
        "out_linear_channels": params.get("out_linear_channels", [32]),
        "dropout": params.get("dropout", [0.1, 0.3, 0.5]),
        "l1_penalty": params.get("l1_penalty", [0.0]),
        "topk_pooling": params.get("topk_pooling", [0.0]),
        "pooling_fn": params.get("pooling_fn", ["global_max"]),
    }
    is_set_model = params.get("is_set_model", True)
    input_dims = params["input_dims"]
    random_seed = params.get("random_seed", 42)
    return hyperparams, is_set_model, input_dims, random_seed


def setup_folds(graphs_dirpath: str, output_dirpath: str, n_folds: int = 5, n_repeats: int = 10):
    """Create repeat dirs and data_split.json (mirror of 1_0_setup_model)."""
    graph_label_map = {}
    for fname in os.listdir(graphs_dirpath):
        if not fname.endswith(".h5py"):
            continue
        graph_id = os.path.splitext(fname)[0]
        g = data_handling.load_omicsgraph(os.path.join(graphs_dirpath, fname))
        lab = g.graph_label
        graph_label_map[graph_id] = int(np.asarray(lab).flat[0])
    for repeat in range(n_repeats):
        split = []
        for train, val, test in learning.stratified_kfold_split(
            graph_label_map, n_folds, include_validation=True
        ):
            split.append([train, val, test])
        repeat_dir = os.path.join(output_dirpath, f"repeat_{repeat}")
        os.makedirs(repeat_dir, exist_ok=True)
        learning.create_data_split_record(split, repeat_dir)


def _run_stage2_knn_and_save(perf_dir: str) -> None:
    """Run stage-2 KNeighbors (leave-one-split-out), save models and summary to perf_dir."""
    spec = importlib.util.spec_from_file_location(
        "two_stage", os.path.join(ROOT, "scripts", "two_stage_graph_readout.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.run_stage2_knn_and_save(perf_dir)


def infer_input_dims(graphs_dirpath: str) -> int:
    """Load first graph and return number of features (markers)."""
    for fname in sorted(os.listdir(graphs_dirpath)):
        if not fname.endswith(".h5py"):
            continue
        g = data_handling.load_omicsgraph(os.path.join(graphs_dirpath, fname))
        markers, data = g.get_node_data("mnn" if "mnn" in g.get_node_data_types() else None)
        return data.shape[1]
    raise FileNotFoundError(f"No .h5py graph found in {graphs_dirpath}")


def main():
    parser = argparse.ArgumentParser(description="Run baseline and export perf JSON for fail-case analysis")
    parser.add_argument("--graphs_dir", default="data/CosMx/graphs", help="Directory of OmicsGraph .h5py files")
    parser.add_argument("--output_dir", default="outputs/cosmx_training", help="Experiment root (e.g. contains repeat_0/)")
    parser.add_argument("--subgraph_masks", default="data/CosMx/subgraph_masks/microenvironment_Mean.S100B_10_50_0.p",
                        help="Path to subgraph masks .p file")
    parser.add_argument("--normalization_key", default="mnn", help="Key used in fit (e.g. mnn, to-range, z-normalize)")
    parser.add_argument("--params_file", default=None, help="JSON params file; if not set, uses cosmx_baseline_params.json and infers input_dims")
    parser.add_argument("--repeat", type=int, default=0, help="Which repeat to run (must already exist from 1_0_setup_model)")
    parser.add_argument("--splits", type=str, default=None, help="Comma-separated split indices (e.g. 0,1) or 'all'")
    parser.add_argument("--n_evals", type=int, default=25, help="Number of hyperparameter evaluations per split")
    parser.add_argument("--output_dirname", default=None, help="Subdir under perf/ for this run (default: base_run)")
    parser.add_argument("--pooling_fn", default=None, help="Force pooling (e.g. global_mean, attention_simple, spanorm); overrides params")
    parser.add_argument("--stage2_readout", default="knn", choices=("knn", "none"), help="After exporting perf, run stage-2 KNeighbors and save (default: knn)")
    parser.add_argument("--ray_temp_dir", default=None, help="Ray temp dir (use unique dir per process when running multiple in parallel)")
    opts = parser.parse_args()

    graphs_dirpath = os.path.abspath(opts.graphs_dir)
    output_dirpath = os.path.abspath(opts.output_dir)
    repeat_dir = os.path.join(output_dirpath, f"repeat_{opts.repeat}")
    if not os.path.isdir(repeat_dir):
        print(f"Creating folds and repeat dir: {repeat_dir}")
        os.makedirs(output_dirpath, exist_ok=True)
        setup_folds(graphs_dirpath, output_dirpath, n_folds=5, n_repeats=opts.repeat + 1)

    split, split_record = learning.load_data_split_record(repeat_dir)
    params_file = opts.params_file
    if params_file is None:
        params_file = os.path.join(ROOT, "scripts", "cosmx_baseline_params.json")
    with open(params_file) as f:
        params = json.load(f)
    # Always infer input_dims from data when graphs exist, so we match actual feature dimension
    input_dims = infer_input_dims(graphs_dirpath)
    params["input_dims"] = input_dims

    subgraphs_masks_fpath = os.path.abspath(opts.subgraph_masks)
    if not os.path.isfile(subgraphs_masks_fpath):
        raise FileNotFoundError(f"Subgraph masks not found: {subgraphs_masks_fpath}")

    subgraphs_dirpath = learning.preprocess_subgraphs_for_torch(
        graphs_dirpath, subgraphs_masks_fpath, normalization_key=opts.normalization_key, progressbar=True
    )
    subgraphs_dirpath = os.path.abspath(subgraphs_dirpath)

    if opts.splits is None or opts.splits.strip() == "":
        split_indices = list(range(len(split)))
    elif opts.splits.strip().lower() == "all":
        split_indices = list(range(len(split)))
    else:
        split_indices = [int(x) for x in opts.splits.split(",")]

    hyperparam_search_space, is_set_model, _, random_seed = extract_model_hyperparam_space(params_file)
    if opts.pooling_fn is not None:
        hyperparam_search_space["pooling_fn"] = [opts.pooling_fn]
    model_type = learning.GCNSorbetBase
    output_dirname = opts.output_dirname or "base_run"
    output_perf_dir = os.path.join(split_record.perf_dir, output_dirname)
    os.makedirs(output_perf_dir, exist_ok=True)

    for idx in split_indices:
        train, val, test = split[idx]
        results = learning.hyperparameter_optimization(
            [[train, val, test]], ROOT, subgraphs_dirpath, subgraphs_masks_fpath, input_dims,
            model_type, hyperparam_search_space, set_model=is_set_model, num_model_evals=opts.n_evals,
            n_cpus=8, n_gpus=min(1, __import__("torch").cuda.device_count()), allow_fractional=1.0, random_seed=random_seed,
            ray_temp_dir=opts.ray_temp_dir
        )
        dataset = [
            learning.TorchOmicsDataset(ROOT, subgraphs_dirpath, subgraphs_masks_fpath, split=train),
            learning.TorchOmicsDataset(ROOT, subgraphs_dirpath, subgraphs_masks_fpath, split=val),
            learning.TorchOmicsDataset(ROOT, subgraphs_dirpath, subgraphs_masks_fpath, split=test),
        ]
        best_config = results.get_best_result(metric="auroc", mode="max").config
        train_params, model_structure = learning.get_model_and_training_specifications(
            best_config, model_type, input_dims, random_seed
        )
        train_params["validate_step"] = train_params["epochs"] - 2
        model, (preds, labels), scores, train_loss, val_loss = learning.train_model(
            model_type, model_structure, dataset, **train_params, print_lvl=0, random_seed=random_seed, progressbar=True
        )
        from collections import defaultdict
        from sklearn.metrics import roc_auc_score
        _preds_dct, _labs_dct = defaultdict(list), {}
        for sgi, pi, li in zip(
            [os.path.splitext(n)[0] for n in dataset[-1].processed_file_names], preds, labels
        ):
            gi = sgi.split("_sg_")[0]
            _preds_dct[gi].append(float(pi))
            _labs_dct[gi] = int(li)
        graph_ids = sorted(_preds_dct.keys())
        graph_labels = [_labs_dct[gi] for gi in graph_ids]
        graph_preds_mean = [np.mean(_preds_dct[gi]) for gi in graph_ids]
        graph_preds_median = [np.median(_preds_dct[gi]) for gi in graph_ids]
        graph_preds_max = [np.max(_preds_dct[gi]) for gi in graph_ids]
        auroc_mean = roc_auc_score(graph_labels, graph_preds_mean)
        auroc_median = roc_auc_score(graph_labels, graph_preds_median)
        auroc_max = roc_auc_score(graph_labels, graph_preds_max)
        subgraph_ids = [os.path.splitext(n)[0] for n in dataset[-1].processed_file_names]
        payload = [
            [graph_ids, graph_labels, graph_preds_mean, auroc_mean],
            [subgraph_ids, list(map(int, labels)), list(map(float, preds)), roc_auc_score(labels, preds)],
        ]
        payload.append({
            "combination": {
                "median": [graph_preds_median, auroc_median],
                "max": [graph_preds_max, auroc_max],
            }
        })
        with open(os.path.join(output_perf_dir, f"split_{idx}.json"), "w") as ofile:
            json.dump(payload, ofile)
        print(f"Split {idx} graph AUROC (mean): {auroc_mean:.4f} (median): {auroc_median:.4f} (max): {auroc_max:.4f}")

    # Summary: split-wise and mean ± std
    aurocs_mean, aurocs_median, aurocs_max = [], [], []
    for idx in split_indices:
        with open(os.path.join(output_perf_dir, f"split_{idx}.json")) as f:
            data = json.load(f)
        aurocs_mean.append(data[0][3])
        if len(data) > 2 and isinstance(data[2], dict) and "combination" in data[2]:
            aurocs_median.append(data[2]["combination"]["median"][1])
            aurocs_max.append(data[2]["combination"]["max"][1])
    aurocs_mean = np.array(aurocs_mean)
    aurocs_median = np.array(aurocs_median) if aurocs_median else aurocs_mean
    aurocs_max = np.array(aurocs_max) if aurocs_max else aurocs_mean
    print(f"Graph AUROC mean ± std: mean = {np.mean(aurocs_mean):.4f} ± {np.std(aurocs_mean):.4f}, "
          f"median = {np.mean(aurocs_median):.4f} ± {np.std(aurocs_median):.4f}, "
          f"max = {np.mean(aurocs_max):.4f} ± {np.std(aurocs_max):.4f}")

    if opts.stage2_readout == "knn" and len(split_indices) >= 2:
        _run_stage2_knn_and_save(output_perf_dir)
    elif opts.stage2_readout == "knn" and len(split_indices) < 2:
        print("Stage-2 KNeighbors skipped: need at least 2 splits (use --splits 0,1 or all).")

    print(f"Perf JSONs written to: {output_perf_dir}")
    print("Use notebooks/explore_fail_cases_and_improvement_tests.ipynb with experiment_dir =", repeat_dir, "and perf_subdir =", output_dirname)


if __name__ == "__main__":
    main()
