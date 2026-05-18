#!/usr/bin/env python3
"""
Run baseline model for CosMx and export per-split predictions for fail-case analysis.

Supports --no_validation (use data_split_no_val.json), --fixed_config (skip HPO),
--stochastic_anchors (compute masks on the fly with --marker, --n_subgraphs;
  use --stochastic_unrestricted for sampling with replacement and overlap).

Usage:
  python scripts/run_baseline_export_perf.py \\
    --graphs_dir data/CosMx/graphs_qc --output_dir outputs/... \\
    --subgraph_masks data/CosMx/subgraph_masks/....p \\
    --normalization_key spanorm_to_range --no_validation --fixed_config scripts/fixed_configs/....json

  # Option B (stochastic anchors, one draw per split):
  python scripts/run_baseline_export_perf.py \\
    --graphs_dir data/CosMx/graphs_qc --output_dir outputs/... \\
    --stochastic_anchors --marker Mean.S100B --n_subgraphs 20 --stochastic_unrestricted \\
    --no_validation --fixed_config scripts/fixed_configs/....json
"""
import os
import sys
import json
import argparse
import tempfile
import pickle
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import importlib.util
import warnings

import numpy as np
import torch
import SORBET.learning as learning
import SORBET.learning.soft_labels as soft_labels
from SORBET.data_handling.graph_model import load_omicsgraph
from SORBET.data_handling.subgraph_extraction import subgraph_extraction
from SORBET.data_handling.subgraph_extraction_utils import (
    compute_overlap_edges,
    dump_subgraph_masking_record,
    get_multiscale_subgraph_masking,
    get_subgraphs_from_dataset,
    load_subgraph_masking_record,
)
from SORBET.learning.experiment_management import _get_directory_structure
from SORBET.learning.eval_utils import summarize_graph_predictions
from SORBET.learning.train import _training_hyperparamters_types

warnings.filterwarnings("ignore", message=".*torch-scatter.*")


_SEARCH_SPACE_EXTRA_KEYS = {"input_dims", "is_set_model", "random_seed", "use_soft_labels"}


def validate_search_space_params(params, model_type):
    """Fail fast on search-space keys that are not wired into the current stack."""
    if "subgraph_loss_type" in params:
        raise ValueError(
            "subgraph_loss_type is present in the search space but is not wired into the current HPO/training path. "
            "Remove it from the search params JSON for this pipeline."
        )
    model_spec = model_type.get_model_specification()
    training_keys = {name for name, _, _ in _training_hyperparamters_types}
    serializable_keys = set(model_spec.model_serializable_parameters)
    non_serializable_keys = {name for name, _, _ in model_spec.model_non_serializable_parameters}
    supported = training_keys | serializable_keys | non_serializable_keys | _SEARCH_SPACE_EXTRA_KEYS
    unknown = sorted(set(params) - supported)
    if unknown:
        raise ValueError(
            f"Unsupported search-space keys for {model_type.__name__}: {unknown}. "
            "Every searched key must be wired into train_params, model_structure, or an explicit runner passthrough."
        )


def extract_model_hyperparam_space(parameters_file, model_type=None, validate=False):
    """Mirror of 1_1_fit_model.extract_model_hyperparam_space."""
    params = json.load(open(parameters_file))
    if validate:
        if model_type is None:
            raise ValueError("validate=True requires model_type.")
        validate_search_space_params(params, model_type)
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
    for opt_key in (
        "graph_loss_weight",
        "uncertainty_weighting",
        "aggregation_mode",
        "dispersion_scale",
        "subgraph_attention",
        "uncertainty_head",
        "multi_scale",
        "conv_type",
        "block",
        "label_smoothing",
        "use_soft_labels",
    ):
        if opt_key in params:
            hyperparams[opt_key] = params[opt_key]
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
        g = load_omicsgraph(os.path.join(graphs_dirpath, fname))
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


def infer_input_dims(graphs_dirpath: str, normalization_key: str = "mnn") -> int:
    """Load first graph and return number of features (markers)."""
    for fname in sorted(os.listdir(graphs_dirpath)):
        if not fname.endswith(".h5py"):
            continue
        g = load_omicsgraph(os.path.join(graphs_dirpath, fname))
        keys = g.get_node_data_types()
        key = normalization_key if normalization_key in keys else (keys[0] if keys else None)
        if key is None:
            continue
        markers, data = g.get_node_data(key)
        return data.shape[1]
    raise FileNotFoundError(f"No .h5py graph found in {graphs_dirpath}")


def _graph_id_for_subgraph(subgraph_id: str, graph_ids: set[str]) -> str | None:
    """Resolve a subgraph id back to its graph id using the mask mapping ids."""
    if "_sg_" in subgraph_id:
        candidate = subgraph_id.split("_sg_", 1)[0]
        if candidate in graph_ids:
            return candidate
    for suffix in ("_whole_graph_0",):
        if subgraph_id.endswith(suffix):
            candidate = subgraph_id[: -len(suffix)]
            if candidate in graph_ids:
                return candidate
    matches = [gid for gid in graph_ids if subgraph_id.startswith(f"{gid}_")]
    if len(matches) == 1:
        return matches[0]
    return None


def _apply_graph_label_permutation(
    subgraphs_dirpath: str,
    subgraphs_masks_fpath: str,
    split_graph_ids: list[str],
    random_state: int,
) -> dict[str, int]:
    """Permute graph labels within one split's processed torch subgraphs.

    This is a reviewer null-control hook. It mutates only the temporary
    per-split `.pt` files created by this runner, never the source graphs.
    """
    subgraph_masking = load_subgraph_masking_record(subgraphs_masks_fpath)
    graph_ids = [gid for gid in sorted(set(split_graph_ids)) if gid in subgraph_masking.subgraph_mapping]
    if len(graph_ids) < 2:
        raise ValueError("Need at least two graph ids to apply graph-label permutation.")

    label_by_graph: dict[str, int] = {}
    for graph_id in graph_ids:
        subgraph_ids = subgraph_masking.subgraph_mapping.get(graph_id, [])
        first_path = next(
            (Path(subgraphs_dirpath) / f"{sid}.pt" for sid in subgraph_ids if (Path(subgraphs_dirpath) / f"{sid}.pt").is_file()),
            None,
        )
        if first_path is None:
            continue
        data = torch.load(first_path, weights_only=False)
        label_by_graph[graph_id] = int(np.asarray(data.y.detach().cpu()).flat[0])
    if len(label_by_graph) < 2:
        raise ValueError("Could not resolve enough graph labels for permutation.")

    rng = np.random.default_rng(random_state)
    ordered_graphs = sorted(label_by_graph)
    labels = np.array([label_by_graph[gid] for gid in ordered_graphs], dtype=int)
    for _ in range(10):
        permuted = rng.permutation(labels)
        if not np.array_equal(permuted, labels):
            break
    permutation = {gid: int(label) for gid, label in zip(ordered_graphs, permuted)}

    graph_id_set = set(subgraph_masking.subgraph_mapping)
    changed = 0
    for pt_path in Path(subgraphs_dirpath).glob("*.pt"):
        subgraph_id = pt_path.stem
        graph_id = _graph_id_for_subgraph(subgraph_id, graph_id_set)
        if graph_id not in permutation:
            continue
        data = torch.load(pt_path, weights_only=False)
        data.y = torch.tensor(permutation[graph_id], dtype=torch.long)
        torch.save(data, pt_path)
        changed += 1
    if changed == 0:
        raise ValueError("Graph-label permutation did not update any processed subgraphs.")
    return permutation


def _compute_stochastic_masks(
    graphs_dirpath: str,
    marker: str,
    n_subgraphs: int,
    unrestricted: bool,
    random_state: int,
    require_1hop_median: bool = False,
) -> str:
    """Compute subgraph masks with weighted sampling (optionally unrestricted). Returns path to .p file."""
    method = "microenvironment_weighted_unrestricted" if unrestricted else "microenvironment_weighted"
    extraction_args = {
        "marker": marker,
        "k": 10,
        "minimum_size": 50,
        "n_subgraphs": n_subgraphs,
        "random_state": random_state,
    }
    if unrestricted:
        extraction_args["require_1hop_median"] = require_1hop_median
    extraction_fn = lambda g: subgraph_extraction(g, method, extraction_args)
    subgraph_masking = get_subgraphs_from_dataset(graphs_dirpath, extraction_fn)
    fd, path = tempfile.mkstemp(suffix=".p", prefix="stochastic_masks_")
    os.close(fd)
    dump_subgraph_masking_record(subgraph_masking, path)
    return path


def _compute_multiscale_masks(
    graphs_dirpath: str,
    marker: str,
    random_state: int,
    scale0_k: int = 5,
    scale0_n: int = 10,
    scale1_k: int = 10,
    scale1_n: int = 10,
) -> str:
    """Compute two-scale subgraph masks (scale0: k=scale0_k n=scale0_n, scale1: k=scale1_k n=scale1_n). Returns path to .p file."""
    extraction_configs = [
        {"method": "microenvironment_weighted_unrestricted", "marker": marker, "k": scale0_k, "minimum_size": 50, "n_subgraphs": scale0_n, "random_state": random_state},
        {"method": "microenvironment_weighted_unrestricted", "marker": marker, "k": scale1_k, "minimum_size": 50, "n_subgraphs": scale1_n, "random_state": random_state + 1},
    ]
    subgraph_masking = get_multiscale_subgraph_masking(graphs_dirpath, extraction_configs)
    fd, path = tempfile.mkstemp(suffix=".p", prefix="multiscale_masks_")
    os.close(fd)
    dump_subgraph_masking_record(subgraph_masking, path)
    return path


def main():
    parser = argparse.ArgumentParser(description="Run baseline and export perf JSON")
    parser.add_argument("--graphs_dir", default="data/CosMx/graphs", help="Directory of OmicsGraph .h5py files")
    parser.add_argument("--output_dir", default="outputs/cosmx_training", help="Experiment root (e.g. contains repeat_0/)")
    parser.add_argument("--subgraph_masks", default=None, help="Path to subgraph masks .p file (omit when using --stochastic_anchors)")
    parser.add_argument("--normalization_key", default="mnn", help="Key used in fit (e.g. spanorm_to_range)")
    parser.add_argument("--params_file", default=None, help="JSON params file; if not set, uses cosmx_baseline_params.json")
    parser.add_argument("--repeat", type=int, default=0, help="Which repeat to run")
    parser.add_argument("--splits", type=str, default=None, help="Comma-separated split indices or 'all'")
    parser.add_argument("--n_evals", type=int, default=25, help="Number of hyperparameter evaluations per split (ignored if --fixed_config)")
    parser.add_argument("--output_dirname", default=None, help="Subdir under perf/ for this run (default: base_run)")
    parser.add_argument("--pooling_fn", default=None, help="Force pooling (e.g. set2set); overrides params")
    parser.add_argument("--stage2_readout", default="knn", choices=("knn", "none"))
    parser.add_argument("--ray_temp_dir", default=None)
    parser.add_argument("--no_validation", action="store_true", help="Use data_split_no_val.json; train on train, test on test")
    parser.add_argument("--fixed_config", default=None, help="Path to fixed config JSON (skip HPO)")
    parser.add_argument("--pos_weight", type=float, default=None, help="Pos weight for loss (merged into fixed config if given)")
    parser.add_argument("--stochastic_anchors", action="store_true", help="Compute masks per split with --marker and --n_subgraphs")
    parser.add_argument("--marker", default="Mean.S100B", help="Marker for stochastic anchor sampling")
    parser.add_argument("--n_subgraphs", type=int, default=20, help="Target subgraphs per graph for stochastic sampling")
    parser.add_argument("--stochastic_unrestricted", action="store_true", help="Use unrestricted sampling (with replacement, overlap)")
    parser.add_argument("--require_1hop_median", action="store_true", help="Unrestricted only: require 1-hop median marker >= T (default False)")
    parser.add_argument("--multi_scale", action="store_true", help="Use two-scale masks (scale0 k=5 n=10, scale1 k=10 n=10) for multi_scale model")
    parser.add_argument("--permute_labels", default="none", choices=("none", "graph"), help="Reviewer null control: permute graph labels within each split's temporary torch subgraphs.")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader num_workers (0 to avoid shm issues)")
    parser.add_argument("--sample_mapping", default=None, help="CSV for FOV->CPID (optional, for soft labels)")
    parser.add_argument("--clinical_metadata", default=None, help="CSV with CPID, BEST_RESPONSE_BY_SCAN (optional, for soft labels)")
    parser.add_argument("--n_dropout_passes", type=int, default=1, help="Eval: number of dropout passes for variance weighting (default 1)")
    parser.add_argument("--search_only", action="store_true", help="Validation-only search mode: select configs on data_split.json and write validation summaries only.")
    opts = parser.parse_args()

    graphs_dirpath = os.path.abspath(opts.graphs_dir)
    output_dirpath = os.path.abspath(opts.output_dir)
    repeat_dir = os.path.join(output_dirpath, f"repeat_{opts.repeat}")
    use_stochastic = opts.stochastic_anchors
    use_multiscale = getattr(opts, "multi_scale", False)
    use_no_val = opts.no_validation
    use_fixed = opts.fixed_config is not None
    use_search_only = opts.search_only
    if use_no_val and not use_fixed:
        raise ValueError("--no_validation is only supported with --fixed_config (avoids train-test leak from using test as val).")
    if use_search_only and use_no_val:
        raise ValueError("--search_only uses data_split.json and cannot be combined with --no_validation.")

    if use_no_val:
        no_val_path = os.path.join(repeat_dir, "data_split_no_val.json")
        if not os.path.isfile(no_val_path):
            raise FileNotFoundError(f"No-validation split not found: {no_val_path}. Create with experiment script (--create_splits_only).")
        with open(no_val_path) as f:
            split = json.load(f)  # list of [train, test]; no val to avoid train-test leak
        record = _get_directory_structure(repeat_dir)
        record.data_split = split
    else:
        if not os.path.isdir(repeat_dir):
            os.makedirs(output_dirpath, exist_ok=True)
            setup_folds(graphs_dirpath, output_dirpath, n_folds=5, n_repeats=opts.repeat + 1)
        split, record = learning.load_data_split_record(repeat_dir)

    params_file = opts.params_file or os.path.join(ROOT, "scripts", "cosmx_baseline_params.json")
    if not os.path.isfile(params_file):
        params_file = os.path.join(ROOT, "scripts", "cosmx_baseline_params.json")
    with open(params_file) as f:
        params = json.load(f)
    input_dims = infer_input_dims(graphs_dirpath, opts.normalization_key)
    params["input_dims"] = input_dims

    if opts.splits is None or opts.splits.strip() == "":
        split_indices = list(range(len(split)))
    elif opts.splits.strip().lower() == "all":
        split_indices = list(range(len(split)))
    else:
        split_indices = [int(x) for x in opts.splits.split(",")]

    model_type = learning.GCNSorbetBase
    hyperparam_search_space, is_set_model, _, random_seed = extract_model_hyperparam_space(
        params_file, model_type=model_type, validate=use_search_only
    )
    if opts.pooling_fn is not None:
        hyperparam_search_space["pooling_fn"] = [opts.pooling_fn]
    output_dirname = opts.output_dirname or "base_run"
    output_perf_dir = os.path.join(record.perf_dir, output_dirname)
    os.makedirs(output_perf_dir, exist_ok=True)
    ray_storage_dir = os.path.join(record.ray_dir, output_dirname)
    os.makedirs(ray_storage_dir, exist_ok=True)

    def split_outputs_exist(split_idx: int) -> bool:
        best_config_path = os.path.join(output_perf_dir, f"split_{split_idx}_best_config.json")
        if use_search_only:
            return os.path.isfile(best_config_path) and os.path.isfile(
                os.path.join(output_perf_dir, f"split_{split_idx}_validation_summary.json")
            )
        return os.path.isfile(best_config_path) and os.path.isfile(
            os.path.join(output_perf_dir, f"split_{split_idx}.json")
        )

    fixed_configs = None
    if use_fixed:
        with open(opts.fixed_config) as f:
            cfg = json.load(f)
        if use_search_only and "subgraph_loss_type" in cfg:
            raise ValueError(
                "subgraph_loss_type is present in the fixed config but is not wired into the current HPO/training path. "
                "Do not use it in search_only mode."
            )
        if opts.pos_weight is not None:
            cfg["pos_weight"] = opts.pos_weight
        if opts.pooling_fn is not None:
            cfg["pooling_fn"] = opts.pooling_fn
        fixed_configs = [cfg]

    graph_soft_labels = None
    if opts.sample_mapping and opts.clinical_metadata:
        graph_soft_labels = soft_labels.load_graph_soft_labels(graphs_dirpath, opts.sample_mapping, opts.clinical_metadata)
        if not graph_soft_labels:
            graph_soft_labels = None

    # Use output_dir for preprocessed subgraphs to avoid filling /tmp when many jobs run in parallel
    subgraphs_temp_base = os.path.join(opts.output_dir, "_subgraphs_tmp")
    for idx in split_indices:
        if split_outputs_exist(idx):
            print(f"Skipping split {idx}: existing artifacts found in {output_perf_dir}")
            continue
        if use_no_val:
            train_ids, test_ids = split[idx]
            val_ids = None  # no validation set; avoid using test as val (train-test leak)
        else:
            train_ids, val_ids, test_ids = split[idx]
        masks_path_to_remove = None
        subgraphs_dirpath_for_split = os.path.join(
            subgraphs_temp_base, f"{opts.output_dirname or 'base'}_r{opts.repeat}_split{idx}"
        )
        os.makedirs(subgraphs_dirpath_for_split, exist_ok=True)
        if use_multiscale:
            seed = opts.repeat * 1000 + idx
            masks_path = _compute_multiscale_masks(graphs_dirpath, opts.marker, seed)
            subgraph_masking = load_subgraph_masking_record(masks_path)
            overlap_dict = compute_overlap_edges(subgraph_masking)
            overlap_basename = "overlap_edges_" + os.path.splitext(os.path.basename(masks_path))[0] + ".p"
            overlap_path = os.path.join(os.path.dirname(masks_path), overlap_basename)
            with open(overlap_path, "wb") as f:
                pickle.dump(overlap_dict, f)
            overlap_path_to_remove = overlap_path
            subgraphs_dirpath = learning.preprocess_subgraphs_for_torch(
                graphs_dirpath, masks_path, normalization_key=opts.normalization_key,
                subgraphs_dirpath=subgraphs_dirpath_for_split, progressbar=True
            )
            subgraphs_dirpath = os.path.abspath(subgraphs_dirpath)
            subgraphs_masks_fpath = masks_path
            masks_path_to_remove = masks_path
        elif use_stochastic:
            seed = opts.repeat * 1000 + idx
            masks_path = _compute_stochastic_masks(
                graphs_dirpath, opts.marker, opts.n_subgraphs, opts.stochastic_unrestricted, seed,
                require_1hop_median=getattr(opts, "require_1hop_median", False),
            )
            # Write overlap edges for subgraph_gnn poolers (same convention as load_overlap_edges_for_masks).
            subgraph_masking = load_subgraph_masking_record(masks_path)
            overlap_dict = compute_overlap_edges(subgraph_masking)
            overlap_basename = "overlap_edges_" + os.path.splitext(os.path.basename(masks_path))[0] + ".p"
            overlap_path = os.path.join(os.path.dirname(masks_path), overlap_basename)
            with open(overlap_path, "wb") as f:
                pickle.dump(overlap_dict, f)
            overlap_path_to_remove = overlap_path
            subgraphs_dirpath = learning.preprocess_subgraphs_for_torch(
                graphs_dirpath, masks_path, normalization_key=opts.normalization_key,
                subgraphs_dirpath=subgraphs_dirpath_for_split, progressbar=True
            )
            subgraphs_dirpath = os.path.abspath(subgraphs_dirpath)
            subgraphs_masks_fpath = masks_path
            masks_path_to_remove = masks_path
        else:
            subgraphs_masks_fpath = os.path.abspath(opts.subgraph_masks)
            if not os.path.isfile(subgraphs_masks_fpath):
                raise FileNotFoundError(f"Subgraph masks not found: {subgraphs_masks_fpath}")
            subgraphs_dirpath = learning.preprocess_subgraphs_for_torch(
                graphs_dirpath, subgraphs_masks_fpath, normalization_key=opts.normalization_key,
                subgraphs_dirpath=subgraphs_dirpath_for_split, progressbar=True
            )
            subgraphs_dirpath = os.path.abspath(subgraphs_dirpath)
            overlap_path_to_remove = None

        label_permutation = None
        if opts.permute_labels == "graph":
            split_graph_ids = list(train_ids) + list(test_ids)
            if val_ids is not None:
                split_graph_ids += list(val_ids)
            label_permutation = _apply_graph_label_permutation(
                subgraphs_dirpath,
                subgraphs_masks_fpath,
                split_graph_ids=split_graph_ids,
                random_state=opts.repeat * 1000 + idx,
            )

        if use_fixed:
            if use_no_val:
                best_config = fixed_configs[0]
                best_result = None
            else:
                ray_run_config_kwargs = {
                    "verbose": 1,
                    "name": f"{output_dirname}_split_{idx}",
                    "storage_path": ray_storage_dir,
                }
                results = learning.hyperparameter_optimization(
                    [[train_ids, val_ids, test_ids]], ROOT, subgraphs_dirpath, subgraphs_masks_fpath, input_dims,
                    model_type, hyperparam_search_space, set_model=is_set_model, num_model_evals=1,
                    n_cpus=1, n_gpus=min(1, __import__("torch").cuda.device_count()), allow_fractional=1.0,
                    random_seed=random_seed, ray_temp_dir=opts.ray_temp_dir,
                    fixed_configs=fixed_configs, use_early_stopping=False, graph_soft_labels=graph_soft_labels,
                    selection_metric=("graph_auroc" if use_search_only else "auroc"),
                    ray_run_config_kwargs=ray_run_config_kwargs,
                )
                best_result = results.get_best_result(metric=("graph_auroc" if use_search_only else "auroc"), mode="max")
                best_config = best_result.config
                best_config = fixed_configs[best_config["_config_idx"]]
        else:
            ray_run_config_kwargs = {
                "verbose": 1,
                "name": f"{output_dirname}_split_{idx}",
                "storage_path": ray_storage_dir,
            }
            results = learning.hyperparameter_optimization(
                [[train_ids, val_ids, test_ids]], ROOT, subgraphs_dirpath, subgraphs_masks_fpath, input_dims,
                model_type, hyperparam_search_space, set_model=is_set_model, num_model_evals=opts.n_evals,
                n_cpus=8, n_gpus=min(1, __import__("torch").cuda.device_count()), allow_fractional=1.0,
                random_seed=random_seed, ray_temp_dir=opts.ray_temp_dir, graph_soft_labels=graph_soft_labels,
                use_early_stopping=(not use_search_only),
                selection_metric=("graph_auroc" if use_search_only else "auroc"),
                ray_run_config_kwargs=ray_run_config_kwargs,
            )
            best_result = results.get_best_result(metric=("graph_auroc" if use_search_only else "auroc"), mode="max")
            best_config = best_result.config

        with open(os.path.join(output_perf_dir, f"split_{idx}_best_config.json"), "w") as ofile:
            json.dump(best_config, ofile)

        if use_search_only:
            if best_result is None:
                raise ValueError("--search_only requires validation-based selection and cannot be used with --no_validation.")
            metrics = getattr(best_result, "metrics", {}) or {}
            validation_summary = {
                "repeat": opts.repeat,
                "split_idx": idx,
                "mode": "search_only",
                "selection_metric": "graph_auroc",
                "best_validation_graph_auroc": float(metrics.get("graph_auroc", float("nan"))),
                "best_validation_subgraph_auroc": float(metrics.get("auroc", float("nan"))),
                "best_config": best_config,
            }
            with open(os.path.join(output_perf_dir, f"split_{idx}_validation_summary.json"), "w") as ofile:
                json.dump(validation_summary, ofile)
            print(
                f"Split {idx} validation graph AUROC: {validation_summary['best_validation_graph_auroc']:.4f} "
                f"(subgraph: {validation_summary['best_validation_subgraph_auroc']:.4f})"
            )
            if masks_path_to_remove and os.path.isfile(masks_path_to_remove):
                try:
                    os.remove(masks_path_to_remove)
                except Exception:
                    pass
            if overlap_path_to_remove and os.path.isfile(overlap_path_to_remove):
                try:
                    os.remove(overlap_path_to_remove)
                except Exception:
                    pass
            continue

        if use_no_val:
            dataset = [
                learning.TorchOmicsDataset(ROOT, subgraphs_dirpath, subgraphs_masks_fpath, split=train_ids),
                learning.TorchOmicsDataset(ROOT, subgraphs_dirpath, subgraphs_masks_fpath, split=test_ids),
            ]
        else:
            dataset = [
                learning.TorchOmicsDataset(ROOT, subgraphs_dirpath, subgraphs_masks_fpath, split=train_ids),
                learning.TorchOmicsDataset(ROOT, subgraphs_dirpath, subgraphs_masks_fpath, split=val_ids),
                learning.TorchOmicsDataset(ROOT, subgraphs_dirpath, subgraphs_masks_fpath, split=test_ids),
            ]
        train_params, model_structure = learning.get_model_and_training_specifications(
            best_config, model_type, input_dims, random_seed
        )
        train_params["collate_fn"] = learning.get_collate_fn_for_config(best_config, subgraphs_masks_fpath)
        train_params["validate_step"] = train_params["epochs"] - 2
        train_params.pop("num_workers", None)
        if best_config.get("use_soft_labels"):
            if graph_soft_labels is None:
                raise ValueError("Config requires soft labels, but --sample_mapping/--clinical_metadata were not resolved.")
            train_params["graph_soft_labels"] = graph_soft_labels
        train_params["n_dropout_passes"] = (best_config.get("n_dropout_passes") or opts.n_dropout_passes) if best_config.get("eval_dropout_variance") else 1
        train_params["return_graph_level"] = best_config.get("subgraph_attention", False)
        model, result_tuple, scores, train_loss, val_loss = learning.train_model(
            model_type, model_structure, dataset, **train_params, print_lvl=0, random_seed=random_seed, progressbar=True
        )
        preds, labels, _gids, test_aux = result_tuple[0], result_tuple[1], result_tuple[2], (result_tuple[3] if len(result_tuple) > 3 else None)
        subgraph_ids = [os.path.splitext(n)[0] for n in dataset[-1].processed_file_names]
        summary = summarize_graph_predictions(best_config, subgraph_ids, labels, preds, test_aux=test_aux)
        payload = [
            [summary["graph_ids"], summary["graph_labels"], summary["graph_preds_mean"], summary["graph_auroc_mean"]],
            [subgraph_ids, list(map(int, labels)), list(map(float, preds)), summary["subgraph_auroc"]],
        ]
        payload.append({
            "combination": {
                "median": [summary["graph_preds_median"], summary["graph_auroc_median"]],
                "max": [summary["graph_preds_max"], summary["graph_auroc_max"]],
            }
        })
        if label_permutation is not None:
            payload.append({
                "ablation": {
                    "permute_labels": opts.permute_labels,
                    "label_permutation": label_permutation,
                }
            })
        with open(os.path.join(output_perf_dir, f"split_{idx}.json"), "w") as ofile:
            json.dump(payload, ofile)
        print(
            f"Split {idx} graph AUROC (mean): {summary['graph_auroc_mean']:.4f} "
            f"(median): {summary['graph_auroc_median']:.4f} (max): {summary['graph_auroc_max']:.4f}"
        )
        if masks_path_to_remove and os.path.isfile(masks_path_to_remove):
            try:
                os.remove(masks_path_to_remove)
            except Exception:
                pass
        if overlap_path_to_remove and os.path.isfile(overlap_path_to_remove):
            try:
                os.remove(overlap_path_to_remove)
            except Exception:
                pass

    if use_search_only:
        val_graph_aurocs, val_subgraph_aurocs = [], []
        for idx in split_indices:
            with open(os.path.join(output_perf_dir, f"split_{idx}_validation_summary.json")) as f:
                data = json.load(f)
            val_graph_aurocs.append(data["best_validation_graph_auroc"])
            val_subgraph_aurocs.append(data["best_validation_subgraph_auroc"])
        val_graph_aurocs = np.array(val_graph_aurocs, dtype=np.float64)
        val_subgraph_aurocs = np.array(val_subgraph_aurocs, dtype=np.float64)
        print(
            f"Validation graph AUROC mean ± std: {np.nanmean(val_graph_aurocs):.4f} ± {np.nanstd(val_graph_aurocs):.4f}; "
            f"subgraph AUROC mean ± std: {np.nanmean(val_subgraph_aurocs):.4f} ± {np.nanstd(val_subgraph_aurocs):.4f}"
        )
    else:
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

    if not use_search_only and opts.stage2_readout == "knn" and len(split_indices) >= 2:
        _run_stage2_knn_and_save(output_perf_dir)
    elif not use_search_only and opts.stage2_readout == "knn" and len(split_indices) < 2:
        print("Stage-2 KNeighbors skipped: need at least 2 splits.")

    print(f"Perf JSONs written to: {output_perf_dir}")


if __name__ == "__main__":
    main()
