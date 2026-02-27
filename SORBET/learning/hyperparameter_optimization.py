import os
from typing import List, Tuple, Dict, Union, Any, Optional
from dataclasses import dataclass
from functools import partial
from tqdm import tqdm as tqdm
import warnings

import numpy as np
from sklearn.metrics import roc_auc_score

import optuna
import ray
from ray import tune
from ray.air import ScalingConfig, RunConfig
from ray.tune.schedulers import MedianStoppingRule
from ray.tune.search.optuna import OptunaSearch

from optuna.samplers import RandomSampler, TPESampler, CmaEsSampler 

from .dataset import TorchOmicsDataset, make_batch_collate, load_overlap_edges_for_masks
from .train import train_model, _training_hyperparamters_types 
from .hyperparameter_optimization_utils import _serialize_layer_structure, _deserialize_layer_structure, _parse_hyperparameter_type
from .hyperparameter_optimization_utils import get_model_and_training_specifications 

from .predict import predict_graphs_from_subgraphs


def generate_fixed_configs(model_hyperparameters: Dict[str, Any], n_configs: int, random_seed: int = 42
        ) -> List[Dict[str, Any]]:
    """Generate a fixed, reproducible set of configs for fair comparison across methods.
    Uses Latin Hypercube sampling over (epochs, learning_rate, dropout) for uniform coverage.
    Method-specific params (graph_loss_weight, subgraph_loss_type, pooling_fn) are set from model_hyperparameters.
    """
    rng = np.random.default_rng(random_seed)
    model_spec = ["in_linear_channels", "conv_channels", "embedding_linear_channels", "out_linear_channels"]
    base = {}
    for k, v in model_hyperparameters.items():
        if k in model_spec or k in ("input_dims", "is_set_model"):
            continue
        if isinstance(v, list) and len(v) == 1:
            base[k] = v[0]
        elif not isinstance(v, list):
            base[k] = v
    for k in model_spec:
        if k in model_hyperparameters:
            v = model_hyperparameters[k]
            layers = v[0] if isinstance(v, list) and isinstance(v[0], list) else (v if isinstance(v, list) else [v])
            base[f"{k}_n_layers"] = len(layers)
            for i, s in enumerate(layers):
                base[f"{k}_{i}"] = s
    epochs_space = model_hyperparameters.get("epochs", [50, 100])
    lr_space = model_hyperparameters.get("learning_rate", [1e-3])
    dropout_space = model_hyperparameters.get("dropout", [0.1, 0.3])
    gw_space = model_hyperparameters.get("graph_loss_weight", [0.0])
    st_space = model_hyperparameters.get("subgraph_loss_type", ["bce"])
    pool_space = model_hyperparameters.get("pooling_fn", ["global_mean"])
    lhs = rng.random((n_configs, 4))
    configs = []
    for i in range(n_configs):
        cfg = dict(base)
        ei = min(int(lhs[i, 0] * len(epochs_space)), len(epochs_space) - 1)
        li = min(int(lhs[i, 1] * len(lr_space)), len(lr_space) - 1)
        di = min(int(lhs[i, 2] * len(dropout_space)), len(dropout_space) - 1)
        gwi = min(int(lhs[i, 3] * len(gw_space)), len(gw_space) - 1)
        cfg["epochs"] = epochs_space[ei]
        cfg["learning_rate"] = lr_space[li]
        cfg["dropout"] = dropout_space[di]
        cfg["graph_loss_weight"] = gw_space[gwi]
        cfg["subgraph_loss_type"] = st_space[i % len(st_space)]
        cfg["pooling_fn"] = pool_space[i % len(pool_space)]
        configs.append(cfg)
    return configs


def objective(config: Dict[str, any], data_split: List[Tuple[list]], root_fpath: str, subgraph_dirpath: Any, subgraph_masks_fpath: Any, 
        model_type: Any, in_data_dimension: int, random_seed: Optional[int] = None, tensorboard: Optional[str] = None,
        fixed_configs: Optional[List[Dict[str, Any]]] = None, use_early_stopping: bool = False):
    """The standard objective function, defined for use with Ray / Optuna.
    Estimated performance is reported using the tune framework (not returned), as is typical.

    Args:
        config: the config to evaluate. Passed via ray tune framework
        data_split: list of data splits. See train_utils.py for typical outputs
        root_fpath: the root of the data directories
        subgraph_dirpath: a directory where subgraphs are stored.  
        subgraph_masks_fpath: a file with subgraph masks pickled. 
        model_type: model class that optimization is applied to. See models/ 
        in_data_dimension: input data dimension to models
        random_seed: optional capacity to set random seed
        tensorboard: tensorboard filepath to save output values to
        fixed_configs: when provided, config is {"_config_idx": i} and we use fixed_configs[i]
    """
    if fixed_configs is not None and "_config_idx" in config:
        full_config = fixed_configs[config["_config_idx"]].copy()
    else:
        full_config = config
    train_params, model_structure = get_model_and_training_specifications(full_config, model_type, in_data_dimension, random_seed)

    pooling_fn = full_config.get("pooling_fn", "global_max")
    if pooling_fn.startswith("subgraph_gnn") or pooling_fn == "multi_head_attention":
        overlap_dict = load_overlap_edges_for_masks(subgraph_masks_fpath) if pooling_fn.startswith("subgraph_gnn") else None
        train_params["collate_fn"] = make_batch_collate(overlap_dict)
    else:
        train_params["collate_fn"] = None

    graph_aurocs = list()
    aurocs = list()
    max_epochs = train_params.get("epochs", 200)
    if use_early_stopping:
        train_params["validate_step"] = min(5, max(1, max_epochs - 2))

    # The third argument is the test set -- ignored.
    for fold_idx, (train_ids, val_ids, _) in enumerate(data_split):
        train_ds = TorchOmicsDataset(root_fpath, subgraph_dirpath, subgraph_masks_fpath, split=train_ids)
        test_ds = TorchOmicsDataset(root_fpath, subgraph_dirpath, subgraph_masks_fpath, split=val_ids)

        if not use_early_stopping:
            train_params["validate_step"] = train_params["epochs"] - 2  # Do not need to evaluate validation step.

        def _report_callback(epoch: int, val_auroc: float, val_loss: float) -> bool:
            step = fold_idx * max_epochs + epoch
            tune.report(auroc=val_auroc, training_iteration=step)
            return False

        report_callback = _report_callback if use_early_stopping else None
        with warnings.catch_warnings():  # Ignore warnings arising from CUDA scatter not being handled well
            warnings.filterwarnings('ignore')
            _, (_preds, _labs, _gids), acc, tl, vl = train_model(
                model_type, model_structure, [train_ds, test_ds],
                report_callback=report_callback,
                **train_params,
                print_lvl=0, tensorboard_dir=tensorboard, random_seed=random_seed,
            )

        _auroc = roc_auc_score(_labs, _preds)
        aurocs.append(_auroc)

        subgraph_ids_for_comb = _gids if _gids is not None else test_ds._processed_files
        _, _ls, _ps = predict_graphs_from_subgraphs(subgraph_ids_for_comb, _labs, _preds)
        _auroc_comb = roc_auc_score(_ls, _ps)
        graph_aurocs.append(_auroc_comb)

    mean_auroc = np.mean(aurocs)
    tune.report(auroc=mean_auroc) 

def hyperparameter_optimization(data_split: List[Tuple[list]], root_fpath: str, subgraph_dirpath: Any, subgraph_masks_fpath: Any, 
        input_data_dimension: int, model_type: Any, model_hyperparameters: Dict[str, Any], set_model: bool = False, 
        tensorboard_dir: str = None, ray_run_config_kwargs: dict = None, ray_temp_dir: Optional[str] = None,
        num_model_evals: int = 100, n_cpus: int = 12, n_gpus: int = 6, allow_fractional: float = 0, random_seed: Optional[int] = None,
        fixed_configs: Optional[List[Dict[str, Any]]] = None, use_early_stopping: bool = True) -> tune.ResultGrid:
    """The central function for hyperparameter optimization. Called to set-up and run Ray-tuning.

    Args:
        data_split: list of data splits. See train_utils.py for typical outputs
        root_fpath: the root of the data directories
        subgraph_dirpath: a directory where subgraphs are stored.  
        subgraph_masks_fpath: a file with subgraph masks pickled. 
        input_data_dimension: input data dimension to models
        model_type: model class that optimization is applied to. See models/ 
        model_hyperparameters: dictionary of model hyperparameters used for defining the optimization framework.
        set_model: whether the structure of the model (n. layers, width of layers, etc) is pre-set. If not, ray optimizes over passed hyperparameters.
        tensorboard_dir: tensorboard filepath to save output values to
        ray_run_config_kwargs: additional keyword arguments passed to Ray.
        num_model_evals: number of sampled trials to run.
        n_cpus: number of CPUs used during optimzation
        n_gpus: number of GPUs used during evaluation. Assumes n_cpus >= n_gpus.
        allow_fractional: allow multiple models on each GPU.
        random_seed: a random seed to set for training all models
        fixed_configs: if provided, evaluate exactly these configs (same set for all methods = fair comparison)
        use_early_stopping: if True and not using fixed_configs, use MedianStoppingRule to stop underperforming trials early.

    Returns:
        A ray tune ResultGrid object summarizing the results of the experiment. 
    """

    # Identify available resources and infer concurrent jobs:
    # NOTE: Assumes that n. GPUs <= n. CPUs. This seems like the right assumption generally, but may need to be addressed in future iterations.
    # Avoid division by zero when n_gpus=0 (e.g. CUDA_VISIBLE_DEVICES with busy/unavailable device).
    if allow_fractional != 0 and allow_fractional < 1:
        n_concurrent = max(1, int(n_gpus // allow_fractional))
        per_trial = {'gpu': n_gpus / n_concurrent, 'cpu': n_cpus / n_concurrent}
    else:
        n_concurrent = max(1, min(n_gpus, n_cpus))
        per_trial = {'gpu': n_gpus // n_concurrent, 'cpu': n_cpus // n_concurrent}
    
    if n_gpus > n_cpus:
        import warnings; warnings.warn("Passed resource indicate fewer CPUs than GPUs. This will degrade performance.")

    if ray_run_config_kwargs is None:
        ray_run_config_kwargs = {'verbose': 1}

    # Initialize Ray instance (use unique temp dir when running multiple experiments in parallel)
    if ray_temp_dir:
        import os
        os.makedirs(ray_temp_dir, exist_ok=True)
        ray.init(_temp_dir=ray_temp_dir)
    else:
        ray.init()

    # Set-up: fixed configs (fair comparison) or Optuna search
    if fixed_configs is not None:
        # Evaluate exactly these configs - same set for all methods
        param_space = {"_config_idx": tune.grid_search(list(range(len(fixed_configs))))}
        tune_config = tune.TuneConfig(max_concurrent_trials=n_concurrent)
        trainable = tune.with_parameters(
            objective,
            data_split=data_split,
            root_fpath=root_fpath,
            subgraph_dirpath=subgraph_dirpath,
            subgraph_masks_fpath=subgraph_masks_fpath,
            model_type=model_type,
            in_data_dimension=input_data_dimension,
            random_seed=random_seed,
            tensorboard=tensorboard_dir,
            fixed_configs=fixed_configs,
        )
    else:
        model_specification = model_type.get_model_specification()
        hparam_suggestion_fn = partial(_define_by_run_func, model_hyperparameters=model_hyperparameters, model_specification=model_specification, pre_defined_model=set_model)
        sampler = RandomSampler(seed=random_seed if random_seed is not None else 42)
        search = OptunaSearch(space=hparam_suggestion_fn, metric="auroc", mode="max", sampler=sampler)
        param_space = None
        scheduler = (
            MedianStoppingRule(
                metric="auroc",
                mode="max",
                time_attr="training_iteration",
                grace_period=5,
                min_samples_required=2,
            )
            if use_early_stopping
            else None
        )
        tune_config = tune.TuneConfig(
            search_alg=search,
            num_samples=num_model_evals,
            max_concurrent_trials=n_concurrent,
            scheduler=scheduler,
        )
        trainable = tune.with_parameters(
            objective,
            data_split=data_split,
            root_fpath=root_fpath,
            subgraph_dirpath=subgraph_dirpath,
            subgraph_masks_fpath=subgraph_masks_fpath,
            model_type=model_type,
            in_data_dimension=input_data_dimension,
            random_seed=random_seed,
            tensorboard=tensorboard_dir,
            use_early_stopping=use_early_stopping,
        )

    tuner_kw = dict(
        trainable=tune.with_resources(trainable, resources=per_trial),
        tune_config=tune_config,
        run_config=RunConfig(**ray_run_config_kwargs) if ray_run_config_kwargs else RunConfig(verbose=1),
    )
    if param_space is not None:
        tuner_kw["param_space"] = param_space
    tuner = tune.Tuner(**tuner_kw)

    results = tuner.fit()
    
    # Shutdown Ray instance:
    ray.shutdown()

    return results

def _define_by_run_func(trial: optuna.trial, 
        model_hyperparameters: Dict[str, Union[Any, List[Any]]], model_specification: Dict[str, Union[Any, List[Any]]], 
        pre_defined_model: bool = False) -> Optional[Dict[str, Any]]:
    """A function for defining a new model trial. 
    Following example defined in: https://docs.ray.io/en/latest/tune/examples/optuna_example.html
    
    Args:
        trial: an Optuna trial object
        model_hyperparameters: a dictionary mapping hyperparameter labels (as defined in the model's specification) to sampling choices. 
        model_specification: the chosen models specification. See models/model_specification.py
        pre_defined_model: whether the structure of the model (n. layers, width of layers, etc) is pre-set. If not, ray optimizes over passed hyperparameters.

    Returns:
        Optionally returns a dictionary of constants in the configuration. Constants are typically the pre-defined model structure and hyperparameters that 
            are not optimized.
    """
    config_constants = dict()
   
    # Parse model layers (potentially variable number of layers):
    for sparam in model_specification.model_serializable_parameters:
        if pre_defined_model:
            layers = model_hyperparameters[sparam]
            config_constants[f'{sparam}_n_layers'] = len(layers)
            for idx, size in enumerate(layers):
                config_constants[f'{sparam}_{idx}'] = size
        else:
            _spec = model_hyperparameters[sparam]
            if len(_spec) == 3:
                n_low, n_high, _pspace = _spec
                cat = True
            else:
                n_low, n_high, min_size, max_size = _spec
                _pspace = [min_size, max_size]
                cat = False
                
            n_layers = trial.suggest_int(f'{sparam}_n_layers', n_low, n_high) 
            _serialize_layer_structure(trial, sparam, n_layers, _pspace, cat)  
    
    # Defines over training hyperparameters (_training_hyperparamters_types) and model specification hyperparameters.
    parameter_definitions = [*_training_hyperparamters_types, *model_specification.model_non_serializable_parameters] 
    for param_name, param_type, param_log_space in filter(lambda t: t[0] in model_hyperparameters, parameter_definitions):
        param_space = model_hyperparameters[param_name]
        if len(param_space) == 1: # Set as constant if length of space is 1
            config_constants[param_name] = param_space[0]
        else:
            _parse_hyperparameter_type(trial, param_space, param_name, param_type, param_log_space)

    if len(config_constants) > 0:
        return config_constants
