"""The combined model of a reasoning directory and its dataset, for the interpretability scripts (2_2, 4_2, 5_1-5_3).
"""
import os, types

import torch

from SORBET.learning import load_patch_model
from SORBET.learning.data_loading import load_dataset
from .experiment_management import load_data_split_record

def load_combined(reasoning_dir: str, device: torch.device, overrides: dict = dict()):
    """The combined model (models/combined_model.pt, fitted by 1_1_fit_sgc_model.py --all_graphs), its dataset rebuilt
    from the model's saved data options (the same graphs, standardization, partition banks; the model's seed set) and the
    saved info. overrides: data options to replace when not None (e.g. graphs_dirpath, locations, learning_dirpath on
    another machine)

    Returns:
        model, dataset (HierarchicalGraphs with markers and vertex_ids), info, the reasoning directory's record
    """
    record = load_data_split_record(reasoning_dir)
    model, info = load_patch_model(os.path.join(record.model_dir, 'combined_model.pt'), device)
    data_opts = types.SimpleNamespace(**{**info["data_opts"], **{k: v for k, v in overrides.items() if v is not None}})
    dataset = load_dataset(data_opts)
    dataset.seed = info["seed"]
    dataset.with_positions = info["model_type"].startswith("Kernel")
    assert dataset.markers == list(info["markers"]), 'the rebuilt dataset has other markers than the model'
    return model, dataset, info, record
