"""Load a combined patch model and rebuild its dataset for analyses.

The checkpoint lives in the reasoning directory defined by
SORBET.reasoning.experiment_management. Dataset reconstruction uses
SORBET.learning.data_loading and the checkpoint's saved options.
"""
from typing import Optional
import os, types

import torch

from SORBET.learning import load_patch_model
from SORBET.learning.data_loading import load_dataset
from .experiment_management import load_data_split_record

def load_combined(reasoning_dir: str, device: torch.device, overrides: Optional[dict] = None):
    """Load models/combined_model.pt and rebuild its dataset.

    The dataset is rebuilt from the saved data options. The saved
    partition seed is restored, and cell coordinates are enabled for
    kernel models.

    Args:
        reasoning_dir: Directory containing the combined model.
        device: Device on which to load the model.
        overrides: Non-None replacements for saved data options, such as
            graphs_dirpath, locations, or learning_dirpath after moving
            files.

    Returns:
        The model, rebuilt HierarchicalGraphs dataset, checkpoint
        metadata, and reasoning directory record.

    Raises:
        AssertionError: If the reasoning directory does not exist, or
            the rebuilt dataset has other markers than the model.
    """
    record = load_data_split_record(reasoning_dir)
    model, info = load_patch_model(os.path.join(record.model_dir, 'combined_model.pt'), device)
    data_opts = types.SimpleNamespace(**{**info["data_opts"], **{k: v for k, v in (overrides or {}).items() if v is not None}})
    dataset = load_dataset(data_opts)
    dataset.seed = info["seed"]
    dataset.with_positions = info["model_type"].startswith("Kernel")
    assert dataset.markers == list(info["markers"]), 'the rebuilt dataset has other markers than the model'
    return model, dataset, info, record
