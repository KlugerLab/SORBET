"""Provide the patch models and their training.

A patch model scores patches (groups of cells from a partition of a tissue
graph) and reads the patch logits out per graph. The modules are:

    dataset.py                Convert an OmicsGraph to a torch graph
                              (x, edge_index, y).
    hierarchy.py              Hierarchical partitions of a cell graph
                              (cells -> patches -> regions).
    data_loading.py           load_dataset (graphs and locations ->
                              HierarchicalGraphs), input variants and
                              null models.
    dataset_hierarchical.py   HierarchicalGraphs: whole graphs with a
                              cached bank of draws per graph and seed.
    models/                   SGCSorbet, KernelSorbet, ConvSorbet,
                              SGCProjSorbet and the cached versions.
    train_hierarchical.py     Training and prediction loop of the patch
                              models on HierarchicalGraphs.
    train_sgc.py              The loop of the cached models, the
                              cross-fitted calibration and epoch selection
                              (fit_sgc_crossfit), standardization, C -> L2,
                              saving and loading fitted models.
    train_utils.py            Stratified cross-validation splits.
    experiment_management.py  Split records and their output directories, and
                              atomic JSON writes.
"""
from .train_utils import stratified_kfold_split
from .experiment_management import create_data_split_record, load_data_split_record, atomic_json
from .dataset import omicsgraph_to_torch
from .dataset_hierarchical import HierarchyData, HierarchicalGraphs, bank_tag
from .train_hierarchical import train_hierarchical_model, predict_hierarchical
from .models import PatchSorbet, SGCSorbet, SGCSorbetFast, SGCStatisticsCache, CachedStatistics, KernelSorbet, KernelSorbetFast
from .models import ConvSorbet, SAGEPatchSorbet, GCNPatchSorbet, GINPatchSorbet, GATPatchSorbet, GATv2PatchSorbet, SGCProjSorbet
from .train_sgc import train_sgc_fast, predict_sgc_fast, fit_sgc_crossfit, input_standardization, l2_from_C, save_patch_model, load_patch_model
