"""SORBET.learning: the patch models and their training.

    dataset.py              OmicsGraphs -> torch graphs (x, edge_index, y)
    hierarchy.py            hierarchical partitions of a cell graph (cells -> patches -> regions)
    dataset_hierarchical.py HierarchicalGraphs: whole graphs with a bank of partitions per graph and seed (cached)
    models/                 SGCSorbet, KernelSorbet, ConvSorbet, SGCProjSorbet and the cached (fast) versions
    train_hierarchical.py   training / prediction loop of the patch models on HierarchicalGraphs
    train_sgc.py            the fast loop, the cross-fitted calibration and epoch selection (fit_sgc_crossfit),
                            standardization, C -> L2, saving / loading fitted models
    train_utils.py          stratified cross-validation splits
    experiment_management.py  the repeat_* split records and their output directories
The paper's subgraph GCN pipeline (TorchOmicsDataset, train.py, hyperparameter optimization, the GCN / GIN / GAT /
hierarchical SAGE models) is in archive/sorbet_legacy/.
"""
from .train_utils import stratified_kfold_split
from .experiment_management import create_data_split_record, load_data_split_record
from .dataset import preprocess_subgraphs_for_torch, omicsgraph_to_torch
from .dataset_hierarchical import HierarchyData, HierarchicalGraphs, bank_tag
from .train_hierarchical import train_hierarchical_model, predict_hierarchical
from .models import BaseGraphModel, PatchSorbet, SGCSorbet, SGCSorbetFast, SGCStatisticsCache, CachedStatistics, KernelSorbet, KernelSorbetFast
from .models import ConvSorbet, SAGEPatchSorbet, GCNPatchSorbet, GINPatchSorbet, GATPatchSorbet, GATv2PatchSorbet, SGCProjSorbet
from .train_sgc import train_sgc_fast, predict_sgc_fast, fit_sgc_crossfit, input_standardization, l2_from_C, save_patch_model, load_patch_model
