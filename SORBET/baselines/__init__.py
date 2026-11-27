"""Fit and evaluate graph-level classification baselines.

Use the estimators in this package to score OmicsGraph or PyG Data objects. Use
evaluation.load_graphs and evaluation.run_splits to evaluate estimators on
saved cross-validation splits.
"""

from ._base import GraphBaseline, GraphSample, to_sample
from .pseudobulk import Pseudobulk, CountPseudobulk
from .subgraph import SubgraphLinear
from .mil import CellMIL, AttentionMIL
from .composition import ClusterComposition, CellularNeighborhoods
from .controls import Prior, ShuffledCells
from .evaluation import load_graphs, run_splits, write_perf, clear_run, fold_auroc
