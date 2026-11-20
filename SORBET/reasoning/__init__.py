"""Analyze fitted spatial omics models and their representations.

Use model_loading to rebuild a fitted model's dataset and patch_embeddings
to extract its cell and patch representations. Use cell_niche_significance
and niches for tissue and neighborhood analyses, and patch_cca and
cca_model to relate cell profiles to patch representations.
"""

from .reasoning_utils import load_model_precomputed_embedding
from .experiment_management import create_data_split_record, load_data_split_record 
from .cca_model import L0SparseCCA
from .cca_model import StreamingL0SparseCCA, kfold_cv_from_statistics, select_regularization, structure_correlations
from .cca_model import CCASufficientStatistics, merge_statistics, pool_within, combine_statistics, save_statistics, load_statistics
from .cca_model import load_cca_model, save_cca_model 
from .cell_niche_significance import cell_niche_idws, idws_space
from .patch_embeddings import compute_patch_model_embeddings, load_embeddings, graph_of, column_names, column_blocks, model_summary
from .model_loading import load_combined
from .patch_cca import assign_graph_folds, expression_clusters, load_cell_types, within_group_permutation, graph_pairs, fold_statistics, graph_variates, kept_components
from . import niches, enrichment, marker_agreement
