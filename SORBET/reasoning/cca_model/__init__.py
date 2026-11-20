"""Fit sparse canonical correlation models to paired representations.

Use CCASufficientStatistics to summarize cell and patch pairs, and
StreamingL0SparseCCA to fit canonical components from those summaries.
Use kfold_cv_from_statistics to score sparsity settings on held-out folds.

Notation used throughout this package: CCA is between two datasets X
and Y with paired rows, of shapes (n x d1) and (n x d2). A component
is one pair of canonical weight vectors a (length d1) and b (length
d2). Its canonical variates are the projections Xa and Yb. A structure
correlation is the correlation of a variable with a canonical variate.
"""

from .model import L0SparseCCA
from .model import save_cca_model, load_cca_model
from .streaming import StreamingL0SparseCCA, kfold_cv_from_statistics, select_regularization, structure_correlations
from ._statistics import CCASufficientStatistics, merge_statistics, pool_within, combine_statistics, save_statistics, load_statistics
