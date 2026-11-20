"""Define the cached distance-kernel patch model.

KernelSorbetFast is KernelSorbet (sorbet_kernel.py) trained from cached
per-patch statistics (SGCStatisticsCache), like SGCSorbetFast in
sorbet_sgc_fast.py. The kernel means and the statistics of each
(graph, draw) are computed once. It has the same parameters as
KernelSorbet, so state dicts are interchangeable. Train it with
SORBET.learning.train_sgc.train_sgc_fast or fit_sgc_crossfit. The dataset
must carry the coordinates (with_positions = True).
"""
from .sorbet_kernel import KernelSorbet
from .sorbet_sgc_fast import CachedStatistics

class KernelSorbetFast(CachedStatistics, KernelSorbet):
    """Run the distance-kernel patch model from cached patch statistics.

    The arguments are those of KernelSorbet.
    """
