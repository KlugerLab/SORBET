"""KernelSorbetFast: KernelSorbet (sorbet_kernel.py) trained from cached per-patch statistics (SGCStatisticsCache, as
SGCSorbetFast in sorbet_sgc_fast.py): the kernel means and the statistics of each (graph, draw) are computed once. Same
parameters as KernelSorbet (state dicts are interchangeable); trains with ../train_sgc.py train_sgc_fast /
fit_sgc_crossfit. The dataset must carry the coordinates (graphs.with_positions = True).
"""
from .sorbet_kernel import KernelSorbet
from .sorbet_sgc_fast import CachedStatistics

class KernelSorbetFast(CachedStatistics, KernelSorbet):
    """See module docstring
    """
