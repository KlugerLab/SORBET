"""Provide the patch models.

    SGCSorbet      Fixed neighbor propagation.
    KernelSorbet   Gaussian distance kernels.
    ConvSorbet     Learned message passing. SAGEPatchSorbet, GCNPatchSorbet,
                   GINPatchSorbet, GATPatchSorbet and GATv2PatchSorbet fix
                   the layer type.
    SGCProjSorbet  Learned per-hop projections.

SGCSorbetFast and KernelSorbetFast are the cached versions of SGCSorbet and
KernelSorbet. They run from an SGCStatisticsCache through the
CachedStatistics mixin. PatchSorbet is the base class of all patch models.
"""
from .sorbet_sgc import PatchSorbet, SGCSorbet
from .sorbet_sgc_fast import SGCSorbetFast, SGCStatisticsCache, CachedStatistics
from .sorbet_kernel import KernelSorbet
from .sorbet_kernel_fast import KernelSorbetFast
from .sorbet_conv import ConvSorbet, SAGEPatchSorbet, GCNPatchSorbet, GINPatchSorbet, GATPatchSorbet, GATv2PatchSorbet
from .sorbet_proj import SGCProjSorbet
