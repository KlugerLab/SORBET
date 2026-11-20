"""Pool row features per group.

The groups are patches or niches of cells. The reductions are mean, max,
sd, q<percent> (linear interpolation, numpy's default) and lse
(log-mean-exp). The patch models (sorbet_sgc.py) use all but lse for the
per-patch statistics. lse needs a temperature beta, which they do not pass.
The groups must be non-empty and indexed 0 .. n - 1.
"""
from typing import List, Optional

import torch
from torch import Tensor

def group_quantile(x: Tensor, index: Tensor, n: int, q: float, column_block: int = 128) -> Tensor:
    """Return the q-quantile of every column within every group.

    The quantile uses linear interpolation, numpy's default. The columns are
    independent, so they are sorted in blocks of column_block columns. This
    gives the same values and bounds the peak memory of the sort, which
    holds x plus three int64 index arrays of its size. Sorting 10^5 cells x
    10^3 columns at once would need about 6-8 GB.

    Args:
        x: Row features, shape (n_rows, n_features).
        index: Group index of each row, shape (n_rows,).
        n: Number of groups.
        q: Quantile between 0 and 1.
        column_block: Number of columns sorted at a time.

    Returns:
        Tensor of shape (n, n_features).
    """
    if x.size(1) > column_block:
        return torch.cat([group_quantile(x[:, a:a + column_block], index, n, q, column_block)
                          for a in range(0, x.size(1), column_block)], dim=1)
    # Sort by value, then stably by group. The values are then sorted within
    # their groups.
    order = torch.argsort(x, dim=0)
    groups = index[order]
    regroup = torch.argsort(groups, dim=0, stable=True)
    xs = torch.gather(torch.gather(x, 0, order), 0, regroup)
    counts = torch.bincount(index, minlength=n)
    starts = torch.cumsum(counts, 0) - counts
    pos = q * (counts - 1).clamp(min=0).to(x.dtype)
    lo, frac = pos.floor().long(), (pos - pos.floor())[:, None]
    hi = torch.minimum(lo + 1, (counts - 1).clamp(min=0))
    return xs[starts + lo] * (1 - frac) + xs[starts + hi] * frac

def group_pool(x: Tensor, index: Tensor, n: int, names: List[str], beta: Optional[Tensor] = None) -> Tensor:
    """Return the pooled rows of x per group.

    Args:
        x: Row features, shape (n_rows, n_features).
        index: Group index of each row, shape (n_rows,).
        n: Number of groups.
        names: Reductions, among "mean", "max", "sd", "q<percent>" (for
            example "q90") and "lse". sd is the population sd with 1e-8
            added to the variance. lse is the log-mean-exp
            log(mean(exp(beta * x))) / beta.
        beta: Temperature of lse per column. Required for lse.

    Returns:
        Tensor of shape (n, len(names) * n_features), with one block of
        n_features columns per reduction in the order of names.

    Raises:
        AssertionError: If names has "lse" and beta is None.
        ValueError: If a reduction is unknown.
    """
    counts = torch.zeros(n, device=x.device, dtype=x.dtype).index_add_(0, index, torch.ones_like(index, dtype=x.dtype))[:, None]
    mean = torch.zeros(n, x.size(1), device=x.device, dtype=x.dtype).index_add_(0, index, x) / counts
    out = list()
    for name in names:
        if name == 'mean':
            out.append(mean)
        elif name == 'max':
            out.append(torch.zeros(n, x.size(1), device=x.device, dtype=x.dtype).scatter_reduce(0,
                index[:, None].expand_as(x), x, reduce='amax', include_self=False))
        elif name == 'sd':
            sq = torch.zeros(n, x.size(1), device=x.device, dtype=x.dtype).index_add_(0, index, x * x) / counts
            out.append(torch.sqrt(torch.clamp(sq - mean * mean, min=0) + 1e-8))
        elif name.startswith('q') and name[1:].isdigit():
            out.append(group_quantile(x, index, n, int(name[1:]) / 100))
        elif name == 'lse':
            assert beta is not None, 'lse pooling needs beta'
            bx = x * beta
            m = torch.zeros(n, x.size(1), device=x.device, dtype=x.dtype).scatter_reduce(0,
                    index[:, None].expand_as(x), bx, reduce='amax', include_self=False).detach()
            s = torch.zeros(n, x.size(1), device=x.device, dtype=x.dtype).index_add_(0, index, torch.exp(bx - m[index])) / counts
            out.append((m + torch.log(s)) / beta)
        else:
            raise ValueError(f'Unknown pooling {name}; use mean, max, sd, lse or q<percent>')
    return torch.cat(out, dim=1)
