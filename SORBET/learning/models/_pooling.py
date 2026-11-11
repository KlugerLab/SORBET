"""Per-group pooling of row features (cells -> patches / niches): mean, max, sd, q<percent> (linear interpolation, as
numpy's default) and lse (log-mean-exp). Used by the patch models (sorbet_sgc.py) for the per-patch statistics; the
groups must be non-empty and indexed 0 .. n - 1.
"""
from typing import List, Optional

import torch
from torch import Tensor

def group_quantile(x: Tensor, index: Tensor, n: int, q: float) -> Tensor:
    """Per group and column, the q-quantile of the rows of x (linear interpolation, as numpy's default); n x features
    """
    order = torch.argsort(x, dim=0) # by value, then (stably) by group: sorted within groups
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
    """Pooled rows of x per group (n x len(names) * features); mean, max, sd, q<percent> (e.g. q90), lse (log-mean-exp
    with temperature beta per column; see module docstring)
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
