"""Cross-validation splits of graphs: stratified K-fold over the graph labels (1_0_setup_model.py writes them as the
repeat_* split records that every fit and baseline reads). The paper pipeline's other helpers (repeated / inner splits,
model saving, global seeding) are in archive/sorbet_legacy/.

Importing this module sets CUBLAS_WORKSPACE_CONFIG (a fixed cuBLAS workspace, needed for deterministic cuBLAS results
when deterministic algorithms are enabled); kept as before so GPU numerics do not change.
"""
from typing import Dict, Iterable, List, Optional
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np

def stratified_kfold_split(labels: Dict[str, int], k: int, include_validation: bool = False,
        rng: Optional[np.random.Generator] = None) -> Iterable[List[list]]:
    """Stratified K-fold split (a generator over the folds): the graphs of each class (label != 0 / == 0) shuffled and
    cut into k near-equal parts (np.array_split: the first parts get the extra graphs); fold i tests part i

    Args:
        labels: graph id -> label
        k: number of folds
        include_validation: also a validation set per fold (part i + 1; the fits merge it into training)
        rng: generator of the shuffles (reproducible splits; graph ids sorted first); None: the global numpy generator
            on the given order (the original, unseeded behaviour)

    Returns:
        Per fold (train, test) or (train, val, test) lists of graph ids (str)
    """
    ids = sorted(labels) if rng is not None else list(labels)
    positives = [g for g in ids if labels[g] != 0]
    negatives = [g for g in ids if labels[g] == 0]
    perm = rng.permutation if rng is not None else np.random.permutation
    positives = np.array_split(perm(positives), k)
    negatives = np.array_split(perm(negatives), k)
    make_str = lambda t: list(map(str, t))
    for ki in range(k):
        test_set = [*positives[ki], *negatives[ki]]
        if include_validation:
            val_idx = (ki + 1) % k
            val_set = [*positives[val_idx], *negatives[val_idx]]
            train_set = [g for kj in range(k) if kj not in (ki, val_idx) for g in (*positives[kj], *negatives[kj])]
            yield make_str(train_set), make_str(val_set), make_str(test_set)
        else:
            train_set = [g for kj in range(k) if kj != ki for g in (*positives[kj], *negatives[kj])]
            yield make_str(train_set), make_str(test_set)
