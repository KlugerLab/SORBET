"""Create stratified cross-validation splits from graph labels.

A graph key is the string that identifies a graph. Here it is a key of the
labels mapping.

Importing this module sets CUBLAS_WORKSPACE_CONFIG for deterministic
cuBLAS results when deterministic algorithms are enabled.
"""
from typing import Dict, Iterable, List, Optional, Tuple
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np

def stratified_kfold_split(labels: Dict[str, int], k: int, include_validation: bool = False,
        rng: Optional[np.random.Generator] = None) -> Iterable[Tuple[list, ...]]:
    """Generate stratified K-fold splits of labeled graphs.

    The graphs of each class (label != 0 and label == 0) are shuffled and cut
    into k near-equal parts with np.array_split, so the first parts get the
    extra graphs. Fold i tests part i.

    Args:
        labels: Mapping from graph key to label.
        k: Number of folds.
        include_validation: Also return a validation set per fold, which is
            part (i + 1) % k. A caller that needs no validation set can
            merge it into the training set.
        rng: Generator of the shuffles. With a generator the graph keys are
            sorted first, so the splits are reproducible. None shuffles the
            keys in the order of labels with the global numpy generator.

    Returns:
        A generator over the k folds. Each item is (train, test), or
        (train, val, test) with include_validation, as lists of graph keys
        converted to str.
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
