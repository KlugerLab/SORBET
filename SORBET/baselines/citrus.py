"""Re-implements the CITRUS model (hierarchical clustering + graph-level features + logistic regression)."""
from typing import List, Dict

import numpy as np
import scipy.cluster.hierarchy as hier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from tqdm import tqdm


def citrus_precompute_features(
    data_matrices: List[np.ndarray],
    graph_ids: List[str],
    min_cluster_size_threshold: float = 0.05,
):
    """Pre-computes inputs for downstream CITRUS. Universal up to min_cluster_size."""
    graph_sizes = dict()
    combined_data, combined_ids = list(), list()
    for di, gid in zip(data_matrices, graph_ids):
        combined_data.append(di)
        combined_ids.extend([gid] * di.shape[0])
        graph_sizes[gid] = di.shape[0]

    combined_data = np.vstack(combined_data)
    combined_ids = np.array(combined_ids)

    print("Computing hierarchical clustering")
    Z = hier.linkage(combined_data, method="ward")
    print("Computed hierarchical clustering")

    citrus_features = {gid: list() for gid in graph_ids}

    min_cluster_size = combined_data.shape[0] * min_cluster_size_threshold

    print("Starting Cluster Determination")
    clusters = {i: [i] for i in range(combined_data.shape[0])}
    index = combined_data.shape[0]
    for ci, cj, _, _ in tqdm(Z):
        ci, cj = int(ci), int(cj)
        new_cluster = [*clusters[ci], *clusters[cj]]
        clusters[index] = new_cluster

        index += 1
        del clusters[ci]
        del clusters[cj]

        if len(new_cluster) >= min_cluster_size:
            cluster_features = _compute_cluster_features(
                combined_data, combined_ids, new_cluster, graph_sizes
            )
            for gid, gid_features in cluster_features.items():
                citrus_features[gid].extend(gid_features)

    first_len = len(citrus_features[graph_ids[0]]) if graph_ids else 0
    if first_len == 0:
        raise ValueError(
            "CITRUS: no clusters reached min_cluster_size. Try lowering min_cluster_size_threshold."
        )
    citrus_features_array = np.vstack([
        np.array(citrus_features[gid], dtype=np.float64) for gid in graph_ids
    ])
    return graph_ids, citrus_features_array


def _compute_cluster_features(
    data_array: np.ndarray,
    row_ids: np.ndarray,
    cluster_members: List[int],
    graph_sizes_dict: Dict[str, int],
):
    cluster_features = dict()

    cluster_membership_mask = np.zeros(data_array.shape[0])
    cluster_membership_mask[cluster_members] = 1
    cluster_membership_mask = cluster_membership_mask.astype(bool)

    for rid in np.unique(row_ids):
        row_id_mask = row_ids == rid
        joint_mask = np.logical_and(row_id_mask, cluster_membership_mask)

        if np.count_nonzero(joint_mask) == 0:
            cluster_features[rid] = [0.0] + [0.0] * data_array.shape[1]
        else:
            frac_assigned = np.count_nonzero(joint_mask) / graph_sizes_dict[rid]
            cluster_features[rid] = [
                float(frac_assigned),
                *np.median(data_array[joint_mask], axis=0).tolist(),
            ]

    return cluster_features


def citrus(
    citrus_features: np.ndarray,
    labels: np.ndarray,
    graph_ids: List[str],
    train_test_split: List[List[str]],
    random_seed: int = 42,
):
    """CITRUS: train logistic regression on pre-computed graph-level features."""
    train_ids, test_ids = train_test_split
    train_mask = np.array([gid in train_ids for gid in graph_ids])
    test_mask = np.logical_not(train_mask)

    lr_cv = LogisticRegressionCV(
        penalty="l1",
        solver="liblinear",
        Cs=50,
        random_state=random_seed,
    )
    lr_cv.fit(citrus_features[train_mask], labels[train_mask])

    test_preds = lr_cv.predict_proba(citrus_features[test_mask])
    test_labs = labels[test_mask]

    return (
        lr_cv,
        (test_labs, test_preds[:, 1]),
        roc_auc_score(test_labs, test_preds[:, 1]),
        np.array(graph_ids)[test_mask],
    )
