"""Re-implementation of RandomForest-based Augur model."""
from typing import List

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score
from tqdm import tqdm


def augur(
    data_arr: np.ndarray,
    labels: np.ndarray,
    graph_ids: np.ndarray,
    cell_labels: np.ndarray,
    train_test_split: List[List[str]],
    subsample_size: int = 20,
    n_subsamples: int = 50,
    n_trees: int = 1000,
    n_feat: int = 2,
    n_jobs: int | None = None,
    random_seed: int | None = None,
):
    rng = np.random.default_rng(random_seed)
    train, test = train_test_split
    train_mask = np.isin(graph_ids, train)
    test_mask = np.isin(graph_ids, test)

    graph_label_dct = {gi: li for li, gi in zip(labels, graph_ids)}

    per_graph_prediction = {gid: list() for gid in test}

    output_results = dict()

    cell_types = set(cell_labels)
    for cell_type in tqdm(cell_types):
        cell_type_mask = cell_labels == cell_type

        train_ct_mask = np.logical_and(cell_type_mask, train_mask)
        train_data, train_labels = data_arr[train_ct_mask], labels[train_ct_mask]

        test_ct_mask = np.logical_and(cell_type_mask, test_mask)
        test_data, test_labels = data_arr[test_ct_mask], labels[test_ct_mask]

        if len(set(labels[train_ct_mask])) != 2 or len(set(labels[test_ct_mask])) != 2:
            continue

        if (
            np.count_nonzero(train_labels == 0) < subsample_size
            or np.count_nonzero(train_labels == 1) < subsample_size
        ):
            continue

        if (
            np.count_nonzero(test_labels == 0) < subsample_size
            or np.count_nonzero(test_labels == 1) < subsample_size
        ):
            continue

        cv_scores = list()
        ct_predictions, ct_labels = list(), list()
        ct_gids = list()
        for _ in tqdm(range(n_subsamples), disable=True):
            positive_subsample = rng.choice(
                np.argwhere(train_labels == 1).flatten(), subsample_size, replace=False
            )
            negative_subsample = rng.choice(
                np.argwhere(train_labels == 0).flatten(), subsample_size, replace=False
            )
            subsample = np.array(sorted([*positive_subsample, *negative_subsample]))

            train_data_subsample = train_data[subsample]
            train_labels_subsample = train_labels[subsample]

            rf = RandomForestClassifier(
                n_estimators=n_trees, max_features=n_feat,
                n_jobs=n_jobs,
                random_state=None if random_seed is None else random_seed + len(cv_scores),
            )
            _mean_cv_score = np.mean(
                cross_val_score(
                    rf, train_data_subsample, train_labels_subsample, cv=3,
                    n_jobs=n_jobs,
                )
            )
            cv_scores.append(_mean_cv_score)

            rf = RandomForestClassifier(
                n_estimators=n_trees, max_features=n_feat,
                n_jobs=n_jobs,
                random_state=None if random_seed is None else random_seed + 10000 + len(cv_scores),
            )
            rf.fit(train_data_subsample, train_labels_subsample)

            pred_labels = rf.predict_proba(data_arr)

            _gids = list()
            _predictions, _labs = list(), list()
            for gid in test:
                graph_id_mask = np.logical_and(test_ct_mask, graph_ids == gid)
                if np.count_nonzero(graph_id_mask) == 0:
                    continue

                mean_pred = np.mean(pred_labels[:, 1][graph_id_mask])

                _labs.append(graph_label_dct[gid])
                _predictions.append(mean_pred)
                _gids.append(gid)

            ct_predictions.append(np.array(_predictions))
            ct_labels = np.array(_labs)
            ct_gids = _gids

        ct_predictions = np.mean(np.vstack(ct_predictions), axis=0)
        mean_cv_score = np.mean(cv_scores)

        for gid, pi in zip(test, ct_predictions):
            per_graph_prediction[gid].append((mean_cv_score, pi))

        output_results[f"ct_{cell_type}"] = (
            ct_predictions,
            ct_labels,
            ct_gids,
            mean_cv_score,
        )

    if not output_results:
        raise ValueError(
            "Augur: no cell type had both train and test with two classes and sufficient samples. "
            "Cannot produce predictions."
        )

    _p, _l, _tids, _mcv = max(output_results.values(), key=lambda t: t[-1])
    print(f"{roc_auc_score(_l, _p):.3f}", f"{_mcv:.3f}", len(_tids))

    cv_scores = list()
    labels, preds = list(), list()
    for gid in test:
        predictions = per_graph_prediction[gid]
        labels.append(int(graph_label_dct[gid]))

        if not predictions:
            preds.append(0.5)
            cv_scores.append(0.0)
            continue

        weights = np.array([t[0] for t in predictions])
        scores = np.array([t[1] for t in predictions])
        denom = np.sum(scores)
        if denom <= 0:
            preds.append(0.5)
            cv_scores.append(float(np.mean(weights)))
        else:
            preds.append(float(np.sum(weights * scores) / denom))
            cv_scores.append(np.mean(weights))

    output_results["weighted"] = (
        labels,
        preds,
        test,
        np.mean(cv_scores) if cv_scores else 0.0,
    )
    print(f"{roc_auc_score(labels, preds):.3f}")
    return output_results
