from collections import Counter
import unittest

import numpy as np

from SORBET.learning.train_utils import stratified_kfold_split


class TestStratifiedKfoldSplit(unittest.TestCase):
    def test_each_fold_has_disjoint_balanced_test_and_validation_sets(self):
        labels = {f"sample-{i}": i % 2 for i in range(12)}
        folds = list(stratified_kfold_split(labels, 3, include_validation=True, rng=np.random.default_rng(11)))

        self.assertEqual(len(folds), 3)
        for train, validation, test in folds:
            self.assertCountEqual(train + validation + test, labels.keys())
            for subset in (train, validation, test):
                self.assertEqual(Counter(labels[i] for i in subset), {0: 2, 1: 2})
        self.assertCountEqual([item for _, _, test in folds for item in test], labels.keys())
        self.assertCountEqual([item for _, validation, _ in folds for item in validation], labels.keys())

    def test_seeded_splits_are_independent_of_dictionary_order(self):
        labels = {f"sample-{i}": int(i < 5) for i in range(12)}
        reordered = dict(reversed(list(labels.items())))
        self.assertEqual(
            list(stratified_kfold_split(labels, 3, rng=np.random.default_rng(11))),
            list(stratified_kfold_split(reordered, 3, rng=np.random.default_rng(11))),
        )
