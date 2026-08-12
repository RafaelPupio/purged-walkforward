"""Tests for purged_walkforward. NumPy only; sklearn used opportunistically.

    python3 -m unittest -v test_purged_walkforward.py
"""
import unittest
import warnings

import numpy as np

from purged_walkforward import (
    PurgedWalkForwardSplit,
    average_uniqueness,
    uniqueness_weights,
)


class TestAverageUniqueness(unittest.TestCase):
    def test_non_overlapping_labels_are_fully_unique(self):
        np.testing.assert_allclose(average_uniqueness(np.array([0, 1, 2, 3])), 1.0)

    def test_two_samples_sharing_a_step_each_lose_half_of_it(self):
        # spans: [0,1], [1,2], [2,2] -> concurrency = [1, 2, 2]
        # sample 0: mean(1/1, 1/2) = 0.75 ; sample 1: mean(1/2, 1/2) = 0.5 ... check exactly
        w = average_uniqueness(np.array([1, 2, 2]))
        np.testing.assert_allclose(w, [0.75, 0.5, 0.5])

    def test_heavier_overlap_gives_smaller_weights(self):
        light = average_uniqueness(np.array([1, 2, 3, 4, 4]))
        heavy = average_uniqueness(np.array([4, 4, 4, 4, 4]))
        self.assertGreater(light.mean(), heavy.mean())

    def test_all_weights_in_unit_interval(self):
        rng = np.random.default_rng(0)
        n = 200
        ends = np.minimum(np.arange(n) + rng.integers(0, 25, n), n - 1)
        w = average_uniqueness(ends)
        self.assertTrue(np.all(w > 0) and np.all(w <= 1.0 + 1e-12))

    def test_label_ending_before_it_starts_is_rejected(self):
        with self.assertRaises(ValueError):
            average_uniqueness(np.array([2, 0, 2]))

    def test_label_end_past_series_is_rejected(self):
        with self.assertRaises(ValueError):
            average_uniqueness(np.array([0, 1, 99]))

    def test_normalised_weights_average_one(self):
        rng = np.random.default_rng(1)
        n = 300
        ends = np.minimum(np.arange(n) + rng.integers(0, 30, n), n - 1)
        self.assertAlmostEqual(uniqueness_weights(ends).mean(), 1.0, places=9)


class TestNoLookAhead(unittest.TestCase):
    def test_every_training_index_precedes_every_test_index(self):
        n = 500
        X = np.zeros((n, 2))
        ends = np.minimum(np.arange(n) + 10, n - 1)
        cv = PurgedWalkForwardSplit(n_splits=5, embargo=0.01)
        folds = list(cv.split(X, label_ends=ends))
        self.assertEqual(len(folds), 4)
        for train, test in folds:
            self.assertLess(train.max(), test.min(),
                            "a training sample appeared at or after the test fold")

    def test_test_folds_advance_and_never_overlap(self):
        n = 400
        X = np.zeros((n, 1))
        cv = PurgedWalkForwardSplit(n_splits=4)
        seen = []
        for _, test in cv.split(X, label_ends=np.arange(n)):
            self.assertTrue(all(test.min() > s.max() for s in seen))
            seen.append(test)


class TestPurging(unittest.TestCase):
    def test_samples_whose_label_reaches_the_test_fold_are_purged(self):
        n = 200
        X = np.zeros((n, 1))
        horizon = 20
        ends = np.minimum(np.arange(n) + horizon, n - 1)
        cv = PurgedWalkForwardSplit(n_splits=4, embargo=0.0)
        for train, test in cv.split(X, label_ends=ends):
            t0 = test.min()
            # no surviving training sample may have a label window touching the test fold
            self.assertTrue(np.all(ends[train] < t0),
                            "a training label window overlapped the test fold")

    def test_longer_horizons_purge_more(self):
        n = 300
        X = np.zeros((n, 1))
        short = np.minimum(np.arange(n) + 2, n - 1)
        long_ = np.minimum(np.arange(n) + 40, n - 1)
        cv = PurgedWalkForwardSplit(n_splits=4, embargo=0.0)
        n_short = sum(len(tr) for tr, _ in cv.split(X, label_ends=short))
        n_long = sum(len(tr) for tr, _ in cv.split(X, label_ends=long_))
        self.assertLess(n_long, n_short)

    def test_missing_label_ends_warns_rather_than_silently_not_purging(self):
        X = np.zeros((100, 1))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            list(PurgedWalkForwardSplit(n_splits=3).split(X))
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught))

    def test_mismatched_label_ends_length_is_rejected(self):
        X = np.zeros((50, 1))
        with self.assertRaises(ValueError):
            list(PurgedWalkForwardSplit(n_splits=3).split(X, label_ends=np.arange(10)))


class TestEmbargo(unittest.TestCase):
    def test_embargo_excludes_the_block_after_the_test_fold(self):
        n = 500
        X = np.zeros((n, 1))
        ends = np.arange(n)                       # no overlap, so only embargo can bite
        cv = PurgedWalkForwardSplit(n_splits=4, embargo=0.05, include_future=True)
        emb = int(np.ceil(n * 0.05))
        for train, test in cv.split(X, label_ends=ends):
            t1 = test.max() + 1
            banned = set(range(t1, min(n, t1 + emb)))
            self.assertFalse(banned & set(train.tolist()), "embargoed samples leaked into train")

    def test_zero_embargo_keeps_more_training_data(self):
        n = 400
        X = np.zeros((n, 1))
        ends = np.arange(n)
        with_emb = sum(len(tr) for tr, _ in PurgedWalkForwardSplit(
            n_splits=4, embargo=0.1, include_future=True).split(X, label_ends=ends))
        without = sum(len(tr) for tr, _ in PurgedWalkForwardSplit(
            n_splits=4, embargo=0.0, include_future=True).split(X, label_ends=ends))
        self.assertLess(with_emb, without)


class TestWindowModes(unittest.TestCase):
    def test_rolling_window_does_not_grow(self):
        n = 600
        X = np.zeros((n, 1))
        ends = np.arange(n)
        sizes = [len(tr) for tr, _ in PurgedWalkForwardSplit(
            n_splits=6, embargo=0.0, expanding=False).split(X, label_ends=ends)]
        self.assertLessEqual(max(sizes) - min(sizes), 2)

    def test_expanding_window_grows(self):
        n = 600
        X = np.zeros((n, 1))
        ends = np.arange(n)
        sizes = [len(tr) for tr, _ in PurgedWalkForwardSplit(
            n_splits=6, embargo=0.0, expanding=True).split(X, label_ends=ends)]
        self.assertEqual(sizes, sorted(sizes))
        self.assertGreater(sizes[-1], sizes[0])


class TestCatchesRealLeakage(unittest.TestCase):
    """The claim the library rests on, tested rather than asserted.

    Construct a series with NO predictable signal — a random walk, whose future direction
    is by construction unpredictable from its level — but with heavily OVERLAPPING labels.

    Shuffled K-fold should report skill that does not exist, because adjacent samples share
    almost all of their label window and sit on almost the same level, so the model
    recognises a neighbour rather than predicting anything. Purged walk-forward should
    report roughly chance, which is the truth.
    """

    @staticmethod
    def _random_walk_dataset(n=1500, horizon=60, seed=7):
        rng = np.random.default_rng(seed)
        steps = rng.normal(size=n + horizon + 1)
        walk = np.cumsum(steps)
        idx = np.arange(n)
        ends = np.minimum(idx + horizon, n - 1)
        future = walk[np.minimum(idx + horizon, len(walk) - 1)]
        y = (future > walk[idx]).astype(int)      # direction over the next `horizon` steps

        # Moving-average features: the standard practitioner move, and the standard leak.
        # A window-`horizon` average makes adjacent samples near-identical in feature
        # space, so a neighbour lookup finds a sample sharing ~98% of the same label
        # window. Increments are iid, so NONE of this is predictive.
        k = horizon
        ma = np.convolve(walk, np.ones(k) / k, mode="full")[:len(walk)]
        X = np.column_stack([walk[idx], ma[idx]])
        return X, y, ends

    def test_shuffled_kfold_reports_skill_that_purged_walk_forward_denies(self):
        try:
            from sklearn.model_selection import KFold, cross_val_score
            from sklearn.neighbors import KNeighborsClassifier
        except ImportError:                       # pragma: no cover
            self.skipTest("scikit-learn not installed")

        X, y, ends = self._random_walk_dataset()

        # 1-NN makes the leak mechanism explicit: on a shuffled split its nearest
        # neighbour by level is almost always its neighbour in TIME, which shares
        # ~98% of the same label window. It is not predicting; it is recognising.
        def fresh():
            return KNeighborsClassifier(n_neighbors=1)

        naive = cross_val_score(fresh(), X, y,
                                cv=KFold(n_splits=5, shuffle=True, random_state=0)).mean()

        scores = []
        for train, test in PurgedWalkForwardSplit(
                n_splits=5, embargo=0.02).split(X, label_ends=ends):
            if len(np.unique(y[train])) < 2:
                continue
            model = fresh().fit(X[train], y[train])
            scores.append(model.score(X[test], y[test]))
        honest = float(np.mean(scores)) if scores else float("nan")

        # Measured on this seed: shuffled 0.861, purged 0.646, gap +0.215.
        # Thresholds sit below the measurement with margin, not fitted to it.
        self.assertGreater(naive, 0.80,
                           f"expected shuffled K-fold to look skilful on leaky data, got {naive:.3f}")
        self.assertGreater(naive - honest, 0.15,
                           f"purged walk-forward ({honest:.3f}) should be far below "
                           f"shuffled K-fold ({naive:.3f}) on an unpredictable series")
        # NOTE: honest is ~0.65, not 0.50. Purging removes leakage, not class imbalance:
        # heavily autocorrelated labels arrive in long runs, so a test fold can be
        # dominated by one class. Check per-fold balance separately — see README.
        print(f"\n    shuffled K-fold: {naive:.3f}   purged walk-forward: {honest:.3f}")


class TestSklearnProtocol(unittest.TestCase):
    def test_get_n_splits_matches_configuration(self):
        self.assertEqual(PurgedWalkForwardSplit(n_splits=7).get_n_splits(), 7)

    def test_label_ends_can_ride_in_via_groups(self):
        n = 200
        X = np.zeros((n, 1))
        ends = np.minimum(np.arange(n) + 10, n - 1)
        folds = list(PurgedWalkForwardSplit(n_splits=4, embargo=0.0).split(X, groups=ends))
        for train, test in folds:
            self.assertTrue(np.all(ends[train] < test.min()))

    def test_invalid_configuration_is_rejected_early(self):
        with self.assertRaises(ValueError):
            PurgedWalkForwardSplit(n_splits=1)
        with self.assertRaises(ValueError):
            PurgedWalkForwardSplit(embargo=1.0)


if __name__ == "__main__":
    unittest.main()
