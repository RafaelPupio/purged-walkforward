"""Purged, embargoed walk-forward cross-validation for overlapping-label time series.

NumPy only. The splitter follows scikit-learn's cross-validator protocol, so it drops
into `cross_val_score`, `GridSearchCV` and friends without sklearn being installed.

------------------------------------------------------------------------------
The problem this solves
------------------------------------------------------------------------------

Standard K-fold assumes samples are independent. On a time series whose labels are
resolved over a *window* — "what happened in the 20 steps after t" — they are not, and
K-fold reports a model as skilful when it has simply memorised the answer:

  * **Look-ahead.** Shuffling puts future samples in the training set.
  * **Overlap leakage.** Sample t's label window covers t+1 … t+20. Sample t+1's window
    covers t+2 … t+21. Train on t, test on t+1, and the two share almost all of the
    outcome they are supposed to be predicting independently.
  * **Over-confidence.** Overlapping labels are correlated, so the effective sample size
    is far smaller than the row count. Naive CV computes its error bars from the row
    count and reports a confidence the data cannot support.

Three fixes, applied together:

  **Walk-forward** — folds run in time order. Train on the past, test on the future.
  **Purge** — drop training samples whose label window overlaps the test window.
  **Embargo** — drop a gap of samples immediately after the test window, because serial
  correlation leaks a little way past the boundary even after purging.

The uniqueness weights are the fourth piece: down-weight samples whose label windows
overlap many others, so a crowded stretch of the series does not count once per row.

Method from Marcos López de Prado, *Advances in Financial Machine Learning* (2018),
chapters 4 and 7. This is a clean-room implementation of published methodology.
"""
from __future__ import annotations

import numpy as np

__all__ = ["PurgedWalkForwardSplit", "average_uniqueness", "uniqueness_weights"]


# --------------------------------------------------------------------------- #
# Uniqueness
# --------------------------------------------------------------------------- #

def average_uniqueness(label_ends: np.ndarray) -> np.ndarray:
    """Per-sample average uniqueness in (0, 1] from label spans ``[i, label_ends[i]]``.

    ``concurrency[t]`` counts how many label windows cover step ``t``. A sample's
    uniqueness is the mean of ``1 / concurrency`` across its own span: a sample sharing
    its window with many others contributes proportionally less.

    Parameters
    ----------
    label_ends : array of int, shape (n_samples,)
        ``label_ends[i]`` is the index at which sample ``i``'s label resolves,
        inclusive. Must satisfy ``label_ends[i] >= i``.

    Returns
    -------
    array of float, shape (n_samples,), each in (0, 1].

    Examples
    --------
    Non-overlapping labels are perfectly unique:

    >>> average_uniqueness(np.array([0, 1, 2]))
    array([1., 1., 1.])

    Overlapping spans ``[0,1]``, ``[1,2]``, ``[2,2]`` give concurrency ``[1, 2, 2]``.
    Sample 0 spans one exclusive step and one shared step, so it averages
    ``(1 + 1/2) / 2``; samples 1 and 2 sit entirely on shared steps:

    >>> average_uniqueness(np.array([1, 2, 2]))
    array([0.75, 0.5 , 0.5 ])
    """
    ends = np.asarray(label_ends, dtype=np.int64)
    n = ends.size
    if n == 0:
        return np.empty(0, dtype=float)
    idx = np.arange(n)
    if np.any(ends < idx):
        raise ValueError("label_ends[i] must be >= i (a label cannot resolve before it starts)")
    if np.any(ends >= n):
        raise ValueError("label_ends[i] must be < n_samples")

    # concurrency via difference array: O(n) rather than O(n * span)
    delta = np.zeros(n + 1, dtype=np.int64)
    np.add.at(delta, idx, 1)
    np.add.at(delta, ends + 1, -1)
    concurrency = np.cumsum(delta[:-1])
    inv = 1.0 / np.maximum(concurrency, 1)

    # mean of inv over each span, via prefix sums
    prefix = np.concatenate([[0.0], np.cumsum(inv)])
    spans = (ends - idx + 1).astype(float)
    return (prefix[ends + 1] - prefix[idx]) / spans


def uniqueness_weights(label_ends: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Sample weights from average uniqueness, for ``fit(..., sample_weight=w)``.

    With ``normalize=True`` the weights average 1.0, so loss magnitudes stay comparable
    to an unweighted fit.
    """
    w = average_uniqueness(label_ends)
    if normalize and w.size and w.mean() > 0:
        w = w / w.mean()
    return w


# --------------------------------------------------------------------------- #
# Splitter
# --------------------------------------------------------------------------- #

class PurgedWalkForwardSplit:
    """Walk-forward CV with purging and an embargo.

    Test folds are contiguous, equally sized, and advance forward in time. Training data
    is everything before the test fold (plus, optionally, everything after the embargo),
    minus any sample whose label window overlaps the test fold.

    Parameters
    ----------
    n_splits : int, default 5
        Number of sequential test folds.
    embargo : float, default 0.01
        Fraction of the series embargoed immediately after each test fold. ``0.01``
        means 1%. Set to 0 to disable.
    expanding : bool, default True
        ``True`` grows the training window from the start of the series (standard
        walk-forward). ``False`` uses a rolling window the size of the first training
        block, which is preferable when the process is non-stationary.
    include_future : bool, default False
        ``True`` also trains on data after the embargo — combinatorial-style, uses more
        data, but only defensible when you are explicitly not simulating live deployment.

    Notes
    -----
    Purging needs ``label_ends``. Without it the splitter still walks forward and
    embargoes, but cannot purge overlap — and will say so via ``RuntimeWarning``.
    """

    def __init__(self, n_splits: int = 5, embargo: float = 0.01,
                 expanding: bool = True, include_future: bool = False):
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2")
        if not 0.0 <= embargo < 1.0:
            raise ValueError("embargo must be in [0, 1)")
        self.n_splits = n_splits
        self.embargo = embargo
        self.expanding = expanding
        self.include_future = include_future

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X, y=None, groups=None, label_ends=None):
        """Yield ``(train_idx, test_idx)`` pairs in time order.

        ``label_ends`` may be passed here or as ``groups`` — the latter lets the splitter
        carry span information through sklearn helpers that only forward ``groups``.
        """
        n = _n_samples(X)
        ends = label_ends if label_ends is not None else groups
        if ends is None:
            import warnings
            warnings.warn(
                "no label_ends given: folds will walk forward and embargo, but overlapping "
                "labels cannot be purged. Pass label_ends=... (or groups=...) to purge.",
                RuntimeWarning, stacklevel=2)
        else:
            ends = np.asarray(ends, dtype=np.int64)
            if ends.size != n:
                raise ValueError(f"label_ends has {ends.size} entries, expected {n}")

        indices = np.arange(n)
        fold_edges = np.linspace(0, n, self.n_splits + 1).astype(int)
        embargo_len = int(np.ceil(n * self.embargo))
        first_train_size = fold_edges[1]

        for k in range(1, self.n_splits):
            t0, t1 = fold_edges[k], fold_edges[k + 1]      # test fold [t0, t1)
            if t1 <= t0:
                continue
            test_idx = indices[t0:t1]

            train_mask = np.zeros(n, dtype=bool)
            train_mask[:t0] = True
            if not self.expanding:
                lo = max(0, t0 - first_train_size)
                train_mask[:lo] = False
            if self.include_future:
                train_mask[min(n, t1 + embargo_len):] = True

            # embargo: silence the block immediately after the test fold
            train_mask[t1:min(n, t1 + embargo_len)] = False

            # purge: drop training samples whose label window reaches into the test fold
            if ends is not None:
                overlaps = (indices <= t1 - 1) & (ends >= t0)
                train_mask &= ~overlaps

            train_idx = indices[train_mask]
            if train_idx.size == 0:
                continue
            yield train_idx, test_idx


def _n_samples(X) -> int:
    if X is None:
        raise ValueError("X is required to determine the number of samples")
    if hasattr(X, "shape"):
        return int(X.shape[0])
    return len(X)
