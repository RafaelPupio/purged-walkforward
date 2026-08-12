# purged-walkforward

Purged, embargoed walk-forward cross-validation for time series with **overlapping labels**.
NumPy only; follows scikit-learn's cross-validator protocol, so it drops into
`cross_val_score` and `GridSearchCV` without sklearn being a dependency.

```python
from purged_walkforward import PurgedWalkForwardSplit, uniqueness_weights

cv = PurgedWalkForwardSplit(n_splits=5, embargo=0.02)
for train, test in cv.split(X, label_ends=ends):
    model.fit(X[train], y[train], sample_weight=uniqueness_weights(ends)[train])
    score(model, X[test], y[test])
```

`ends[i]` is the index at which sample `i`'s label resolves. That single array is what
makes purging possible.

## Why K-fold lies on time series

If your label answers *"what happened over the next N steps?"*, your samples are not
independent, and `KFold(shuffle=True)` will report skill that does not exist.

Here is that failure, reproduced by the test suite on a **random walk** — a series whose
future direction is unpredictable by construction, so the honest score is chance:

```
shuffled K-fold : 0.861
purged walk-fwd : 0.646
```

Nothing in that data is predictable. The 0.861 is entirely an artefact of three things:

1. **Look-ahead.** Shuffling puts future rows in the training set.
2. **Overlap leakage.** Sample `t`'s label covers `t+1 … t+60`; sample `t+1`'s covers
   `t+2 … t+61`. Train on one, test on the other, and they share 98% of the outcome they
   are each supposed to predict independently.
3. **Feature smoothness.** Moving-average features — the most common feature engineering
   there is — make adjacent samples near-identical. The model is not predicting. It is
   recognising a neighbour it already saw the answer for.

Run it yourself: `python3 -m unittest test_purged_walkforward -v`

## What this does about it

| Mechanism | What it removes |
|-----------|-----------------|
| **Walk-forward** | Look-ahead. Folds run in time order — train on the past, test on the future. |
| **Purge** | Overlap leakage. Training samples whose label window reaches into the test fold are dropped. |
| **Embargo** | Residual serial correlation just past the fold boundary, which purging alone does not catch. |
| **Uniqueness weights** | Over-confidence. Samples whose label windows overlap many others are down-weighted, so a crowded stretch is not counted once per row. |

## An honest caveat

In the demo above, purged walk-forward scores **0.646, not 0.500** — and that gap is not
residual leakage.

Heavily autocorrelated labels arrive in **long runs**, so a contiguous test fold can be
dominated by one class. A model predicting the majority looks better than chance without
knowing anything. **Purging fixes leakage; it does not fix class imbalance.** Check the
class balance of each fold and compare against a majority-class baseline per fold, not
against 0.5.

Anyone selling you a validation scheme that makes the problem disappear entirely is
selling you the same over-confidence in a new wrapper.

## API

### `PurgedWalkForwardSplit(n_splits=5, embargo=0.01, expanding=True, include_future=False)`

- **`n_splits`** — number of sequential test folds. Yields `n_splits - 1` train/test pairs,
  since the first block is training-only.
- **`embargo`** — fraction of the series silenced immediately after each test fold. `0.02` = 2%.
- **`expanding`** — `True` grows the training window from the start (standard walk-forward);
  `False` uses a fixed-size rolling window, preferable when the process is non-stationary.
- **`include_future`** — `True` also trains on data after the embargo. Uses more data, but
  only defensible when you are explicitly not simulating live deployment.

`split(X, y=None, groups=None, label_ends=None)` accepts the spans as either `label_ends`
or `groups` — the latter lets them ride through sklearn helpers that only forward `groups`.

**Without `label_ends` the splitter still walks forward and embargoes, but cannot purge,
and emits a `RuntimeWarning` saying so.** Silent non-purging is how this class of bug
survives code review.

### `average_uniqueness(label_ends)` → weights in (0, 1]

```python
>>> average_uniqueness(np.array([0, 1, 2]))     # no overlap
array([1., 1., 1.])
>>> average_uniqueness(np.array([1, 2, 2]))     # overlapping spans
array([0.75, 0.5 , 0.5 ])
```

`concurrency[t]` counts label windows covering step `t`; a sample's weight is the mean of
`1/concurrency` across its own span. Computed in O(n) via a difference array and prefix
sums, not O(n × span).

### `uniqueness_weights(label_ends, normalize=True)`

The same weights, rescaled to average 1.0 so loss magnitudes stay comparable to an
unweighted fit. Pass straight to `fit(..., sample_weight=...)`.

## Install

```bash
curl -O https://raw.githubusercontent.com/RafaelPupio/purged-walkforward/main/purged_walkforward.py
```

Single file, NumPy only.

## Credit

Method from Marcos López de Prado, *Advances in Financial Machine Learning* (2018),
chapters 4 and 7. This is a clean-room implementation of published methodology — the
approach is his, the code is mine, and the caveat above is the part most implementations
leave out.

## License

MIT
