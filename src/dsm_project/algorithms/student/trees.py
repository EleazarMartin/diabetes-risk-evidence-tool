"""Transparent CART-style decision trees.

Mathematical contract
---------------------
A tree partitions the feature space with axis-aligned rules of the form
``x[feature] <= threshold``. Growth is greedy: at each node, every feature
and every midpoint between consecutive distinct sorted values is scored,
and the split maximizing the impurity decrease

    decrease = impurity(node) - (n_L * impurity(L) + n_R * impurity(R)) / n

is taken. Classification impurity is the Gini index ``1 - sum_k p_k^2``;
regression impurity is the within-node variance (so decrease is variance
reduction). Leaves predict the majority class (ties to the smallest label)
or the node mean.

Stopping: maximum depth, minimum samples to split, minimum samples per
leaf, pure nodes, or no positive-decrease split. For random forests,
``max_features`` restricts each node's split search to a fresh uniform
random subset of features drawn with the tree's seeded generator; the
default considers every feature and is fully deterministic. The split search scans
prefix statistics over each sorted feature, costing
O(features * n log n) per node.

Fitted state: ``tree_`` (root node), ``n_features_in_``, and for the
classifier ``classes_``. Trees are deterministic: ties in the split score
resolve to the lowest feature index, then the lowest threshold.

Assumptions and failure conditions: no feature scaling is required;
unbounded depth on noisy data memorizes the training set, so depth is the
primary capacity control; extrapolation beyond observed feature ranges
follows whichever leaf the rules assign.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

_MINIMUM_DECREASE = 1e-12


@dataclass
class _Node:
    """One tree node; leaves carry a value and no children."""

    value: NDArray[np.float64]
    feature: int = -1
    threshold: float = 0.0
    left: _Node | None = None
    right: _Node | None = None

    @property
    def is_leaf(self) -> bool:
        return self.left is None


def _best_split_for_feature(
    column: NDArray[np.float64],
    left_stats: NDArray[np.float64],
    total_stats: NDArray[np.float64],
    impurity_from_stats,
    min_samples_leaf: int,
) -> tuple[float, float]:
    """Score every valid threshold on one pre-sorted feature column.

    ``left_stats[i]`` holds sufficient statistics of the first ``i + 1``
    sorted rows; ``total_stats`` holds the whole node's. Returns the best
    (decrease, threshold) pair, with decrease ``-inf`` when no threshold
    is valid.
    """

    sample_count = column.shape[0]
    sizes = np.arange(1, sample_count, dtype=float)
    distinct = column[:-1] < column[1:]
    large_enough = (sizes >= min_samples_leaf) & (
        sample_count - sizes >= min_samples_leaf
    )
    valid = distinct & large_enough
    if not np.any(valid):
        return float("-inf"), 0.0

    left = left_stats[:-1]
    right = total_stats[None, :] - left
    weighted = (
        sizes * impurity_from_stats(left, sizes)
        + (sample_count - sizes) * impurity_from_stats(right, sample_count - sizes)
    ) / sample_count
    parent = impurity_from_stats(total_stats[None, :], np.array([sample_count]))[0]
    decreases = np.where(valid, parent - weighted, float("-inf"))
    best = int(np.argmax(decreases))
    threshold = float((column[best] + column[best + 1]) / 2.0)
    return float(decreases[best]), threshold


class _DecisionTreeBase(BaseEstimator):
    """Shared validation, greedy growth, and traversal."""

    def __init__(
        self,
        *,
        max_depth: int = 5,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | None = None,
        random_state: int = 438,
    ) -> None:
        if int(max_depth) <= 0:
            raise ValueError("max_depth must be positive")
        if int(min_samples_split) < 2:
            raise ValueError("min_samples_split must be at least two")
        if int(min_samples_leaf) < 1:
            raise ValueError("min_samples_leaf must be at least one")
        if max_features is not None and int(max_features) <= 0:
            raise ValueError("max_features must be positive when given")
        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = None if max_features is None else int(max_features)
        self.random_state = int(random_state)

    # Subclasses define the statistics driving impurity and leaf values.
    def _target_statistics(self, targets: NDArray) -> NDArray[np.float64]:
        raise NotImplementedError

    def _impurity_from_stats(self, stats: NDArray, sizes: NDArray) -> NDArray:
        raise NotImplementedError

    def _leaf_value(self, targets: NDArray) -> NDArray[np.float64]:
        raise NotImplementedError

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Grow the tree greedily from validated inputs."""

        array = np.asarray(features, dtype=float)
        target_array = np.asarray(targets, dtype=float)
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("features must be a nonempty two-dimensional array")
        if target_array.shape != (array.shape[0],):
            raise ValueError("targets must contain one value per observation")
        if not np.isfinite(array).all() or not np.isfinite(target_array).all():
            raise ValueError("features and targets must be finite")
        if self.max_features is not None and self.max_features > array.shape[1]:
            raise ValueError(
                "max_features may not exceed the number of features"
            )
        self._prepare_targets(target_array)
        self.n_features_in_ = array.shape[1]
        self._generator = np.random.default_rng(self.random_state)
        self.tree_ = self._grow(array, target_array, depth=0)
        del self._generator
        return self

    def _prepare_targets(self, targets: NDArray[np.float64]) -> None:
        """Hook for the classifier's class bookkeeping."""

    def _grow(
        self,
        features: NDArray[np.float64],
        targets: NDArray[np.float64],
        depth: int,
    ) -> _Node:
        node = _Node(value=self._leaf_value(targets))
        sample_count = features.shape[0]
        statistics = self._target_statistics(targets)
        parent_impurity = self._impurity_from_stats(
            statistics[None, :], np.array([sample_count])
        )[0]
        if (
            depth >= self.max_depth
            or sample_count < self.min_samples_split
            or parent_impurity <= _MINIMUM_DECREASE
        ):
            return node

        if self.max_features is None:
            candidates = range(features.shape[1])
        else:
            candidates = self._generator.choice(
                features.shape[1], size=self.max_features, replace=False
            )
        best_decrease = _MINIMUM_DECREASE
        best_feature = -1
        best_threshold = 0.0
        for feature in candidates:
            order = np.argsort(features[:, feature], kind="stable")
            column = features[order, feature]
            cumulative = np.cumsum(
                self._row_statistics(targets[order]), axis=0
            )
            decrease, threshold = _best_split_for_feature(
                column,
                cumulative,
                statistics,
                self._impurity_from_stats,
                self.min_samples_leaf,
            )
            if decrease > best_decrease:
                best_decrease = decrease
                best_feature = feature
                best_threshold = threshold

        if best_feature < 0:
            return node

        goes_left = features[:, best_feature] <= best_threshold
        node.feature = int(best_feature)
        node.threshold = best_threshold
        node.left = self._grow(
            features[goes_left], targets[goes_left], depth + 1
        )
        node.right = self._grow(
            features[~goes_left], targets[~goes_left], depth + 1
        )
        return node

    def _row_statistics(self, targets: NDArray) -> NDArray[np.float64]:
        raise NotImplementedError

    def _leaf_values_for(self, features: ArrayLike) -> NDArray[np.float64]:
        if not hasattr(self, "tree_"):
            raise RuntimeError("fit must be called before predict")
        array = np.asarray(features, dtype=float)
        if array.ndim != 2 or array.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape for this fitted model")
        if not np.isfinite(array).all():
            raise ValueError("features must be finite")
        values = np.empty((array.shape[0], self.tree_.value.shape[0]))
        for index, row in enumerate(array):
            node = self.tree_
            while not node.is_leaf:
                node = node.left if row[node.feature] <= node.threshold else node.right
            values[index] = node.value
        return values


class DecisionTreeGiniClassifier(ClassifierMixin, _DecisionTreeBase):
    """Greedy Gini-impurity classification tree."""

    def _prepare_targets(self, targets: NDArray[np.float64]) -> None:
        self.classes_ = np.unique(targets)
        if self.classes_.size < 2:
            raise ValueError("targets must contain at least two classes")
        self._encoded = np.searchsorted(self.classes_, targets)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        super().fit(features, targets)
        del self._encoded
        return self

    def _row_statistics(self, targets: NDArray) -> NDArray[np.float64]:
        encoded = np.searchsorted(self.classes_, targets)
        return np.eye(self.classes_.size)[encoded]

    def _target_statistics(self, targets: NDArray) -> NDArray[np.float64]:
        return self._row_statistics(targets).sum(axis=0)

    def _impurity_from_stats(self, stats: NDArray, sizes: NDArray) -> NDArray:
        shares = stats / sizes[:, None] if stats.ndim == 2 else stats / sizes
        return 1.0 - np.sum(shares**2, axis=-1)

    def _leaf_value(self, targets: NDArray) -> NDArray[np.float64]:
        counts = self._target_statistics(targets)
        return counts / counts.sum()

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return leaf class shares, columns ordered as ``classes_``."""

        return self._leaf_values_for(features)

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict the leaf-majority class; ties go to the smallest label."""

        probabilities = self.predict_proba(features)
        return self.classes_[np.argmax(probabilities, axis=1)]


class DecisionTreeVarianceRegressor(RegressorMixin, _DecisionTreeBase):
    """Greedy variance-reduction regression tree."""

    def _row_statistics(self, targets: NDArray) -> NDArray[np.float64]:
        return np.stack([targets, targets**2], axis=1)

    def _target_statistics(self, targets: NDArray) -> NDArray[np.float64]:
        return np.array([targets.sum(), np.sum(targets**2)])

    def _impurity_from_stats(self, stats: NDArray, sizes: NDArray) -> NDArray:
        sums = stats[..., 0]
        squares = stats[..., 1]
        variance = squares / sizes - (sums / sizes) ** 2
        return np.maximum(variance, 0.0)

    def _leaf_value(self, targets: NDArray) -> NDArray[np.float64]:
        return np.array([float(targets.mean())])

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict each row's leaf mean."""

        return self._leaf_values_for(features)[:, 0]
