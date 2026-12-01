"""Transparent k-nearest-neighbor estimators.

Mathematical contract
---------------------
Both estimators memorize the training set at ``fit`` and, at prediction
time, locate the ``n_neighbors`` training rows nearest to each query under
the Euclidean metric,

    d(x, z) = sqrt(sum_j (x_j - z_j)^2).

The classifier predicts by unweighted majority vote among those neighbors;
vote ties resolve deterministically to the smallest class label. The
regressor predicts the unweighted mean of the neighbors' targets.

Fitted state: ``training_features_``, ``training_targets_``,
``n_features_in_``, and for the classifier ``classes_``.

Assumptions and failure conditions: features must share comparable scales
(standardize first — BRFSS indicators mix 0/1 flags with 0–30 counts);
``n_neighbors`` may not exceed the number of training rows; distance ties
at the neighborhood boundary resolve by training-row order, so results are
deterministic for fixed training data.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


def _pairwise_squared_distances(
    queries: NDArray[np.float64], references: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Squared Euclidean distances between query and reference rows."""

    cross = queries @ references.T
    query_norms = np.sum(queries**2, axis=1)[:, None]
    reference_norms = np.sum(references**2, axis=1)[None, :]
    squared = query_norms - 2.0 * cross + reference_norms
    return np.maximum(squared, 0.0)


class _NearestNeighborBase(BaseEstimator):
    """Shared validation, storage, and neighbor search."""

    def __init__(self, *, n_neighbors: int = 5) -> None:
        if int(n_neighbors) <= 0:
            raise ValueError("n_neighbors must be positive")
        self.n_neighbors = int(n_neighbors)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Memorize the validated training observations."""

        array = np.asarray(features, dtype=float)
        target_array = np.asarray(targets)
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("features must be a nonempty two-dimensional array")
        if target_array.shape != (array.shape[0],):
            raise ValueError("targets must contain one value per observation")
        if not np.isfinite(array).all():
            raise ValueError("features must be finite")
        if self.n_neighbors > array.shape[0]:
            raise ValueError(
                "n_neighbors may not exceed the number of training observations"
            )
        self._validate_targets(target_array)
        self.training_features_ = array
        self.training_targets_ = target_array
        self.n_features_in_ = array.shape[1]
        return self

    def _validate_targets(self, targets: NDArray) -> None:
        raise NotImplementedError

    def _neighbor_indices(self, features: ArrayLike) -> NDArray[np.int64]:
        if not hasattr(self, "training_features_"):
            raise RuntimeError("fit must be called before predict")
        array = np.asarray(features, dtype=float)
        if array.ndim != 2 or array.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape for this fitted model")
        if not np.isfinite(array).all():
            raise ValueError("features must be finite")
        distances = _pairwise_squared_distances(array, self.training_features_)
        # argsort is stable, so boundary distance ties resolve by row order.
        return np.argsort(distances, axis=1, kind="stable")[:, : self.n_neighbors]


class KNearestClassifier(ClassifierMixin, _NearestNeighborBase):
    """Majority-vote k-nearest-neighbor classification."""

    def _validate_targets(self, targets: NDArray) -> None:
        if not np.isfinite(np.asarray(targets, dtype=float)).all():
            raise ValueError("targets must be finite")
        if np.unique(targets).size < 2:
            raise ValueError("targets must contain at least two classes")

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        super().fit(features, np.asarray(targets, dtype=float))
        self.classes_ = np.unique(self.training_targets_)
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return neighborhood vote shares, columns ordered as ``classes_``."""

        neighbors = self._neighbor_indices(features)
        neighbor_targets = self.training_targets_[neighbors]
        votes = np.stack(
            [
                np.mean(neighbor_targets == label, axis=1)
                for label in self.classes_
            ],
            axis=1,
        )
        return votes

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict the majority class; ties go to the smallest label."""

        votes = self.predict_proba(features)
        # argmax returns the first maximum; classes_ is sorted ascending.
        return self.classes_[np.argmax(votes, axis=1)]


class KNearestRegressor(RegressorMixin, _NearestNeighborBase):
    """Neighborhood-mean k-nearest-neighbor regression."""

    def _validate_targets(self, targets: NDArray) -> None:
        if not np.isfinite(np.asarray(targets, dtype=float)).all():
            raise ValueError("targets must be finite")

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        return super().fit(features, np.asarray(targets, dtype=float))

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict the unweighted mean of the nearest training targets."""

        neighbors = self._neighbor_indices(features)
        return self.training_targets_[neighbors].mean(axis=1)
