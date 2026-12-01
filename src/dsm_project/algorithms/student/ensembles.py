"""Transparent bootstrap-aggregated (bagged) tree ensembles.

Mathematical contract
---------------------
Bagging fits ``n_estimators`` copies of a high-variance base learner — here
the project's own CART-style trees — each on a bootstrap resample of the
training data (``n`` rows drawn with replacement). Predictions aggregate:
the regressor averages member predictions, and the classifier averages
member leaf-probability estimates and takes the most probable class (ties
to the smallest label).

Averaging ``m`` identically distributed predictors with pairwise
correlation ``rho`` and variance ``v`` yields variance
``rho * v + (1 - rho) * v / m``: aggregation reduces the variance term of
the error while leaving bias essentially unchanged, which is why deep,
unpruned trees are the standard base learner.

Fitted state: ``estimators_`` (the fitted member trees), ``classes_`` for
the classifier, and ``n_features_in_``.

Assumptions and failure conditions: members are trained on resamples of
the same data, so bagging cannot repair a biased base learner; randomness
is controlled entirely by ``random_state`` (fixed by default) for
reproducible course evidence.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from dsm_project.algorithms.student.trees import (
    DecisionTreeGiniClassifier,
    DecisionTreeVarianceRegressor,
)


class _BaggedTreesBase(BaseEstimator):
    """Shared bootstrap-fitting machinery."""

    def __init__(
        self,
        *,
        n_estimators: int = 25,
        max_depth: int = 8,
        min_samples_leaf: int = 1,
        random_state: int = 438,
    ) -> None:
        if int(n_estimators) <= 0:
            raise ValueError("n_estimators must be positive")
        # Depth and leaf-size validation is delegated to the base tree.
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.random_state = int(random_state)

    def _make_tree(self):
        raise NotImplementedError

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit each member tree on an independent bootstrap resample."""

        array = np.asarray(features, dtype=float)
        target_array = np.asarray(targets, dtype=float)
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("features must be a nonempty two-dimensional array")
        if target_array.shape != (array.shape[0],):
            raise ValueError("targets must contain one value per observation")
        if not np.isfinite(array).all() or not np.isfinite(target_array).all():
            raise ValueError("features and targets must be finite")
        self._prepare_targets(target_array)

        generator = np.random.default_rng(self.random_state)
        sample_count = array.shape[0]
        self.estimators_ = []
        for _ in range(self.n_estimators):
            rows = generator.integers(0, sample_count, size=sample_count)
            tree = self._make_tree()
            tree.fit(array[rows], target_array[rows])
            self.estimators_.append(tree)
        self.n_features_in_ = array.shape[1]
        return self

    def _prepare_targets(self, targets: NDArray[np.float64]) -> None:
        """Hook for the classifier's class bookkeeping."""

    def _check_ready(self, features: ArrayLike) -> NDArray[np.float64]:
        if not hasattr(self, "estimators_"):
            raise RuntimeError("fit must be called before predict")
        array = np.asarray(features, dtype=float)
        if array.ndim != 2 or array.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape for this fitted model")
        if not np.isfinite(array).all():
            raise ValueError("features must be finite")
        return array


class BaggedTreesClassifier(ClassifierMixin, _BaggedTreesBase):
    """Probability-averaging bagged classification trees."""

    def _prepare_targets(self, targets: NDArray[np.float64]) -> None:
        self.classes_ = np.unique(targets)
        if self.classes_.size < 2:
            raise ValueError("targets must contain at least two classes")

    def _make_tree(self) -> DecisionTreeGiniClassifier:
        return DecisionTreeGiniClassifier(
            max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf
        )

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Average member leaf shares, columns ordered as ``classes_``.

        A bootstrap resample may miss a rare class entirely, so each
        member's columns are aligned into the ensemble's class order.
        """

        array = self._check_ready(features)
        votes = np.zeros((array.shape[0], self.classes_.size))
        for tree in self.estimators_:
            member = tree.predict_proba(array)
            columns = np.searchsorted(self.classes_, tree.classes_)
            votes[:, columns] += member
        return votes / self.n_estimators

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict the most probable class; ties go to the smallest label."""

        probabilities = self.predict_proba(features)
        return self.classes_[np.argmax(probabilities, axis=1)]


class BaggedTreesRegressor(RegressorMixin, _BaggedTreesBase):
    """Mean-aggregating bagged regression trees."""

    def _make_tree(self) -> DecisionTreeVarianceRegressor:
        return DecisionTreeVarianceRegressor(
            max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf
        )

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Average the member trees' predictions."""

        array = self._check_ready(features)
        predictions = np.stack(
            [tree.predict(array) for tree in self.estimators_], axis=0
        )
        return predictions.mean(axis=0)
