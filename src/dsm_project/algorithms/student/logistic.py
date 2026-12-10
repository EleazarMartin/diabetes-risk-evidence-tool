"""Transparent batch-gradient logistic regression.

Mathematical contract
---------------------
Model: for features ``x`` with weights ``w`` and bias ``b``, the predicted
probability of the positive class is the sigmoid of the linear score,

    p(x) = sigmoid(x @ w + b),  sigmoid(z) = 1 / (1 + exp(-z)).

Objective: mean binary cross-entropy (log loss) with optional L2 penalty,

    L(w, b) = -mean(y * log(p) + (1 - y) * log(1 - p)) + l2 * ||w||^2 / 2.

Gradient: with residual ``r = p - y``,

    dL/dw = X.T @ r / n + l2 * w,   dL/db = mean(r).

Optimizer: batch gradient descent with a fixed step size and a gradient-norm
stopping rule. Fitted state: ``coef_``, ``intercept_``, ``classes_``,
``loss_history_``, ``n_features_in_``.

Assumptions and failure conditions: the target must contain exactly the two
classes 0 and 1; features should be standardized to comparable scales, or
convergence will be slow; perfectly separable data push ``||w||`` toward
infinity unless ``l2 > 0``.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin


def _stable_sigmoid(scores: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate the sigmoid without overflow for large |score|."""

    out = np.empty_like(scores)
    positive = scores >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-scores[positive]))
    exp_score = np.exp(scores[~positive])
    out[~positive] = exp_score / (1.0 + exp_score)
    return out


class BatchLogisticRegressor(ClassifierMixin, BaseEstimator):
    """Fit binary logistic regression by batch gradient descent.

    Parameters
    ----------
    learning_rate
        Positive gradient-descent step size.
    max_iterations
        Positive number of parameter updates.
    tolerance
        Nonnegative gradient-norm stopping threshold.
    l2
        Nonnegative L2 penalty strength on the weights (never the bias).
    decision_threshold
        Probability cut in the open interval (0, 1) above which ``predict``
        returns the positive class. The default one half matches the usual
        convention; a promoted screen may carry a tuned operating point so
        that the deployed artifact's label decisions are reproducible.

    Notes
    -----
    This transparent implementation exists for mathematical verification and
    teaching evidence, not as a claim of superiority over mature solvers.
    Standardize features before fitting when their units differ.
    """

    def __init__(
        self,
        *,
        learning_rate: float = 0.1,
        max_iterations: int = 5_000,
        tolerance: float = 1e-8,
        l2: float = 0.0,
        decision_threshold: float = 0.5,
    ) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if max_iterations <= 0:
            raise ValueError("max_iterations must be positive")
        if tolerance < 0:
            raise ValueError("tolerance must be nonnegative")
        if l2 < 0:
            raise ValueError("l2 must be nonnegative")
        if not 0.0 < decision_threshold < 1.0:
            raise ValueError("decision_threshold must lie strictly between 0 and 1")
        self.learning_rate = float(learning_rate)
        self.max_iterations = int(max_iterations)
        self.tolerance = float(tolerance)
        self.l2 = float(l2)
        self.decision_threshold = float(decision_threshold)

    @staticmethod
    def _mean_log_loss(
        probabilities: NDArray[np.float64], targets: NDArray[np.float64]
    ) -> float:
        """Mean binary cross-entropy, clipped away from log(0)."""

        eps = 1e-12
        clipped = np.clip(probabilities, eps, 1.0 - eps)
        return float(
            -np.mean(
                targets * np.log(clipped) + (1.0 - targets) * np.log(1.0 - clipped)
            )
        )

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit the model and retain a reproducible objective trace."""

        array = np.asarray(features, dtype=float)
        target_array = np.asarray(targets, dtype=float)
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("features must be a nonempty two-dimensional array")
        if target_array.shape != (array.shape[0],):
            raise ValueError("targets must contain one value per observation")
        if not np.isfinite(array).all() or not np.isfinite(target_array).all():
            raise ValueError("features and targets must be finite")
        classes = np.unique(target_array)
        if not np.array_equal(classes, [0.0, 1.0]):
            raise ValueError("targets must contain exactly the two classes 0 and 1")

        sample_count, feature_count = array.shape
        weights = np.zeros(feature_count, dtype=float)
        bias = 0.0
        losses: list[float] = []
        for _ in range(self.max_iterations):
            probabilities = _stable_sigmoid(array @ weights + bias)
            penalty = 0.5 * self.l2 * float(weights @ weights)
            losses.append(self._mean_log_loss(probabilities, target_array) + penalty)
            residual = probabilities - target_array
            weight_gradient = array.T @ residual / sample_count + self.l2 * weights
            bias_gradient = float(residual.mean())
            gradient_norm = float(
                np.sqrt(weight_gradient @ weight_gradient + bias_gradient**2)
            )
            if gradient_norm <= self.tolerance:
                break
            weights -= self.learning_rate * weight_gradient
            bias -= self.learning_rate * bias_gradient

        self.coef_ = weights
        self.intercept_ = bias
        self.classes_ = np.array([0.0, 1.0])
        self.loss_history_ = np.asarray(losses)
        self.n_features_in_ = feature_count
        return self

    def _validated(self, features: ArrayLike) -> NDArray[np.float64]:
        if not hasattr(self, "coef_"):
            raise RuntimeError("fit must be called before predict")
        array = np.asarray(features, dtype=float)
        if array.ndim != 2 or array.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape for this fitted model")
        if not np.isfinite(array).all():
            raise ValueError("features must be finite")
        return array

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return class probabilities with columns ordered as ``classes_``."""

        array = self._validated(features)
        positive = _stable_sigmoid(array @ self.coef_ + self.intercept_)
        return np.column_stack([1.0 - positive, positive])

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict the positive class at the configured decision threshold."""

        positive = self.predict_proba(features)[:, 1]
        return (positive >= self.decision_threshold).astype(float)
