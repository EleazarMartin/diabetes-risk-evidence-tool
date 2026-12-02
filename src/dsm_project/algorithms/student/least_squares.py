"""Transparent closed-form linear regression.

Mathematical contract
---------------------
Augment the features with a constant column and minimize the mean squared
error; the optimal parameters solve the normal equations

    (A^T A) theta = A^T y,   A = [X, 1].

This implementation solves the equivalent least-squares problem with a
singular value decomposition (``numpy.linalg.lstsq``), which returns the
minimum-norm solution when ``A^T A`` is singular (collinear features)
instead of failing. The fitted model predicts ``X @ coef_ + intercept_``.

This complements the template's gradient-descent exemplar
(``BatchLinearRegressor``): the two approaches minimize the same objective,
so on well-conditioned data their fitted parameters must agree — which the
tests verify directly, closing the loop between the iterative and analytic
views taught in class.

Fitted state: ``coef_``, ``intercept_``, ``n_features_in_``.

Assumptions and failure conditions: errors are treated symmetrically
(squared loss is outlier-sensitive); perfectly collinear features make the
solution non-unique — the minimum-norm one is returned; no regularization
is applied.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin


class LeastSquaresRegressor(RegressorMixin, BaseEstimator):
    """Exact minimum-norm ordinary least squares via SVD."""

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Solve the least-squares problem for coefficients and intercept."""

        array = np.asarray(features, dtype=float)
        target_array = np.asarray(targets, dtype=float)
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("features must be a nonempty two-dimensional array")
        if target_array.shape != (array.shape[0],):
            raise ValueError("targets must contain one value per observation")
        if not np.isfinite(array).all() or not np.isfinite(target_array).all():
            raise ValueError("features and targets must be finite")

        augmented = np.column_stack([array, np.ones(array.shape[0])])
        solution, _, _, _ = np.linalg.lstsq(augmented, target_array, rcond=None)
        self.coef_ = solution[:-1]
        self.intercept_ = float(solution[-1])
        self.n_features_in_ = array.shape[1]
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Evaluate the fitted affine model."""

        if not hasattr(self, "coef_"):
            raise RuntimeError("fit must be called before predict")
        array = np.asarray(features, dtype=float)
        if array.ndim != 2 or array.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape for this fitted model")
        if not np.isfinite(array).all():
            raise ValueError("features must be finite")
        return array @ self.coef_ + self.intercept_
