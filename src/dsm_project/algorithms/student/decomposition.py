"""Transparent principal component analysis.

Mathematical contract
---------------------
Center the data by the column means ``mu`` and take the thin singular value
decomposition of the centered matrix,

    X - mu = U S V^T.

The rows of ``components_`` are the first ``n_components`` right singular
vectors (rows of V^T): orthonormal directions of maximal variance. With
``n`` observations, the variance explained by component ``j`` is
``S_j^2 / (n - 1)``, and the ratio divides by the total variance of the
centered data. ``transform`` projects centered rows onto the components;
``inverse_transform`` maps scores back, reconstructing exactly when all
components are kept.

Deterministic sign convention: each component is flipped so its largest-
magnitude coordinate is positive, fixing the SVD's sign ambiguity.

Fitted state: ``mean_``, ``components_``, ``singular_values_``,
``explained_variance_``, ``explained_variance_ratio_``,
``n_components_``, ``n_features_in_``.

Assumptions and failure conditions: PCA is scale-sensitive, so standardize
features measured in different units first (BRFSS mixes 0/1 flags with
0–30 counts); directions with tied variance are arbitrary within their
subspace; ``n_components`` may not exceed min(n_observations, n_features).
Requires at least two observations for a defined variance.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, TransformerMixin


class PrincipalComponentAnalysis(TransformerMixin, BaseEstimator):
    """SVD-based PCA with a deterministic sign convention.

    Parameters
    ----------
    n_components
        Positive number of directions to keep.
    """

    def __init__(self, *, n_components: int = 2) -> None:
        if int(n_components) <= 0:
            raise ValueError("n_components must be positive")
        self.n_components = int(n_components)

    def fit(self, features: ArrayLike, targets: ArrayLike | None = None) -> Self:
        """Fit the mean and principal directions; targets are ignored."""

        array = np.asarray(features, dtype=float)
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("features must be a nonempty two-dimensional array")
        if not np.isfinite(array).all():
            raise ValueError("features must be finite")
        if array.shape[0] < 2:
            raise ValueError("PCA requires at least two observations")
        limit = min(array.shape)
        if self.n_components > limit:
            raise ValueError(
                "n_components may not exceed min(n_observations, n_features)"
            )

        self.mean_ = array.mean(axis=0)
        centered = array - self.mean_
        _, singular_values, right_vectors = np.linalg.svd(
            centered, full_matrices=False
        )
        components = right_vectors[: self.n_components]
        # Deterministic signs: largest-magnitude coordinate positive.
        extremes = components[
            np.arange(components.shape[0]),
            np.argmax(np.abs(components), axis=1),
        ]
        components = components * np.where(extremes < 0, -1.0, 1.0)[:, None]

        total_variance = float(np.sum(singular_values**2) / (array.shape[0] - 1))
        kept = singular_values[: self.n_components]
        self.components_ = components
        self.singular_values_ = kept
        self.explained_variance_ = kept**2 / (array.shape[0] - 1)
        self.explained_variance_ratio_ = (
            self.explained_variance_ / total_variance
            if total_variance > 0
            else np.zeros_like(kept)
        )
        self.n_components_ = self.n_components
        self.n_features_in_ = array.shape[1]
        return self

    def _validated(
        self, features: ArrayLike, *, scores: bool = False
    ) -> NDArray[np.float64]:
        if not hasattr(self, "components_"):
            raise RuntimeError("fit must be called before transform")
        width = self.n_components_ if scores else self.n_features_in_
        array = np.asarray(features, dtype=float)
        if array.ndim != 2 or array.shape[1] != width:
            raise ValueError("features have the wrong shape for this fitted model")
        if not np.isfinite(array).all():
            raise ValueError("features must be finite")
        return array

    def transform(self, features: ArrayLike) -> NDArray[np.float64]:
        """Project centered rows onto the principal directions."""

        array = self._validated(features)
        return (array - self.mean_) @ self.components_.T

    def inverse_transform(self, scores: ArrayLike) -> NDArray[np.float64]:
        """Map component scores back to the original feature space."""

        array = self._validated(scores, scores=True)
        return array @ self.components_ + self.mean_
