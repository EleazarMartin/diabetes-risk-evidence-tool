"""Transparent k-means clustering.

Mathematical contract
---------------------
Given ``n_clusters`` prototypes, k-means minimizes the within-cluster sum
of squared Euclidean distances (the inertia)

    J = sum_i || x_i - c_{a(i)} ||^2,  a(i) = argmin_k || x_i - c_k ||^2,

by Lloyd's alternation: assign each row to its nearest prototype, then move
each prototype to the mean of its assigned rows. Each full step cannot
increase J, so the recorded ``inertia_history_`` is non-increasing.
Initialization is k-means++: the first prototype is a data row drawn
uniformly, and each later prototype is drawn with probability proportional
to the squared distance from the nearest prototype chosen so far.

Stopping: prototypes move less than ``tolerance`` (summed squared shift) or
``max_iterations`` is reached. An emptied cluster is reseeded at the row
farthest from its current prototype, keeping all prototypes occupied.

J is non-convex, so a single run can stall in a poor local minimum;
``n_init`` independent seeded restarts are fitted and the lowest-inertia
run is kept. Because restart ``r`` draws from ``default_rng([random_state,
r])``, the candidate set for ``n_init = m`` contains the candidates for any
smaller ``n_init`` with the same seed, so the kept inertia is non-increasing
in ``n_init``.

Fitted state: ``cluster_centers_``, ``labels_``, ``inertia_``,
``inertia_history_``, ``n_iter_``, ``n_features_in_``.

Assumptions and failure conditions: features must share comparable scales
(standardize BRFSS indicators first); J is non-convex, so different seeds
may reach different local minima — fix ``random_state`` for reproducible
evidence and report sensitivity across seeds; ``n_clusters`` may not
exceed the number of observations.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator

from dsm_project.algorithms.student.neighbors import _pairwise_squared_distances


class KMeansClusterer(BaseEstimator):
    """Lloyd's k-means with k-means++ initialization.

    Parameters
    ----------
    n_clusters
        Positive number of prototypes to fit.
    max_iterations
        Positive cap on Lloyd iterations.
    tolerance
        Nonnegative summed-squared-shift stopping threshold.
    random_state
        Seed controlling initialization; fixed by default for reproducible
        course evidence.
    n_init
        Positive number of independent seeded restarts; the lowest-inertia
        run is kept.
    """

    def __init__(
        self,
        *,
        n_clusters: int = 4,
        max_iterations: int = 300,
        tolerance: float = 1e-8,
        random_state: int = 438,
        n_init: int = 1,
    ) -> None:
        if int(n_clusters) <= 0:
            raise ValueError("n_clusters must be positive")
        if int(max_iterations) <= 0:
            raise ValueError("max_iterations must be positive")
        if tolerance < 0:
            raise ValueError("tolerance must be nonnegative")
        if int(n_init) <= 0:
            raise ValueError("n_init must be positive")
        self.n_clusters = int(n_clusters)
        self.max_iterations = int(max_iterations)
        self.tolerance = float(tolerance)
        self.random_state = int(random_state)
        self.n_init = int(n_init)

    def _plus_plus_centers(
        self, array: NDArray[np.float64], generator: np.random.Generator
    ) -> NDArray[np.float64]:
        """Draw k-means++ initial prototypes from the data rows."""

        first = int(generator.integers(array.shape[0]))
        centers = [array[first]]
        for _ in range(1, self.n_clusters):
            squared = _pairwise_squared_distances(array, np.asarray(centers))
            nearest = squared.min(axis=1)
            total = float(nearest.sum())
            if total <= 0.0:
                # All remaining rows coincide with a chosen prototype.
                probabilities = np.full(array.shape[0], 1.0 / array.shape[0])
            else:
                probabilities = nearest / total
            choice = int(generator.choice(array.shape[0], p=probabilities))
            centers.append(array[choice])
        return np.asarray(centers, dtype=float)

    def fit(self, features: ArrayLike, targets: ArrayLike | None = None) -> Self:
        """Fit prototypes; ``targets`` is accepted and ignored by contract.

        Runs ``n_init`` independent seeded restarts and keeps the one with
        the lowest final inertia.
        """

        array = np.asarray(features, dtype=float)
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("features must be a nonempty two-dimensional array")
        if not np.isfinite(array).all():
            raise ValueError("features must be finite")
        if self.n_clusters > array.shape[0]:
            raise ValueError(
                "n_clusters may not exceed the number of observations"
            )

        best: dict | None = None
        for restart in range(self.n_init):
            candidate = self._fit_once(array, restart)
            if best is None or candidate["inertia"] < best["inertia"]:
                best = candidate

        self.cluster_centers_ = best["centers"]
        self.labels_ = best["labels"]
        self.inertia_ = best["inertia"]
        self.inertia_history_ = best["history"]
        self.n_iter_ = best["n_iter"]
        self.n_features_in_ = array.shape[1]
        return self

    def _fit_once(self, array: NDArray[np.float64], restart: int) -> dict:
        """One seeded Lloyd run; restart ``r`` seeds from [random_state, r]."""

        generator = np.random.default_rng([self.random_state, restart])
        centers = self._plus_plus_centers(array, generator)
        history: list[float] = []
        labels = np.zeros(array.shape[0], dtype=int)
        completed = 0
        for iteration in range(1, self.max_iterations + 1):
            completed = iteration
            squared = _pairwise_squared_distances(array, centers)
            labels = np.argmin(squared, axis=1)
            history.append(float(squared[np.arange(array.shape[0]), labels].sum()))
            updated = centers.copy()
            for index in range(self.n_clusters):
                members = array[labels == index]
                if members.shape[0] == 0:
                    # Reseed an emptied prototype at the worst-fit row.
                    farthest = int(
                        np.argmax(squared[np.arange(array.shape[0]), labels])
                    )
                    updated[index] = array[farthest]
                else:
                    updated[index] = members.mean(axis=0)
            shift = float(np.sum((updated - centers) ** 2))
            centers = updated
            if shift <= self.tolerance:
                break

        squared = _pairwise_squared_distances(array, centers)
        labels = np.argmin(squared, axis=1)
        return {
            "centers": centers,
            "labels": labels,
            "inertia": float(squared[np.arange(array.shape[0]), labels].sum()),
            "history": np.asarray(history),
            "n_iter": completed,
        }

    def predict(self, features: ArrayLike) -> NDArray[np.int64]:
        """Assign each row to its nearest fitted prototype."""

        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("fit must be called before predict")
        array = np.asarray(features, dtype=float)
        if array.ndim != 2 or array.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape for this fitted model")
        if not np.isfinite(array).all():
            raise ValueError("features must be finite")
        squared = _pairwise_squared_distances(array, self.cluster_centers_)
        return np.argmin(squared, axis=1)

    def fit_predict(
        self, features: ArrayLike, targets: ArrayLike | None = None
    ) -> NDArray[np.int64]:
        """Fit the prototypes and return the training assignments."""

        return self.fit(features).labels_
