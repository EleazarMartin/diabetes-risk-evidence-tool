"""Transparent DBSCAN density-based clustering.

Mathematical contract
---------------------
Fix a radius ``eps`` and a threshold ``min_samples``. A row is a *core
point* when at least ``min_samples`` rows (itself included) lie within
Euclidean distance ``eps`` of it. Two core points within ``eps`` of each
other are *density-connected*; clusters are the connected components of
the core points under that relation, found here by breadth-first
expansion. A non-core row within ``eps`` of a core point is a *border
point* of that core point's cluster; every other row is *noise*, labeled
``-1``.

Unlike k-means, the number of clusters is not chosen in advance, clusters
may take arbitrary shapes, and outliers are named rather than absorbed.
The algorithm is deterministic given the data order: clusters are seeded
by scanning rows in index order, and a border point reachable from two
clusters joins the one whose core reached it first in the expansion.

Fitted state: ``labels_`` (cluster index per training row, ``-1`` for
noise), ``core_sample_indices_``, ``n_clusters_``, ``n_features_in_``.

Assumptions and failure conditions: Euclidean distance makes the usual
scaling demand (standardize BRFSS indicators first); ``eps`` is scale-
dependent and the clustering can change sharply with it; distances are
computed as a dense pairwise matrix, costing O(n^2) memory — subsample
large datasets. DBSCAN assigns training labels only; it defines no
prediction rule for unseen rows.
"""

from __future__ import annotations

from collections import deque
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator

from dsm_project.algorithms.student.neighbors import _pairwise_squared_distances

NOISE = -1


class DBSCANClusterer(BaseEstimator):
    """Breadth-first DBSCAN over a dense Euclidean distance matrix.

    Parameters
    ----------
    eps
        Positive neighborhood radius.
    min_samples
        Positive neighbor count (the row itself included) that makes a
        row a core point.
    """

    def __init__(self, *, eps: float = 0.5, min_samples: int = 5) -> None:
        if eps <= 0:
            raise ValueError("eps must be positive")
        if int(min_samples) <= 0:
            raise ValueError("min_samples must be positive")
        self.eps = float(eps)
        self.min_samples = int(min_samples)

    def fit(self, features: ArrayLike, targets: ArrayLike | None = None) -> Self:
        """Label every training row; ``targets`` is accepted and ignored."""

        array = np.asarray(features, dtype=float)
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("features must be a nonempty two-dimensional array")
        if not np.isfinite(array).all():
            raise ValueError("features must be finite")

        squared = _pairwise_squared_distances(array, array)
        within = squared <= self.eps**2
        neighbor_counts = within.sum(axis=1)
        is_core = neighbor_counts >= self.min_samples
        neighbor_lists = [np.flatnonzero(row) for row in within]

        labels = np.full(array.shape[0], NOISE, dtype=int)
        cluster = 0
        for seed in range(array.shape[0]):
            if labels[seed] != NOISE or not is_core[seed]:
                continue
            # Breadth-first expansion of one density-connected component.
            labels[seed] = cluster
            frontier = deque([seed])
            while frontier:
                point = frontier.popleft()
                if not is_core[point]:
                    continue  # Border points adopt a label but never expand.
                for neighbor in neighbor_lists[point]:
                    if labels[neighbor] == NOISE:
                        labels[neighbor] = cluster
                        frontier.append(int(neighbor))
            cluster += 1

        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(is_core)
        self.n_clusters_ = cluster
        self.n_features_in_ = array.shape[1]
        return self

    def fit_predict(
        self, features: ArrayLike, targets: ArrayLike | None = None
    ) -> NDArray[np.int64]:
        """Fit the clusterer and return the training labels."""

        return self.fit(features).labels_
