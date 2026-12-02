"""Mathematical and failure-mode tests for the student k-means clusterer."""

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.clustering import KMeansClusterer


def test_recovers_hand_computable_prototypes() -> None:
    # Two tight groups on a line: the optimal prototypes are the group
    # means, 0.1 and 10.05, and the assignments separate the groups.
    features = np.array([[0.0], [0.1], [0.2], [10.0], [10.1]])

    model = KMeansClusterer(n_clusters=2).fit(features)
    centers = np.sort(model.cluster_centers_[:, 0])

    np.testing.assert_allclose(centers, [0.1, 10.05], atol=1e-8)
    labels = model.labels_
    assert len({labels[0], labels[1], labels[2]}) == 1
    assert len({labels[3], labels[4]}) == 1
    assert labels[0] != labels[3]


def test_inertia_matches_its_definition_and_never_increases() -> None:
    rng = np.random.default_rng(438)
    features = rng.normal(size=(120, 3))

    model = KMeansClusterer(n_clusters=4).fit(features)

    by_hand = float(
        np.sum(
            np.min(
                np.sum(
                    (features[:, None, :] - model.cluster_centers_[None]) ** 2,
                    axis=2,
                ),
                axis=1,
            )
        )
    )
    assert model.inertia_ == pytest.approx(by_hand)
    assert np.all(np.diff(model.inertia_history_) <= 1e-9)


def test_fixed_seed_is_reproducible() -> None:
    rng = np.random.default_rng(1)
    features = rng.normal(size=(80, 2))

    first = KMeansClusterer(n_clusters=3, random_state=7).fit(features)
    second = KMeansClusterer(n_clusters=3, random_state=7).fit(features)

    np.testing.assert_array_equal(first.cluster_centers_, second.cluster_centers_)
    np.testing.assert_array_equal(first.labels_, second.labels_)


def test_matches_trusted_kmeans_on_separated_blobs() -> None:
    features, _ = make_blobs(
        n_samples=300, centers=3, cluster_std=0.4, random_state=438
    )

    model = KMeansClusterer(n_clusters=3).fit(features)
    trusted = KMeans(n_clusters=3, n_init=10, random_state=0).fit(features)

    # Both must find the same optimum: equal inertia and matching
    # prototypes after sorting (labels are arbitrary permutations).
    assert model.inertia_ == pytest.approx(trusted.inertia_, rel=1e-6)
    mine = model.cluster_centers_[np.lexsort(model.cluster_centers_.T)]
    theirs = trusted.cluster_centers_[np.lexsort(trusted.cluster_centers_.T)]
    np.testing.assert_allclose(mine, theirs, atol=1e-6)


def test_predict_assigns_new_rows_to_nearest_prototype() -> None:
    features = np.array([[0.0], [0.2], [10.0], [10.2]])
    model = KMeansClusterer(n_clusters=2).fit(features)

    labels = model.predict([[0.05], [9.9]])

    assert labels[0] == model.predict([[0.1]])[0]
    assert labels[1] == model.predict([[10.1]])[0]
    assert labels[0] != labels[1]


def test_duplicate_rows_do_not_break_initialization() -> None:
    features = np.array([[1.0, 1.0]] * 6 + [[5.0, 5.0]] * 6)

    model = KMeansClusterer(n_clusters=2).fit(features)

    assert model.inertia_ == pytest.approx(0.0, abs=1e-12)


def test_rejects_invalid_construction_and_inputs() -> None:
    with pytest.raises(ValueError, match="n_clusters must be positive"):
        KMeansClusterer(n_clusters=0)
    with pytest.raises(ValueError, match="max_iterations"):
        KMeansClusterer(max_iterations=0)
    with pytest.raises(ValueError, match="tolerance"):
        KMeansClusterer(tolerance=-1.0)

    with pytest.raises(ValueError, match="two-dimensional"):
        KMeansClusterer(n_clusters=1).fit([1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        KMeansClusterer(n_clusters=1).fit([[np.nan]])
    with pytest.raises(ValueError, match="may not exceed"):
        KMeansClusterer(n_clusters=3).fit([[1.0], [2.0]])


def test_rejects_use_before_fit_and_wrong_shapes() -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        KMeansClusterer().predict([[1.0]])

    fitted = KMeansClusterer(n_clusters=2).fit([[0.0], [1.0], [10.0]])
    with pytest.raises(ValueError, match="wrong shape"):
        fitted.predict([[1.0, 2.0]])


def test_registry_constructs_the_clusterer() -> None:
    model = create_student_algorithm("k_means", n_clusters=5, random_state=3)

    assert isinstance(model, KMeansClusterer)
    assert model.n_clusters == 5
    assert model.random_state == 3


def test_restarts_keep_the_lowest_inertia_run() -> None:
    # The candidate set for n_init = m contains the candidates for any
    # smaller n_init with the same seed, so inertia is non-increasing in
    # n_init; on data with competing local minima the inequality is strict
    # often enough to matter, but the guarantee itself is what we test.
    rng = np.random.default_rng(438)
    features = np.vstack([
        rng.normal(loc=center, scale=0.6, size=(40, 3))
        for center in (0.0, 3.0, 6.0, 9.0)
    ])

    single = KMeansClusterer(n_clusters=4, random_state=438, n_init=1).fit(features)
    restarted = KMeansClusterer(n_clusters=4, random_state=438, n_init=8).fit(features)

    assert restarted.inertia_ <= single.inertia_ + 1e-9


def test_rejects_nonpositive_n_init() -> None:
    with pytest.raises(ValueError, match="n_init must be positive"):
        KMeansClusterer(n_init=0)
