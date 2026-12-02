"""Mathematical and failure-mode tests for the student DBSCAN."""

import numpy as np
import pytest
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.density import NOISE, DBSCANClusterer


def test_hand_computable_clusters_and_noise() -> None:
    # Two tight groups and one isolated row. With eps=0.5 and
    # min_samples=2, each group is one cluster and the isolated row has
    # no neighbor within eps, so it must be labeled noise (-1).
    features = np.array(
        [[0.0], [0.3], [0.6], [10.0], [10.3], [50.0]]
    )

    model = DBSCANClusterer(eps=0.5, min_samples=2).fit(features)

    assert model.n_clusters_ == 2
    assert model.labels_[0] == model.labels_[1] == model.labels_[2]
    assert model.labels_[3] == model.labels_[4]
    assert model.labels_[0] != model.labels_[3]
    assert model.labels_[5] == NOISE


def test_core_and_border_points_follow_the_definitions() -> None:
    # Chain 0.0 - 0.4 - 0.8 with eps=0.5: the middle row has three
    # neighbors (itself included) and is core at min_samples=3; the ends
    # have two each, so they are border points of the same cluster.
    features = np.array([[0.0], [0.4], [0.8]])

    model = DBSCANClusterer(eps=0.5, min_samples=3).fit(features)

    np.testing.assert_array_equal(model.core_sample_indices_, [1])
    assert model.n_clusters_ == 1
    assert set(model.labels_) == {0}


def test_everything_noise_when_density_is_insufficient() -> None:
    features = np.array([[0.0], [10.0], [20.0]])

    model = DBSCANClusterer(eps=1.0, min_samples=2).fit(features)

    assert model.n_clusters_ == 0
    assert np.all(model.labels_ == NOISE)


def test_recovers_nonconvex_shapes_kmeans_cannot() -> None:
    # The two-moons shapes are not linearly separable prototypes; density
    # expansion must still recover them exactly.
    features, truth = make_moons(n_samples=240, noise=0.05, random_state=438)

    model = DBSCANClusterer(eps=0.2, min_samples=5).fit(features)

    assert model.n_clusters_ == 2
    assert adjusted_rand_score(truth, model.labels_) == pytest.approx(1.0)


def test_agrees_with_trusted_dbscan() -> None:
    rng = np.random.default_rng(438)
    blobs = np.vstack(
        [
            rng.normal(loc=0.0, scale=0.3, size=(60, 2)),
            rng.normal(loc=5.0, scale=0.3, size=(60, 2)),
            rng.uniform(-10.0, 15.0, size=(15, 2)),
        ]
    )

    mine = DBSCANClusterer(eps=0.6, min_samples=4).fit(blobs)
    trusted = DBSCAN(eps=0.6, min_samples=4).fit(blobs)

    # Same partition up to label permutation, and the same noise rows.
    assert adjusted_rand_score(trusted.labels_, mine.labels_) == pytest.approx(
        1.0
    )
    np.testing.assert_array_equal(
        mine.labels_ == NOISE, trusted.labels_ == NOISE
    )
    np.testing.assert_array_equal(
        np.sort(mine.core_sample_indices_),
        np.sort(trusted.core_sample_indices_),
    )


def test_is_deterministic() -> None:
    rng = np.random.default_rng(7)
    features = rng.normal(size=(80, 3))

    first = DBSCANClusterer(eps=0.8, min_samples=4).fit(features)
    second = DBSCANClusterer(eps=0.8, min_samples=4).fit(features)

    np.testing.assert_array_equal(first.labels_, second.labels_)


def test_rejects_invalid_construction_and_inputs() -> None:
    with pytest.raises(ValueError, match="eps must be positive"):
        DBSCANClusterer(eps=0.0)
    with pytest.raises(ValueError, match="min_samples must be positive"):
        DBSCANClusterer(min_samples=0)

    with pytest.raises(ValueError, match="two-dimensional"):
        DBSCANClusterer().fit([1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        DBSCANClusterer().fit([[np.nan], [1.0]])


def test_registry_constructs_the_clusterer() -> None:
    model = create_student_algorithm("dbscan", eps=0.9, min_samples=7)

    assert isinstance(model, DBSCANClusterer)
    assert model.eps == 0.9
    assert model.min_samples == 7
