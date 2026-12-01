"""Mathematical and failure-mode tests for the student KNN estimators."""

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.neighbors import (
    KNearestClassifier,
    KNearestRegressor,
    _pairwise_squared_distances,
)


def test_pairwise_distances_match_hand_computation() -> None:
    queries = np.array([[0.0, 0.0], [1.0, 1.0]])
    references = np.array([[3.0, 4.0], [0.0, 0.0]])

    squared = _pairwise_squared_distances(queries, references)

    # By hand: |(0,0)-(3,4)|^2 = 25, |(0,0)-(0,0)|^2 = 0,
    #          |(1,1)-(3,4)|^2 = 4 + 9 = 13, |(1,1)-(0,0)|^2 = 2.
    np.testing.assert_allclose(squared, [[25.0, 0.0], [13.0, 2.0]])


def test_classifier_votes_in_a_hand_computable_neighborhood() -> None:
    # Training points on a line; query at 2.2 with k=3 has neighbors
    # {2, 3, 1} labeled {1, 1, 0} -> majority class 1. With k=5 the
    # neighborhood adds {4, 0} labeled {0, 0} -> 2/5 vs 3/5 -> class 0.
    features = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]])
    targets = np.array([0.0, 0.0, 1.0, 1.0, 0.0])

    near = KNearestClassifier(n_neighbors=3).fit(features, targets)
    wide = KNearestClassifier(n_neighbors=5).fit(features, targets)

    assert near.predict([[2.2]]) == pytest.approx([1.0])
    assert wide.predict([[2.2]]) == pytest.approx([0.0])
    np.testing.assert_allclose(near.predict_proba([[2.2]]), [[1 / 3, 2 / 3]])


def test_classifier_breaks_vote_ties_toward_the_smallest_label() -> None:
    features = np.array([[0.0], [1.0], [10.0], [11.0]])
    targets = np.array([1.0, 1.0, 0.0, 0.0])

    model = KNearestClassifier(n_neighbors=4).fit(features, targets)

    # All four neighbors vote 2-2; the tie must resolve to class 0.
    assert model.predict([[5.5]]) == pytest.approx([0.0])


def test_regressor_averages_the_nearest_targets() -> None:
    features = np.array([[0.0], [1.0], [2.0], [10.0]])
    targets = np.array([1.0, 3.0, 5.0, 100.0])

    model = KNearestRegressor(n_neighbors=3).fit(features, targets)

    # Neighbors of 1.0 are {1.0, 0.0, 2.0} -> mean(3, 1, 5) = 3.
    assert model.predict([[1.0]]) == pytest.approx([3.0])


def test_agrees_with_trusted_neighbors_estimators() -> None:
    rng = np.random.default_rng(438)
    features = rng.normal(size=(200, 4))
    labels = (features[:, 0] + features[:, 1] > 0).astype(float)
    values = features @ np.array([1.0, -2.0, 0.5, 0.0])
    queries = rng.normal(size=(50, 4))

    classifier = KNearestClassifier(n_neighbors=7).fit(features, labels)
    trusted_classifier = KNeighborsClassifier(n_neighbors=7).fit(features, labels)
    regressor = KNearestRegressor(n_neighbors=7).fit(features, values)
    trusted_regressor = KNeighborsRegressor(n_neighbors=7).fit(features, values)

    np.testing.assert_array_equal(
        classifier.predict(queries), trusted_classifier.predict(queries)
    )
    np.testing.assert_allclose(
        regressor.predict(queries), trusted_regressor.predict(queries), atol=1e-10
    )


def test_rejects_invalid_construction_and_inputs() -> None:
    with pytest.raises(ValueError, match="n_neighbors must be positive"):
        KNearestClassifier(n_neighbors=0)

    with pytest.raises(ValueError, match="two-dimensional"):
        KNearestRegressor(n_neighbors=1).fit([1.0, 2.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="one value per observation"):
        KNearestRegressor(n_neighbors=1).fit([[1.0], [2.0]], [0.0])
    with pytest.raises(ValueError, match="may not exceed"):
        KNearestRegressor(n_neighbors=3).fit([[1.0], [2.0]], [0.0, 1.0])
    with pytest.raises(ValueError, match="at least two classes"):
        KNearestClassifier(n_neighbors=1).fit([[1.0], [2.0]], [1.0, 1.0])
    with pytest.raises(ValueError, match="finite"):
        KNearestRegressor(n_neighbors=1).fit([[np.nan]], [1.0])


def test_rejects_use_before_fit_and_wrong_shapes() -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        KNearestClassifier().predict([[1.0]])

    fitted = KNearestRegressor(n_neighbors=1).fit([[1.0], [2.0]], [1.0, 2.0])
    with pytest.raises(ValueError, match="wrong shape"):
        fitted.predict([[1.0, 2.0]])
    with pytest.raises(ValueError, match="finite"):
        fitted.predict([[np.inf]])


def test_registry_constructs_the_neighbor_estimators() -> None:
    classifier = create_student_algorithm("k_nearest_classifier", n_neighbors=3)
    regressor = create_student_algorithm("k_nearest_regressor", n_neighbors=9)

    assert isinstance(classifier, KNearestClassifier)
    assert isinstance(regressor, KNearestRegressor)
    assert classifier.n_neighbors == 3
    assert regressor.n_neighbors == 9
