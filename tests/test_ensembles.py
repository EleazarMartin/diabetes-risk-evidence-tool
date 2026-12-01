"""Mathematical and failure-mode tests for the bagged-tree ensembles."""

import numpy as np
import pytest
from sklearn.ensemble import BaggingRegressor
from sklearn.metrics import mean_squared_error
from sklearn.tree import DecisionTreeRegressor

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.ensembles import (
    BaggedTreesClassifier,
    BaggedTreesRegressor,
)
from dsm_project.algorithms.student.trees import DecisionTreeVarianceRegressor


def _noisy_step_data(seed: int, size: int = 200):
    rng = np.random.default_rng(seed)
    features = rng.uniform(-2.0, 2.0, size=(size, 2))
    signal = np.where(features[:, 0] > 0.0, 3.0, -3.0)
    return features, signal + rng.normal(scale=1.0, size=size)


def test_single_member_equals_its_base_tree() -> None:
    # With one bootstrap member the ensemble IS a tree fitted on that
    # resample; rebuilding the same resample by hand must reproduce it.
    features, targets = _noisy_step_data(438)
    ensemble = BaggedTreesRegressor(
        n_estimators=1, max_depth=3, random_state=7
    ).fit(features, targets)

    rows = np.random.default_rng(7).integers(0, len(targets), size=len(targets))
    by_hand = DecisionTreeVarianceRegressor(max_depth=3).fit(
        features[rows], targets[rows]
    )

    queries = _noisy_step_data(1)[0]
    np.testing.assert_allclose(
        ensemble.predict(queries), by_hand.predict(queries), atol=1e-12
    )


def test_aggregation_is_the_member_mean() -> None:
    features, targets = _noisy_step_data(2)
    ensemble = BaggedTreesRegressor(n_estimators=5, max_depth=3).fit(
        features, targets
    )
    queries = features[:10]

    member_mean = np.mean(
        [tree.predict(queries) for tree in ensemble.estimators_], axis=0
    )
    np.testing.assert_allclose(ensemble.predict(queries), member_mean, atol=1e-12)


def test_bagging_reduces_deep_tree_test_error() -> None:
    # Variance-reduction evidence: on noisy data, averaged deep trees must
    # beat a single deep tree on held-out error.
    train_x, train_y = _noisy_step_data(438, size=300)
    test_x, test_y = _noisy_step_data(999, size=300)

    single = DecisionTreeVarianceRegressor(max_depth=12).fit(train_x, train_y)
    bagged = BaggedTreesRegressor(n_estimators=30, max_depth=12).fit(
        train_x, train_y
    )

    single_error = mean_squared_error(test_y, single.predict(test_x))
    bagged_error = mean_squared_error(test_y, bagged.predict(test_x))
    assert bagged_error < single_error


def test_competitive_with_trusted_bagging() -> None:
    # Differential evidence: random resamples differ, so compare held-out
    # error rather than predictions. The student ensemble must land in the
    # same error regime as scikit-learn bagging over equivalent trees.
    train_x, train_y = _noisy_step_data(3, size=300)
    test_x, test_y = _noisy_step_data(4, size=300)

    mine = BaggedTreesRegressor(n_estimators=30, max_depth=6).fit(
        train_x, train_y
    )
    trusted = BaggingRegressor(
        estimator=DecisionTreeRegressor(max_depth=6),
        n_estimators=30,
        random_state=0,
    ).fit(train_x, train_y)

    my_error = mean_squared_error(test_y, mine.predict(test_x))
    trusted_error = mean_squared_error(test_y, trusted.predict(test_x))
    assert my_error <= 1.25 * trusted_error


def test_classifier_probabilities_and_separable_predictions() -> None:
    rng = np.random.default_rng(438)
    features = rng.normal(size=(200, 2))
    labels = (features[:, 0] + features[:, 1] > 0).astype(float)

    model = BaggedTreesClassifier(n_estimators=15, max_depth=4).fit(
        features, labels
    )
    probabilities = model.predict_proba(features)

    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-12)
    # Clearly separated rows must be classified correctly.
    margin = np.abs(features[:, 0] + features[:, 1]) > 0.5
    np.testing.assert_array_equal(
        model.predict(features[margin]), labels[margin]
    )


def test_fixed_seed_is_reproducible() -> None:
    features, targets = _noisy_step_data(5)

    first = BaggedTreesRegressor(n_estimators=8, random_state=11).fit(
        features, targets
    )
    second = BaggedTreesRegressor(n_estimators=8, random_state=11).fit(
        features, targets
    )

    np.testing.assert_array_equal(
        first.predict(features), second.predict(features)
    )


def test_rejects_invalid_construction_and_inputs() -> None:
    with pytest.raises(ValueError, match="n_estimators must be positive"):
        BaggedTreesRegressor(n_estimators=0)
    with pytest.raises(ValueError, match="max_depth"):
        BaggedTreesRegressor(max_depth=0).fit([[1.0], [2.0]], [1.0, 2.0])

    with pytest.raises(ValueError, match="two-dimensional"):
        BaggedTreesRegressor().fit([1.0, 2.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="one value per observation"):
        BaggedTreesRegressor().fit([[1.0], [2.0]], [0.0])
    with pytest.raises(ValueError, match="finite"):
        BaggedTreesRegressor().fit([[np.nan]], [1.0])
    with pytest.raises(ValueError, match="at least two classes"):
        BaggedTreesClassifier().fit([[1.0], [2.0]], [1.0, 1.0])


def test_rejects_use_before_fit_and_wrong_shapes() -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        BaggedTreesClassifier().predict([[1.0]])

    features, targets = _noisy_step_data(6, size=50)
    fitted = BaggedTreesRegressor(n_estimators=2, max_depth=2).fit(
        features, targets
    )
    with pytest.raises(ValueError, match="wrong shape"):
        fitted.predict([[1.0]])
    with pytest.raises(ValueError, match="finite"):
        fitted.predict([[np.inf, 0.0]])


def test_registry_constructs_the_ensembles() -> None:
    classifier = create_student_algorithm(
        "bagged_trees_classifier", n_estimators=10, max_depth=3
    )
    regressor = create_student_algorithm(
        "bagged_trees_regressor", n_estimators=12, random_state=5
    )

    assert isinstance(classifier, BaggedTreesClassifier)
    assert isinstance(regressor, BaggedTreesRegressor)
    assert classifier.n_estimators == 10
    assert regressor.random_state == 5
