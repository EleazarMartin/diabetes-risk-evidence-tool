"""Mathematical and failure-mode tests for the student decision trees."""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.trees import (
    DecisionTreeGiniClassifier,
    DecisionTreeVarianceRegressor,
)


def test_classifier_finds_the_hand_computable_split() -> None:
    # Labels 0,0,1,1 along one feature: the only zero-impurity split is at
    # the midpoint 2.5, yielding two pure leaves. Gini check by hand:
    # parent = 1 - (1/2)^2 - (1/2)^2 = 1/2; children = 0.
    features = np.array([[1.0], [2.0], [3.0], [4.0]])
    targets = np.array([0.0, 0.0, 1.0, 1.0])

    model = DecisionTreeGiniClassifier(max_depth=1).fit(features, targets)

    assert model.tree_.feature == 0
    assert model.tree_.threshold == pytest.approx(2.5)
    np.testing.assert_array_equal(
        model.predict([[0.0], [2.49], [2.51], [9.0]]), [0.0, 0.0, 1.0, 1.0]
    )


def test_regressor_finds_the_variance_reducing_split() -> None:
    # Targets 1,1,5,5: splitting at 2.5 removes all within-leaf variance;
    # leaf means are exactly 1 and 5.
    features = np.array([[1.0], [2.0], [3.0], [4.0]])
    targets = np.array([1.0, 1.0, 5.0, 5.0])

    model = DecisionTreeVarianceRegressor(max_depth=1).fit(features, targets)

    assert model.tree_.threshold == pytest.approx(2.5)
    np.testing.assert_allclose(model.predict([[0.0], [9.0]]), [1.0, 5.0])


def test_pure_nodes_stop_growing() -> None:
    features = np.array([[1.0], [2.0], [3.0]])
    model = DecisionTreeGiniClassifier(max_depth=5).fit(
        np.vstack([features, features]),
        np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
    )
    # Duplicate feature values with mixed labels admit no distinct-value
    # threshold, so the root must remain a leaf rather than recurse forever.
    assert model.tree_.is_leaf


def test_depth_controls_memorization() -> None:
    rng = np.random.default_rng(438)
    features = rng.normal(size=(64, 3))
    targets = rng.normal(size=64)

    deep = DecisionTreeVarianceRegressor(max_depth=64).fit(features, targets)
    stump = DecisionTreeVarianceRegressor(max_depth=1).fit(features, targets)

    # Continuous features are almost surely distinct, so an unbounded tree
    # memorizes training targets exactly; a stump cannot.
    np.testing.assert_allclose(deep.predict(features), targets, atol=1e-10)
    assert np.abs(stump.predict(features) - targets).max() > 0.1


def test_min_samples_leaf_is_respected() -> None:
    features = np.array([[1.0], [2.0], [3.0], [4.0]])
    targets = np.array([0.0, 1.0, 1.0, 1.0])

    model = DecisionTreeGiniClassifier(max_depth=3, min_samples_leaf=2).fit(
        features, targets
    )

    def smallest_leaf(node, rows):
        if node.is_leaf:
            return len(rows)
        left = [r for r in rows if r[node.feature] <= node.threshold]
        right = [r for r in rows if r[node.feature] > node.threshold]
        return min(smallest_leaf(node.left, left), smallest_leaf(node.right, right))

    assert smallest_leaf(model.tree_, list(features)) >= 2


def test_agrees_with_trusted_trees_on_separable_data() -> None:
    rng = np.random.default_rng(438)
    features = rng.normal(size=(300, 4))
    labels = ((features[:, 0] > 0.3) & (features[:, 2] < 0.5)).astype(float)
    steps = np.where(features[:, 1] > 0.0, 4.0, -1.0) + np.where(
        features[:, 3] > 1.0, 10.0, 0.0
    )
    queries = rng.normal(size=(80, 4))

    classifier = DecisionTreeGiniClassifier(max_depth=4).fit(features, labels)
    trusted_classifier = DecisionTreeClassifier(
        max_depth=4, random_state=0
    ).fit(features, labels)
    regressor = DecisionTreeVarianceRegressor(max_depth=4).fit(features, steps)
    trusted_regressor = DecisionTreeRegressor(max_depth=4, random_state=0).fit(
        features, steps
    )

    np.testing.assert_array_equal(
        classifier.predict(queries), trusted_classifier.predict(queries)
    )
    np.testing.assert_allclose(
        regressor.predict(queries), trusted_regressor.predict(queries), atol=1e-8
    )


def test_probabilities_are_leaf_shares() -> None:
    features = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]])
    targets = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0])

    model = DecisionTreeGiniClassifier(max_depth=1).fit(features, targets)
    probabilities = model.predict_proba(features)

    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert probabilities.shape == (6, 2)


def test_rejects_invalid_construction_and_inputs() -> None:
    with pytest.raises(ValueError, match="max_depth"):
        DecisionTreeGiniClassifier(max_depth=0)
    with pytest.raises(ValueError, match="min_samples_split"):
        DecisionTreeGiniClassifier(min_samples_split=1)
    with pytest.raises(ValueError, match="min_samples_leaf"):
        DecisionTreeGiniClassifier(min_samples_leaf=0)

    with pytest.raises(ValueError, match="two-dimensional"):
        DecisionTreeVarianceRegressor().fit([1.0, 2.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="one value per observation"):
        DecisionTreeVarianceRegressor().fit([[1.0], [2.0]], [0.0])
    with pytest.raises(ValueError, match="finite"):
        DecisionTreeVarianceRegressor().fit([[np.nan]], [1.0])
    with pytest.raises(ValueError, match="at least two classes"):
        DecisionTreeGiniClassifier().fit([[1.0], [2.0]], [1.0, 1.0])


def test_rejects_use_before_fit_and_wrong_shapes() -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        DecisionTreeGiniClassifier().predict([[1.0]])

    fitted = DecisionTreeVarianceRegressor(max_depth=1).fit(
        [[1.0], [2.0]], [1.0, 2.0]
    )
    with pytest.raises(ValueError, match="wrong shape"):
        fitted.predict([[1.0, 2.0]])
    with pytest.raises(ValueError, match="finite"):
        fitted.predict([[np.inf]])


def test_registry_constructs_the_tree_estimators() -> None:
    classifier = create_student_algorithm("decision_tree_classifier", max_depth=3)
    regressor = create_student_algorithm(
        "decision_tree_regressor", max_depth=4, min_samples_leaf=5
    )

    assert isinstance(classifier, DecisionTreeGiniClassifier)
    assert isinstance(regressor, DecisionTreeVarianceRegressor)
    assert classifier.max_depth == 3
    assert regressor.min_samples_leaf == 5
