"""Mathematical and failure-mode tests for the student random forests."""

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier as TrustedForestClassifier
from sklearn.ensemble import RandomForestRegressor as TrustedForestRegressor
from sklearn.metrics import mean_squared_error

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.ensembles import (
    RandomForestClassifier,
    RandomForestRegressor,
)


def _friedman_like_data(seed: int, size: int = 300):
    rng = np.random.default_rng(seed)
    features = rng.uniform(-2.0, 2.0, size=(size, 6))
    signal = (
        4.0 * np.where(features[:, 0] > 0.0, 1.0, -1.0)
        + 2.0 * features[:, 1]
        + np.where(features[:, 2] > 1.0, 3.0, 0.0)
    )
    return features, signal + rng.normal(scale=1.0, size=size)


def test_members_use_restricted_feature_subsets() -> None:
    # With max_features=1 and several informative features, seeded members
    # must disagree on their root split feature — the decorrelation that
    # distinguishes a forest from plain bagging.
    rng = np.random.default_rng(438)
    features = rng.normal(size=(300, 4))
    labels = ((features[:, 0] + features[:, 1] + features[:, 2]) > 0).astype(
        float
    )

    forest = RandomForestClassifier(
        n_estimators=12, max_depth=3, max_features=1
    ).fit(features, labels)
    root_features = {tree.tree_.feature for tree in forest.estimators_}

    assert len(root_features) > 1


def test_default_feature_budgets_follow_the_stated_rules() -> None:
    features, targets = _friedman_like_data(1, size=80)
    labels = (targets > targets.mean()).astype(float)

    classifier = RandomForestClassifier(n_estimators=2, max_depth=2).fit(
        features, labels
    )
    regressor = RandomForestRegressor(n_estimators=2, max_depth=2).fit(
        features, targets
    )

    # 6 features: floor(sqrt(6)) = 2 for classification, 6 // 3 = 2 for
    # regression; every member tree must carry that budget.
    assert all(t.max_features == 2 for t in classifier.estimators_)
    assert all(t.max_features == 2 for t in regressor.estimators_)


def test_fixed_seed_is_reproducible_and_seeds_decorrelate_members() -> None:
    features, targets = _friedman_like_data(2)

    first = RandomForestRegressor(
        n_estimators=6, max_depth=4, random_state=11
    ).fit(features, targets)
    second = RandomForestRegressor(
        n_estimators=6, max_depth=4, random_state=11
    ).fit(features, targets)

    np.testing.assert_array_equal(
        first.predict(features), second.predict(features)
    )
    seeds = {tree.random_state for tree in first.estimators_}
    assert len(seeds) == len(first.estimators_)


def test_forest_beats_a_single_member_on_held_out_data() -> None:
    train_x, train_y = _friedman_like_data(438)
    test_x, test_y = _friedman_like_data(999)

    forest = RandomForestRegressor(n_estimators=40, max_depth=10).fit(
        train_x, train_y
    )
    single = forest.estimators_[0]

    forest_error = mean_squared_error(test_y, forest.predict(test_x))
    single_error = mean_squared_error(test_y, single.predict(test_x))
    assert forest_error < single_error


def test_competitive_with_trusted_forests() -> None:
    train_x, train_y = _friedman_like_data(3)
    test_x, test_y = _friedman_like_data(4)
    train_labels = (train_y > train_y.mean()).astype(float)
    test_labels = (test_y > train_y.mean()).astype(float)

    my_regressor = RandomForestRegressor(n_estimators=40, max_depth=8).fit(
        train_x, train_y
    )
    trusted_regressor = TrustedForestRegressor(
        n_estimators=40, max_depth=8, random_state=0
    ).fit(train_x, train_y)
    my_classifier = RandomForestClassifier(n_estimators=40, max_depth=8).fit(
        train_x, train_labels
    )
    trusted_classifier = TrustedForestClassifier(
        n_estimators=40, max_depth=8, random_state=0
    ).fit(train_x, train_labels)

    my_mse = mean_squared_error(test_y, my_regressor.predict(test_x))
    trusted_mse = mean_squared_error(test_y, trusted_regressor.predict(test_x))
    assert my_mse <= 1.25 * trusted_mse

    my_accuracy = float(np.mean(my_classifier.predict(test_x) == test_labels))
    trusted_accuracy = float(
        np.mean(trusted_classifier.predict(test_x) == test_labels)
    )
    assert my_accuracy >= trusted_accuracy - 0.05


def test_rejects_invalid_construction_and_inputs() -> None:
    with pytest.raises(ValueError, match="max_features must be positive"):
        RandomForestClassifier(max_features=0)
    with pytest.raises(ValueError, match="n_estimators must be positive"):
        RandomForestRegressor(n_estimators=0)
    with pytest.raises(ValueError, match="may not exceed the number of features"):
        RandomForestRegressor(n_estimators=2, max_features=9).fit(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], [1.0, 2.0, 3.0]
        )
    with pytest.raises(ValueError, match="at least two classes"):
        RandomForestClassifier(n_estimators=2).fit([[1.0], [2.0]], [1.0, 1.0])


def test_rejects_use_before_fit() -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        RandomForestClassifier().predict([[1.0]])


def test_registry_constructs_the_forests() -> None:
    classifier = create_student_algorithm(
        "random_forest_classifier", n_estimators=5, max_features=2
    )
    regressor = create_student_algorithm(
        "random_forest_regressor", n_estimators=7
    )

    assert isinstance(classifier, RandomForestClassifier)
    assert isinstance(regressor, RandomForestRegressor)
    assert classifier.max_features == 2
    assert regressor.n_estimators == 7
