"""Mathematical and failure-mode tests for the student logistic regressor."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.logistic import (
    BatchLogisticRegressor,
    _stable_sigmoid,
)


def test_sigmoid_matches_definition_and_is_overflow_safe() -> None:
    scores = np.array([-800.0, -2.0, 0.0, 2.0, 800.0])
    values = _stable_sigmoid(scores)

    assert values[2] == pytest.approx(0.5)
    assert values[1] == pytest.approx(1.0 / (1.0 + np.exp(2.0)))
    assert np.all(values >= 0.0) and np.all(values <= 1.0)
    assert np.all(np.isfinite(values))
    # Symmetry identity: sigmoid(-z) = 1 - sigmoid(z).
    np.testing.assert_allclose(values, 1.0 - _stable_sigmoid(-scores), atol=1e-12)


def test_recovers_a_known_log_odds_rule() -> None:
    # Analytic case: data generated from p = sigmoid(0.5 + 2x) with ample
    # samples; the fitted parameters must approach the generating rule.
    rng = np.random.default_rng(438)
    features = rng.normal(size=(20_000, 1))
    probabilities = _stable_sigmoid(0.5 + 2.0 * features[:, 0])
    targets = (rng.uniform(size=20_000) < probabilities).astype(float)

    model = BatchLogisticRegressor(learning_rate=0.5, max_iterations=20_000).fit(
        features, targets
    )

    assert model.coef_[0] == pytest.approx(2.0, abs=0.1)
    assert model.intercept_ == pytest.approx(0.5, abs=0.1)
    assert model.loss_history_[-1] < model.loss_history_[0]


def test_gradient_matches_finite_differences() -> None:
    # The analytic gradient used by the optimizer must match a central
    # finite-difference estimate of the objective at a non-optimal point.
    rng = np.random.default_rng(7)
    features = rng.normal(size=(60, 3))
    targets = (rng.uniform(size=60) < 0.4).astype(float)
    weights = np.array([0.3, -0.7, 1.1])
    bias = 0.25
    l2 = 0.5

    def objective(w: np.ndarray, b: float) -> float:
        probabilities = _stable_sigmoid(features @ w + b)
        model = BatchLogisticRegressor(l2=l2)
        return model._mean_log_loss(probabilities, targets) + 0.5 * l2 * float(w @ w)

    probabilities = _stable_sigmoid(features @ weights + bias)
    residual = probabilities - targets
    analytic_weight_gradient = features.T @ residual / len(targets) + l2 * weights
    analytic_bias_gradient = float(residual.mean())

    step = 1e-6
    for index in range(3):
        bumped = weights.copy()
        bumped[index] += step
        dipped = weights.copy()
        dipped[index] -= step
        numeric = (objective(bumped, bias) - objective(dipped, bias)) / (2 * step)
        assert analytic_weight_gradient[index] == pytest.approx(numeric, abs=1e-6)
    numeric_bias = (
        objective(weights, bias + step) - objective(weights, bias - step)
    ) / (2 * step)
    assert analytic_bias_gradient == pytest.approx(numeric_bias, abs=1e-6)


def test_agrees_with_trusted_classifier() -> None:
    # Differential test: with matching objectives (sklearn C = 1 / (n * l2)),
    # probabilities from the transparent solver must track the trusted one.
    rng = np.random.default_rng(438)
    features = rng.normal(size=(500, 3))
    logits = features @ np.array([1.0, -2.0, 0.5]) - 0.3
    targets = (rng.uniform(size=500) < _stable_sigmoid(logits)).astype(float)
    l2 = 0.1

    transparent = BatchLogisticRegressor(
        learning_rate=0.5, max_iterations=50_000, l2=l2
    ).fit(features, targets)
    trusted = LogisticRegression(C=1.0 / (500 * l2), penalty="l2").fit(
        features, targets
    )

    np.testing.assert_allclose(
        transparent.predict_proba(features)[:, 1],
        trusted.predict_proba(features)[:, 1],
        atol=1e-3,
    )
    agreement = float(
        np.mean(transparent.predict(features) == trusted.predict(features))
    )
    assert agreement == 1.0


def test_probabilities_are_valid_and_classes_ordered() -> None:
    features = np.array([[0.0], [1.0], [2.0], [3.0]])
    targets = np.array([0.0, 0.0, 1.0, 1.0])
    model = BatchLogisticRegressor().fit(features, targets)
    probabilities = model.predict_proba(features)

    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-12)
    assert probabilities.shape == (4, 2)
    np.testing.assert_array_equal(model.classes_, [0.0, 1.0])


def test_l2_regularization_shrinks_weights() -> None:
    rng = np.random.default_rng(1)
    features = rng.normal(size=(200, 2))
    targets = (features[:, 0] + features[:, 1] > 0).astype(float)

    free = BatchLogisticRegressor(max_iterations=2_000).fit(features, targets)
    penalized = BatchLogisticRegressor(max_iterations=2_000, l2=1.0).fit(
        features, targets
    )

    assert np.linalg.norm(penalized.coef_) < np.linalg.norm(free.coef_)


def test_fit_is_deterministic() -> None:
    rng = np.random.default_rng(2)
    features = rng.normal(size=(100, 2))
    targets = (rng.uniform(size=100) < 0.5).astype(float)

    first = BatchLogisticRegressor(max_iterations=500).fit(features, targets)
    second = BatchLogisticRegressor(max_iterations=500).fit(features, targets)

    np.testing.assert_array_equal(first.coef_, second.coef_)
    assert first.intercept_ == second.intercept_


def test_rejects_invalid_construction_and_inputs() -> None:
    with pytest.raises(ValueError, match="learning_rate"):
        BatchLogisticRegressor(learning_rate=0.0)
    with pytest.raises(ValueError, match="max_iterations"):
        BatchLogisticRegressor(max_iterations=0)
    with pytest.raises(ValueError, match="tolerance"):
        BatchLogisticRegressor(tolerance=-1.0)
    with pytest.raises(ValueError, match="l2"):
        BatchLogisticRegressor(l2=-0.1)

    model = BatchLogisticRegressor()
    with pytest.raises(ValueError, match="two-dimensional"):
        model.fit([1.0, 2.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="one value per observation"):
        model.fit([[1.0], [2.0]], [0.0])
    with pytest.raises(ValueError, match="finite"):
        model.fit([[np.nan], [2.0]], [0.0, 1.0])
    with pytest.raises(ValueError, match="exactly the two classes"):
        model.fit([[1.0], [2.0], [3.0]], [0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="exactly the two classes"):
        model.fit([[1.0], [2.0]], [1.0, 1.0])


def test_rejects_use_before_fit_and_wrong_shapes() -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        BatchLogisticRegressor().predict([[1.0]])

    fitted = BatchLogisticRegressor().fit(
        [[0.0], [1.0], [2.0], [3.0]], [0.0, 0.0, 1.0, 1.0]
    )
    with pytest.raises(ValueError, match="wrong shape"):
        fitted.predict([[1.0, 2.0]])
    with pytest.raises(ValueError, match="finite"):
        fitted.predict([[np.inf]])


def test_registry_constructs_the_student_classifier() -> None:
    estimator = create_student_algorithm(
        "batch_logistic_regression", learning_rate=0.2, l2=0.01
    )
    assert isinstance(estimator, BatchLogisticRegressor)
    assert estimator.learning_rate == 0.2
    assert estimator.l2 == 0.01
