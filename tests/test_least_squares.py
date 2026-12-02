"""Mathematical and failure-mode tests for the closed-form regressor."""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.linear import BatchLinearRegressor
from dsm_project.algorithms.student.least_squares import LeastSquaresRegressor


def test_recovers_an_exact_affine_rule() -> None:
    # Noise-free data from y = 2x1 - 3x2 + 5 must be recovered exactly.
    rng = np.random.default_rng(438)
    features = rng.normal(size=(50, 2))
    targets = 2.0 * features[:, 0] - 3.0 * features[:, 1] + 5.0

    model = LeastSquaresRegressor().fit(features, targets)

    np.testing.assert_allclose(model.coef_, [2.0, -3.0], atol=1e-10)
    assert model.intercept_ == pytest.approx(5.0, abs=1e-10)
    np.testing.assert_allclose(model.predict(features), targets, atol=1e-10)


def test_solves_the_normal_equations() -> None:
    # The fitted parameters must satisfy A^T A theta = A^T y by hand.
    rng = np.random.default_rng(7)
    features = rng.normal(size=(40, 3))
    targets = rng.normal(size=40)

    model = LeastSquaresRegressor().fit(features, targets)

    augmented = np.column_stack([features, np.ones(40)])
    theta = np.append(model.coef_, model.intercept_)
    np.testing.assert_allclose(
        augmented.T @ augmented @ theta, augmented.T @ targets, atol=1e-8
    )


def test_agrees_with_trusted_linear_regression() -> None:
    rng = np.random.default_rng(1)
    features = rng.normal(size=(200, 4))
    targets = features @ np.array([1.0, -2.0, 0.5, 3.0]) + rng.normal(size=200)

    mine = LeastSquaresRegressor().fit(features, targets)
    trusted = LinearRegression().fit(features, targets)

    np.testing.assert_allclose(mine.coef_, trusted.coef_, atol=1e-10)
    assert mine.intercept_ == pytest.approx(trusted.intercept_, abs=1e-10)


def test_agrees_with_the_gradient_descent_exemplar() -> None:
    # Analytic and iterative minimizers of the same convex objective must
    # meet at the same parameters on well-conditioned data.
    rng = np.random.default_rng(2)
    features = rng.normal(size=(150, 2))
    targets = features @ np.array([1.5, -0.5]) + 2.0 + rng.normal(
        scale=0.1, size=150
    )

    analytic = LeastSquaresRegressor().fit(features, targets)
    iterative = BatchLinearRegressor(
        learning_rate=0.1, max_iterations=20_000
    ).fit(features, targets)

    np.testing.assert_allclose(analytic.coef_, iterative.coef_, atol=1e-4)
    assert analytic.intercept_ == pytest.approx(iterative.intercept_, abs=1e-4)


def test_collinear_features_yield_the_minimum_norm_solution() -> None:
    # Duplicated feature: solutions are non-unique; SVD-lstsq returns the
    # minimum-norm one, which splits the weight evenly across the copies.
    rng = np.random.default_rng(3)
    base = rng.normal(size=(60, 1))
    features = np.column_stack([base, base])
    targets = 4.0 * base[:, 0] + 1.0

    model = LeastSquaresRegressor().fit(features, targets)

    np.testing.assert_allclose(model.coef_, [2.0, 2.0], atol=1e-8)
    np.testing.assert_allclose(model.predict(features), targets, atol=1e-8)


def test_rejects_invalid_inputs() -> None:
    model = LeastSquaresRegressor()
    with pytest.raises(ValueError, match="two-dimensional"):
        model.fit([1.0, 2.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="one value per observation"):
        model.fit([[1.0], [2.0]], [0.0])
    with pytest.raises(ValueError, match="finite"):
        model.fit([[np.nan], [2.0]], [0.0, 1.0])


def test_rejects_use_before_fit_and_wrong_shapes() -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        LeastSquaresRegressor().predict([[1.0]])

    fitted = LeastSquaresRegressor().fit([[1.0], [2.0], [3.0]], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="wrong shape"):
        fitted.predict([[1.0, 2.0]])
    with pytest.raises(ValueError, match="finite"):
        fitted.predict([[np.inf]])


def test_registry_constructs_the_regressor() -> None:
    model = create_student_algorithm("least_squares_regression")

    assert isinstance(model, LeastSquaresRegressor)
