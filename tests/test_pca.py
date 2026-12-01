"""Mathematical and failure-mode tests for the student PCA."""

import numpy as np
import pytest
from sklearn.decomposition import PCA

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.decomposition import PrincipalComponentAnalysis


def test_finds_the_hand_computable_direction() -> None:
    # Points on the line y = 2x: all variance lies along (1, 2)/sqrt(5),
    # so one component explains everything and reconstructs exactly.
    features = np.array([[-2.0, -4.0], [0.0, 0.0], [1.0, 2.0], [3.0, 6.0]])

    model = PrincipalComponentAnalysis(n_components=1).fit(features)

    np.testing.assert_allclose(
        np.abs(model.components_[0]), [1 / np.sqrt(5), 2 / np.sqrt(5)], atol=1e-12
    )
    assert model.explained_variance_ratio_[0] == pytest.approx(1.0)
    reconstructed = model.inverse_transform(model.transform(features))
    np.testing.assert_allclose(reconstructed, features, atol=1e-12)


def test_variance_identity_holds() -> None:
    # Keeping every component, the explained variances must sum to the
    # total variance of the centered data (trace of the covariance).
    rng = np.random.default_rng(438)
    features = rng.normal(size=(60, 4)) @ np.diag([3.0, 2.0, 1.0, 0.5])

    model = PrincipalComponentAnalysis(n_components=4).fit(features)

    total = float(np.var(features, axis=0, ddof=1).sum())
    assert float(model.explained_variance_.sum()) == pytest.approx(total)
    assert float(model.explained_variance_ratio_.sum()) == pytest.approx(1.0)
    # Ratios arrive in non-increasing order by construction of the SVD.
    assert np.all(np.diff(model.explained_variance_) <= 1e-12)


def test_components_are_orthonormal() -> None:
    rng = np.random.default_rng(7)
    features = rng.normal(size=(50, 5))

    model = PrincipalComponentAnalysis(n_components=3).fit(features)
    gram = model.components_ @ model.components_.T

    np.testing.assert_allclose(gram, np.eye(3), atol=1e-12)


def test_full_reconstruction_is_exact_and_truncation_loses_variance() -> None:
    rng = np.random.default_rng(2)
    features = rng.normal(size=(40, 3))

    full = PrincipalComponentAnalysis(n_components=3).fit(features)
    truncated = PrincipalComponentAnalysis(n_components=1).fit(features)

    np.testing.assert_allclose(
        full.inverse_transform(full.transform(features)), features, atol=1e-10
    )
    error = np.mean(
        (truncated.inverse_transform(truncated.transform(features)) - features)
        ** 2
    )
    assert error > 0.0


def test_agrees_with_trusted_pca() -> None:
    rng = np.random.default_rng(438)
    features = rng.normal(size=(100, 6)) @ rng.normal(size=(6, 6))

    model = PrincipalComponentAnalysis(n_components=3).fit(features)
    trusted = PCA(n_components=3).fit(features)

    np.testing.assert_allclose(
        model.explained_variance_, trusted.explained_variance_, atol=1e-10
    )
    np.testing.assert_allclose(
        model.explained_variance_ratio_,
        trusted.explained_variance_ratio_,
        atol=1e-10,
    )
    # Directions match up to sign; compare the projection operators, which
    # are sign-invariant descriptions of the same fitted subspace.
    mine = model.components_.T @ model.components_
    theirs = trusted.components_.T @ trusted.components_
    np.testing.assert_allclose(mine, theirs, atol=1e-10)


def test_rejects_invalid_construction_and_inputs() -> None:
    with pytest.raises(ValueError, match="n_components must be positive"):
        PrincipalComponentAnalysis(n_components=0)

    with pytest.raises(ValueError, match="two-dimensional"):
        PrincipalComponentAnalysis(n_components=1).fit([1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        PrincipalComponentAnalysis(n_components=1).fit([[np.nan], [1.0]])
    with pytest.raises(ValueError, match="at least two observations"):
        PrincipalComponentAnalysis(n_components=1).fit([[1.0, 2.0]])
    with pytest.raises(ValueError, match="may not exceed"):
        PrincipalComponentAnalysis(n_components=3).fit([[1.0, 2.0], [3.0, 4.0]])


def test_rejects_use_before_fit_and_wrong_shapes() -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        PrincipalComponentAnalysis().transform([[1.0, 2.0]])

    fitted = PrincipalComponentAnalysis(n_components=1).fit(
        [[0.0, 0.0], [1.0, 2.0], [2.0, 4.0]]
    )
    with pytest.raises(ValueError, match="wrong shape"):
        fitted.transform([[1.0]])
    with pytest.raises(ValueError, match="wrong shape"):
        fitted.inverse_transform([[1.0, 2.0]])
    with pytest.raises(ValueError, match="finite"):
        fitted.transform([[np.inf, 0.0]])


def test_registry_constructs_the_transformer() -> None:
    model = create_student_algorithm("principal_components", n_components=4)

    assert isinstance(model, PrincipalComponentAnalysis)
    assert model.n_components == 4
