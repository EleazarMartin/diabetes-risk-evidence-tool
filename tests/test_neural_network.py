"""Mathematical and failure-mode tests for the student MLP."""

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.neural import MLPBinaryClassifier

XOR_FEATURES = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
XOR_TARGETS = np.array([0.0, 1.0, 1.0, 0.0])


def test_backpropagation_matches_finite_differences() -> None:
    # The decisive correctness evidence for backprop: every analytic
    # weight and bias gradient must match a central finite-difference
    # estimate of the penalized objective at a random non-optimal point.
    rng = np.random.default_rng(438)
    features = rng.normal(size=(20, 3))
    targets = (rng.uniform(size=20) < 0.5).astype(float)
    model = MLPBinaryClassifier(hidden_layer_sizes=(4, 3), l2=0.1)
    generator = np.random.default_rng(0)
    layer_sizes = (3, 4, 3, 1)
    weights = [
        generator.normal(size=(fan_in, fan_out))
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:], strict=True)
    ]
    biases = [generator.normal(size=fan_out) for fan_out in layer_sizes[1:]]

    activations, probabilities = model._forward(features, weights, biases)
    weight_gradients, bias_gradients = model._gradients(
        activations, probabilities, targets, weights
    )

    def objective() -> float:
        _, probs = model._forward(features, weights, biases)
        return model._loss(probs, targets, weights)

    step = 1e-6
    for layer in range(len(weights)):
        flat_index = np.unravel_index(
            np.argmax(np.abs(weight_gradients[layer])), weights[layer].shape
        )
        original = weights[layer][flat_index]
        weights[layer][flat_index] = original + step
        upper = objective()
        weights[layer][flat_index] = original - step
        lower = objective()
        weights[layer][flat_index] = original
        numeric = (upper - lower) / (2 * step)
        assert weight_gradients[layer][flat_index] == pytest.approx(
            numeric, abs=1e-6
        )

        original = biases[layer][0]
        biases[layer][0] = original + step
        upper = objective()
        biases[layer][0] = original - step
        lower = objective()
        biases[layer][0] = original
        numeric = (upper - lower) / (2 * step)
        assert bias_gradients[layer][0] == pytest.approx(numeric, abs=1e-6)


def test_learns_xor_which_a_linear_model_cannot() -> None:
    # XOR has no separating hyperplane, so solving it is evidence the
    # hidden layer contributes genuine nonlinearity.
    model = MLPBinaryClassifier(
        hidden_layer_sizes=(8,), learning_rate=0.5, max_iterations=4_000
    ).fit(XOR_FEATURES, XOR_TARGETS)

    np.testing.assert_array_equal(model.predict(XOR_FEATURES), XOR_TARGETS)


def test_loss_decreases_during_training() -> None:
    rng = np.random.default_rng(1)
    features = rng.normal(size=(100, 2))
    targets = (features[:, 0] * features[:, 1] > 0).astype(float)

    model = MLPBinaryClassifier(max_iterations=500).fit(features, targets)

    assert model.loss_history_[-1] < model.loss_history_[0]


def test_fixed_seed_is_reproducible_and_seeds_differ() -> None:
    rng = np.random.default_rng(2)
    features = rng.normal(size=(60, 2))
    targets = (rng.uniform(size=60) < 0.5).astype(float)

    first = MLPBinaryClassifier(max_iterations=200, random_state=9).fit(
        features, targets
    )
    second = MLPBinaryClassifier(max_iterations=200, random_state=9).fit(
        features, targets
    )
    other = MLPBinaryClassifier(max_iterations=200, random_state=10).fit(
        features, targets
    )

    for mine, same in zip(first.weights_, second.weights_, strict=True):
        np.testing.assert_array_equal(mine, same)
    assert any(
        not np.array_equal(a, b)
        for a, b in zip(first.weights_, other.weights_, strict=True)
    )


def test_probabilities_are_valid() -> None:
    model = MLPBinaryClassifier(max_iterations=200).fit(
        XOR_FEATURES, XOR_TARGETS
    )
    probabilities = model.predict_proba(XOR_FEATURES)

    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(probabilities >= 0.0) and np.all(probabilities <= 1.0)


def test_l2_regularization_shrinks_weights() -> None:
    rng = np.random.default_rng(3)
    features = rng.normal(size=(80, 2))
    targets = (features[:, 0] > 0).astype(float)

    free = MLPBinaryClassifier(max_iterations=500, random_state=4).fit(
        features, targets
    )
    penalized = MLPBinaryClassifier(
        max_iterations=500, l2=1.0, random_state=4
    ).fit(features, targets)

    free_norm = sum(float(np.sum(w**2)) for w in free.weights_)
    penalized_norm = sum(float(np.sum(w**2)) for w in penalized.weights_)
    assert penalized_norm < free_norm


def test_comparable_with_trusted_mlp_on_a_separable_task() -> None:
    # Non-convex training admits no exact agreement; the evidence standard
    # is landing in the same accuracy regime as the trusted implementation
    # on an easy nonlinear task.
    rng = np.random.default_rng(438)
    features = rng.normal(size=(400, 2))
    targets = ((features[:, 0] ** 2 + features[:, 1] ** 2) < 1.0).astype(float)

    mine = MLPBinaryClassifier(
        hidden_layer_sizes=(16,), learning_rate=0.5, max_iterations=3_000
    ).fit(features, targets)
    trusted = MLPClassifier(
        hidden_layer_sizes=(16,), max_iter=3_000, random_state=0
    ).fit(features, targets)

    my_accuracy = float(np.mean(mine.predict(features) == targets))
    trusted_accuracy = float(np.mean(trusted.predict(features) == targets))
    assert my_accuracy >= 0.95
    assert my_accuracy >= trusted_accuracy - 0.05


def test_rejects_invalid_construction_and_inputs() -> None:
    with pytest.raises(ValueError, match="hidden_layer_sizes"):
        MLPBinaryClassifier(hidden_layer_sizes=())
    with pytest.raises(ValueError, match="hidden_layer_sizes"):
        MLPBinaryClassifier(hidden_layer_sizes=(0,))
    with pytest.raises(ValueError, match="learning_rate"):
        MLPBinaryClassifier(learning_rate=0.0)
    with pytest.raises(ValueError, match="max_iterations"):
        MLPBinaryClassifier(max_iterations=0)
    with pytest.raises(ValueError, match="l2"):
        MLPBinaryClassifier(l2=-0.1)

    model = MLPBinaryClassifier()
    with pytest.raises(ValueError, match="two-dimensional"):
        model.fit([1.0, 2.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="one value per observation"):
        model.fit([[1.0], [2.0]], [0.0])
    with pytest.raises(ValueError, match="finite"):
        model.fit([[np.nan], [2.0]], [0.0, 1.0])
    with pytest.raises(ValueError, match="exactly the two classes"):
        model.fit([[1.0], [2.0], [3.0]], [0.0, 1.0, 2.0])


def test_rejects_use_before_fit_and_wrong_shapes() -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        MLPBinaryClassifier().predict([[1.0, 2.0]])

    fitted = MLPBinaryClassifier(max_iterations=50).fit(
        XOR_FEATURES, XOR_TARGETS
    )
    with pytest.raises(ValueError, match="wrong shape"):
        fitted.predict([[1.0]])
    with pytest.raises(ValueError, match="finite"):
        fitted.predict([[np.inf, 0.0]])


def test_registry_constructs_the_network() -> None:
    model = create_student_algorithm(
        "mlp_binary_classifier", hidden_layer_sizes=(8, 4), learning_rate=0.2
    )

    assert isinstance(model, MLPBinaryClassifier)
    assert model.hidden_layer_sizes == (8, 4)
    assert model.learning_rate == 0.2
