"""Transparent multilayer perceptron for binary classification.

Mathematical contract
---------------------
A network with hidden widths ``(h_1, ..., h_L)`` computes

    a_0 = x,
    z_l = a_{l-1} @ W_l + b_l,   a_l = relu(z_l)        for l = 1..L,
    p   = sigmoid(a_L @ W_out + b_out),

and is trained by full-batch gradient descent on the L2-penalized mean
binary cross-entropy

    J = -mean(y log p + (1 - y) log(1 - p)) + l2/2 * sum_l ||W_l||^2.

Gradients come from reverse-mode differentiation (backpropagation): with
``delta_out = (p - y) / n``, each layer receives
``delta_l = (delta_{l+1} @ W_{l+1}^T) * relu'(z_l)``, giving
``dJ/dW_l = a_{l-1}^T @ delta_l + l2 * W_l`` and
``dJ/db_l = sum(delta_l)``. ReLU's subgradient at zero is taken as zero.

Weights initialize with He scaling (std sqrt(2 / fan_in)) from a seeded
generator; biases start at zero. Fitted state: ``weights_``, ``biases_``,
``classes_``, ``loss_history_``, ``n_features_in_``.

Assumptions and failure conditions: the objective is non-convex, so
different seeds reach different minima — evidence must fix
``random_state``; features should be standardized or training slows;
targets must be exactly the two classes 0 and 1; too large a learning
rate diverges (watch ``loss_history_``).
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin

from dsm_project.algorithms.student.logistic import _stable_sigmoid


class MLPBinaryClassifier(ClassifierMixin, BaseEstimator):
    """Fully connected ReLU network with a sigmoid output head.

    Parameters
    ----------
    hidden_layer_sizes
        Positive widths of the hidden layers, e.g. ``(16, 8)``.
    learning_rate
        Positive gradient-descent step size.
    max_iterations
        Positive number of full-batch updates.
    l2
        Nonnegative L2 penalty on the weights (never the biases).
    tolerance
        Nonnegative stopping threshold on the gradient norm.
    random_state
        Seed for the He-scaled weight initialization.
    """

    def __init__(
        self,
        *,
        hidden_layer_sizes: tuple[int, ...] = (16,),
        learning_rate: float = 0.1,
        max_iterations: int = 2_000,
        l2: float = 0.0,
        tolerance: float = 1e-8,
        random_state: int = 438,
    ) -> None:
        sizes = tuple(int(size) for size in hidden_layer_sizes)
        if len(sizes) == 0 or any(size <= 0 for size in sizes):
            raise ValueError("hidden_layer_sizes must be positive widths")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if int(max_iterations) <= 0:
            raise ValueError("max_iterations must be positive")
        if l2 < 0:
            raise ValueError("l2 must be nonnegative")
        if tolerance < 0:
            raise ValueError("tolerance must be nonnegative")
        self.hidden_layer_sizes = sizes
        self.learning_rate = float(learning_rate)
        self.max_iterations = int(max_iterations)
        self.l2 = float(l2)
        self.tolerance = float(tolerance)
        self.random_state = int(random_state)

    # ----- forward / backward ------------------------------------------------

    def _forward(
        self,
        array: NDArray[np.float64],
        weights: list[NDArray[np.float64]],
        biases: list[NDArray[np.float64]],
    ) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]:
        """Return hidden activations (inputs included) and probabilities."""

        activations = [array]
        for weight, bias in zip(weights[:-1], biases[:-1], strict=True):
            activations.append(np.maximum(activations[-1] @ weight + bias, 0.0))
        scores = activations[-1] @ weights[-1] + biases[-1]
        return activations, _stable_sigmoid(scores[:, 0])

    def _loss(
        self,
        probabilities: NDArray[np.float64],
        targets: NDArray[np.float64],
        weights: list[NDArray[np.float64]],
    ) -> float:
        eps = 1e-12
        clipped = np.clip(probabilities, eps, 1.0 - eps)
        data_term = -float(
            np.mean(
                targets * np.log(clipped) + (1.0 - targets) * np.log(1.0 - clipped)
            )
        )
        penalty = 0.5 * self.l2 * sum(float(np.sum(w**2)) for w in weights)
        return data_term + penalty

    def _gradients(
        self,
        activations: list[NDArray[np.float64]],
        probabilities: NDArray[np.float64],
        targets: NDArray[np.float64],
        weights: list[NDArray[np.float64]],
    ) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]:
        """Backpropagate the penalized cross-entropy gradient."""

        sample_count = targets.shape[0]
        delta = ((probabilities - targets) / sample_count)[:, None]
        weight_gradients: list[NDArray[np.float64]] = []
        bias_gradients: list[NDArray[np.float64]] = []
        for layer in range(len(weights) - 1, -1, -1):
            weight_gradients.append(
                activations[layer].T @ delta + self.l2 * weights[layer]
            )
            bias_gradients.append(delta.sum(axis=0))
            if layer > 0:
                upstream = delta @ weights[layer].T
                delta = upstream * (activations[layer] > 0.0)
        weight_gradients.reverse()
        bias_gradients.reverse()
        return weight_gradients, bias_gradients

    # ----- estimator API -----------------------------------------------------

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Train by full-batch gradient descent from a seeded start."""

        array = np.asarray(features, dtype=float)
        target_array = np.asarray(targets, dtype=float)
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("features must be a nonempty two-dimensional array")
        if target_array.shape != (array.shape[0],):
            raise ValueError("targets must contain one value per observation")
        if not np.isfinite(array).all() or not np.isfinite(target_array).all():
            raise ValueError("features and targets must be finite")
        if not np.array_equal(np.unique(target_array), [0.0, 1.0]):
            raise ValueError("targets must contain exactly the two classes 0 and 1")

        generator = np.random.default_rng(self.random_state)
        layer_sizes = (array.shape[1], *self.hidden_layer_sizes, 1)
        weights = [
            generator.normal(
                scale=np.sqrt(2.0 / fan_in), size=(fan_in, fan_out)
            )
            for fan_in, fan_out in zip(
                layer_sizes[:-1], layer_sizes[1:], strict=True
            )
        ]
        biases = [np.zeros(fan_out) for fan_out in layer_sizes[1:]]

        losses: list[float] = []
        for _ in range(self.max_iterations):
            activations, probabilities = self._forward(array, weights, biases)
            losses.append(self._loss(probabilities, target_array, weights))
            weight_gradients, bias_gradients = self._gradients(
                activations, probabilities, target_array, weights
            )
            norm = float(
                np.sqrt(
                    sum(float(np.sum(g**2)) for g in weight_gradients)
                    + sum(float(np.sum(g**2)) for g in bias_gradients)
                )
            )
            if norm <= self.tolerance:
                break
            for layer in range(len(weights)):
                weights[layer] -= self.learning_rate * weight_gradients[layer]
                biases[layer] -= self.learning_rate * bias_gradients[layer]

        self.weights_ = weights
        self.biases_ = biases
        self.classes_ = np.array([0.0, 1.0])
        self.loss_history_ = np.asarray(losses)
        self.n_features_in_ = array.shape[1]
        return self

    def _validated(self, features: ArrayLike) -> NDArray[np.float64]:
        if not hasattr(self, "weights_"):
            raise RuntimeError("fit must be called before predict")
        array = np.asarray(features, dtype=float)
        if array.ndim != 2 or array.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong shape for this fitted model")
        if not np.isfinite(array).all():
            raise ValueError("features must be finite")
        return array

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return class probabilities with columns ordered as ``classes_``."""

        array = self._validated(features)
        _, positive = self._forward(array, self.weights_, self.biases_)
        return np.column_stack([1.0 - positive, positive])

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict the most probable class (threshold one half)."""

        return (self.predict_proba(features)[:, 1] >= 0.5).astype(float)
