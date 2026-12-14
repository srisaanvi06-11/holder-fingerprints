"""Fully connected feed-forward networks trained by backpropagation and Adam."""

from __future__ import annotations

from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from dsm_project.algorithms.student._validation import (
    check_features,
    check_is_fitted,
    check_nonnegative,
    check_positive,
    check_random_state,
    check_targets,
    encode_labels,
)

Activation = Literal["relu", "tanh"]


def _activate(z: NDArray[np.float64], kind: Activation) -> NDArray[np.float64]:
    return np.maximum(z, 0.0) if kind == "relu" else np.tanh(z)


def _activation_derivative(
    z: NDArray[np.float64], a: NDArray[np.float64], kind: Activation
) -> NDArray[np.float64]:
    return (z > 0).astype(float) if kind == "relu" else 1.0 - a**2


def _softmax(z: NDArray[np.float64]) -> NDArray[np.float64]:
    shifted = z - z.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class _BaseMLP(BaseEstimator):
    r"""Shared forward pass, backpropagation, and Adam optimizer.

    Hidden layer :math:`\ell` computes :math:`a^{(\ell)} =
    g(a^{(\ell-1)}W^{(\ell)} + b^{(\ell)})` with :math:`g` = ReLU or tanh.
    The output layer is linear; the loss turns it into a prediction (softmax
    cross-entropy for classification, half squared error for regression).
    Backpropagation applies the chain rule layer by layer:

    .. math::

        \delta^{(L)} = \frac{\partial \mathcal L}{\partial z^{(L)}},\qquad
        \delta^{(\ell)} = \big(\delta^{(\ell+1)}W^{(\ell+1)\top}\big)\odot
        g'(z^{(\ell)}),\qquad
        \nabla_{W^{(\ell)}}\mathcal L = a^{(\ell-1)\top}\delta^{(\ell)} .

    Parameters are initialized with He (ReLU) or Glorot (tanh) scaling and
    updated by Adam on mini-batches. An L2 penalty
    :math:`\frac{\alpha}{2n}\sum_\ell\lVert W^{(\ell)}\rVert^2` regularizes
    weights (not biases).
    """

    def __init__(
        self,
        *,
        hidden_layer_sizes: tuple[int, ...] = (32,),
        activation: Activation = "relu",
        alpha: float = 1e-4,
        learning_rate: float = 1e-3,
        batch_size: int = 128,
        max_epochs: int = 200,
        early_stopping: bool = False,
        validation_fraction: float = 0.1,
        n_iter_no_change: int = 10,
        tol: float = 1e-5,
        random_state: int | None = None,
    ) -> None:
        if not hidden_layer_sizes or any(
            not isinstance(size, (int, np.integer)) or size <= 0
            for size in hidden_layer_sizes
        ):
            raise ValueError("hidden_layer_sizes must be positive integers")
        if activation not in ("relu", "tanh"):
            raise ValueError("activation must be 'relu' or 'tanh'")
        check_nonnegative(alpha, "alpha")
        check_positive(learning_rate, "learning_rate")
        check_positive(batch_size, "batch_size", integer=True)
        check_positive(max_epochs, "max_epochs", integer=True)
        if not 0 < validation_fraction < 1:
            raise ValueError("validation_fraction must be in (0, 1)")
        check_positive(n_iter_no_change, "n_iter_no_change", integer=True)
        check_nonnegative(tol, "tol")
        self.hidden_layer_sizes = tuple(hidden_layer_sizes)
        self.activation = activation
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.random_state = random_state

    # -- subclass hooks -----------------------------------------------------
    def _output_loss(
        self, output: NDArray[np.float64], target: NDArray[np.float64]
    ) -> tuple[float, NDArray[np.float64]]:
        raise NotImplementedError

    # -- network mechanics --------------------------------------------------
    def _initialize(self, sizes: list[int], rng: np.random.Generator) -> None:
        gain = 2.0 if self.activation == "relu" else 1.0
        self.weights_: list[NDArray[np.float64]] = []
        self.biases_: list[NDArray[np.float64]] = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:], strict=True):
            scale = (
                np.sqrt(gain / fan_in)
                if self.activation == "relu"
                else np.sqrt(2.0 / (fan_in + fan_out))
            )
            self.weights_.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases_.append(np.zeros(fan_out))

    def _forward(
        self, X: NDArray[np.float64]
    ) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]:
        activations = [X]
        pre_activations = []
        for layer, (weight, bias) in enumerate(
            zip(self.weights_, self.biases_, strict=True)
        ):
            z = activations[-1] @ weight + bias
            pre_activations.append(z)
            is_output = layer == len(self.weights_) - 1
            activations.append(z if is_output else _activate(z, self.activation))
        return pre_activations, activations

    def loss_and_gradients(
        self, X: NDArray[np.float64], target: NDArray[np.float64]
    ) -> tuple[float, list[NDArray[np.float64]], list[NDArray[np.float64]]]:
        """Mean loss and its gradients for every weight and bias (for testing)."""

        n = X.shape[0]
        pre, acts = self._forward(X)
        loss, delta = self._output_loss(acts[-1], target)
        loss += 0.5 * self.alpha * sum(float((w**2).sum()) for w in self.weights_) / n
        weight_grads: list[NDArray[np.float64]] = [np.empty(0)] * len(self.weights_)
        bias_grads: list[NDArray[np.float64]] = [np.empty(0)] * len(self.weights_)
        for layer in range(len(self.weights_) - 1, -1, -1):
            weight_grads[layer] = (
                acts[layer].T @ delta + self.alpha * self.weights_[layer] / n
            )
            bias_grads[layer] = delta.sum(axis=0)
            if layer > 0:
                delta = (delta @ self.weights_[layer].T) * _activation_derivative(
                    pre[layer - 1], acts[layer], self.activation
                )
        return loss, weight_grads, bias_grads

    def _train(self, X: NDArray[np.float64], target: NDArray[np.float64]) -> None:
        rng = check_random_state(self.random_state)
        n_outputs = target.shape[1]
        self._initialize([X.shape[1], *self.hidden_layer_sizes, n_outputs], rng)

        if self.early_stopping:
            order = rng.permutation(X.shape[0])
            n_val = max(1, int(round(self.validation_fraction * X.shape[0])))
            val_idx, train_idx = order[:n_val], order[n_val:]
            X_val, t_val = X[val_idx], target[val_idx]
            X, target = X[train_idx], target[train_idx]

        params = [*self.weights_, *self.biases_]
        first = [np.zeros_like(p) for p in params]
        second = [np.zeros_like(p) for p in params]
        beta1, beta2, epsilon = 0.9, 0.999, 1e-8
        step = 0
        self.loss_curve_: list[float] = []
        self.validation_curve_: list[float] = []
        best, stale = np.inf, 0
        best_params = [p.copy() for p in params]

        for _ in range(self.max_epochs):
            order = rng.permutation(X.shape[0])
            epoch_loss = 0.0
            for start in range(0, X.shape[0], self.batch_size):
                batch = order[start : start + self.batch_size]
                loss, w_grads, b_grads = self.loss_and_gradients(
                    X[batch], target[batch]
                )
                epoch_loss += loss * batch.shape[0]
                step += 1
                params = [*self.weights_, *self.biases_]
                for index, (param, grad) in enumerate(
                    zip(params, [*w_grads, *b_grads], strict=True)
                ):
                    first[index] = beta1 * first[index] + (1 - beta1) * grad
                    second[index] = beta2 * second[index] + (1 - beta2) * grad**2
                    m_hat = first[index] / (1 - beta1**step)
                    v_hat = second[index] / (1 - beta2**step)
                    param -= self.learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)
            self.loss_curve_.append(epoch_loss / X.shape[0])

            monitored = (
                self._output_loss(self._forward(X_val)[1][-1], t_val)[0]
                if self.early_stopping
                else self.loss_curve_[-1]
            )
            if self.early_stopping:
                self.validation_curve_.append(monitored)
            if monitored < best - self.tol:
                best, stale = monitored, 0
                best_params = [p.copy() for p in [*self.weights_, *self.biases_]]
            else:
                stale += 1
                if stale >= self.n_iter_no_change:
                    break

        if self.early_stopping:
            count = len(self.weights_)
            self.weights_ = best_params[:count]
            self.biases_ = best_params[count:]
        self.n_iter_ = len(self.loss_curve_)
        self.n_features_in_ = X.shape[1]

    def _raw_output(self, X: ArrayLike) -> NDArray[np.float64]:
        check_is_fitted(self, "weights_")
        features = check_features(X, n_features=self.n_features_in_)
        return self._forward(features)[1][-1]


class MLPClassifier(ClassifierMixin, _BaseMLP):
    """Multilayer perceptron with a softmax cross-entropy output.

    Parameters
    ----------
    hidden_layer_sizes : tuple of int, default=(32,)
        Width of each hidden layer.
    activation : {"relu", "tanh"}, default="relu"
        Hidden-layer nonlinearity.
    alpha : float, default=1e-4
        L2 penalty on weights.
    learning_rate : float, default=1e-3
        Adam step size.
    batch_size : int, default=128
        Mini-batch size.
    max_epochs : int, default=200
        Maximum passes over the training data.
    early_stopping : bool, default=False
        Hold out ``validation_fraction`` of rows and keep the best epoch.
    validation_fraction : float, default=0.1
        Share of rows held out when ``early_stopping`` is on.
    n_iter_no_change : int, default=10
        Epochs without improvement before stopping.
    tol : float, default=1e-5
        Minimum improvement that resets the patience counter.
    random_state : int or None, default=None
        Seed for initialization, shuffling, and the validation split.

    Attributes
    ----------
    classes_, weights_, biases_, loss_curve_, validation_curve_, n_iter_
    """

    def _output_loss(
        self, output: NDArray[np.float64], target: NDArray[np.float64]
    ) -> tuple[float, NDArray[np.float64]]:
        probabilities = _softmax(output)
        n = output.shape[0]
        log_prob = output - output.max(axis=1, keepdims=True)
        log_prob -= np.log(np.exp(log_prob).sum(axis=1, keepdims=True))
        loss = float(-(target * log_prob).sum() / n)
        return loss, (probabilities - target) / n

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Train on features ``X`` and class labels ``y``."""

        features = check_features(X)
        self.classes_, encoded = encode_labels(y, features.shape[0])
        one_hot = np.eye(self.classes_.shape[0])[encoded]
        self._train(features, one_hot)
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Softmax class probabilities, columns ordered as ``classes_``."""

        return _softmax(self._raw_output(X))

    def predict(self, X: ArrayLike) -> NDArray:
        """Most probable class for each row."""

        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]


class MLPRegressor(RegressorMixin, _BaseMLP):
    """Multilayer perceptron with a linear output and squared-error loss.

    The loss is :math:`\\frac{1}{2n}\\sum_i (\\hat y_i - y_i)^2`, computed on
    the standardized target :math:`(y - \\bar y)/s_y` so that the default
    learning rate suits any target scale; predictions are mapped back to the
    original units. Set ``standardize_target=False`` to train on raw ``y``.

    Parameters
    ----------
    hidden_layer_sizes : tuple of int, default=(32,)
        Width of each hidden layer.
    activation : {"relu", "tanh"}, default="relu"
        Hidden-layer nonlinearity.
    alpha : float, default=1e-4
        L2 penalty on weights.
    learning_rate : float, default=1e-3
        Adam step size.
    batch_size : int, default=128
        Mini-batch size.
    max_epochs : int, default=200
        Maximum passes over the training data.
    early_stopping : bool, default=False
        Hold out ``validation_fraction`` of rows and keep the best epoch.
    validation_fraction : float, default=0.1
        Share of rows held out when ``early_stopping`` is on.
    n_iter_no_change : int, default=10
        Epochs without improvement before stopping.
    tol : float, default=1e-5
        Minimum improvement that resets the patience counter.
    random_state : int or None, default=None
        Seed for initialization, shuffling, and the validation split.
    standardize_target : bool, default=True
        Train on the standardized target and map predictions back.

    Attributes
    ----------
    target_mean_, target_scale_ : float
        Moments used to standardize the target (0 and 1 when disabled).
    """

    def __init__(
        self,
        *,
        hidden_layer_sizes: tuple[int, ...] = (32,),
        activation: Activation = "relu",
        alpha: float = 1e-4,
        learning_rate: float = 1e-3,
        batch_size: int = 128,
        max_epochs: int = 200,
        early_stopping: bool = False,
        validation_fraction: float = 0.1,
        n_iter_no_change: int = 10,
        tol: float = 1e-5,
        random_state: int | None = None,
        standardize_target: bool = True,
    ) -> None:
        super().__init__(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            alpha=alpha,
            learning_rate=learning_rate,
            batch_size=batch_size,
            max_epochs=max_epochs,
            early_stopping=early_stopping,
            validation_fraction=validation_fraction,
            n_iter_no_change=n_iter_no_change,
            tol=tol,
            random_state=random_state,
        )
        self.standardize_target = standardize_target

    def _output_loss(
        self, output: NDArray[np.float64], target: NDArray[np.float64]
    ) -> tuple[float, NDArray[np.float64]]:
        n = output.shape[0]
        residual = output - target
        return float(0.5 * (residual**2).sum() / n), residual / n

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Train on features ``X`` and continuous targets ``y``."""

        features = check_features(X)
        targets = check_targets(y, features.shape[0])
        if self.standardize_target:
            self.target_mean_ = float(targets.mean())
            scale = float(targets.std())
            self.target_scale_ = scale if scale > 0 else 1.0
        else:
            self.target_mean_, self.target_scale_ = 0.0, 1.0
        scaled = (targets - self.target_mean_) / self.target_scale_
        self._train(features, scaled[:, None])
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Predicted continuous response for each row."""

        raw = self._raw_output(X)[:, 0]
        return raw * self.target_scale_ + self.target_mean_
