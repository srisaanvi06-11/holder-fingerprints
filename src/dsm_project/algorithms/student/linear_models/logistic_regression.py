"""Binary logistic regression fitted by Newton's method or gradient descent."""

from __future__ import annotations

from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin

from dsm_project.algorithms.student._validation import (
    check_features,
    check_is_fitted,
    check_nonnegative,
    check_positive,
    encode_labels,
)


def sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Numerically stable logistic function :math:`1 / (1 + e^{-z})`."""

    return np.exp(-np.logaddexp(0.0, -z))


class LogisticRegression(ClassifierMixin, BaseEstimator):
    r"""L2-regularized binary logistic regression.

    With labels :math:`y_i \in \{0, 1\}`, scores :math:`z_i = x_i^\top w + b`,
    and sample weights :math:`s_i`, fitting minimizes the weighted mean
    negative log-likelihood plus a ridge penalty on :math:`w`:

    .. math::

        J(w, b) = \frac{1}{\sum_i s_i}\sum_i s_i\left[\log(1 + e^{z_i})
                  - y_i z_i\right] + \frac{\alpha}{2}\lVert w\rVert_2^2 .

    The gradient is :math:`\nabla_w J = X^\top S(p - y)/\sum s + \alpha w`
    with :math:`p = \sigma(z)`. ``solver="newton"`` uses the exact Hessian
    :math:`X^\top S\,\mathrm{diag}(p(1-p))X/\sum s + \alpha I` (iteratively
    reweighted least squares); ``solver="gradient"`` uses fixed-step descent.
    The objective is convex, so both reach the same optimum.

    Parameters
    ----------
    alpha
        Nonnegative L2 strength.
    class_weight
        ``None`` or ``"balanced"`` (weights inversely proportional to class
        frequency, useful when positives are rare).
    solver
        ``"newton"`` (default) or ``"gradient"``.
    learning_rate
        Step size for the gradient solver.
    max_iter
        Maximum iterations of either solver.
    tol
        Stop when the gradient norm falls below this value.

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
    coef_ : ndarray of shape (n_features,)
    intercept_ : float
    n_iter_ : int
    loss_history_ : ndarray
    """

    def __init__(
        self,
        *,
        alpha: float = 1e-4,
        class_weight: Literal["balanced"] | None = None,
        solver: Literal["newton", "gradient"] = "newton",
        learning_rate: float = 0.5,
        max_iter: int = 100,
        tol: float = 1e-8,
    ) -> None:
        check_nonnegative(alpha, "alpha")
        if class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be None or 'balanced'")
        if solver not in ("newton", "gradient"):
            raise ValueError("solver must be 'newton' or 'gradient'")
        check_positive(learning_rate, "learning_rate")
        check_positive(max_iter, "max_iter", integer=True)
        check_nonnegative(tol, "tol")
        self.alpha = alpha
        self.class_weight = class_weight
        self.solver = solver
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol

    def _sample_weights(self, labels: NDArray[np.int64]) -> NDArray[np.float64]:
        if self.class_weight is None:
            return np.ones(labels.shape[0])
        counts = np.bincount(labels, minlength=2).astype(float)
        return (labels.shape[0] / (2.0 * counts))[labels]

    def loss_and_gradient(
        self,
        params: NDArray[np.float64],
        X: NDArray[np.float64],
        y: NDArray[np.float64],
        weights: NDArray[np.float64],
    ) -> tuple[float, NDArray[np.float64]]:
        """Objective and gradient at ``params = [w, b]`` (exposed for testing)."""

        coef, intercept = params[:-1], params[-1]
        scores = X @ coef + intercept
        total = weights.sum()
        loss = float(weights @ (np.logaddexp(0.0, scores) - y * scores) / total)
        loss += 0.5 * self.alpha * float(coef @ coef)
        error = weights * (sigmoid(scores) - y) / total
        gradient = np.append(X.T @ error + self.alpha * coef, error.sum())
        return loss, gradient

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Fit the coefficients; ``y`` must contain exactly two classes."""

        features = check_features(X)
        classes, encoded = encode_labels(y, features.shape[0])
        if classes.shape[0] != 2:
            raise ValueError("LogisticRegression supports exactly two classes")
        targets = encoded.astype(float)
        weights = self._sample_weights(encoded)
        design = np.hstack([features, np.ones((features.shape[0], 1))])
        params = np.zeros(features.shape[1] + 1)
        penalty = np.full(params.shape[0], self.alpha)
        penalty[-1] = 0.0  # never penalize the intercept

        losses: list[float] = []
        iteration = 0
        for step in range(1, self.max_iter + 1):
            iteration = step
            loss, gradient = self.loss_and_gradient(params, features, targets, weights)
            losses.append(loss)
            if np.linalg.norm(gradient) <= self.tol:
                break
            if self.solver == "newton":
                p = sigmoid(design @ params)
                curvature = weights * p * (1 - p) / weights.sum()
                hessian = design.T @ (design * curvature[:, None]) + np.diag(penalty)
                hessian += 1e-10 * np.eye(params.shape[0])
                params = params - np.linalg.solve(hessian, gradient)
            else:
                params = params - self.learning_rate * gradient

        self.classes_ = classes
        self.coef_ = params[:-1]
        self.intercept_ = float(params[-1])
        self.n_features_in_ = features.shape[1]
        self.n_iter_ = iteration
        self.loss_history_ = np.asarray(losses)
        return self

    def decision_function(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the log-odds :math:`x^\\top w + b` of the positive class."""

        check_is_fitted(self, "coef_")
        features = check_features(X, n_features=self.n_features_in_)
        return features @ self.coef_ + self.intercept_

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return class probabilities with columns ordered as ``classes_``."""

        positive = sigmoid(self.decision_function(X))
        return np.column_stack([1.0 - positive, positive])

    def predict(self, X: ArrayLike) -> NDArray:
        """Predict the class with probability at least one half."""

        positive = self.decision_function(X) >= 0
        return self.classes_[positive.astype(int)]
