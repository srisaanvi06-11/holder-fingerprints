"""Ordinary least squares and ridge regression."""

from __future__ import annotations

from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin

from dsm_project.algorithms.student._validation import (
    check_features,
    check_is_fitted,
    check_nonnegative,
    check_positive,
    check_targets,
)


class LinearRegression(RegressorMixin, BaseEstimator):
    r"""Linear regression with an optional ridge penalty.

    The model is :math:`\hat y = Xw + b`. Fitting minimizes

    .. math::

        J(w, b) = \frac{1}{2n}\lVert y - Xw - b\mathbf 1\rVert_2^2
                  + \frac{\alpha}{2n}\lVert w\rVert_2^2 .

    The intercept is never penalized. With ``solver="exact"`` the problem is
    solved after centering: :math:`w = (X_c^\top X_c + \alpha I)^{-1}X_c^\top y_c`
    (computed with a least-squares solve when :math:`\alpha = 0`, which also
    handles rank-deficient designs) and :math:`b = \bar y - \bar x^\top w`.
    With ``solver="gradient"`` the same objective is minimized by batch
    gradient descent, and the loss trace is retained.

    Parameters
    ----------
    alpha
        Nonnegative ridge strength. ``0`` gives ordinary least squares.
    fit_intercept
        Whether to estimate :math:`b`.
    solver
        ``"exact"`` (default) or ``"gradient"``.
    learning_rate
        Gradient-descent step size (``solver="gradient"`` only).
    max_iter
        Maximum gradient-descent iterations (``solver="gradient"`` only).
    tol
        Stop when the gradient norm falls below this value
        (``solver="gradient"`` only).

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
    intercept_ : float
    n_features_in_ : int
    loss_history_ : ndarray
        Objective values per iteration (gradient solver only; empty otherwise).
    """

    def __init__(
        self,
        *,
        alpha: float = 0.0,
        fit_intercept: bool = True,
        solver: Literal["exact", "gradient"] = "exact",
        learning_rate: float = 0.05,
        max_iter: int = 10_000,
        tol: float = 1e-8,
    ) -> None:
        check_nonnegative(alpha, "alpha")
        if solver not in ("exact", "gradient"):
            raise ValueError("solver must be 'exact' or 'gradient'")
        check_positive(learning_rate, "learning_rate")
        check_positive(max_iter, "max_iter", integer=True)
        check_nonnegative(tol, "tol")
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.solver = solver
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Estimate ``coef_`` and ``intercept_`` from training data."""

        features = check_features(X)
        targets = check_targets(y, features.shape[0])
        n_samples, n_features = features.shape
        x_mean = features.mean(axis=0) if self.fit_intercept else np.zeros(n_features)
        y_mean = targets.mean() if self.fit_intercept else 0.0
        centered_x = features - x_mean
        centered_y = targets - y_mean

        if self.solver == "exact":
            if self.alpha == 0:
                weights = np.linalg.lstsq(centered_x, centered_y, rcond=None)[0]
            else:
                gram = centered_x.T @ centered_x + self.alpha * np.eye(n_features)
                weights = np.linalg.solve(gram, centered_x.T @ centered_y)
            losses: list[float] = []
        else:
            weights = np.zeros(n_features)
            losses = []
            for _ in range(self.max_iter):
                residual = centered_x @ weights - centered_y
                losses.append(
                    float(
                        0.5 * np.mean(residual**2)
                        + 0.5 * self.alpha * weights @ weights / n_samples
                    )
                )
                gradient = (centered_x.T @ residual + self.alpha * weights) / n_samples
                if np.linalg.norm(gradient) <= self.tol:
                    break
                weights = weights - self.learning_rate * gradient

        self.coef_ = np.asarray(weights, dtype=float)
        self.intercept_ = float(y_mean - x_mean @ self.coef_)
        self.n_features_in_ = n_features
        self.loss_history_ = np.asarray(losses)
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return :math:`Xw + b` for each row of ``X``."""

        check_is_fitted(self, "coef_")
        features = check_features(X, n_features=self.n_features_in_)
        return features @ self.coef_ + self.intercept_
