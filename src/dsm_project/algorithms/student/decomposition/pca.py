"""Principal component analysis via the singular value decomposition."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, TransformerMixin

from dsm_project.algorithms.student._validation import (
    check_features,
    check_is_fitted,
)


class PCA(TransformerMixin, BaseEstimator):
    r"""Linear dimensionality reduction onto directions of maximal variance.

    After centering, :math:`X_c = X - \mathbf 1\mu^\top` has the thin SVD
    :math:`X_c = U\Sigma V^\top`. The principal axes are the rows of
    :math:`V^\top`; the first :math:`k` maximize retained variance among all
    rank-:math:`k` orthogonal projections (Eckart–Young). Component variances
    are :math:`\sigma_j^2/(n-1)`, scores are :math:`Z = X_cV_k`, and the
    reconstruction is :math:`\hat X = ZV_k^\top + \mathbf 1\mu^\top`, whose
    squared Frobenius error equals the sum of the discarded
    :math:`\sigma_j^2`.

    Signs of singular vectors are arbitrary; each component is flipped so its
    largest-magnitude loading is positive, making results deterministic.

    Parameters
    ----------
    n_components
        ``None`` keeps all ``min(n, p)`` components; an ``int`` keeps that
        many; a ``float`` in (0, 1) keeps the fewest components whose
        cumulative explained-variance ratio reaches it.
    whiten
        If ``True``, scale scores to unit variance.

    Attributes
    ----------
    mean_, components_, explained_variance_, explained_variance_ratio_,
    singular_values_, n_components_, n_features_in_
    """

    def __init__(
        self, *, n_components: int | float | None = None, whiten: bool = False
    ) -> None:
        if n_components is not None:
            if isinstance(n_components, float) and not 0 < n_components < 1:
                raise ValueError("float n_components must be in (0, 1)")
            if isinstance(n_components, (int, np.integer)) and n_components <= 0:
                raise ValueError("int n_components must be positive")
            if not isinstance(n_components, (int, float, np.integer)):
                raise ValueError("n_components must be None, int, or float")
        self.n_components = n_components
        self.whiten = whiten

    def fit(self, X: ArrayLike, y: object = None) -> Self:
        """Compute the mean and principal axes of ``X`` (``y`` is ignored)."""

        features = check_features(X)
        n_samples, n_features = features.shape
        if n_samples < 2:
            raise ValueError("PCA requires at least two samples")
        self.mean_ = features.mean(axis=0)
        _, singular, vt = np.linalg.svd(features - self.mean_, full_matrices=False)
        signs = np.sign(vt[np.arange(vt.shape[0]), np.argmax(np.abs(vt), axis=1)])
        vt = vt * np.where(signs == 0, 1.0, signs)[:, None]
        variance = singular**2 / (n_samples - 1)
        total = variance.sum()
        ratio = variance / total if total > 0 else np.zeros_like(variance)

        maximum = singular.shape[0]
        if self.n_components is None:
            k = maximum
        elif isinstance(self.n_components, float):
            k = int(np.searchsorted(np.cumsum(ratio), self.n_components) + 1)
            k = min(k, maximum)
        else:
            if self.n_components > maximum:
                raise ValueError(f"n_components must be <= min(n, p) = {maximum}")
            k = int(self.n_components)

        self.components_ = vt[:k]
        self.singular_values_ = singular[:k]
        self.explained_variance_ = variance[:k]
        self.explained_variance_ratio_ = ratio[:k]
        self.n_components_ = k
        self.n_features_in_ = n_features
        return self

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Project rows of ``X`` onto the fitted principal axes."""

        check_is_fitted(self, "components_")
        features = check_features(X, n_features=self.n_features_in_)
        scores = (features - self.mean_) @ self.components_.T
        if self.whiten:
            scores = scores / np.sqrt(np.maximum(self.explained_variance_, 1e-12))
        return scores

    def inverse_transform(self, Z: ArrayLike) -> NDArray[np.float64]:
        """Map scores back to the original feature space."""

        check_is_fitted(self, "components_")
        scores = check_features(Z, n_features=self.n_components_, name="Z")
        if self.whiten:
            scores = scores * np.sqrt(np.maximum(self.explained_variance_, 1e-12))
        return scores @ self.components_ + self.mean_

    def reconstruction_error(self, X: ArrayLike) -> float:
        """Mean squared reconstruction error per entry of ``X``."""

        features = check_features(X, n_features=getattr(self, "n_features_in_", None))
        restored = self.inverse_transform(self.transform(features))
        return float(np.mean((features - restored) ** 2))
