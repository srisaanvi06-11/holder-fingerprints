"""Brute-force k-nearest-neighbor classification and regression."""

from __future__ import annotations

from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from dsm_project.algorithms.student._validation import (
    check_features,
    check_is_fitted,
    check_positive,
    check_targets,
    encode_labels,
)


def pairwise_distances(
    A: NDArray[np.float64],
    B: NDArray[np.float64],
    metric: Literal["euclidean", "manhattan"] = "euclidean",
) -> NDArray[np.float64]:
    """Distances between every row of ``A`` and every row of ``B``.

    Euclidean distances use the expansion
    :math:`\\lVert a-b\\rVert^2 = \\lVert a\\rVert^2 + \\lVert b\\rVert^2 - 2a^\\top b`
    (clipped at zero to absorb rounding).
    """

    if metric == "euclidean":
        squared = (
            (A**2).sum(axis=1)[:, None] + (B**2).sum(axis=1)[None, :] - 2.0 * A @ B.T
        )
        return np.sqrt(np.maximum(squared, 0.0))
    if metric == "manhattan":
        return np.abs(A[:, None, :] - B[None, :, :]).sum(axis=2)
    raise ValueError("metric must be 'euclidean' or 'manhattan'")


class _BaseKNN(BaseEstimator):
    def __init__(
        self,
        *,
        n_neighbors: int = 5,
        weights: Literal["uniform", "distance"] = "uniform",
        metric: Literal["euclidean", "manhattan"] = "euclidean",
        chunk_size: int = 1_024,
    ) -> None:
        check_positive(n_neighbors, "n_neighbors", integer=True)
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        if metric not in ("euclidean", "manhattan"):
            raise ValueError("metric must be 'euclidean' or 'manhattan'")
        check_positive(chunk_size, "chunk_size", integer=True)
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric
        self.chunk_size = chunk_size

    def _store(self, X: ArrayLike) -> NDArray[np.float64]:
        features = check_features(X)
        if self.n_neighbors > features.shape[0]:
            raise ValueError("n_neighbors cannot exceed the number of training rows")
        self.X_fit_ = features
        self.n_features_in_ = features.shape[1]
        return features

    def kneighbors(self, X: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        """Return distances and indices of the ``n_neighbors`` closest rows.

        Ties are broken by training-row order (stable sort), so results are
        deterministic.
        """

        check_is_fitted(self, "X_fit_")
        queries = check_features(X, n_features=self.n_features_in_)
        k = self.n_neighbors
        distances = np.empty((queries.shape[0], k))
        indices = np.empty((queries.shape[0], k), dtype=np.int64)
        for start in range(0, queries.shape[0], self.chunk_size):
            block = pairwise_distances(
                queries[start : start + self.chunk_size], self.X_fit_, self.metric
            )
            # Partial selection of the k smallest (O(n)), then a stable sort of
            # those k by (distance, training index) for deterministic ties.
            if k < block.shape[1]:
                candidates = np.argpartition(block, k - 1, axis=1)[:, :k]
            else:
                candidates = np.tile(np.arange(block.shape[1]), (block.shape[0], 1))
            candidates = np.sort(candidates, axis=1)
            within = np.argsort(
                np.take_along_axis(block, candidates, axis=1), axis=1, kind="stable"
            )
            order = np.take_along_axis(candidates, within, axis=1)
            indices[start : start + block.shape[0]] = order
            distances[start : start + block.shape[0]] = np.take_along_axis(
                block, order, axis=1
            )
        return distances, indices

    def _neighbor_weights(self, distances: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.weights == "uniform":
            return np.ones_like(distances)
        with np.errstate(divide="ignore"):
            inverse = 1.0 / distances
        # An exact match receives all the weight.
        exact = np.isinf(inverse)
        inverse[exact.any(axis=1)] = exact[exact.any(axis=1)].astype(float)
        return inverse


class KNNClassifier(ClassifierMixin, _BaseKNN):
    r"""Majority vote among the :math:`k` nearest training rows.

    For query :math:`x`, with neighbor set :math:`N_k(x)` and weights
    :math:`\omega_i` (1, or :math:`1/d(x, x_i)` when ``weights="distance"``),

    .. math::

        \hat P(y = c \mid x) = \frac{\sum_{i \in N_k(x)} \omega_i
        \mathbf 1[y_i = c]}{\sum_{i \in N_k(x)} \omega_i}.

    Features should be standardized first: distances mix units otherwise.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbors :math:`k`; must not exceed the training rows.
    weights : {"uniform", "distance"}, default="uniform"
        Equal votes, or votes proportional to inverse distance.
    metric : {"euclidean", "manhattan"}, default="euclidean"
        Distance used to find neighbors.
    chunk_size : int, default=1024
        Query rows processed per block (bounds memory use).

    Attributes
    ----------
    classes_, X_fit_, y_fit_ (encoded labels), n_features_in_
    """

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Memorize the training data (KNN is a lazy learner)."""

        features = self._store(X)
        self.classes_, self.y_fit_ = encode_labels(y, features.shape[0])
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Weighted class-vote fractions, columns ordered as ``classes_``."""

        distances, indices = self.kneighbors(X)
        weights = self._neighbor_weights(distances)
        votes = np.zeros((indices.shape[0], self.classes_.shape[0]))
        labels = self.y_fit_[indices]
        for column in range(self.classes_.shape[0]):
            votes[:, column] = (weights * (labels == column)).sum(axis=1)
        return votes / votes.sum(axis=1, keepdims=True)

    def predict(self, X: ArrayLike) -> NDArray:
        """Return the class with the largest vote (lowest label wins ties)."""

        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]


class KNNRegressor(RegressorMixin, _BaseKNN):
    r"""Average target of the :math:`k` nearest training rows.

    .. math::

        \hat y(x) = \frac{\sum_{i \in N_k(x)} \omega_i y_i}
                         {\sum_{i \in N_k(x)} \omega_i}.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbors :math:`k`; must not exceed the training rows.
    weights : {"uniform", "distance"}, default="uniform"
        Equal votes, or votes proportional to inverse distance.
    metric : {"euclidean", "manhattan"}, default="euclidean"
        Distance used to find neighbors.
    chunk_size : int, default=1024
        Query rows processed per block (bounds memory use).

    Attributes
    ----------
    X_fit_ : ndarray
        Training features (KNN is a lazy learner).
    y_fit_ : ndarray
        Training targets.
    n_features_in_ : int
    """

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Memorize the training data."""

        features = self._store(X)
        self.y_fit_ = check_targets(y, features.shape[0])
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the weighted neighbor mean for each query."""

        distances, indices = self.kneighbors(X)
        weights = self._neighbor_weights(distances)
        return (weights * self.y_fit_[indices]).sum(axis=1) / weights.sum(axis=1)
