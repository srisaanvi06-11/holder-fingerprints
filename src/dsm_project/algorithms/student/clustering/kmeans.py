"""k-means clustering with k-means++ seeding (Lloyd's algorithm)."""

from __future__ import annotations

from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClusterMixin

from dsm_project.algorithms.student._validation import (
    check_features,
    check_is_fitted,
    check_nonnegative,
    check_positive,
    check_random_state,
)


def _squared_distances(
    X: NDArray[np.float64], centers: NDArray[np.float64]
) -> NDArray[np.float64]:
    squared = (
        (X**2).sum(axis=1)[:, None]
        + (centers**2).sum(axis=1)[None, :]
        - 2.0 * X @ centers.T
    )
    return np.maximum(squared, 0.0)


class KMeans(ClusterMixin, BaseEstimator):
    r"""Partition rows into :math:`k` clusters minimizing within-cluster SSE.

    The objective (inertia) is

    .. math::

        J(C, \mu) = \sum_{i=1}^n \lVert x_i - \mu_{c_i}\rVert_2^2 .

    Lloyd's algorithm alternates the assignment step
    :math:`c_i = \arg\min_j \lVert x_i - \mu_j\rVert^2` and the update step
    :math:`\mu_j = \text{mean}\{x_i : c_i = j\}`; neither step can increase
    :math:`J`, so it converges to a local minimum. k-means++ seeding chooses
    each new center with probability proportional to its squared distance to
    the nearest existing center, and the best of ``n_init`` runs is kept. An
    empty cluster is re-seeded at the row farthest from its center.

    Parameters
    ----------
    n_clusters : int, default=8
        Number of clusters :math:`k`.
    init : {"k-means++", "random"}, default="k-means++"
        Seeding strategy.
    n_init : int, default=10
        Independent restarts; the lowest-inertia run is kept.
    max_iter : int, default=300
        Maximum Lloyd iterations per restart.
    tol : float, default=1e-6
        Stop when the squared center shift falls below this value.
    random_state : int or None, default=None
        Seed for initialization.

    Attributes
    ----------
    cluster_centers_, labels_, inertia_, n_iter_, n_features_in_
    """

    def __init__(
        self,
        *,
        n_clusters: int = 8,
        init: Literal["k-means++", "random"] = "k-means++",
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-6,
        random_state: int | None = None,
    ) -> None:
        check_positive(n_clusters, "n_clusters", integer=True)
        if init not in ("k-means++", "random"):
            raise ValueError("init must be 'k-means++' or 'random'")
        check_positive(n_init, "n_init", integer=True)
        check_positive(max_iter, "max_iter", integer=True)
        check_nonnegative(tol, "tol")
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _seed(self, X: NDArray[np.float64], rng: np.random.Generator) -> NDArray:
        n = X.shape[0]
        if self.init == "random":
            return X[rng.choice(n, size=self.n_clusters, replace=False)].copy()
        centers = [X[rng.integers(n)]]
        closest = _squared_distances(X, np.asarray(centers))[:, 0]
        for _ in range(1, self.n_clusters):
            total = closest.sum()
            choice = rng.integers(n) if total <= 0 else rng.choice(n, p=closest / total)
            centers.append(X[choice])
            closest = np.minimum(closest, _squared_distances(X, X[[choice]])[:, 0])
        return np.asarray(centers)

    def _lloyd(
        self, X: NDArray[np.float64], centers: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.int64], float, int]:
        iteration = 0
        for step in range(1, self.max_iter + 1):
            iteration = step
            distances = _squared_distances(X, centers)
            labels = np.argmin(distances, axis=1)
            new_centers = centers.copy()
            for cluster in range(self.n_clusters):
                members = labels == cluster
                if members.any():
                    new_centers[cluster] = X[members].mean(axis=0)
                else:
                    farthest = int(np.argmax(distances[np.arange(len(X)), labels]))
                    new_centers[cluster] = X[farthest]
            shift = float(((new_centers - centers) ** 2).sum())
            centers = new_centers
            if shift <= self.tol:
                break
        distances = _squared_distances(X, centers)
        labels = np.argmin(distances, axis=1)
        inertia = float(distances[np.arange(len(X)), labels].sum())
        return centers, labels, inertia, iteration

    def fit(self, X: ArrayLike, y: object = None) -> Self:
        """Run ``n_init`` seeded Lloyd iterations and keep the lowest inertia."""

        features = check_features(X)
        if self.n_clusters > features.shape[0]:
            raise ValueError("n_clusters cannot exceed the number of rows")
        rng = check_random_state(self.random_state)
        best = None
        for _ in range(self.n_init):
            result = self._lloyd(features, self._seed(features, rng))
            if best is None or result[2] < best[2]:
                best = result
        assert best is not None
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = best
        self.n_features_in_ = features.shape[1]
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.int64]:
        """Assign each row to its nearest fitted center."""

        check_is_fitted(self, "cluster_centers_")
        features = check_features(X, n_features=self.n_features_in_)
        return np.argmin(_squared_distances(features, self.cluster_centers_), axis=1)

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Euclidean distance from each row to every center."""

        check_is_fitted(self, "cluster_centers_")
        features = check_features(X, n_features=self.n_features_in_)
        return np.sqrt(_squared_distances(features, self.cluster_centers_))
