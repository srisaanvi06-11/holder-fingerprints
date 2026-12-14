"""Density-based spatial clustering of applications with noise (DBSCAN)."""

from __future__ import annotations

from collections import deque
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClusterMixin

from dsm_project.algorithms.student._validation import (
    check_features,
    check_positive,
)
from dsm_project.algorithms.student.neighbors.knn import pairwise_distances


class DBSCAN(ClusterMixin, BaseEstimator):
    r"""Clusters as maximal sets of density-connected points.

    The :math:`\varepsilon`-neighborhood of :math:`x_i` is
    :math:`N_\varepsilon(x_i) = \{x_j : d(x_i, x_j) \le \varepsilon\}`
    (including :math:`x_i`). A point is a **core** point when
    :math:`|N_\varepsilon(x_i)| \ge` ``min_samples``. Clusters grow by
    breadth-first search from core points through neighborhoods; non-core
    points reached this way are **border** points, and points reached by no
    core point are **noise** (label ``-1``). Unlike k-means, the number of
    clusters is not fixed in advance and clusters can take any shape, but a
    single global :math:`\varepsilon` assumes roughly uniform density.

    Clusters are numbered in order of discovery by row index, so labels are
    deterministic. A border point within reach of two clusters joins the
    first one discovered.

    Parameters
    ----------
    eps : float, default=0.5
        Neighborhood radius :math:`\varepsilon`.
    min_samples : int, default=5
        Neighbors (including the point itself) required for a core point.
    metric : {"euclidean", "manhattan"}, default="euclidean"
        Distance function.
    chunk_size : int, default=2048
        Rows processed per block when computing neighborhoods.

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
    core_sample_indices_ : ndarray
    components_ : ndarray of shape (n_core, n_features)
    n_clusters_ : int
    """

    def __init__(
        self,
        *,
        eps: float = 0.5,
        min_samples: int = 5,
        metric: str = "euclidean",
        chunk_size: int = 2_048,
    ) -> None:
        check_positive(eps, "eps")
        check_positive(min_samples, "min_samples", integer=True)
        if metric not in ("euclidean", "manhattan"):
            raise ValueError("metric must be 'euclidean' or 'manhattan'")
        check_positive(chunk_size, "chunk_size", integer=True)
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric
        self.chunk_size = chunk_size

    def _neighborhoods(self, X: NDArray[np.float64]) -> list[NDArray[np.int64]]:
        neighbors: list[NDArray[np.int64]] = []
        for start in range(0, X.shape[0], self.chunk_size):
            block = pairwise_distances(
                X[start : start + self.chunk_size], X, self.metric
            )
            neighbors.extend(np.flatnonzero(row <= self.eps) for row in block)
        return neighbors

    def fit(self, X: ArrayLike, y: object = None) -> Self:
        """Label every row as a cluster member or noise."""

        features = check_features(X)
        neighbors = self._neighborhoods(features)
        is_core = np.array([len(n) >= self.min_samples for n in neighbors])
        labels = np.full(features.shape[0], -1, dtype=np.int64)
        cluster = 0
        for seed in range(features.shape[0]):
            if not is_core[seed] or labels[seed] != -1:
                continue
            labels[seed] = cluster
            queue = deque([seed])
            while queue:
                point = queue.popleft()
                if not is_core[point]:
                    continue  # border points do not expand the cluster
                for neighbor in neighbors[point]:
                    if labels[neighbor] == -1:
                        labels[neighbor] = cluster
                        queue.append(neighbor)
            cluster += 1
        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(is_core)
        self.components_ = features[is_core]
        self.n_clusters_ = cluster
        self.n_features_in_ = features.shape[1]
        return self
