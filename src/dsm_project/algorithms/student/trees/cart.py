"""Classification and regression trees (CART) with histogram split search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from dsm_project.algorithms.student._validation import (
    check_features,
    check_is_fitted,
    check_positive,
    check_random_state,
    check_targets,
    encode_labels,
)

MaxFeatures = int | float | Literal["sqrt", "log2"] | None


@dataclass(frozen=True)
class BinnedFeatures:
    """Features discretized once so every split search is a histogram scan.

    ``codes[i, j]`` is the number of candidate thresholds of feature ``j``
    strictly below ``X[i, j]``. Splitting "code <= k" is therefore identical
    to "x <= thresholds[j][k]" on the original scale.
    """

    codes: NDArray[np.int32]
    thresholds: list[NDArray[np.float64]]


def bin_features(X: NDArray[np.float64], max_bins: int) -> BinnedFeatures:
    """Build candidate thresholds per feature.

    If a feature has at most ``max_bins`` distinct values, candidates are the
    midpoints between consecutive distinct values: the split search is then
    *exact* (identical to classical CART). Otherwise candidates are interior
    quantiles, the standard histogram approximation used by modern libraries.
    """

    codes = np.empty(X.shape, dtype=np.int32)
    thresholds = []
    for column in range(X.shape[1]):
        values = np.unique(X[:, column])
        if values.shape[0] <= max_bins:
            edges = (values[:-1] + values[1:]) / 2.0
        else:
            quantiles = np.linspace(0, 1, max_bins + 1)[1:-1]
            edges = np.unique(np.quantile(X[:, column], quantiles))
        thresholds.append(edges)
        codes[:, column] = np.searchsorted(edges, X[:, column], side="left")
    return BinnedFeatures(codes=codes, thresholds=thresholds)


def _resolve_max_features(max_features: MaxFeatures, n_features: int) -> int:
    if max_features is None:
        return n_features
    if max_features == "sqrt":
        return max(1, int(np.sqrt(n_features)))
    if max_features == "log2":
        return max(1, int(np.log2(n_features)))
    if isinstance(max_features, float):
        if not 0 < max_features <= 1:
            raise ValueError("float max_features must be in (0, 1]")
        return max(1, int(max_features * n_features))
    if isinstance(max_features, (int, np.integer)) and max_features > 0:
        return min(int(max_features), n_features)
    raise ValueError("max_features must be None, 'sqrt', 'log2', int, or float")


class _BaseTree(BaseEstimator):
    r"""Greedy recursive binary partitioning.

    At each node with samples :math:`S`, CART chooses feature :math:`j` and
    threshold :math:`\tau` to maximize the impurity decrease

    .. math::

        \Delta = |S|\,H(S) - |S_L|\,H(S_L) - |S_R|\,H(S_R),
        \qquad S_L = \{i \in S: x_{ij} \le \tau\},

    where :math:`H` is Gini impurity :math:`1 - \sum_c p_c^2` (classification)
    or variance (regression). For each feature the per-bin sufficient
    statistics (class counts, or sums of :math:`y` and :math:`y^2`) are
    accumulated with ``bincount`` and prefix sums, so every threshold of a
    feature is scored in one vectorized pass. Growth stops at ``max_depth``,
    when a node is pure, has fewer than ``min_samples_split`` rows, or when no
    split leaves ``min_samples_leaf`` rows on each side.
    """

    def __init__(
        self,
        *,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: MaxFeatures = None,
        max_bins: int = 255,
        random_state: int | None = None,
    ) -> None:
        if max_depth is not None:
            check_positive(max_depth, "max_depth", integer=True)
        check_positive(min_samples_split, "min_samples_split", integer=True)
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2")
        check_positive(min_samples_leaf, "min_samples_leaf", integer=True)
        check_positive(max_bins, "max_bins", integer=True)
        if max_bins < 2:
            raise ValueError("max_bins must be at least 2")
        _resolve_max_features(max_features, 10)  # validate the specification
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_bins = max_bins
        self.random_state = random_state

    # -- task-specific hooks ------------------------------------------------
    _n_outputs: int

    def _node_value(self, targets: NDArray) -> NDArray[np.float64]:
        raise NotImplementedError

    def _best_split_for_feature(
        self, codes: NDArray[np.int32], targets: NDArray, n_bins: int
    ) -> tuple[float, int]:
        raise NotImplementedError

    def _impurity(self, targets: NDArray) -> float:
        raise NotImplementedError

    # -- growing ------------------------------------------------------------
    def _grow(
        self,
        binned: BinnedFeatures,
        targets: NDArray,
        sample_indices: NDArray[np.int64],
        rng: np.random.Generator,
    ) -> None:
        n_features = binned.codes.shape[1]
        k_features = _resolve_max_features(self.max_features, n_features)
        max_depth = np.inf if self.max_depth is None else self.max_depth

        feature, threshold, left, right, values, counts, impurity = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        importances = np.zeros(n_features)
        total = sample_indices.shape[0]

        def new_node(indices: NDArray[np.int64]) -> int:
            node_targets = targets[indices]
            feature.append(-1)
            threshold.append(np.nan)
            left.append(-1)
            right.append(-1)
            values.append(self._node_value(node_targets))
            counts.append(indices.shape[0])
            impurity.append(self._impurity(node_targets))
            return len(feature) - 1

        root = new_node(sample_indices)
        stack = [(root, sample_indices, 0)]
        while stack:
            node, indices, depth = stack.pop()
            if (
                depth >= max_depth
                or indices.shape[0] < self.min_samples_split
                or indices.shape[0] < 2 * self.min_samples_leaf
                or impurity[node] <= 1e-12
            ):
                continue
            node_targets = targets[indices]
            candidates = (
                rng.choice(n_features, size=k_features, replace=False)
                if k_features < n_features
                else np.arange(n_features)
            )
            best_gain, best_feature, best_bin = 0.0, -1, -1
            for column in candidates:
                n_bins = binned.thresholds[column].shape[0] + 1
                if n_bins < 2:
                    continue
                gain, split_bin = self._best_split_for_feature(
                    binned.codes[indices, column], node_targets, n_bins
                )
                if gain > best_gain + 1e-12:
                    best_gain, best_feature, best_bin = gain, int(column), split_bin
            if best_feature < 0:
                continue
            goes_left = binned.codes[indices, best_feature] <= best_bin
            left_indices, right_indices = indices[goes_left], indices[~goes_left]
            feature[node] = best_feature
            threshold[node] = float(binned.thresholds[best_feature][best_bin])
            importances[best_feature] += best_gain
            left[node] = new_node(left_indices)
            right[node] = new_node(right_indices)
            stack.append((right[node], right_indices, depth + 1))
            stack.append((left[node], left_indices, depth + 1))

        self.feature_ = np.asarray(feature, dtype=np.int64)
        self.threshold_ = np.asarray(threshold, dtype=float)
        self.children_left_ = np.asarray(left, dtype=np.int64)
        self.children_right_ = np.asarray(right, dtype=np.int64)
        self.value_ = np.asarray(values, dtype=float)
        self.n_node_samples_ = np.asarray(counts, dtype=np.int64)
        self.impurity_ = np.asarray(impurity, dtype=float)
        total_gain = importances.sum()
        self.feature_importances_ = (
            importances / total_gain if total_gain > 0 else importances
        )
        self.n_features_in_ = n_features
        self._total_samples = total

    def _fit_arrays(
        self,
        X: NDArray[np.float64],
        targets: NDArray,
        *,
        binned: BinnedFeatures | None = None,
        sample_indices: NDArray[np.int64] | None = None,
        rng: np.random.Generator | None = None,
    ) -> Self:
        binned = binned if binned is not None else bin_features(X, self.max_bins)
        indices = (
            sample_indices if sample_indices is not None else np.arange(X.shape[0])
        )
        generator = rng if rng is not None else check_random_state(self.random_state)
        self._grow(binned, targets, indices, generator)
        return self

    # -- inference ----------------------------------------------------------
    def apply(self, X: ArrayLike) -> NDArray[np.int64]:
        """Return the index of the leaf reached by each row."""

        check_is_fitted(self, "feature_")
        features = check_features(X, n_features=self.n_features_in_)
        node = np.zeros(features.shape[0], dtype=np.int64)
        active = self.feature_[node] >= 0
        while active.any():
            rows = np.flatnonzero(active)
            current = node[rows]
            go_left = features[rows, self.feature_[current]] <= self.threshold_[current]
            node[rows] = np.where(
                go_left, self.children_left_[current], self.children_right_[current]
            )
            active = self.feature_[node] >= 0
        return node

    @property
    def depth_(self) -> int:
        """Depth of the fitted tree (a single leaf has depth 0)."""

        check_is_fitted(self, "feature_")
        depth = np.zeros(self.feature_.shape[0], dtype=np.int64)
        for node in range(self.feature_.shape[0]):
            for child in (self.children_left_[node], self.children_right_[node]):
                if child >= 0:
                    depth[child] = depth[node] + 1
        return int(depth.max())

    @property
    def n_leaves_(self) -> int:
        """Number of leaves of the fitted tree."""

        check_is_fitted(self, "feature_")
        return int((self.feature_ < 0).sum())


def _gini_from_counts(counts: NDArray[np.float64]) -> NDArray[np.float64]:
    totals = counts.sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        proportions = counts / totals[..., None]
    return np.nan_to_num(1.0 - (proportions**2).sum(axis=-1))


class DecisionTreeClassifier(ClassifierMixin, _BaseTree):
    """CART classifier using Gini impurity.

    Parameters
    ----------
    max_depth : int or None, default=None
        Maximum depth; ``None`` grows until other stopping rules apply.
    min_samples_split : int, default=2
        Minimum rows a node needs to be considered for splitting.
    min_samples_leaf : int, default=1
        Minimum rows each child must keep after a split.
    max_features : int, float, {"sqrt", "log2"} or None, default=None
        Number of features examined at each split (``None`` = all).
    max_bins : int, default=255
        Maximum candidate thresholds per feature (split search is exact when a
        feature has at most this many distinct values).
    random_state : int or None, default=None
        Seed for feature subsampling.

    Attributes
    ----------
    classes_ : ndarray
    value_ : ndarray of shape (n_nodes, n_classes)
        Class proportions of the training rows reaching each node.
    feature_, threshold_, children_left_, children_right_, n_node_samples_,
    impurity_, feature_importances_, n_features_in_
    """

    def _node_value(self, targets: NDArray) -> NDArray[np.float64]:
        counts = np.bincount(targets, minlength=self._n_classes).astype(float)
        return counts / counts.sum()

    def _impurity(self, targets: NDArray) -> float:
        counts = np.bincount(targets, minlength=self._n_classes).astype(float)
        return float(_gini_from_counts(counts))

    def _best_split_for_feature(
        self, codes: NDArray[np.int32], targets: NDArray, n_bins: int
    ) -> tuple[float, int]:
        k = self._n_classes
        hist = np.bincount(codes * k + targets, minlength=n_bins * k).reshape(n_bins, k)
        left = np.cumsum(hist, axis=0)[:-1].astype(float)
        total = hist.sum(axis=0).astype(float)
        right = total - left
        n_left, n_right = left.sum(axis=1), right.sum(axis=1)
        n = total.sum()
        valid = (n_left >= self.min_samples_leaf) & (n_right >= self.min_samples_leaf)
        if not valid.any():
            return 0.0, -1
        gain = (
            n * _gini_from_counts(total)
            - n_left * _gini_from_counts(left)
            - n_right * _gini_from_counts(right)
        )
        gain = np.where(valid, gain, -np.inf)
        best = int(np.argmax(gain))
        return float(gain[best]), best

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Grow the tree on features ``X`` and class labels ``y``."""

        features = check_features(X)
        self.classes_, encoded = encode_labels(y, features.shape[0])
        self._n_classes = self.classes_.shape[0]
        return self._fit_arrays(features, encoded)

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Class proportions of the leaf reached by each row."""

        leaves = self.apply(X)
        return self.value_[leaves]

    def predict(self, X: ArrayLike) -> NDArray:
        """Majority class of the leaf reached by each row."""

        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]


class DecisionTreeRegressor(RegressorMixin, _BaseTree):
    """CART regressor using squared error (variance reduction).

    Leaf predictions are the mean training target of the leaf.

    Parameters
    ----------
    max_depth : int or None, default=None
        Maximum depth; ``None`` grows until other stopping rules apply.
    min_samples_split : int, default=2
        Minimum rows a node needs to be considered for splitting.
    min_samples_leaf : int, default=1
        Minimum rows each child must keep after a split.
    max_features : int, float, {"sqrt", "log2"} or None, default=None
        Number of features examined at each split (``None`` = all).
    max_bins : int, default=255
        Maximum candidate thresholds per feature (split search is exact when a
        feature has at most this many distinct values).
    random_state : int or None, default=None
        Seed for feature subsampling.

    Attributes
    ----------
    value_ : ndarray of shape (n_nodes, 1)
        Mean training target of the rows reaching each node.
    feature_, threshold_, children_left_, children_right_, n_node_samples_,
    impurity_, feature_importances_, n_features_in_
    """

    def _node_value(self, targets: NDArray) -> NDArray[np.float64]:
        return np.array([targets.mean()])

    def _impurity(self, targets: NDArray) -> float:
        return float(targets.var())

    def _best_split_for_feature(
        self, codes: NDArray[np.int32], targets: NDArray, n_bins: int
    ) -> tuple[float, int]:
        count = np.bincount(codes, minlength=n_bins).astype(float)
        total = np.bincount(codes, weights=targets, minlength=n_bins)
        left_n = np.cumsum(count)[:-1]
        left_sum = np.cumsum(total)[:-1]
        n, grand = count.sum(), total.sum()
        right_n, right_sum = n - left_n, grand - left_sum
        valid = (left_n >= self.min_samples_leaf) & (right_n >= self.min_samples_leaf)
        if not valid.any():
            return 0.0, -1
        # n*Var decrease = sum_L^2/n_L + sum_R^2/n_R - total^2/n (SSE identity).
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = left_sum**2 / left_n + right_sum**2 / right_n - grand**2 / n
        gain = np.where(valid, gain, -np.inf)
        best = int(np.argmax(gain))
        return float(gain[best]), best

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Grow the tree on features ``X`` and continuous targets ``y``."""

        features = check_features(X)
        targets = check_targets(y, features.shape[0])
        return self._fit_arrays(features, targets)

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Mean training target of the leaf reached by each row."""

        leaves = self.apply(X)
        return self.value_[leaves, 0]
