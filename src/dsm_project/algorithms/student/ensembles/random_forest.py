"""Random forests: bagged CART trees with random feature subsets."""

from __future__ import annotations

from typing import Self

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
from dsm_project.algorithms.student.trees.cart import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    MaxFeatures,
    _resolve_max_features,
    bin_features,
)


class _BaseForest(BaseEstimator):
    r"""Bootstrap aggregation of decorrelated trees.

    Tree :math:`b` is grown on a bootstrap resample of the rows, and every
    split considers only ``max_features`` randomly chosen columns. Averaging
    :math:`B` trees whose errors have variance :math:`\sigma^2` and pairwise
    correlation :math:`\rho` gives ensemble variance
    :math:`\rho\sigma^2 + (1-\rho)\sigma^2/B`; feature subsampling lowers
    :math:`\rho`, bootstrapping supplies independent noise, and more trees
    shrink the second term. Rows left out of a tree's bootstrap ("out of bag")
    give a free validation estimate, stored in ``oob_prediction_``.
    """

    _tree_class: type

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        max_features: MaxFeatures = "sqrt",
        bootstrap: bool = True,
        max_samples: float | None = None,
        max_bins: int = 64,
        random_state: int | None = None,
    ) -> None:
        check_positive(n_estimators, "n_estimators", integer=True)
        if max_depth is not None:
            check_positive(max_depth, "max_depth", integer=True)
        check_positive(min_samples_leaf, "min_samples_leaf", integer=True)
        _resolve_max_features(max_features, 10)
        if max_samples is not None and not 0 < max_samples <= 1:
            raise ValueError("max_samples must be in (0, 1]")
        check_positive(max_bins, "max_bins", integer=True)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.max_samples = max_samples
        self.max_bins = max_bins
        self.random_state = random_state

    def _make_tree(self) -> DecisionTreeClassifier | DecisionTreeRegressor:
        return self._tree_class(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            max_bins=self.max_bins,
        )

    def _grow_forest(self, X: NDArray[np.float64], targets: NDArray) -> None:
        rng = check_random_state(self.random_state)
        binned = bin_features(X, self.max_bins)  # shared by every tree
        n = X.shape[0]
        draw = n if self.max_samples is None else max(1, int(self.max_samples * n))
        self.estimators_ = []
        self.in_bag_ = np.zeros((self.n_estimators, n), dtype=bool)
        for index in range(self.n_estimators):
            sample = (
                rng.integers(0, n, size=draw)
                if self.bootstrap
                else rng.permutation(n)[:draw]
            )
            self.in_bag_[index, sample] = True
            tree = self._make_tree()
            self._prepare_tree(tree)
            tree._fit_arrays(X, targets, binned=binned, sample_indices=sample, rng=rng)
            self.estimators_.append(tree)
        self.n_features_in_ = X.shape[1]
        importances = np.mean([t.feature_importances_ for t in self.estimators_], 0)
        self.feature_importances_ = importances / max(importances.sum(), 1e-12)

    def _prepare_tree(self, tree: object) -> None:
        """Hook for subclasses to set fitted metadata on a fresh tree."""

    def _check(self, X: ArrayLike) -> NDArray[np.float64]:
        check_is_fitted(self, "estimators_")
        return check_features(X, n_features=self.n_features_in_)


class RandomForestClassifier(ClassifierMixin, _BaseForest):
    """Random forest classifier: average of tree class-probability vectors.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees.
    max_depth : int or None, default=None
        Maximum depth of each tree.
    min_samples_leaf : int, default=1
        Minimum rows per leaf.
    max_features : int, float, {"sqrt", "log2"} or None
        Features considered at each split (default ``"sqrt"`` for
        classification, ``1.0`` for regression).
    bootstrap : bool, default=True
        Resample rows with replacement for each tree (otherwise subsample).
    max_samples : float or None, default=None
        Fraction of rows drawn per tree (``None`` = all rows).
    max_bins : int, default=64
        Candidate thresholds per feature, shared by all trees.
    random_state : int or None, default=None
        Seed for bootstrap draws and feature subsampling.

    Attributes
    ----------
    classes_, estimators_, feature_importances_, in_bag_
    oob_decision_ : ndarray of shape (n_samples, n_classes)
        Out-of-bag class probabilities (rows never out of bag are NaN).
    """

    _tree_class = DecisionTreeClassifier

    def _prepare_tree(self, tree: DecisionTreeClassifier) -> None:
        tree.classes_ = self.classes_
        tree._n_classes = self.classes_.shape[0]

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Grow ``n_estimators`` trees on bootstrap resamples."""

        features = check_features(X)
        self.classes_, encoded = encode_labels(y, features.shape[0])
        self._grow_forest(features, encoded)
        votes = np.zeros((features.shape[0], self.classes_.shape[0]))
        counts = np.zeros(features.shape[0])
        for tree, in_bag in zip(self.estimators_, self.in_bag_, strict=True):
            out = ~in_bag
            if out.any():
                votes[out] += tree.predict_proba(features[out])
                counts[out] += 1
        with np.errstate(invalid="ignore"):
            self.oob_decision_ = votes / counts[:, None]
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Mean of the trees' leaf class proportions."""

        features = self._check(X)
        return np.mean([tree.predict_proba(features) for tree in self.estimators_], 0)

    def predict(self, X: ArrayLike) -> NDArray:
        """Class with the highest averaged probability."""

        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]


class RandomForestRegressor(RegressorMixin, _BaseForest):
    """Random forest regressor: average of tree predictions.

    The default ``max_features=1.0`` (all features) follows the common
    regression default; lower it to decorrelate trees further.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees.
    max_depth : int or None, default=None
        Maximum depth of each tree.
    min_samples_leaf : int, default=1
        Minimum rows per leaf.
    max_features : int, float, {"sqrt", "log2"} or None
        Features considered at each split (default ``"sqrt"`` for
        classification, ``1.0`` for regression).
    bootstrap : bool, default=True
        Resample rows with replacement for each tree (otherwise subsample).
    max_samples : float or None, default=None
        Fraction of rows drawn per tree (``None`` = all rows).
    max_bins : int, default=64
        Candidate thresholds per feature, shared by all trees.
    random_state : int or None, default=None
        Seed for bootstrap draws and feature subsampling.

    Attributes
    ----------
    estimators_ : list of DecisionTreeRegressor
    feature_importances_ : ndarray of shape (n_features,)
    in_bag_ : ndarray of shape (n_estimators, n_samples)
        Which rows each tree was trained on.
    oob_prediction_ : ndarray of shape (n_samples,)
        Out-of-bag predictions (NaN for rows never out of bag).
    n_features_in_ : int
    """

    _tree_class = DecisionTreeRegressor

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        max_features: MaxFeatures = 1.0,
        bootstrap: bool = True,
        max_samples: float | None = None,
        max_bins: int = 64,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            bootstrap=bootstrap,
            max_samples=max_samples,
            max_bins=max_bins,
            random_state=random_state,
        )

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Grow ``n_estimators`` trees on bootstrap resamples."""

        features = check_features(X)
        targets = check_targets(y, features.shape[0])
        self._grow_forest(features, targets)
        total = np.zeros(features.shape[0])
        counts = np.zeros(features.shape[0])
        for tree, in_bag in zip(self.estimators_, self.in_bag_, strict=True):
            out = ~in_bag
            if out.any():
                total[out] += tree.predict(features[out])
                counts[out] += 1
        with np.errstate(invalid="ignore"):
            self.oob_prediction_ = total / counts
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Mean prediction of the trees."""

        features = self._check(X)
        return np.mean([tree.predict(features) for tree in self.estimators_], 0)
