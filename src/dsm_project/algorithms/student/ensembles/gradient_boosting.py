"""Gradient-boosted regression trees for squared error and binary log loss."""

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
from dsm_project.algorithms.student.linear_models.logistic_regression import sigmoid
from dsm_project.algorithms.student.trees.cart import (
    DecisionTreeRegressor,
    bin_features,
)


class _BaseBoosting(BaseEstimator):
    r"""Functional gradient descent with shallow regression trees.

    Starting from a constant :math:`F_0`, stage :math:`m` fits a regression
    tree :math:`h_m` to the negative gradient (pseudo-residual)
    :math:`r_i = -\partial \ell(y_i, F)/\partial F\,|_{F=F_{m-1}(x_i)}`,
    re-estimates each leaf value :math:`\gamma` to minimize the loss within the
    leaf, and updates

    .. math::

        F_m(x) = F_{m-1}(x) + \nu\,h_m(x),

    with shrinkage :math:`0 < \nu \le 1` (``learning_rate``). Row subsampling
    (``subsample < 1``) gives stochastic gradient boosting.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_leaf: int = 1,
        subsample: float = 1.0,
        max_bins: int = 64,
        random_state: int | None = None,
    ) -> None:
        check_positive(n_estimators, "n_estimators", integer=True)
        if not 0 < learning_rate <= 1:
            raise ValueError("learning_rate must be in (0, 1]")
        check_positive(max_depth, "max_depth", integer=True)
        check_positive(min_samples_leaf, "min_samples_leaf", integer=True)
        if not 0 < subsample <= 1:
            raise ValueError("subsample must be in (0, 1]")
        check_positive(max_bins, "max_bins", integer=True)
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.max_bins = max_bins
        self.random_state = random_state

    def _initial(self, targets: NDArray[np.float64]) -> float:
        raise NotImplementedError

    def _negative_gradient(
        self, targets: NDArray[np.float64], raw: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        raise NotImplementedError

    def _leaf_value(
        self, residual: NDArray[np.float64], raw: NDArray[np.float64]
    ) -> float:
        raise NotImplementedError

    def _loss(self, targets: NDArray[np.float64], raw: NDArray[np.float64]) -> float:
        raise NotImplementedError

    def _boost(self, X: NDArray[np.float64], targets: NDArray[np.float64]) -> None:
        rng = check_random_state(self.random_state)
        binned = bin_features(X, self.max_bins)
        n = X.shape[0]
        self.init_ = self._initial(targets)
        raw = np.full(n, self.init_)
        self.estimators_: list[DecisionTreeRegressor] = []
        self.train_loss_ = [self._loss(targets, raw)]
        for _ in range(self.n_estimators):
            residual = self._negative_gradient(targets, raw)
            sample = (
                np.sort(
                    rng.choice(n, size=max(1, int(self.subsample * n)), replace=False)
                )
                if self.subsample < 1
                else np.arange(n)
            )
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_bins=self.max_bins,
            )
            tree._fit_arrays(X, residual, binned=binned, sample_indices=sample, rng=rng)
            leaves = tree.apply(X)
            in_sample = np.zeros(n, dtype=bool)
            in_sample[sample] = True
            for leaf in np.flatnonzero(tree.feature_ < 0):
                members = (leaves == leaf) & in_sample
                if members.any():
                    tree.value_[leaf, 0] = self._leaf_value(
                        residual[members], raw[members]
                    )
            raw = raw + self.learning_rate * tree.value_[leaves, 0]
            self.estimators_.append(tree)
            self.train_loss_.append(self._loss(targets, raw))
        self.train_loss_ = np.asarray(self.train_loss_)
        self.n_features_in_ = X.shape[1]

    def _raw_prediction(self, X: ArrayLike) -> NDArray[np.float64]:
        check_is_fitted(self, "estimators_")
        features = check_features(X, n_features=self.n_features_in_)
        raw = np.full(features.shape[0], self.init_)
        for tree in self.estimators_:
            raw += self.learning_rate * tree.predict(features)
        return raw

    def staged_raw_prediction(self, X: ArrayLike) -> NDArray[np.float64]:
        """Raw scores after each stage, shape (n_estimators + 1, n_samples).

        Useful for choosing the number of stages on validation data.
        """

        check_is_fitted(self, "estimators_")
        features = check_features(X, n_features=self.n_features_in_)
        raw = np.full(features.shape[0], self.init_)
        stages = [raw.copy()]
        for tree in self.estimators_:
            raw = raw + self.learning_rate * tree.predict(features)
            stages.append(raw.copy())
        return np.asarray(stages)


class GradientBoostingRegressor(RegressorMixin, _BaseBoosting):
    r"""Least-squares boosting.

    For :math:`\ell = \tfrac12(y - F)^2` the pseudo-residual is
    :math:`y - F`, :math:`F_0 = \bar y`, and the optimal leaf value is the
    leaf's mean residual (exactly what a regression tree already predicts).

    Parameters
    ----------
    n_estimators : int, default=100
        Number of boosting stages :math:`M`.
    learning_rate : float, default=0.1
        Shrinkage :math:`\nu \in (0, 1]` applied to every stage.
    max_depth : int, default=3
        Depth of each regression tree.
    min_samples_leaf : int, default=1
        Minimum rows per leaf.
    subsample : float, default=1.0
        Fraction of rows drawn (without replacement) per stage.
    max_bins : int, default=64
        Candidate thresholds per feature.
    random_state : int or None, default=None
        Seed for row subsampling.

    Attributes
    ----------
    init_ : float
        Initial constant :math:`F_0`.
    estimators_ : list of DecisionTreeRegressor
        Fitted stage trees.
    train_loss_ : ndarray of shape (n_estimators + 1,)
        Training loss after each stage.
    n_features_in_ : int
    """

    def _initial(self, targets: NDArray[np.float64]) -> float:
        return float(targets.mean())

    def _negative_gradient(
        self, targets: NDArray[np.float64], raw: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return targets - raw

    def _leaf_value(
        self, residual: NDArray[np.float64], raw: NDArray[np.float64]
    ) -> float:
        return float(residual.mean())

    def _loss(self, targets: NDArray[np.float64], raw: NDArray[np.float64]) -> float:
        return float(0.5 * np.mean((targets - raw) ** 2))

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Fit ``n_estimators`` stages to continuous targets."""

        features = check_features(X)
        self._boost(features, check_targets(y, features.shape[0]))
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Sum of the initial constant and the shrunken stage predictions."""

        return self._raw_prediction(X)


class GradientBoostingClassifier(ClassifierMixin, _BaseBoosting):
    r"""Binary log-loss boosting on the log-odds scale.

    With :math:`p = \sigma(F)`, the pseudo-residual is :math:`y - p`,
    :math:`F_0 = \log(\bar y/(1-\bar y))`, and each leaf takes the one-step
    Newton value :math:`\gamma = \sum r_i / \sum p_i(1-p_i)`.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of boosting stages :math:`M`.
    learning_rate : float, default=0.1
        Shrinkage :math:`\nu \in (0, 1]` applied to every stage.
    max_depth : int, default=3
        Depth of each regression tree.
    min_samples_leaf : int, default=1
        Minimum rows per leaf.
    subsample : float, default=1.0
        Fraction of rows drawn (without replacement) per stage.
    max_bins : int, default=64
        Candidate thresholds per feature.
    random_state : int or None, default=None
        Seed for row subsampling.

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
    init_ : float
        Initial log-odds :math:`F_0`.
    estimators_ : list of DecisionTreeRegressor
        Fitted stage trees.
    train_loss_ : ndarray of shape (n_estimators + 1,)
        Training log loss after each stage.
    n_features_in_ : int
    """

    def _initial(self, targets: NDArray[np.float64]) -> float:
        rate = np.clip(targets.mean(), 1e-12, 1 - 1e-12)
        return float(np.log(rate / (1 - rate)))

    def _negative_gradient(
        self, targets: NDArray[np.float64], raw: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return targets - sigmoid(raw)

    def _leaf_value(
        self, residual: NDArray[np.float64], raw: NDArray[np.float64]
    ) -> float:
        p = sigmoid(raw)
        denominator = float((p * (1 - p)).sum())
        return float(residual.sum() / denominator) if denominator > 1e-12 else 0.0

    def _loss(self, targets: NDArray[np.float64], raw: NDArray[np.float64]) -> float:
        return float(np.mean(np.logaddexp(0.0, raw) - targets * raw))

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Fit ``n_estimators`` stages; ``y`` must contain exactly two classes."""

        features = check_features(X)
        self.classes_, encoded = encode_labels(y, features.shape[0])
        if self.classes_.shape[0] != 2:
            raise ValueError("GradientBoostingClassifier supports two classes")
        self._boost(features, encoded.astype(float))
        return self

    def decision_function(self, X: ArrayLike) -> NDArray[np.float64]:
        """Log-odds of the positive class."""

        return self._raw_prediction(X)

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Class probabilities, columns ordered as ``classes_``."""

        positive = sigmoid(self._raw_prediction(X))
        return np.column_stack([1 - positive, positive])

    def predict(self, X: ArrayLike) -> NDArray:
        """Positive class when its probability is at least one half."""

        positive = self._raw_prediction(X) >= 0
        return self.classes_[positive.astype(int)]
