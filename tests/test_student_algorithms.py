"""Correctness tests for the from-scratch student estimators.

Structure:

1. A shared contract applied to every estimator (shapes, invalid input,
   use before fit, determinism).
2. Small analytically verifiable cases and gradient checks per algorithm.
3. Differential comparisons against scikit-learn where objectives agree.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from sklearn import cluster as sk_cluster
from sklearn import datasets
from sklearn import decomposition as sk_decomposition
from sklearn import ensemble as sk_ensemble
from sklearn import linear_model as sk_linear
from sklearn import neighbors as sk_neighbors
from sklearn import tree as sk_tree
from sklearn.metrics import adjusted_rand_score, r2_score

from dsm_project.algorithms import student as st
from dsm_project.algorithms.registry import (
    STUDENT_ALGORITHMS,
    create_student_algorithm,
)
from dsm_project.algorithms.student.trees.cart import bin_features

# ---------------------------------------------------------------------------
# Shared data
# ---------------------------------------------------------------------------


def classification_data(seed: int = 0, n: int = 300) -> tuple[np.ndarray, np.ndarray]:
    X, y = datasets.make_classification(
        n_samples=n,
        n_features=5,
        n_informative=3,
        n_redundant=0,
        random_state=seed,
    )
    return X, y


def regression_data(seed: int = 0, n: int = 300) -> tuple[np.ndarray, np.ndarray]:
    X, y = datasets.make_regression(
        n_samples=n, n_features=5, n_informative=4, noise=5.0, random_state=seed
    )
    return X, y


CLASSIFIERS: dict[str, Callable[[], Any]] = {
    "logistic": lambda: st.LogisticRegression(),
    "knn": lambda: st.KNNClassifier(n_neighbors=5),
    "tree": lambda: st.DecisionTreeClassifier(max_depth=4, random_state=0),
    "forest": lambda: st.RandomForestClassifier(n_estimators=10, random_state=0),
    "boosting": lambda: st.GradientBoostingClassifier(n_estimators=20, random_state=0),
    "mlp": lambda: st.MLPClassifier(
        hidden_layer_sizes=(8,), learning_rate=0.01, max_epochs=60, random_state=0
    ),
}
REGRESSORS: dict[str, Callable[[], Any]] = {
    "linear": lambda: st.LinearRegression(),
    "knn": lambda: st.KNNRegressor(n_neighbors=5),
    "tree": lambda: st.DecisionTreeRegressor(max_depth=4, random_state=0),
    "forest": lambda: st.RandomForestRegressor(n_estimators=10, random_state=0),
    "boosting": lambda: st.GradientBoostingRegressor(n_estimators=20, random_state=0),
    "mlp": lambda: st.MLPRegressor(
        hidden_layer_sizes=(8,), learning_rate=0.01, max_epochs=60, random_state=0
    ),
}
SUPERVISED = [("classifier", name, make) for name, make in CLASSIFIERS.items()] + [
    ("regressor", name, make) for name, make in REGRESSORS.items()
]


def _data_for(kind: str) -> tuple[np.ndarray, np.ndarray]:
    return classification_data() if kind == "classifier" else regression_data()


# ---------------------------------------------------------------------------
# 1. Shared contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("kind", "name", "make"), SUPERVISED, ids=lambda v: str(v))
def test_supervised_contract(kind: str, name: str, make: Callable[[], Any]) -> None:
    X, y = _data_for(kind)
    model = make()
    with pytest.raises(st.NotFittedError):
        model.predict(X)
    model.fit(X, y)
    prediction = model.predict(X)
    assert prediction.shape == (X.shape[0],)
    if kind == "classifier":
        proba = model.predict_proba(X)
        assert proba.shape == (X.shape[0], 2)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)
        assert set(np.unique(prediction)) <= set(model.classes_)
        assert model.score(X, y) > 0.65
    else:
        assert model.score(X, y) > 0.5
    with pytest.raises(ValueError, match="features"):
        model.predict(X[:, :3])
    bad = X.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        model.predict(bad)
    with pytest.raises(ValueError):
        make().fit(X, y[:-1])
    with pytest.raises(ValueError):
        make().fit(X[0], y)


@pytest.mark.parametrize(("kind", "name", "make"), SUPERVISED, ids=lambda v: str(v))
def test_supervised_determinism(kind: str, name: str, make: Callable[[], Any]) -> None:
    X, y = _data_for(kind)
    first = make().fit(X, y).predict(X)
    second = make().fit(X, y).predict(X)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize(
    "make",
    [
        lambda: st.LinearRegression(alpha=-1),
        lambda: st.LinearRegression(solver="magic"),
        lambda: st.LogisticRegression(class_weight="heavy"),
        lambda: st.LogisticRegression(max_iter=0),
        lambda: st.KNNClassifier(n_neighbors=0),
        lambda: st.KNNRegressor(weights="cubic"),
        lambda: st.DecisionTreeClassifier(max_depth=0),
        lambda: st.DecisionTreeRegressor(min_samples_split=1),
        lambda: st.DecisionTreeClassifier(max_features="half"),
        lambda: st.RandomForestClassifier(n_estimators=0),
        lambda: st.RandomForestRegressor(max_samples=1.5),
        lambda: st.GradientBoostingRegressor(learning_rate=0),
        lambda: st.GradientBoostingClassifier(subsample=0),
        lambda: st.MLPClassifier(hidden_layer_sizes=(0,)),
        lambda: st.MLPRegressor(activation="sigmoidal"),
        lambda: st.PCA(n_components=1.5),
        lambda: st.PCA(n_components=0),
        lambda: st.KMeans(n_clusters=0),
        lambda: st.KMeans(init="best"),
        lambda: st.DBSCAN(eps=0),
        lambda: st.DBSCAN(min_samples=0),
    ],
)
def test_invalid_hyperparameters_raise(make: Callable[[], Any]) -> None:
    with pytest.raises(ValueError):
        make()


def test_every_student_estimator_is_registered() -> None:
    expected = {
        "linear_regression",
        "logistic_regression",
        "mlp_classifier",
        "mlp_regressor",
        "knn_classifier",
        "knn_regressor",
        "decision_tree_classifier",
        "decision_tree_regressor",
        "random_forest_classifier",
        "random_forest_regressor",
        "gradient_boosting_classifier",
        "gradient_boosting_regressor",
        "pca",
        "kmeans",
        "dbscan",
    }
    assert expected <= set(STUDENT_ALGORITHMS)
    model = create_student_algorithm("kmeans", n_clusters=2, random_state=0)
    assert isinstance(model, st.KMeans)


def test_classifiers_reject_single_class() -> None:
    X = np.ones((4, 2))
    with pytest.raises(ValueError, match="two classes"):
        st.LogisticRegression().fit(X, np.zeros(4))


# ---------------------------------------------------------------------------
# 2a. Linear models
# ---------------------------------------------------------------------------


def test_linear_regression_recovers_exact_line() -> None:
    x = np.linspace(-3, 3, 20)[:, None]
    model = st.LinearRegression().fit(x, 2.0 * x[:, 0] + 1.0)
    assert model.coef_[0] == pytest.approx(2.0)
    assert model.intercept_ == pytest.approx(1.0)


def test_linear_regression_gradient_solver_matches_exact() -> None:
    X, y = regression_data()
    exact = st.LinearRegression(alpha=3.0).fit(X, y)
    gradient = st.LinearRegression(alpha=3.0, solver="gradient", learning_rate=0.1)
    gradient.fit(X, y)
    np.testing.assert_allclose(gradient.coef_, exact.coef_, rtol=1e-4, atol=1e-4)
    assert np.all(np.diff(gradient.loss_history_) <= 1e-12)


@pytest.mark.parametrize("alpha", [0.0, 2.5])
def test_linear_regression_matches_sklearn(alpha: float) -> None:
    X, y = regression_data()
    ours = st.LinearRegression(alpha=alpha).fit(X, y)
    reference = sk_linear.Ridge(alpha=alpha) if alpha else sk_linear.LinearRegression()
    reference.fit(X, y)
    np.testing.assert_allclose(ours.coef_, reference.coef_, rtol=1e-8, atol=1e-8)
    assert ours.intercept_ == pytest.approx(reference.intercept_)


def test_sigmoid_is_stable_at_extremes() -> None:
    values = st.linear_models.sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    np.testing.assert_allclose(values, [0.0, 0.5, 1.0])
    assert np.isfinite(values).all()


def test_logistic_gradient_matches_finite_differences() -> None:
    X, y = classification_data(n=40)
    model = st.LogisticRegression(alpha=0.3)
    weights = np.linspace(0.5, 1.5, X.shape[0])
    params = np.random.default_rng(0).normal(size=X.shape[1] + 1)
    _, gradient = model.loss_and_gradient(params, X, y.astype(float), weights)
    step = 1e-6
    numeric = np.empty_like(params)
    for i in range(params.shape[0]):
        bump = np.zeros_like(params)
        bump[i] = step
        plus = model.loss_and_gradient(params + bump, X, y.astype(float), weights)[0]
        minus = model.loss_and_gradient(params - bump, X, y.astype(float), weights)[0]
        numeric[i] = (plus - minus) / (2 * step)
    np.testing.assert_allclose(gradient, numeric, rtol=1e-5, atol=1e-7)


def test_logistic_matches_sklearn_and_solvers_agree() -> None:
    X, y = classification_data()
    alpha = 0.01
    newton = st.LogisticRegression(alpha=alpha).fit(X, y)
    gradient = st.LogisticRegression(
        alpha=alpha, solver="gradient", learning_rate=1.0, max_iter=20_000, tol=1e-9
    ).fit(X, y)
    # Our mean-loss + (alpha/2)||w||^2 equals sklearn's C*sum-loss + ||w||^2/2
    # when C = 1 / (alpha * n).
    reference = sk_linear.LogisticRegression(C=1 / (alpha * len(y)), tol=1e-10)
    reference.fit(X, y)
    np.testing.assert_allclose(newton.coef_, reference.coef_[0], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(gradient.coef_, newton.coef_, rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(
        newton.predict_proba(X), reference.predict_proba(X), atol=1e-5
    )


def test_balanced_logistic_raises_minority_recall() -> None:
    X, y = datasets.make_classification(
        n_samples=600, n_features=4, weights=[0.9], random_state=1
    )
    plain = st.LogisticRegression().fit(X, y).predict(X)
    balanced = st.LogisticRegression(class_weight="balanced").fit(X, y).predict(X)
    assert (balanced[y == 1] == 1).mean() >= (plain[y == 1] == 1).mean()


# ---------------------------------------------------------------------------
# 2b. Neighbors
# ---------------------------------------------------------------------------


def test_knn_hand_computed_neighborhood() -> None:
    X = np.array([[0.0], [1.0], [2.0], [10.0], [11.0]])
    y = np.array([0, 0, 0, 1, 1])
    model = st.KNNClassifier(n_neighbors=3).fit(X, y)
    distances, indices = model.kneighbors(np.array([[1.4]]))
    np.testing.assert_array_equal(indices[0], [1, 2, 0])
    np.testing.assert_allclose(distances[0], [0.4, 0.6, 1.4])
    assert model.predict(np.array([[9.0]]))[0] == 1
    regressor = st.KNNRegressor(n_neighbors=2).fit(X, y.astype(float) * 10)
    assert regressor.predict(np.array([[10.4]]))[0] == pytest.approx(10.0)


def test_knn_distance_weighting_handles_exact_matches() -> None:
    X = np.array([[0.0], [1.0], [2.0]])
    model = st.KNNRegressor(n_neighbors=3, weights="distance").fit(X, [0.0, 5.0, 9.0])
    assert model.predict(np.array([[1.0]]))[0] == pytest.approx(5.0)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_knn_matches_sklearn(weights: str) -> None:
    X, y = classification_data()
    X_test = classification_data(seed=1, n=50)[0]
    ours = st.KNNClassifier(n_neighbors=7, weights=weights).fit(X, y)
    reference = sk_neighbors.KNeighborsClassifier(n_neighbors=7, weights=weights)
    reference.fit(X, y)
    np.testing.assert_allclose(
        ours.predict_proba(X_test), reference.predict_proba(X_test)
    )
    Xr, yr = regression_data()
    ours_r = st.KNNRegressor(n_neighbors=4, metric="manhattan").fit(Xr, yr)
    ref_r = sk_neighbors.KNeighborsRegressor(n_neighbors=4, metric="manhattan")
    ref_r.fit(Xr, yr)
    np.testing.assert_allclose(ours_r.predict(Xr[:40]), ref_r.predict(Xr[:40]))


def test_knn_rejects_k_larger_than_training_set() -> None:
    with pytest.raises(ValueError, match="n_neighbors"):
        st.KNNClassifier(n_neighbors=5).fit(np.ones((3, 1)), [0, 1, 0])


# ---------------------------------------------------------------------------
# 2c. Trees and ensembles
# ---------------------------------------------------------------------------


def test_tree_stump_hand_computed_split() -> None:
    X = np.array([[1.0], [2.0], [3.0], [10.0], [11.0], [12.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    stump = st.DecisionTreeClassifier(max_depth=1).fit(X, y)
    assert stump.feature_[0] == 0
    assert stump.threshold_[0] == pytest.approx(6.5)  # midpoint of 3 and 10
    assert stump.impurity_[0] == pytest.approx(0.5)
    assert stump.n_leaves_ == 2 and stump.depth_ == 1
    regressor = st.DecisionTreeRegressor(max_depth=1).fit(X, y * 4.0)
    np.testing.assert_allclose(regressor.predict(np.array([[0.0], [20.0]])), [0, 4])


def test_binning_is_exact_for_few_values_and_bounded_otherwise() -> None:
    X = np.column_stack([np.repeat([1.0, 2.0, 3.0], 10), np.arange(30.0)])
    binned = bin_features(X, max_bins=8)
    np.testing.assert_allclose(binned.thresholds[0], [1.5, 2.5])
    assert binned.thresholds[1].shape[0] <= 7
    assert binned.codes.max() <= 7


@pytest.mark.parametrize("depth", [1, 2, 4])
def test_tree_matches_sklearn_with_exact_splits(depth: int) -> None:
    X, y = classification_data(n=200)
    ours = st.DecisionTreeClassifier(max_depth=depth, max_bins=512).fit(X, y)
    reference = sk_tree.DecisionTreeClassifier(max_depth=depth, random_state=0)
    reference.fit(X, y)
    np.testing.assert_array_equal(ours.predict(X), reference.predict(X))
    Xr, yr = regression_data(n=200)
    ours_r = st.DecisionTreeRegressor(max_depth=depth, max_bins=512).fit(Xr, yr)
    ref_r = sk_tree.DecisionTreeRegressor(max_depth=depth, random_state=0).fit(Xr, yr)
    np.testing.assert_allclose(ours_r.predict(Xr), ref_r.predict(Xr))


def test_tree_respects_min_samples_leaf() -> None:
    X, y = regression_data()
    tree = st.DecisionTreeRegressor(min_samples_leaf=25).fit(X, y)
    leaves = tree.feature_ < 0
    assert tree.n_node_samples_[leaves].min() >= 25
    np.testing.assert_allclose(tree.feature_importances_.sum(), 1.0)


def test_forest_beats_single_tree_out_of_sample() -> None:
    X, y = regression_data(n=600)
    X_test, y_test = X[400:], y[400:]
    tree = st.DecisionTreeRegressor(random_state=0).fit(X[:400], y[:400])
    forest = st.RandomForestRegressor(n_estimators=60, random_state=0)
    forest.fit(X[:400], y[:400])
    assert r2_score(y_test, forest.predict(X_test)) > r2_score(
        y_test, tree.predict(X_test)
    )
    assert np.isfinite(forest.oob_prediction_).mean() > 0.95


def test_forest_classifier_comparable_to_sklearn() -> None:
    X, y = classification_data(n=600)
    ours = st.RandomForestClassifier(n_estimators=60, random_state=0).fit(
        X[:400], y[:400]
    )
    reference = sk_ensemble.RandomForestClassifier(n_estimators=60, random_state=0)
    reference.fit(X[:400], y[:400])
    assert ours.score(X[400:], y[400:]) >= reference.score(X[400:], y[400:]) - 0.05


def test_boosting_training_loss_decreases_and_matches_sklearn() -> None:
    X, y = regression_data(n=500)
    ours = st.GradientBoostingRegressor(n_estimators=80, max_depth=2, random_state=0)
    ours.fit(X[:350], y[:350])
    assert np.all(np.diff(ours.train_loss_) <= 1e-9)
    reference = sk_ensemble.GradientBoostingRegressor(
        n_estimators=80, max_depth=2, random_state=0
    ).fit(X[:350], y[:350])
    assert r2_score(y[350:], ours.predict(X[350:])) > (
        r2_score(y[350:], reference.predict(X[350:])) - 0.05
    )
    stages = ours.staged_raw_prediction(X[:5])
    assert stages.shape == (81, 5)
    np.testing.assert_allclose(stages[-1], ours.predict(X[:5]))


def test_boosting_classifier_log_loss_decreases() -> None:
    X, y = classification_data(n=400)
    model = st.GradientBoostingClassifier(n_estimators=40, random_state=0).fit(X, y)
    assert model.train_loss_[-1] < model.train_loss_[0]
    assert model.init_ == pytest.approx(np.log(y.mean() / (1 - y.mean())))
    reference = sk_ensemble.GradientBoostingClassifier(n_estimators=40, random_state=0)
    reference.fit(X[:300], y[:300])
    ours = st.GradientBoostingClassifier(n_estimators=40, random_state=0)
    ours.fit(X[:300], y[:300])
    assert ours.score(X[300:], y[300:]) >= reference.score(X[300:], y[300:]) - 0.05


# ---------------------------------------------------------------------------
# 2d. Neural networks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("activation", ["relu", "tanh"])
@pytest.mark.parametrize("model_class", [st.MLPClassifier, st.MLPRegressor])
def test_mlp_backpropagation_matches_finite_differences(
    model_class: type, activation: str
) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(7, 3))
    model = model_class(hidden_layer_sizes=(4, 3), activation=activation, alpha=0.1)
    if model_class is st.MLPClassifier:
        target = np.eye(3)[rng.integers(0, 3, size=7)]
    else:
        target = rng.normal(size=(7, 1))
    model._initialize([3, 4, 3, target.shape[1]], rng)
    # Nonzero biases keep pre-activations away from ReLU's kink at 0, where the
    # function is not differentiable and finite differences are meaningless.
    model.biases_ = [rng.normal(0.0, 0.5, size=b.shape) for b in model.biases_]
    _, w_grads, b_grads = model.loss_and_gradients(X, target)
    step = 1e-6
    for params, grads in ((model.weights_, w_grads), (model.biases_, b_grads)):
        for param, grad in zip(params, grads, strict=True):
            flat = param.reshape(-1)
            for index in range(0, flat.shape[0], 2):
                original = flat[index]
                flat[index] = original + step
                plus = model.loss_and_gradients(X, target)[0]
                flat[index] = original - step
                minus = model.loss_and_gradients(X, target)[0]
                flat[index] = original
                numeric = (plus - minus) / (2 * step)
                assert grad.reshape(-1)[index] == pytest.approx(numeric, abs=1e-6)


def test_mlp_learns_xor() -> None:
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 25, dtype=float)
    y = np.array([0, 1, 1, 0] * 25)
    model = st.MLPClassifier(
        hidden_layer_sizes=(16,), learning_rate=0.05, max_epochs=300, random_state=0
    ).fit(X, y)
    assert model.score(X, y) == 1.0


def test_mlp_regressor_fits_nonlinear_function_and_early_stops() -> None:
    rng = np.random.default_rng(0)
    X = rng.uniform(-3, 3, size=(600, 1))
    y = np.sin(X[:, 0])
    model = st.MLPRegressor(
        hidden_layer_sizes=(32, 32),
        activation="tanh",
        learning_rate=0.01,
        max_epochs=400,
        early_stopping=True,
        random_state=0,
    ).fit(X, y)
    assert model.score(X, y) > 0.95
    assert len(model.validation_curve_) == model.n_iter_


# ---------------------------------------------------------------------------
# 2e. PCA
# ---------------------------------------------------------------------------


def test_pca_matches_sklearn_up_to_sign() -> None:
    X = datasets.load_wine().data
    X = (X - X.mean(0)) / X.std(0)
    ours = st.PCA(n_components=4).fit(X)
    reference = sk_decomposition.PCA(n_components=4).fit(X)
    np.testing.assert_allclose(ours.explained_variance_, reference.explained_variance_)
    np.testing.assert_allclose(
        np.abs(ours.components_), np.abs(reference.components_), atol=1e-8
    )
    np.testing.assert_allclose(
        np.abs(ours.transform(X)), np.abs(reference.transform(X))
    )


def test_pca_variance_and_reconstruction_identities() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 6)) @ rng.normal(size=(6, 6))
    full = st.PCA().fit(X)
    np.testing.assert_allclose(
        full.explained_variance_.sum(), X.var(axis=0, ddof=1).sum()
    )
    np.testing.assert_allclose(full.inverse_transform(full.transform(X)), X)
    np.testing.assert_allclose(
        full.components_ @ full.components_.T, np.eye(6), atol=1e-10
    )
    k = 2
    truncated = st.PCA(n_components=k).fit(X)
    expected = (full.singular_values_[k:] ** 2).sum() / X.size
    assert truncated.reconstruction_error(X) == pytest.approx(expected)
    by_ratio = st.PCA(n_components=0.9).fit(X)
    assert by_ratio.explained_variance_ratio_.sum() >= 0.9
    assert st.PCA(n_components=2, whiten=True).fit(X).transform(X).std(0, ddof=1) == (
        pytest.approx(1.0)
    )


def test_pca_rejects_too_many_components() -> None:
    with pytest.raises(ValueError):
        st.PCA(n_components=5).fit(np.ones((3, 4)) + np.arange(12).reshape(3, 4))


# ---------------------------------------------------------------------------
# 2f. Clustering
# ---------------------------------------------------------------------------


def test_kmeans_hand_computable_clusters() -> None:
    X = np.array([[0.0, 0.0], [0.0, 1.0], [10.0, 10.0], [10.0, 11.0]])
    model = st.KMeans(n_clusters=2, random_state=0).fit(X)
    centers = sorted(map(tuple, model.cluster_centers_))
    assert centers == [(0.0, 0.5), (10.0, 10.5)]
    assert model.inertia_ == pytest.approx(1.0)
    assert model.labels_[0] == model.labels_[1] != model.labels_[2]
    np.testing.assert_array_equal(model.predict(X), model.labels_)
    assert model.transform(X).shape == (4, 2)


def test_kmeans_recovers_blobs_and_rivals_sklearn() -> None:
    X, truth = datasets.make_blobs(n_samples=400, centers=4, random_state=3)
    ours = st.KMeans(n_clusters=4, random_state=0).fit(X)
    reference = sk_cluster.KMeans(n_clusters=4, n_init=10, random_state=0).fit(X)
    assert adjusted_rand_score(truth, ours.labels_) > 0.95
    assert ours.inertia_ <= reference.inertia_ * 1.001
    again = st.KMeans(n_clusters=4, random_state=0).fit(X)
    np.testing.assert_array_equal(ours.labels_, again.labels_)


def test_kmeans_rejects_more_clusters_than_rows() -> None:
    with pytest.raises(ValueError):
        st.KMeans(n_clusters=5).fit(np.ones((3, 2)))


def test_dbscan_hand_computed_core_border_noise() -> None:
    X = np.array([[0.0], [0.5], [1.0], [1.5], [5.0]])
    model = st.DBSCAN(eps=0.6, min_samples=3).fit(X)
    np.testing.assert_array_equal(model.core_sample_indices_, [1, 2])
    np.testing.assert_array_equal(model.labels_, [0, 0, 0, 0, -1])
    assert model.n_clusters_ == 1


def test_dbscan_matches_sklearn() -> None:
    X, _ = datasets.make_moons(n_samples=300, noise=0.05, random_state=0)
    ours = st.DBSCAN(eps=0.2, min_samples=5).fit(X)
    reference = sk_cluster.DBSCAN(eps=0.2, min_samples=5).fit(X)
    np.testing.assert_array_equal(ours.labels_ == -1, reference.labels_ == -1)
    assert adjusted_rand_score(reference.labels_, ours.labels_) == pytest.approx(1.0)
    np.testing.assert_array_equal(
        ours.core_sample_indices_, reference.core_sample_indices_
    )


@pytest.mark.parametrize(
    "make",
    [lambda: st.PCA(n_components=2), lambda: st.KMeans(n_clusters=2, random_state=0)],
)
def test_unsupervised_contract(make: Callable[[], Any]) -> None:
    X, _ = datasets.make_blobs(n_samples=60, centers=2, n_features=3, random_state=0)
    model = make()
    method = model.transform
    with pytest.raises(st.NotFittedError):
        method(X)
    model.fit(X)
    with pytest.raises(ValueError):
        method(X[:, :2])
    with pytest.raises(ValueError):
        make().fit(np.full((4, 3), np.inf))


# ---------------------------------------------------------------------------
# 3. Documentation contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", [n for n in st.__all__ if n != "NotFittedError"], ids=lambda n: n
)
def test_public_estimators_document_every_parameter(name: str) -> None:
    import inspect
    import re

    estimator = getattr(st, name)
    doc = inspect.getdoc(estimator) or ""
    assert "Parameters\n----------" in doc, f"{name} lacks a Parameters section"
    parameters = doc.split("Parameters\n----------", 1)[1]
    for parameter in inspect.signature(estimator).parameters:
        assert re.search(rf"^{parameter}\b", parameters, re.M), (name, parameter)
    assert "Attributes\n----------" in doc, f"{name} lacks an Attributes section"
