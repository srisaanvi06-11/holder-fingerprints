# Student-owned implementations

Every algorithm below is implemented from scratch with NumPy. scikit-learn is
used only for `BaseEstimator` parameter plumbing (`get_params`, `clone`) and,
in `tests/test_student_algorithms.py`, as a trusted reference for
differential comparison. No estimator wraps a scikit-learn model.

| Subpackage | Estimators | Core mathematics implemented here | Verification evidence |
| --- | --- | --- | --- |
| `linear_models/` | `LinearRegression` | centered least squares / ridge closed form; batch gradient descent | exact line recovery; GD = closed form; coefficients equal scikit-learn OLS and Ridge |
| | `LogisticRegression` | stable sigmoid and log loss, gradient, Newton (IRLS) and GD solvers, balanced class weights | finite-difference gradient check; Newton = GD = scikit-learn under matched regularization |
| `neural_networks/` | `MLPClassifier`, `MLPRegressor` | forward pass, ReLU/tanh, softmax cross-entropy, backpropagation, Adam, L2, early stopping | finite-difference gradient check for every weight and bias; learns XOR; fits sin(x) |
| `neighbors/` | `KNNClassifier`, `KNNRegressor` | chunked pairwise distances, stable neighbor search, uniform/distance voting | hand-computed neighborhoods; probabilities equal scikit-learn |
| `trees/` | `DecisionTreeClassifier`, `DecisionTreeRegressor` | Gini / variance impurity, histogram split search with prefix sums, stopping rules, traversal, importances | hand-computed stump; predictions equal scikit-learn when splits are exact |
| `ensembles/` | `RandomForestClassifier`, `RandomForestRegressor` | bootstrap, per-split feature subsampling, averaging, out-of-bag estimates | beats a single tree out of sample; accuracy within 5 points of scikit-learn |
| | `GradientBoostingClassifier`, `GradientBoostingRegressor` | pseudo-residuals, Newton leaf values for log loss, shrinkage, subsampling, staged predictions | monotone training loss; held-out R²/accuracy within 5 points of scikit-learn |
| `decomposition/` | `PCA` | centering, thin SVD, deterministic signs, variance-ratio selection, whitening, inverse transform | variances and components equal scikit-learn; Eckart–Young reconstruction identity |
| `clustering/` | `KMeans` | k-means++ seeding, Lloyd iterations, empty-cluster repair, best-of-`n_init` | hand-computed clusters; inertia at least as low as scikit-learn |
| | `DBSCAN` | ε-neighborhoods, core/border/noise, breadth-first cluster expansion | hand-computed core/border/noise; labels equal scikit-learn |

## Shared contract

All estimators (see `_validation.py`):

- validate inputs (finite, two-dimensional, matching feature count) and raise
  `ValueError` with a useful message;
- raise `NotFittedError` (a `RuntimeError`) when used before `fit`;
- store fitted state in trailing-underscore attributes;
- make randomness reproducible through `random_state`; and
- are registered by name in `../registry.py`.
