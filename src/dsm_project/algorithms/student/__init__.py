"""Student-owned, from-scratch implementations of the course algorithms.

Every estimator is written with NumPy only; scikit-learn is used solely for
its ``BaseEstimator`` parameter plumbing and, in the tests, as a trusted
reference for differential comparison.

=====================  ==================================================
Subpackage             Estimators
=====================  ==================================================
``linear_models``      LinearRegression, LogisticRegression
``neural_networks``    MLPClassifier, MLPRegressor
``neighbors``          KNNClassifier, KNNRegressor
``trees``              DecisionTreeClassifier, DecisionTreeRegressor
``ensembles``          RandomForest{Classifier,Regressor},
                       GradientBoosting{Classifier,Regressor}
``decomposition``      PCA
``clustering``         KMeans, DBSCAN
=====================  ==================================================
"""

from dsm_project.algorithms.student._validation import NotFittedError
from dsm_project.algorithms.student.clustering import DBSCAN, KMeans
from dsm_project.algorithms.student.decomposition import PCA
from dsm_project.algorithms.student.ensembles import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from dsm_project.algorithms.student.linear_models import (
    LinearRegression,
    LogisticRegression,
)
from dsm_project.algorithms.student.neighbors import KNNClassifier, KNNRegressor
from dsm_project.algorithms.student.neural_networks import (
    MLPClassifier,
    MLPRegressor,
)
from dsm_project.algorithms.student.trees import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)

__all__ = [
    "DBSCAN",
    "PCA",
    "DecisionTreeClassifier",
    "DecisionTreeRegressor",
    "GradientBoostingClassifier",
    "GradientBoostingRegressor",
    "KMeans",
    "KNNClassifier",
    "KNNRegressor",
    "LinearRegression",
    "LogisticRegression",
    "MLPClassifier",
    "MLPRegressor",
    "NotFittedError",
    "RandomForestClassifier",
    "RandomForestRegressor",
]
