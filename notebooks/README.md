# Project notebooks

Each notebook answers one question about institutional investors with the
SEC 13F panel in `data/processed/13f`, imports every model from
`src/dsm_project/algorithms/student/`, and executes from a clean kernel in CI
(`tests/test_notebooks.py`). Open the repository folder in VS Code or Jupyter
and select the **DSM Project** kernel.

| Notebook | Question | Algorithms |
| --- | --- | --- |
| [`01-manager-fingerprints.ipynb`](01-manager-fingerprints.ipynb) | Do 13F holdings reveal stable behavioral styles of managers? | PCA, k-means, DBSCAN |
| [`02-position-exit-classification.ipynb`](02-position-exit-classification.ipynb) | Which holders will fully exit a position next quarter? | logistic regression, KNN, CART, random forest, gradient boosting, MLP |
| [`03-ownership-breadth-regression.ipynb`](03-ownership-breadth-regression.ipynb) | Can we forecast which stocks institutions crowd into? | linear/ridge regression, KNN, CART, random forest, gradient boosting, MLP |

`00-guided-case-study-template.ipynb` is the course template, kept unchanged
for reference.
