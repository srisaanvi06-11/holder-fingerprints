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

## Headline results

- **01 · Manager fingerprints.** PCA's first axis separates mega-cap stock
  pickers from index and ETF model portfolios. k-means finds five
  interpretable styles that are stable across quarters (adjusted Rand index
  0.91), though they overlap (silhouette ≈ 0.2). DBSCAN finds one genuinely
  tight group of about 20 near-identical model portfolios; its other dense
  regions are artifacts of the compression.
- **02 · Position exits.** On the sealed test quarter (2026Q2), the random
  forest reaches average precision 0.295 (90% fund-bootstrap interval
  0.255–0.340), about 4× the 0.076 base rate and above the turnover rule's
  0.134. Flagging the riskiest 10% catches about 44% of exits. Five of six
  models perform equivalently. **Promoted and served** as artifact v1.0.0
  (`docs/OPERATIONS.md`).
- **03 · Ownership breadth.** Validation rank correlation of 0.25 decayed to
  about 0.04 on the test quarter for every model, because the momentum
  relationship shifts from quarter to quarter (0.10 → 0.36 → 0.04). **Not
  promoted**, under the pre-registered rule.

`00-guided-case-study-template.ipynb` is the course template, kept unchanged
for reference.
