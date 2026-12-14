# Holder Fingerprints

**Machine learning on SEC Form 13F filings: who institutional managers really are, which holders are about to sell, and whether crowding can be forecast.**

CMOR 438 / INDE 577, Fall 2026 · Rice University · Saanvi (@srisaanvi06-11)

[![Project quality](https://github.com/srisaanvi06-11/holder-fingerprints/actions/workflows/quality.yml/badge.svg)](https://github.com/srisaanvi06-11/holder-fingerprints/actions/workflows/quality.yml)

---

## Goals

Every institutional manager with at least $100 million in US equities must disclose its holdings to the SEC each quarter (Form 13F). Analysts usually read these filings one fund at a time. This project reads **all of them together** and uses machine learning to answer three questions that allocators, shareholder-advisory teams, and equity analysts ask:

| # | Question | Task | Result on held-out data |
| --- | --- | --- | --- |
| 1 | Do disclosed holdings reveal **stable behavioral styles** of managers, regardless of how they describe themselves? | Unsupervised: PCA fingerprints, k-means, DBSCAN | Five interpretable styles; **cross-quarter stability ARI 0.91** |
| 2 | Which holders will **fully exit** a position next quarter? | Classification | **Average precision 0.30, 4× the 0.076 base rate**; beats a turnover rule (0.13) with a fund-level bootstrap interval of [0.26, 0.34]. Promoted as a ranked watch list. |
| 3 | Can we forecast which stocks institutions will **crowd into**? | Regression | Validation rank IC 0.25 **decayed to 0.04** on the sealed test quarter. Not promoted; nonstationarity documented. |

The emphasis is on honest evidence: time-ordered splits, pre-registered selection rules, baselines that are hard to beat, uncertainty intervals, and failure analysis, including a negative result.

## Quick start

Requirements: [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/). Python 3.12 is installed by uv.

```bash
git clone https://github.com/srisaanvi06-11/holder-fingerprints.git
cd holder-fingerprints
uv sync --locked                        # exact, locked dependency set in .venv
uv run python scripts/setup_project.py  # registers the "DSM Project" notebook kernel
```

### Run the tests

```bash
uv run ruff check src tests scripts                 # lint
uv run ruff format --check src tests scripts        # formatting
uv run pytest -q                                    # ~185 tests incl. executing every notebook (~3 min)
uv run pytest -q tests/test_student_algorithms.py   # algorithm tests only (~5 s)
```

### Open the examples

Open the repository folder in VS Code (with the Python and Jupyter extensions) or run `uv run jupyter lab`, open a notebook in [`notebooks/`](notebooks/README.md), and select the **DSM Project** kernel. Every notebook runs offline from a fresh clone in under two minutes, because the processed data are committed.

## Notebook → algorithm map

| Notebook | Algorithms (all imported from `src/`) |
| --- | --- |
| [`01-manager-fingerprints.ipynb`](notebooks/01-manager-fingerprints.ipynb) | **PCA**, **k-means**, **DBSCAN** (plus KNN for the k-distance plot) |
| [`02-position-exit-classification.ipynb`](notebooks/02-position-exit-classification.ipynb) | **logistic regression**, **KNN**, **classification tree**, **random forest**, **gradient boosting**, **neural network (MLP)** |
| [`03-ownership-breadth-regression.ipynb`](notebooks/03-ownership-breadth-regression.ipynb) | **linear / ridge regression** (closed form and gradient descent), **KNN**, **regression tree**, **random forest**, **gradient boosting**, **neural network (MLP)** |

Each notebook poses a real question, documents the data source, explains every feature and target, explores the data, teaches each algorithm's intuition and mathematics, explains preprocessing and splits, evaluates against baselines with uncertainty, interprets results, and discusses assumptions, limitations, and failure modes. A CI test checks that every required algorithm appears in a notebook.

## Package organization

All reusable code lives in `src/dsm_project/`. The algorithms are written **from scratch in NumPy**; scikit-learn appears only for `BaseEstimator` parameter plumbing and, in tests and notebook verification cells, as a trusted reference for comparison.

```text
src/dsm_project/
├── algorithms/
│   ├── student/                 # from-scratch implementations (see its README)
│   │   ├── linear_models/       # LinearRegression (OLS/ridge), LogisticRegression
│   │   ├── neural_networks/     # MLPClassifier, MLPRegressor
│   │   ├── neighbors/           # KNNClassifier, KNNRegressor
│   │   ├── trees/               # DecisionTreeClassifier, DecisionTreeRegressor (CART)
│   │   ├── ensembles/           # RandomForest*, GradientBoosting*
│   │   ├── decomposition/       # PCA
│   │   ├── clustering/          # KMeans, DBSCAN
│   │   └── _validation.py       # shared input checks, NotFittedError, seeding
│   └── registry.py              # STUDENT_ALGORITHMS: name -> class
├── data/thirteenf.py            # SEC 13F ingestion, panel, leakage-safe task datasets
└── evaluation/bootstrap.py      # cluster bootstrap confidence intervals
scripts/build_13f_panel.py       # downloads SEC archives and builds data/processed/13f
tests/                           # unit, analytic, differential, data, and notebook tests
notebooks/                       # applied case studies (executed in CI)
docs/                            # product contract, dataset card, decisions
```

Every estimator has a `fit` / `predict` (or `transform`) API, NumPy-style docstrings stating its mathematical objective, type hints, input validation with useful errors, a `NotFittedError` before fitting, explicit fitted attributes (trailing underscore), and a `random_state` for reproducibility. See [`src/dsm_project/algorithms/student/README.md`](src/dsm_project/algorithms/student/README.md) for the verification evidence behind each algorithm.

```python
from dsm_project.algorithms.student import PCA, RandomForestClassifier

forest = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=0).fit(X, y)
exit_risk = forest.predict_proba(X_new)[:, 1]
fingerprints = PCA(n_components=10).fit_transform(portfolio_weights)
```

## Testing

| Test file | What it checks |
| --- | --- |
| `tests/test_student_algorithms.py` | Shared contract for every estimator (shapes, invalid input, unfitted use, determinism); hand-computable cases (exact line, tree stump, KNN neighborhoods, k-means and DBSCAN toy data); finite-difference gradient checks (logistic regression; every MLP weight and bias); identities (PCA variance and Eckart–Young reconstruction); differential comparisons with scikit-learn |
| `tests/test_thirteenf.py` | SEC ingestion rules on a constructed fixture (amendments, late filings, options, bonds, duplicate and notice filings, invalid CUSIPs); exit labels and observability; feature timing; breadth target; time splits |
| `tests/test_processed_panel.py` | Integrity of the committed panel and its provenance manifest |
| `tests/test_bootstrap.py` | Cluster bootstrap reproducibility and correctness |
| `tests/test_notebooks.py` | Every notebook executes from a clean kernel; story structure; every required algorithm is mapped |

GitHub Actions ([`quality.yml`](.github/workflows/quality.yml)) runs on every push and pull request: a clean `uv sync --locked` install, kernel setup, Ruff lint and format checks, a package build, the full test suite (including notebook execution), and an end-to-end smoke test.

## Data

| | |
| --- | --- |
| **Source** | [SEC Form 13F Data Sets](https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets), Division of Economic and Risk Analysis |
| **License** | U.S. government work, public domain |
| **Coverage** | 8 quarterly archives, report quarters 2024Q4–2026Q3 (6,500–8,300 filers and 1.6–2.1 million positions per quarter) |
| **Committed panel** | [`data/processed/13f/`](data/processed/README.md): the 800 most widely held securities × 1,000 randomly sampled managers (both fixed in 2024Q4), 1,042,455 positions, about 12 MB, plus all-filer stock-level counts |
| **Provenance** | archive URLs and SHA-256 digests in [`manifest.json`](data/processed/13f/manifest.json); full details in the [dataset card](docs/DATASET_CARD.md) |

**Rebuild from the SEC** (the SEC requires a User-Agent with contact details):

```bash
SEC_USER_AGENT="Your Name your.email@example.edu" uv run python scripts/build_13f_panel.py --quarters 8
```

Or run the **Build 13F data panel** workflow in the repository's Actions tab. Raw archives (~90 MB each) are cached in the git-ignored `data/local/`.

## Known limitations

- **13F shows only long US equity positions at quarter end:** no shorts, bonds, cash, non-US holdings, or intra-quarter trading. A "fingerprint" describes the disclosed long book.
- **Short history.** Six labeled quarters. The breadth result (notebook 03) shows that one or two quarters of validation can be misleading. Extending to 2013 is the main next step.
- **Sampling.** 800 securities and 1,000 managers, and models fit on 30,000 of about 485,000 training positions, because every estimator is pure NumPy.
- **Amendments are dropped** rather than applied; confidential-treatment filings can create spurious exits.
- **Filer is not team:** one legal filer can cover several strategies.
- **Responsible use:** exit scores are estimates from data up to 45 days old. They must not be presented as knowledge of a named manager's intentions or used to front-run managers.

Changes from the original plan, such as the shorter time window and the deferred API, are recorded in [ADR 0002](docs/decisions/0002-implementation-scope.md).

## Development workflow

Work proceeded through issues, branches, and pull requests, with CI on every change and a self-review recorded in each PR (single-author project). Project commits are attributed to the author's Rice email; the earliest repository-setup commits used a personal address.

## Authors Reflection
Big investment firms have to report their stock holdings every quarter. I wanted to use those reports to show that each firm has a recognizable, stable "personality" that predicts what it will do next. 

Takeaway 1: Investors have fingerprints

Each firm's holdings are like a shopping cart. Two carts with mostly the same items usually belong to the same kind of shopper.
Grouping firms by their carts produced 5 recognizable types, ranging from "just buys index funds" to "makes concentrated bets on a few stocks."
Those types barely change quarter to quarter (about 90% stayed in the same group). However, this is an approximation. It's more like "mostly a picky eater" than a hard category.

Takeaway 2: How you've behaved predicts what you'll do

It's hard to guess at random which holdings a firm will sell. Only about 1 in 13 positions got fully dumped each quarter.
The model is about 4x better than random guessing and about 2x better than the intuitively obvious rule of "firms that traded a lot before will trade a lot again."
What drives it is intuitive:
Restless firms stay restless: Past trading activity was the strongest clue.
Big bets are sticky: Firms rarely dump their largest positions.
New positions are fragile: Something bought last quarter is far more likely to be dropped than something held for years. (new hire vs a 10-year employee)

Takeaway 3: You can't easily predict the crowd

I also tried to predict which stocks would gain or lose owners. One test period looked promising. Yet on a fresh, untouched period, the signal basically disappeared.
Something that worked last quarter isn't always a law of nature. Some of the biggest swings also come from mergers or index changes that the holdings data can't see.
So while individual habits are predictable, crowd behavior shifts.

Takeaway 4: The process mattered as much as the results

I tested only on future quarters the models had never seen, the same way you'd actually use them. 
I wrote all 10 algorithms from scratch, and they matched the standard library's results. So the conclusions come from the data, not from a bug.

## AI assistance

The instructor permitted AI use for this project. I used **Claude** (Anthropic) as a coding and writing assistant throughout: to set up the repository from the course template, draft the product and data documents, and write and test the data pipeline, the algorithm implementations, the notebooks, and this README. Commits that Claude helped write carry a `Co-Authored-By: Claude` trailer, so the history shows where it contributed.

## Repository provenance

Created from the course template [`RandyRDavila/Data-Science-Machine-Learning-Project-Template`](https://github.com/RandyRDavila/Data-Science-Machine-Learning-Project-Template). The template's guidance files (`ASSIGNMENT.md`, `START_HERE.md`, `examples/`, and others) are kept for reference, and the template's reference wine-data service still runs in CI as a smoke test of the production shell.
