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
| 2 | Which holders will **fully exit** a position next quarter? | Classification | **Average precision 0.30, 4× the 0.076 base rate**; beats a turnover rule (0.13) with a fund-level bootstrap interval of [0.26, 0.34]. **Promoted and served** as a versioned API with drift monitoring. |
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
uv run pytest -q                                    # ~215 tests incl. executing every notebook (~4 min)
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
├── evaluation/bootstrap.py      # cluster bootstrap confidence intervals
├── artifacts/exit_risk.py       # versioned artifact of the promoted exit model
├── service/                     # FastAPI: /predict, /monitoring/drift, watch-list page
└── monitoring/                  # JSON logs, PSI drift, quarterly report, incident replay
scripts/build_13f_panel.py       # downloads SEC archives and builds data/processed/13f
scripts/build_exit_artifact.py   # builds artifacts/exit-risk/v<version>
scripts/monitor_exit_model.py    # quarterly drift + delayed-outcome report
scripts/simulate_incident.py     # replays the value-units incident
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

## Product: API, monitoring, and release

The promoted exit model is packaged as an immutable, versioned artifact and served to its user, an analyst reviewing a watch list. The full runbook is in [`docs/OPERATIONS.md`](docs/OPERATIONS.md).

```bash
uv run dsm-project build-exit-artifact --version 1.0.0     # refit; reproduces test AP 0.295 exactly
uv run dsm-project serve --artifact artifacts/exit-risk/v1.0.0
# open http://127.0.0.1:8000 for the watch-list page, or:
curl http://127.0.0.1:8000/health                           # model identity and version
docker compose up --build                                   # same service in a hardened container
```

| Endpoint | Purpose |
| --- | --- |
| `POST /predict` | Exit probabilities for up to 1,000 positions, plus the watch-list flag (top-decile cutoff frozen on the validation quarter); validates feature count and finiteness |
| `POST /monitoring/drift` | Compares a batch with the training reference (PSI per feature, calibrated to normal quarter-to-quarter variation) |
| `GET /model`, `GET /health` | Version, data provenance (SHA-256), metrics, and threshold |

- **Monitoring evidence:** [`docs/monitoring/`](docs/monitoring/exit-risk-quarterly.md) scores every quarter. The model beats the turnover rule in each quarter with known outcomes, and the 2026Q3 production batch shows no drift.
- **Incident exercise:** a replay of the SEC's 2023 change in value units. Drift detection caught it before publication; had the batch been served, it would have wrongly added 11,424 positions to the watch list. Record in [`docs/OPERATIONS.md`](docs/OPERATIONS.md#incident-record).
- **Release:** tag `v1.0.0` runs the full checks and attaches the model artifact and checksums to the GitHub release. Rollback means serving the previous version's artifact.

## Testing

| Test file | What it checks |
| --- | --- |
| `tests/test_student_algorithms.py` | Shared contract for every estimator (shapes, invalid input, unfitted use, determinism); hand-computable cases (exact line, tree stump, KNN neighborhoods, k-means and DBSCAN toy data); finite-difference gradient checks (logistic regression; every MLP weight and bias); identities (PCA variance and Eckart–Young reconstruction); differential comparisons with scikit-learn |
| `tests/test_thirteenf.py` | SEC ingestion rules on a constructed fixture (amendments, late filings, options, bonds, duplicate and notice filings, invalid CUSIPs); exit labels and observability; feature timing; breadth target; time splits |
| `tests/test_processed_panel.py` | Integrity of the committed panel and its provenance manifest |
| `tests/test_bootstrap.py` | Cluster bootstrap reproducibility and correctness |
| `tests/test_exit_service.py` | Artifact identity and provenance, round trip, API validation and model identity, rollback, PSI and calibrated drift, unit-change detection, quarterly monitoring, production scoring frame, log hygiene |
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

Changes from the original plan are recorded as decisions: the shorter time window and sampling in [ADR 0002](docs/decisions/0002-implementation-scope.md), and serving the exit model with monitoring in [ADR 0003](docs/decisions/0003-serve-exit-model.md).

## Development workflow

Work proceeded through issues, branches, and pull requests, with CI on every change and a self-review recorded in each PR (single-author project). Project commits are attributed to the author's Rice email; the earliest repository-setup commits used a personal address.

## Authors Reflection
Big investment firms have to report their stock holdings every quarter. I wanted to use those reports to show that each firm has a recognizable, stable "personality" that predicts what it will do next. 

Takeaway 1: Investors have observable fingerprints

Each firm's holdings are like a shopping cart. Two carts with mostly the same items usually belong to the same kind of shopper.
Grouping firms by their carts created 5 recognizable types, ranging from "only buys index funds" to "sector concentrated bets on a few stocks."
Those types barely change quarter to quarter (about 90% stayed in the same group).

Takeaway 2: How you've behaved predicts what you'll do

It's difficult to randomly predict which holdings a firm will sell, as only about 1 in 13 positions get fully dumped each quarter.
However, the model is about 4x better than random guessing and about 2x better than the intuitively obvious rule of "firms that traded a lot before will trade a lot again."
What drives it:

Restless firms stay restless: Past trading activity was the strongest clue.

Big bets are sticky: Firms rarely dump their largest positions.

New positions are fragile: Something bought last quarter is far more likely to be dropped than something held for years. 

Takeaway 3: You can't easily predict the crowd

I also tried to guess which stocks would gain or lose owners through periods. One test period looked promising. Yet on a fresh, untouched test period, the signal essentially disappeared, showing that something that worked last quarter isn't always a law of nature. Some of the biggest swings also come from mergers or index changes that the holdings data can't view or predict.
So while individual habits are predictable, crowd behavior shifts.


## AI assistance

The instructor permitted AI use for this project. I used **Claude** (Anthropic) as a coding and writing assistant throughout: to set up the repository from the course template, draft the product and data documents, and write and test the data pipeline, the algorithm implementations, the notebooks, and this README. Commits that Claude helped write carry a `Co-Authored-By: Claude` trailer, so the history shows where it contributed.

## Repository provenance

Created from the course template [`RandyRDavila/Data-Science-Machine-Learning-Project-Template`](https://github.com/RandyRDavila/Data-Science-Machine-Learning-Project-Template). The template's guidance files (`ASSIGNMENT.md`, `START_HERE.md`, `examples/`, and others) are kept for reference, and the template's reference wine-data service still runs in CI as a smoke test of the production shell.
