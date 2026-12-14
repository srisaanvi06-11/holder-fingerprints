# Product contract

Status: implemented (December 2026). Changes made during implementation are
recorded in [`decisions/0002-implementation-scope.md`](decisions/0002-implementation-scope.md);
this document reflects the final state.

## Product in one sentence

A holder-behavior tool built from public SEC Form 13F filings. It learns a
behavioral "fingerprint" for every institutional manager, then uses those
fingerprints to estimate which holders of a stock are likely to exit and how
institutional ownership breadth is likely to change next quarter.

## Users and decisions

| User | Question the product supports |
| --- | --- |
| Equity analyst (buy side or sell side) | Who owns this stock, which behavioral groups dominate the holder base, and how crowded is it? |
| Shareholder-advisory, IR, or activism-defense team | Which current holders behave like sellers, and which managers look like the existing holders (targeting)? |
| Allocator, endowment, or OCIO analyst | Does a manager behave like its stated style, or like an index or a different peer group (style drift, closet indexing)? |

The product supports investigation. It must **not** automate:

- trading, rebalancing, or position sizing decisions;
- claims that a specific named manager *is* a closet indexer or has drifted
  from its mandate (the model gives a similarity measurement, not a finding);
- predictions of how a manager will vote in a proxy contest; or
- any claim about a manager's short, bond, derivative, or non-US exposure,
  which 13F filings do not report.

## Dataset suite

| Dataset | Role | Source and license | Observational unit |
| --- | --- | --- | --- |
| SEC Form 13F Data Sets (submission, cover page, info table) | Holdings, filers, filing dates | SEC DERA, public domain | One reported holding line in one 13F filing |
| SEC Official List of Section 13(f) Securities | Universe of reportable CUSIPs and quarterly additions/deletions | SEC Division of Investment Management, public | One CUSIP in one quarterly list |
| OpenFIGI mapping (optional) | CUSIP to ticker and security type for display | Bloomberg OpenFIGI public API | One CUSIP |

Full provenance, schema, and limits are in [`DATASET_CARD.md`](DATASET_CARD.md).

**Time boundary.** Report quarters 2024Q4 through 2026Q3 (eight quarterly SEC
archives in the post-March-2024 windowed format). 2024Q4 fixes the universe and
fund sample and serves as warm-up history; labeled rows exist for 2025Q1–2026Q2.
Extending back to 2013 is the main planned extension (ADR 0002).

## Learning tasks

Notation: fund *f*, stock (CUSIP) *s*, report quarter *t*. *P(t)* is the panel
of funds that file a holdings report for both *t* and *t+1*.

### Task U: manager and stock representations (unsupervised)

- Input: the fund x stock matrix *W_t*, where *W_t[f, s]* is the market-value
  weight of *s* in fund *f*'s reported long equity portfolio (rows sum to 1).
- Method: low-rank factorization (PCA / truncated SVD) to produce *k*-dimensional
  fund and stock embeddings, then clustering of fund embeddings.
- Question: which behavioral groups of managers exist, and do they persist
  across quarters?
- No ground-truth labels. Evaluation uses reconstruction error, cluster
  stability across adjacent quarters and bootstrap resamples, and analyst
  interpretability. Any external labels (for example, index-fund names) are
  audit evidence only, never fitting targets.

### Task C: position exit (classification)

- Unit: one long equity position (*f*, *s*) held at *t* with *f* in *P(t)*.
- Target: `exit = 1` if *f* reports zero shares of *s* at *t+1*, else 0.
- Exclusions (to keep the label a decision, not an accident):
  - positions in stocks with **no holder among all filers** at *t+1*
    (delisting, acquisition, CUSIP change), which force an exit;
  - put/call option lines; and
  - funds that stop filing (not in *P(t)*): their outcome is unobserved, not 0.

### Task R: change in ownership breadth (regression)

- Unit: one stock *s* at quarter *t*.
- Target: Δbreadth = (N_{t+1}(s) − N_t(s)) / |P(t)|, where N counts panel funds
  holding *s*. Breadth needs no shares-outstanding data, which 13F does not
  contain.
- Evaluated cross-sectionally (target minus the quarter median), because the
  user ranks stocks within a quarter; see ADR 0002.

### Information boundary (leakage rule)

13F reports are due 45 days after quarter end. Features for quarter *t* may use
only filings with `FILING_DATE` on or before the 45-day deadline for *t*. Late
filings and amendments filed after that cutoff are excluded from features even
though they exist in the data set. Labels come from *t+1* filings and are never
visible to features.

## Task-algorithm matrix

| Course family | Project task | Applicable? | Mathematical justification | Evidence |
| --- | --- | --- | --- | --- |
| Linear regression | R | Yes | Continuous target; interpretable, and ridge handles collinear size features | `LinearRegression`; notebook 03 |
| Logistic regression | C | Yes | Binary target; calibrated probabilities matter for the exit score | `LogisticRegression`; notebook 02 |
| Nearest neighbors | C, R | Yes | Similar positions and stocks behave similarly | `KNNClassifier`, `KNNRegressor`; notebooks 02, 03 (also k-distance in 01) |
| Support vector machines and kernels | C | Not implemented | Not required by the final rubric; kernel methods scale at least quadratically in rows (ADR 0002) | none |
| Decision trees | C, R | Yes | Nonlinear thresholds (position age, size rank) and mixed feature scales | `DecisionTreeClassifier`, `DecisionTreeRegressor`; notebooks 02, 03 |
| Ensembles | C, R | Yes | Variance reduction (random forest) and bias reduction (boosting) over trees | `RandomForest*`, `GradientBoosting*`; notebooks 02, 03 |
| Neural networks | C, R | Yes | Nonlinear interactions among position and fund features | `MLPClassifier`, `MLPRegressor`; notebooks 02, 03 |
| Clustering | U | Yes | Groups of managers in fingerprint space | `KMeans`, `DBSCAN`; notebook 01 |
| Dimensionality reduction | U | Yes | Fund x stock matrix is sparse and very high-dimensional; low rank is the central modeling assumption | `PCA`; notebook 01 |

Every implementation is tested in `tests/test_student_algorithms.py`.

## Evaluation contract

Frozen before any final-test result is inspected.

- **Splits by time, never at random.** Train 2025Q1–2025Q4, validation 2026Q1,
  sealed test 2026Q2. Rows from the same quarter never appear in two roles.
- **Baselines.**
  - C: base rate, and the rule "rank positions by the fund's past turnover"
    (the strongest single signal in training-quarter exploration).
  - R: zero (every stock moves with the median), and persistence (last
    quarter's breadth change).
- **Metrics.**
  - C: average precision (exits are a minority class), ROC AUC, log loss,
    Brier score, and a calibration curve.
  - R: within-quarter rank correlation (Spearman information coefficient),
    plus MAE.
  - U: reconstruction error by rank *k*, silhouette, and adjusted Rand index
    of cluster assignments across adjacent quarters and seeds.
- **Uncertainty.** Cluster bootstrap intervals (funds for C, stocks for R)
  from `dsm_project.evaluation.bootstrap`. Quarter-to-quarter variation is
  reported separately (notebook 03, section 8).
- **Slices.** Fund size, new vs. established positions (C); per-quarter IC (R).
- **Selection rule.** Choose the best validation candidate on the primary metric
  (C: average precision; R: rank IC). Promote it only if its test metric beats
  the strongest baseline with a bootstrap interval that excludes the baseline
  (C) or zero (R). Open the test quarter once.
- **Outcome.** C: random forest promoted (test AP 0.30 [0.26, 0.34] vs. rule
  0.13). R: no model promoted (test IC 0.04 [−0.03, 0.10]). U: five styles,
  cross-quarter ARI 0.91.

## System interfaces

| Interface | Plan |
| --- | --- |
| Data boundary | Download script into `data/local/`, then a validated local database keyed by accession number |
| Training command | `uv run dsm-project train` with a versioned TOML configuration |
| Experiment artifact | Versioned model bundle with configuration, data snapshot identity, and metrics |
| Prediction API | `GET /stock/{cusip}` holder base and exit scores; `GET /fund/{cik}` nearest managers and cluster |
| User interface | Small web page served with the API |
| Deployment | Container image built by CI |
| Logs, metrics, alerts | Structured request logs; data-freshness and score-drift metrics |
| Rollback | Previous model bundle retained and selectable by version |

Details move to [`OPERATIONS.md`](OPERATIONS.md) at the production milestone.

## Responsible-use boundary

- **Privacy.** Filers are institutions, and the data are public. The product
  stores no personal data. Manager names appear only as filed with the SEC.
- **Misuse.** Exit scores must not be presented as knowledge of a manager's
  intentions or used to front-run specific managers. The interface labels every
  score as a model estimate built from data up to 45 days stale.
- **Uncertainty.** Every score is shown with its calibration context and the
  as-of date of the underlying filings.
- **Human oversight.** Cluster labels such as "index-like" are written by a
  person after review, not generated automatically.
- **What a successful demonstration does not prove:** that the scores predict
  returns, that a manager's full portfolio looks like its 13F (shorts, bonds,
  and non-US holdings are invisible), or that past behavior patterns hold in a
  new market regime.
