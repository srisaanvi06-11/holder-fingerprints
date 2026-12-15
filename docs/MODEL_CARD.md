# Model card: position-exit risk model

## Model identity

- Model: `dsm_project.algorithms.student.RandomForestClassifier`
  (150 trees, `max_depth=10`, `min_samples_leaf=20`, `max_features="sqrt"`,
  `random_state=438`), fitted in `notebooks/02-position-exit-classification.ipynb`
- Training-data identity: `data/processed/13f` built from the SEC archives listed
  with SHA-256 digests in `data/processed/13f/manifest.json`
- Features: `dsm_project.data.thirteenf.EXIT_FEATURES` (12 features),
  standardized with training-sample statistics
- Status: promoted and served. Versioned artifact `exit-risk/v1.0.0`, built by
  `dsm-project build-exit-artifact` and attached to the GitHub release v1.0.0,
  reproduces the notebook's test result exactly. It is served by the FastAPI
  service with a drift check (see `docs/OPERATIONS.md` and ADR 0003)
- Watch-list flag: score at or above 0.163, the 90th percentile of
  validation-quarter scores, frozen before the test quarter was scored

## Intended use

- **Users:** investor-relations, shareholder-advisory, and equity-analysis teams.
- **Output:** probability that a 13F filer fully exits a long position in one of
  the 800 universe securities by the next quarter end.
- **Horizon:** one quarter, refreshed after each 45-day 13F deadline.
- **Prohibited uses:** automated trading or front-running of named managers;
  presenting a score as knowledge of a manager's intentions; decisions about
  individual managers without human review.

## Training and selection

- Train: 30,000 positions sampled from 2025Q1–2025Q4; validation: 15,000 from
  2026Q1; sealed test: 30,000 from 2026Q2 (opened once on 14 December 2026).
- Candidates: logistic regression, KNN, CART, random forest, gradient boosting,
  MLP (all from scratch). Baselines: base rate; fund-past-turnover rule.
- Selection: highest validation average precision; promote only if the test
  average precision beats the turnover rule with a fund-level 90% bootstrap
  interval excluding the rule's value.

## Evaluation (test quarter 2026Q2)

| Measure | Value |
| --- | --- |
| Average precision | 0.295 (90% fund-bootstrap interval 0.255–0.340) |
| ROC AUC | 0.82 |
| Base rate (uninformed AP) | 0.076 |
| Turnover-rule AP | 0.134 |
| Top-10% flag (test-quarter cutoff, notebook) | precision ≈ 0.34, recall ≈ 0.44 |
| Frozen validation cutoff (served flag) | 10.6% flagged, precision 0.35, recall 0.42 |
| AP by fund size | small 0.31, mid 0.33, large 0.23 |
| AP, new vs. established positions | 0.42 vs. 0.19 |

Calibration by decile tracks observed exit rates closely (notebook 02,
section 8).

## Limitations and monitoring

- Weakest for large funds and established positions.
- Cannot see causes outside holdings (redemptions, mandate or staff changes).
- Trained on 2025 behavior; regime shifts in turnover would degrade it.
  Monitored quarterly (`scripts/monitor_exit_model.py`): input drift on every
  feature, and, once outcomes are known, average precision against the
  turnover rule. The 2026Q3 production batch is within normal variation.
- `tenure` is left-censored at the first panel quarter and now exceeds its
  training range; this is accepted drift, and tenure should be capped at the
  next retrain (see `docs/OPERATIONS.md`).
- Data are up to 45 days stale when scored.
