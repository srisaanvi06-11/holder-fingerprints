# Operations and incident response

This runbook covers the one model the project promotes: the **position-exit
risk model** (random forest, notebook 02), served as a ranked watch list for
investor-relations and shareholder-advisory analysts. The other two analyses
are not served: manager fingerprints are a research output, and the breadth
model was not promoted (notebook 03).

## Service objectives

The product is a **quarterly batch** with an on-demand API, not a
low-latency trading system. New information arrives four times a year, when
13F filings are due 45 days after each quarter end.

| Objective | Target | Evidence |
| --- | --- | --- |
| Freshness | Score the new quarter within 7 days of the 45-day filing deadline | Quarterly monitoring report (below) |
| Availability | `GET /health` returns `ok` with the served version; container health check every 10 s (`compose.yaml`) | Container system test in CI |
| Latency | Scoring 1,000 positions in under 1 s at the 99th percentile | Measured during the incident exercise: median 32 ms, p95 36 ms, p99 41 ms per 1,000-row request |
| Model quality | On each quarter whose outcomes are known, average precision above the fund-turnover rule | Delayed-outcome columns of the quarterly report |
| Input integrity | No unexplained drift alert on a served batch | `POST /monitoring/drift`, quarterly report |

## Architecture

```text
SEC archives ──scripts/build_13f_panel.py──▶ data/processed/13f (+ manifest.json, SHA-256)
                                                   │
                      dsm-project build-exit-artifact --version X.Y.Z
                                                   ▼
                     artifacts/exit-risk/vX.Y.Z/{model.joblib, metadata.json}
                                                   │
                    dsm-project serve --artifact …  (FastAPI, src/dsm_project/service)
                                                   ▼
   GET /health · GET /model · POST /predict · POST /monitoring/drift · GET / (watch-list page)
```

- **Artifact** (`src/dsm_project/artifacts/exit_risk.py`): refits the promoted
  forest from the committed panel with the notebook's seed, so it reproduces the
  promotion evidence exactly (test average precision 0.295, 90% interval
  0.255–0.340). `metadata.json` records the version, hyperparameters, training
  quarters, validation and test metrics, the flag threshold, the SHA-256 of the
  data manifest and of every source archive, the source commit, Python and
  NumPy versions, the drift reference profile, and accepted drift.
- **Flag threshold**: the 90th percentile of **validation**-quarter scores
  (0.163), frozen before the test quarter is scored. On the test quarter it
  flags 10.6% of positions with precision 0.35 and recall 0.42.
- **Release**: publishing a GitHub release with a new `vX.Y.Z` tag runs
  `release.yml`, which re-runs lint and the full test suite on the tagged
  source, rebuilds the artifact, and attaches
  `exit-risk-model-vX.Y.Z.tar.gz`, the package, and `SHA256SUMS` to the GitHub
  release. Source, configuration, data provenance and model identity are all
  recoverable from the tag.

## Logs and metrics

The service writes one JSON line per request (`src/dsm_project/monitoring/logging.py`).

| Field | Purpose |
| --- | --- |
| `request_id` | Trace one request across logs and the response body |
| `endpoint`, `level`, `timestamp` | What happened and when |
| `model_name`, `artifact_version` | Which artifact answered (essential after a rollback) |
| `row_count`, `latency_ms` | Load and performance |
| `mean_score`, `flagged_count` | Output summaries; a jump flags a data problem before users notice |
| `drift_status`, `drift_alerts` | Result of each drift check (logged at `WARNING` when not `ok`) |

Holdings themselves are **never logged**, only counts and summaries; a test
(`test_json_logs_carry_operational_fields_but_no_payload`) enforces this.
Example lines from the incident exercise:
[`docs/incidents/value-units-exercise.log`](incidents/value-units-exercise.log).

**Delayed outcomes.** Whether a flagged holder actually exited is known only
after the next quarter's filings. `scripts/monitor_exit_model.py` scores every
quarter and, where outcomes exist, reports the model's average precision
against the turnover rule and the flag's precision and recall.

## Monitoring evidence

Output of `uv run python scripts/monitor_exit_model.py --artifact artifacts/exit-risk/v1.0.0`
([CSV](monitoring/exit-risk-quarterly.csv), [table](monitoring/exit-risk-quarterly.md)):

| Quarter | Role | Positions | Flagged | Drift | Largest drift (PSI / alert level) | Exit rate | Model AP | Turnover-rule AP |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: |
| 2025Q1–Q4 | training | 117k–135k | 10–14% | ok | — | 0.063–0.082 | 0.31–0.43 | 0.12–0.19 |
| 2026Q1 | validation | 118,965 | 10.2% | warn | stock value momentum 3.45 / 4.09 | 0.076 | 0.259 | 0.126 |
| 2026Q2 | test | 130,099 | 10.6% | warn | stock breadth change 0.13 / 0.25 | 0.078 | 0.305 | 0.136 |
| 2026Q3 | **production** | 113,464 | 11.2% | **ok** | stock value momentum 1.66 / 4.09 | not yet known | — | — |

Reading it:

- Every quarter with known outcomes, the model roughly doubles the turnover
  rule. (Training-quarter scores are partly in-sample and are shown for
  context only.)
- The two warnings are real and informative. 2026Q1's market-wide price moves
  were unlike any training quarter's, and that is also the quarter with the
  model's lowest average precision. The warning correctly marked a harder
  quarter, but quality stayed about twice the rule, so no action beyond
  watching was needed.
- The production quarter, 2026Q3, is within normal variation on every
  monitored feature.

**How drift is measured** (`src/dsm_project/monitoring/drift.py`). Each
feature is compared with its training distribution using the population
stability index (PSI) over training deciles, plus the share of values outside
the training range. Thresholds start at the conventional 0.10 (warn) and 0.25
(alert). They are raised for a feature that varies a lot between the training
quarters themselves: warn at the largest single-quarter PSI seen in training,
alert at twice that. Without this calibration, `stock_value_momentum`, which
shifts with each quarter's market return, alerted on every quarter, including
the training quarters. A monitor that always alerts gets ignored.

**Accepted drift.** `tenure` is counted from the first panel quarter, so it
grows by one every quarter by construction. By 2026Q3, about 66% of positions
have a tenure above the training maximum of 5. The trees send every value
above their largest split to the same branch, so these positions are scored as
"held 5+ quarters". This is acceptable and recorded in the artifact's
`accepted_drift`, so it is reported but does not trigger alerts. Follow-up: cap
tenure in the feature definition at the next retrain.

## Alerts and diagnosis

| Alert | Signal and threshold | First diagnostic | Likely causes | Action |
| --- | --- | --- | --- | --- |
| Input drift | `drift_status == "alert"`: a feature's PSI above its alert level, or more than 5% of values outside the training range | `POST /monitoring/drift` on the batch; read `mean_shift_sd` and which features alert | Units or schema change at the SEC; parser regression; genuine regime change | **Do not publish the watch list.** If the shift is a constant in log-dollar features, it is a units problem (see the incident below). Otherwise compare with last quarter's batch |
| Watch-list size | Flagged share outside 7–15% (it was 10–14% in every past quarter) | `flagged_count` and `mean_score` in the logs | Same as input drift; threshold or artifact mix-up | Check `artifact_version` in the logs, then run the drift check |
| Delayed quality | Model AP not above the turnover rule on a quarter with known outcomes | `scripts/monitor_exit_model.py` | Behavioral regime change | Retrain on the newest quarters with the notebook's pre-registered selection rule; if still not better, stop serving and fall back to the turnover rule |
| Service down | `/health` fails 5 times (50 s) | Container logs | Missing or corrupt artifact (`load_bundle` refuses incomplete bundles) | Restart; roll back if the new artifact is at fault |

Owner and escalation: single-author project, so the author (@srisaanvi06-11)
owns every alert. In a team, the model owner would be the first responder, and
the data-pipeline owner would take over for units or schema problems.

## Deployment and rollback

```bash
# Build (or download from the GitHub release) an immutable, versioned artifact
uv run dsm-project build-exit-artifact --version 1.0.0          # -> artifacts/exit-risk/v1.0.0
# Promotion evidence is inside the artifact
python -c "import json; print(json.load(open('artifacts/exit-risk/v1.0.0/metadata.json'))['evaluation'])"
# Serve it (or: docker compose up --build, which builds the same artifact)
uv run dsm-project serve --artifact artifacts/exit-risk/v1.0.0
curl http://127.0.0.1:8000/health   # {"status":"ok","model":"exit_risk_random_forest","version":"1.0.0"}
```

**Rollback.** Artifacts are never overwritten. Each version has its own
directory and release asset. To roll back, restart the service on the
previous version's directory (`--artifact artifacts/exit-risk/v<previous>`),
or download that version's `exit-risk-model-v<previous>.tar.gz` from its GitHub
release and check it against `SHA256SUMS`. Then confirm that `/health` reports
the previous version and that the new log lines carry its
`artifact_version`. `test_rollback_serves_the_previous_version` exercises this
path in CI.

**Compatibility boundary.** An artifact is valid only for inputs computed by
`dsm_project.data.thirteenf.exit_feature_frame` with the same
`feature_names`, in raw units, with dollar values in whole dollars (the SEC
convention since 2023). A change to any feature definition requires a new
artifact version, never an in-place edit.

## Incident record

**Exercise: SEC dollar values silently read in thousands**
(run on 15 December 2026 with `scripts/simulate_incident.py`; full record in
[`incidents/value-units-exercise.json`](incidents/value-units-exercise.json))

*Scenario.* Before the 2023 Form 13F amendments, the SEC reported `VALUE` in
thousands of dollars; it now reports whole dollars. Re-ingesting an old archive
or a parser regression would make every dollar amount 1,000 times too small.
Nothing crashes: values stay positive and finite, and weights and ranks, being
ratios, are unchanged.

*Timeline (steps in the order the exercise runs them).*

1. **Batch arrives:** the 2026Q3 production batch (113,464 positions) arrives with
   values in thousands.
2. **Detection:** `POST /monitoring/drift` returns `alert` on `log_value` (PSI 5.28)
   and `log_fund_value` (PSI 7.49). A `WARNING` log line records the alert.
   The healthy batch had PSI 0.003 and 0.034.
3. **Impact assessed:** had the batch been served, the flagged share
   would have jumped from 11.2% to 20.8%, wrongly adding 11,424 positions to
   the watch list and dropping 553, with a mean absolute score change of 0.055.
4. **Diagnosis.** Competing hypotheses:
   - a market crash, which would shift values but not by the same amount for
     every position;
   - a sampling change, which would also move the count and weight features;
   - a units change.

   The evidence: the shift is **identical for every row** in both log-dollar
   features, all other features are unchanged, and the implied factor is
   exactly 1,000. It is a units change.
5. **Mitigation:** watch-list publication held. Dollar features
   rescaled by the diagnosed factor, and the batch re-checked.
6. **Recovery verified:** the drift check returned `ok` (PSI back to
   0.003 and 0.034), and the repaired scores matched the healthy scores
   exactly (`repaired_matches_healthy: true`). The watch list was released.

*Follow-up actions.*

- Keep the unit-change regression test
  (`test_drift_is_ok_on_production_and_alerts_on_unit_change`) in CI.
- At the next data-pipeline change, add an ingest-time check that the median
  position value stays within its historical range, so this is caught before
  the model sees it.
- Make the drift check a required step before every quarterly publication.
