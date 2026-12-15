# ADR 0003: Serve the exit-risk model with monitoring

- Status: accepted
- Date: 2026-12-15
- Supersedes: decision 7 of [ADR 0002](0002-implementation-scope.md)

## Context

ADR 0002 deferred the API, monitoring and deployment. The assignment requires
a versioned model artifact, a tested API, structured logs, monitoring
evidence, rollback instructions, an incident exercise and a tagged release.
Notebook 02 had already promoted the random-forest exit model under a
pre-registered rule, so its evidence was final and could be packaged
without reopening model selection.

## Decision

1. **Artifact = refit, not a pickle from the notebook.**
   `dsm_project.artifacts.exit_risk.build_exit_artifact` rebuilds the
   notebook's samples and refits with the same seed and hyperparameters. It
   reproduces the test result exactly (average precision 0.295, 90% interval
   0.255–0.340), so the artifact is provably the promoted model. Each
   version lives in its own directory and release asset and is never
   overwritten.
2. **Serve a probability plus a frozen flag.** The template's FastAPI service
   now returns exit probabilities and a watch-list flag at the 90th
   percentile of validation-quarter scores. The threshold was fixed before the
   test quarter and is stored in the artifact.
3. **Production scoring needs no label.** `exit_feature_frame` computes the
   same features for every quarter, including the newest, whose outcomes are
   unknown. `exit_dataset` is unchanged (verified byte-for-byte).
4. **Drift monitoring calibrated to normal quarterly variation.** Fixed PSI
   thresholds alerted on every quarter, training included, because value
   momentum moves with the market. Thresholds are therefore scaled to the
   variation between training quarters. `tenure` drift is structural
   (left-censoring) and recorded as accepted rather than silenced.
5. **Incident exercise from a real reporting change.** The SEC changed
   `VALUE` from thousands to dollars in 2023. Replaying that error is a
   realistic, silent failure that exercises detection, diagnosis,
   mitigation and recovery.

## Consequences

- The product contract's user (an analyst reviewing a watch list) is served
  through `GET /`, `POST /predict`, `GET /model`, and `POST /monitoring/drift`.
- CI runs 14 more tests: artifact identity, API validation, drift, rollback,
  incident corruption, quarterly monitoring, and logging.
- Known follow-ups: cap tenure at the next retrain; add an ingest-time value
  range check; retrain on newer quarters with the notebook's selection rule.
