# ADR 0002: Implementation scope and evaluation changes

- Status: accepted
- Date: 2026-12-14

## Context

ADR 0001 and the first product contract were written before any data had
been retrieved. Implementation against the real SEC archives, and the final
course rubric (ten required algorithms, applied notebooks, tests, CI,
documentation), required several changes. Each is recorded here so the
contract is not silently rewritten. All evaluation changes were made **before**
the sealed test quarter was opened.

## Decisions

1. **Time window: 2024Q4–2026Q3 instead of 2015 onward.** The SEC moved to
   filing-window archives in March 2024; restricting to that format keeps one
   parsing path and fits a GitHub-hosted build in minutes. Cost: six labeled
   quarters, which limits evidence about regime changes (visible in
   notebook 03).
2. **Forced exits detected from the data, not the Official List.** A stock
   with no holder among all filers at `t + 1` is treated as a forced exit. This
   needs no second source; the Official List remains a refinement.
3. **Sampling for compute.** Universe of 800 securities and 1,000 managers fixed
   in 2024Q4; notebooks fit on 30,000 of ~485,000 training positions. All
   estimators are pure NumPy implementations.
4. **Classification baseline.** The turnover rule replaced "cut by more than
   half last quarter" because exploration of training quarters showed fund
   turnover is the strongest single signal, which makes it the harder baseline.
5. **Regression target and metric.** Exploration showed quarter-wide breadth
   shifts and event-driven tails. The target is evaluated cross-sectionally
   (minus the quarter median), training values are winsorized at the training
   1st/99th percentiles, and the primary metric is within-quarter rank
   correlation, because the user ranks stocks within a quarter.
6. **Support vector machines not implemented.** They are not among the ten
   algorithms the final rubric requires, and kernel methods scale at least
   quadratically in the number of positions.
7. **API, monitoring, and deployment deferred.** The template's reference
   service, container, and release workflows remain and pass CI, but the
   promoted exit model is delivered as a notebook-validated package model, not
   yet as a served endpoint.

## Consequences

The project meets the rubric's package, notebook, testing, CI, and
documentation requirements on real data. The main limitations, a short
history and sampled training, are stated in the README and in each notebook.
The natural next steps are extending the window back to 2013 and serving the
exit model through `dsm_project.service`.
