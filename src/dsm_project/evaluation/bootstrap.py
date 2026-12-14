"""Cluster bootstrap confidence intervals for evaluation metrics."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class MetricInterval:
    """Point estimate and percentile bootstrap interval of a metric."""

    estimate: float
    lower: float
    upper: float

    def __str__(self) -> str:
        return f"{self.estimate:.3f} [{self.lower:.3f}, {self.upper:.3f}]"


def cluster_bootstrap(
    metric: Callable[[np.ndarray, np.ndarray], float],
    y_true: ArrayLike,
    y_pred: ArrayLike,
    groups: ArrayLike,
    *,
    n_resamples: int = 200,
    confidence: float = 0.9,
    random_state: int | None = 0,
) -> MetricInterval:
    """Bootstrap a metric by resampling whole groups with replacement.

    Rows that share a group (for example, all positions of one fund) are not
    independent, so resampling rows individually would understate
    uncertainty. Resampling groups preserves that dependence.

    Parameters
    ----------
    metric
        Function ``metric(y_true, y_pred) -> float``.
    y_true, y_pred
        Arrays with one entry per row.
    groups
        Group label of each row (for example, fund CIK or stock CUSIP).
    n_resamples
        Number of bootstrap replicates.
    confidence
        Central coverage of the percentile interval.
    random_state
        Seed for reproducibility.

    Raises
    ------
    ValueError
        On mismatched lengths, fewer than two groups, or invalid settings.
    """

    truth = np.asarray(y_true)
    prediction = np.asarray(y_pred)
    labels = np.asarray(groups)
    if not truth.shape[0] == prediction.shape[0] == labels.shape[0]:
        raise ValueError("y_true, y_pred, and groups must have the same length")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    unique, inverse = np.unique(labels, return_inverse=True)
    if unique.shape[0] < 2:
        raise ValueError("at least two groups are required")
    members = [np.flatnonzero(inverse == g) for g in range(unique.shape[0])]
    rng = np.random.default_rng(random_state)
    values = []
    for _ in range(n_resamples):
        chosen = rng.integers(0, unique.shape[0], size=unique.shape[0])
        rows = np.concatenate([members[g] for g in chosen])
        try:
            values.append(metric(truth[rows], prediction[rows]))
        except ValueError:  # e.g. a resample with a single class
            continue
    tail = (1 - confidence) / 2
    lower, upper = np.quantile(values, [tail, 1 - tail])
    return MetricInterval(float(metric(truth, prediction)), float(lower), float(upper))
