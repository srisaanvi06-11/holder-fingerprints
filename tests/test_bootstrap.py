"""Tests for the cluster bootstrap."""

import numpy as np
import pytest

from dsm_project.evaluation.bootstrap import cluster_bootstrap


def mean_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true - y_pred))


def test_interval_contains_estimate_and_is_reproducible() -> None:
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(30), 10)
    y = rng.normal(size=300) + rng.normal(size=30)[groups]
    first = cluster_bootstrap(mean_error, y, np.zeros(300), groups, random_state=1)
    second = cluster_bootstrap(mean_error, y, np.zeros(300), groups, random_state=1)
    assert first == second
    assert first.lower <= first.estimate <= first.upper
    assert "[" in str(first)


def test_grouping_widens_interval_for_dependent_rows() -> None:
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(20), 50)
    y = rng.normal(size=20)[groups] + 0.1 * rng.normal(size=1000)
    clustered = cluster_bootstrap(mean_error, y, np.zeros(1000), groups)
    naive = cluster_bootstrap(mean_error, y, np.zeros(1000), np.arange(1000))
    assert clustered.upper - clustered.lower > 3 * (naive.upper - naive.lower)


@pytest.mark.parametrize(
    "kwargs",
    [{"n_resamples": 0}, {"confidence": 1.0}],
)
def test_invalid_settings(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        cluster_bootstrap(mean_error, [1, 2], [1, 2], [0, 1], **kwargs)


def test_rejects_mismatch_and_single_group() -> None:
    with pytest.raises(ValueError):
        cluster_bootstrap(mean_error, [1, 2], [1], [0, 1])
    with pytest.raises(ValueError):
        cluster_bootstrap(mean_error, [1, 2], [1, 2], [0, 0])
