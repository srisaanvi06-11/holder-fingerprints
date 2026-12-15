r"""Input-drift monitoring against a frozen training reference.

The exit-risk model is retrained rarely but scored every quarter, so the most
likely silent failure is that the inputs stop looking like the training data:
a change in how the SEC reports values, a parser bug, or a genuine shift in
manager behavior. Each feature is summarized once, on the training sample,
and every new batch is compared with that summary.

The main statistic is the population stability index (PSI) over the
reference deciles,

.. math::

    \mathrm{PSI} = \sum_{b=1}^{B} (q_b - p_b) \ln \frac{q_b}{p_b},

where :math:`p_b` and :math:`q_b` are the reference and current shares of
rows in bin :math:`b`. It is zero when the distributions agree on every bin
and grows with any shift in location or shape. Conventional reading: below
0.10 stable, 0.10-0.25 worth watching, above 0.25 a material shift.

Some features legitimately move from quarter to quarter (a quarter's market
return shifts every stock's value momentum at once). When the training rows
carry quarter labels, each feature's thresholds are calibrated to that normal
variation: warn above the largest PSI of any single training quarter against
the pooled reference, alert above twice that (never below the conventional
0.10 and 0.25). Features whose drift is understood and accepted, such as a
left-censored count that grows mechanically, are reported with status
``accepted`` and do not drive the batch status.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

PSI_WARN = 0.10
PSI_ALERT = 0.25
OUT_OF_RANGE_ALERT = 0.05
_EPSILON = 1e-4


@dataclass(frozen=True)
class FeatureReference:
    """Training-time summary of one feature.

    Attributes
    ----------
    name
        Feature name.
    edges
        Interior decile edges (unique, increasing) defining the PSI bins.
    proportions
        Share of training rows in each bin (``len(edges) + 1`` values).
    mean, std, minimum, maximum
        Training moments and range.
    psi_warn, psi_alert
        Thresholds for this feature (conventional or calibrated).
    """

    name: str
    edges: list[float]
    proportions: list[float]
    mean: float
    std: float
    minimum: float
    maximum: float
    psi_warn: float = PSI_WARN
    psi_alert: float = PSI_ALERT


@dataclass(frozen=True)
class FeatureDrift:
    """Comparison of one feature in a new batch with its reference."""

    name: str
    psi: float
    psi_alert: float
    mean_shift_sd: float
    out_of_range_rate: float
    status: str


def _bin_shares(values: NDArray[np.float64], edges: NDArray[np.float64]) -> NDArray:
    bins = np.searchsorted(edges, values, side="right")
    counts = np.bincount(bins, minlength=len(edges) + 1).astype(float)
    return counts / max(len(values), 1)


def population_stability_index(reference: ArrayLike, current: ArrayLike) -> float:
    """PSI between two vectors of bin shares (each summing to one).

    Empty bins are floored at a small epsilon so the logarithm is defined.
    """

    p = np.clip(np.asarray(reference, dtype=float), _EPSILON, None)
    q = np.clip(np.asarray(current, dtype=float), _EPSILON, None)
    return float(np.sum((q - p) * np.log(q / p)))


def reference_profile(
    X: ArrayLike,
    feature_names: Sequence[str],
    n_bins: int = 10,
    groups: ArrayLike | None = None,
) -> list[FeatureReference]:
    """Summarize each column of the training matrix ``X``.

    Parameters
    ----------
    X
        Training features, shape ``(n_samples, n_features)``, in raw units.
    feature_names
        Names in column order.
    n_bins
        Number of quantile bins; ties (for example a binary feature) merge bins.
    groups
        Optional period label of each row. When given, thresholds are
        calibrated to the PSI between each period and the pooled reference.
    """

    matrix = np.asarray(X, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != len(feature_names):
        raise ValueError("X must be 2-D with one column per feature name")
    if not np.isfinite(matrix).all():
        raise ValueError("reference data must be finite")
    profile = []
    quantiles = np.linspace(0, 1, n_bins + 1)[1:-1]
    for column, name in enumerate(feature_names):
        values = matrix[:, column]
        edges = np.unique(np.quantile(values, quantiles))
        proportions = _bin_shares(values, edges)
        warn, alert = PSI_WARN, PSI_ALERT
        if groups is not None:
            labels = np.asarray(groups)
            normal = max(
                population_stability_index(
                    proportions, _bin_shares(values[labels == label], edges)
                )
                for label in np.unique(labels)
            )
            warn, alert = max(PSI_WARN, normal), max(PSI_ALERT, 2 * normal)
        profile.append(
            FeatureReference(
                name=name,
                edges=edges.tolist(),
                proportions=proportions.tolist(),
                mean=float(values.mean()),
                std=float(values.std()),
                minimum=float(values.min()),
                maximum=float(values.max()),
                psi_warn=round(float(warn), 4),
                psi_alert=round(float(alert), 4),
            )
        )
    return profile


def _status(psi: float, out_of_range: float, ref: FeatureReference) -> str:
    if psi >= ref.psi_alert or out_of_range >= OUT_OF_RANGE_ALERT:
        return "alert"
    if psi >= ref.psi_warn:
        return "warn"
    return "ok"


def drift_report(
    profile: Sequence[FeatureReference | dict[str, Any]],
    X: ArrayLike,
    accepted: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compare a batch with the training reference, feature by feature.

    Parameters
    ----------
    profile
        Output of :func:`reference_profile` (dataclasses or their dicts, as
        stored in an artifact's metadata).
    X
        Batch to check, columns in the same order as ``profile``.
    accepted
        Feature name -> documented reason, for drift that is understood and
        accepted. Such features keep their statistics but get status
        ``accepted`` and do not affect the batch status.

    Returns
    -------
    dict
        ``status`` (worst non-accepted status: ``ok``, ``warn`` or ``alert``),
        ``rows``, ``alerts`` (names of alerting features), ``accepted`` and
        ``features`` (one :class:`FeatureDrift` dict per feature).
    """

    references = [
        item if isinstance(item, FeatureReference) else FeatureReference(**item)
        for item in profile
    ]
    matrix = np.asarray(X, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != len(references):
        raise ValueError("X must be 2-D with one column per reference feature")
    if len(matrix) == 0:
        raise ValueError("cannot assess drift on an empty batch")
    features = []
    for column, ref in enumerate(references):
        values = matrix[:, column]
        shares = _bin_shares(values, np.asarray(ref.edges))
        psi = population_stability_index(ref.proportions, shares)
        outside = float(np.mean((values < ref.minimum) | (values > ref.maximum)))
        shift = (float(values.mean()) - ref.mean) / ref.std if ref.std > 0 else 0.0
        features.append(
            FeatureDrift(
                name=ref.name,
                psi=round(psi, 4),
                psi_alert=ref.psi_alert,
                mean_shift_sd=round(shift, 3),
                out_of_range_rate=round(outside, 4),
                status=(
                    "accepted"
                    if ref.name in (accepted or {})
                    else _status(psi, outside, ref)
                ),
            )
        )
    order = {"accepted": 0, "ok": 0, "warn": 1, "alert": 2}
    worst = max((item.status for item in features), key=order.__getitem__)
    return {
        "status": "ok" if worst == "accepted" else worst,
        "rows": int(len(matrix)),
        "alerts": [item.name for item in features if item.status == "alert"],
        "accepted": dict(accepted or {}),
        "features": [asdict(item) for item in features],
    }
