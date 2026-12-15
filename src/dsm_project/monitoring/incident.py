"""Incident exercise: a silent change in the SEC's reporting units.

Until the 2023 Form 13F amendments, the ``VALUE`` column was reported in
thousands of dollars; it is now reported in whole dollars. A pipeline that
mixes the two conventions (for example, by re-ingesting an older archive or
by a regression in the parser) produces values 1,000 times too small. Nothing
crashes: every number stays positive and finite. This module replays that
failure against a running service so the detection, diagnosis, mitigation
and recovery steps in ``docs/OPERATIONS.md`` are exercised, not just written.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from dsm_project.data.thirteenf import (
    EXIT_FEATURES,
    exit_scoring_frame,
    load_processed_panel,
)
from dsm_project.service import create_app

VALUE_FEATURES = ("log_value", "log_fund_value")
"""Features that are logarithms of dollar amounts and so shift by ln(1000)."""


def corrupt_value_units(X: np.ndarray) -> np.ndarray:
    """Return a copy of ``X`` as if dollar values were reported in thousands.

    Only absolute dollar features change, each by ``-ln(1000)``. Weights and
    ranks within a fund are ratios of values and are unaffected, which is why
    the failure is silent for most of the model's inputs.
    """

    corrupted = np.array(X, dtype=float, copy=True)
    for name in VALUE_FEATURES:
        corrupted[:, EXIT_FEATURES.index(name)] -= np.log(1_000.0)
    return corrupted


def _summary(client: TestClient, X: np.ndarray) -> dict[str, Any]:
    drift = client.post("/monitoring/drift", json={"rows": X.tolist()}).json()
    scores: list[float] = []
    flagged: list[bool] = []
    for start in range(0, len(X), 1_000):
        body = client.post(
            "/predict", json={"rows": X[start : start + 1_000].tolist()}
        ).json()
        scores.extend(body["predictions"])
        flagged.extend(body["flagged"])
    by_name = {item["name"]: item for item in drift["features"]}
    return {
        "drift_status": drift["status"],
        "drift_alerts": drift["alerts"],
        "psi": {name: by_name[name]["psi"] for name in VALUE_FEATURES},
        "mean_shift_sd": {
            name: by_name[name]["mean_shift_sd"] for name in VALUE_FEATURES
        },
        "mean_score": float(np.mean(scores)),
        "share_flagged": float(np.mean(flagged)),
        "scores": np.asarray(scores),
    }


def run_value_units_incident(
    artifact_directory: str | Path,
    panel_directory: str | Path,
    quarter: str | None = None,
) -> dict[str, Any]:
    """Replay the units incident on one quarter's production batch.

    Returns the healthy, corrupted and repaired summaries, plus how many
    positions would have been wrongly added to or dropped from the watch list
    had the corrupted batch been served.
    """

    panel = load_processed_panel(panel_directory)
    batch = exit_scoring_frame(panel, quarter)
    X = batch[list(EXIT_FEATURES)].to_numpy(dtype=float)
    client = TestClient(create_app(artifact_directory))

    healthy = _summary(client, X)
    corrupted_X = corrupt_value_units(X)
    corrupted = _summary(client, corrupted_X)

    # Diagnosis: a units change is a constant shift in every log-dollar
    # feature, identical for every row; a market move is not.
    shifts = {
        name: np.round(
            corrupted_X[:, EXIT_FEATURES.index(name)] - X[:, EXIT_FEATURES.index(name)],
            9,
        )
        for name in VALUE_FEATURES
    }
    constant_shift = {name: bool(np.unique(s).size == 1) for name, s in shifts.items()}
    estimated_factor = float(np.exp(-np.median(shifts["log_value"])))

    # Mitigation: rescale by the diagnosed factor and re-check before serving.
    repaired_X = corrupted_X.copy()
    for name in VALUE_FEATURES:
        repaired_X[:, EXIT_FEATURES.index(name)] += np.log(estimated_factor)
    repaired = _summary(client, repaired_X)

    healthy_flags = healthy["scores"] >= client.get("/model").json()["flag_threshold"]
    corrupted_flags = (
        corrupted["scores"] >= client.get("/model").json()["flag_threshold"]
    )
    return {
        "quarter": str(batch["period"].iloc[0]),
        "positions": int(len(X)),
        "artifact_version": client.get("/health").json()["version"],
        "healthy": {k: v for k, v in healthy.items() if k != "scores"},
        "corrupted": {k: v for k, v in corrupted.items() if k != "scores"},
        "repaired": {k: v for k, v in repaired.items() if k != "scores"},
        "diagnosis": {
            "constant_shift_per_feature": constant_shift,
            "estimated_unit_factor": round(estimated_factor, 3),
        },
        "impact_if_served": {
            "wrongly_added_to_watch_list": int(
                (corrupted_flags & ~healthy_flags).sum()
            ),
            "wrongly_dropped_from_watch_list": int(
                (healthy_flags & ~corrupted_flags).sum()
            ),
            "mean_abs_score_change": float(
                np.mean(np.abs(corrupted["scores"] - healthy["scores"]))
            ),
        },
        "repaired_matches_healthy": bool(
            np.allclose(repaired["scores"], healthy["scores"], atol=1e-6)
        ),
    }
