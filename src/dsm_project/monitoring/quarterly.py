"""Quarterly monitoring of the served exit-risk artifact.

Every quarter, after the 45-day 13F deadline, the product scores all positions
of the newest quarter. Two kinds of evidence are produced:

* **input drift** for every quarter, available immediately, comparing the
  quarter's features with the artifact's training reference; and
* **delayed outcome quality** once the following quarter's filings reveal
  which positions were actually exited: average precision of the model
  against the turnover-rule baseline, and precision and recall of the flag.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from dsm_project.artifacts import load_bundle
from dsm_project.data.thirteenf import (
    EXIT_FEATURES,
    exit_dataset,
    exit_feature_frame,
    exit_scoring_frame,
    load_processed_panel,
)
from dsm_project.monitoring.drift import drift_report


def _role(period: str, metadata: dict[str, Any]) -> str:
    if period in metadata["training"]["quarters"]:
        return "training"
    if period in metadata["evaluation"]["validation_quarter"]:
        return "validation"
    if period in metadata["evaluation"]["test_quarter"]:
        return "test"
    return "production"


def quarterly_monitoring(
    artifact_directory: str | Path, panel_directory: str | Path
) -> pd.DataFrame:
    """Score every scorable quarter and summarize drift and delayed quality.

    Parameters
    ----------
    artifact_directory
        Versioned exit-risk artifact.
    panel_directory
        Processed panel containing the quarters to monitor.

    Returns
    -------
    pandas.DataFrame
        One row per quarter with its role (training, validation, test or
        production), rows scored, mean score, share flagged, drift status,
        alerting features, the feature closest to (or furthest past) its
        alert threshold, and, when outcomes are known, exit rate, model and
        turnover-rule average precision, and flag precision and recall.
    """

    bundle = load_bundle(artifact_directory)
    metadata = bundle.metadata
    threshold = float(metadata["flag_threshold"])
    panel = load_processed_panel(panel_directory)
    labeled = exit_dataset(panel)
    all_features = exit_feature_frame(panel)
    features = list(EXIT_FEATURES)
    rows = []
    for period in panel.periods[1:]:
        batch = exit_scoring_frame(panel, period, all_features)
        X = batch[features].to_numpy(dtype=float)
        scores = bundle.estimator.score(X)
        report = drift_report(
            metadata["reference_profile"], X, accepted=metadata.get("accepted_drift")
        )
        live = [item for item in report["features"] if item["status"] != "accepted"]
        worst = max(live, key=lambda item: item["psi"] / item["psi_alert"])
        row: dict[str, Any] = {
            "quarter": str(period),
            "role": _role(str(period), metadata),
            "positions_scored": len(batch),
            "mean_score": float(scores.mean()),
            "share_flagged": float((scores >= threshold).mean()),
            "drift_status": report["status"],
            "drift_alerts": ", ".join(report["alerts"]) or "none",
            "max_psi_feature": worst["name"],
            "max_psi": worst["psi"],
            "max_psi_alert_level": worst["psi_alert"],
        }
        outcomes = labeled[labeled["period"] == period]
        if len(outcomes):
            scored = batch.assign(score=scores).merge(
                outcomes[["cik", "cusip", "exit"]], on=["cik", "cusip"]
            )
            y = scored["exit"].to_numpy()
            flagged = scored["score"].to_numpy() >= threshold
            row.update(
                {
                    "exit_rate": float(y.mean()),
                    "model_ap": float(average_precision_score(y, scored["score"])),
                    "turnover_rule_ap": float(
                        average_precision_score(y, scored["fund_turnover_prev"])
                    ),
                    "flag_precision": float(y[flagged].mean()),
                    "flag_recall": float(flagged[y == 1].mean()),
                }
            )
        rows.append(row)
    frame = pd.DataFrame(rows)
    numeric = frame.select_dtypes(include=[np.number]).columns
    frame[numeric] = frame[numeric].round(4)
    return frame
