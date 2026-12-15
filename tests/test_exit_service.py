"""Exit-risk artifact, API, drift monitoring, rollback and incident tests.

A small forest is trained on reduced samples so the whole operational path
(build -> load -> serve -> monitor -> roll back) runs in CI in seconds. The
full-size artifact is built by ``scripts/build_exit_artifact.py`` and in the
release workflow.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsm_project.artifacts import load_bundle
from dsm_project.artifacts.exit_risk import (
    ACCEPTED_DRIFT,
    ExitRiskModel,
    SampleSizes,
    build_exit_artifact,
)
from dsm_project.data.thirteenf import (
    EXIT_FEATURES,
    exit_dataset,
    exit_feature_frame,
    exit_scoring_frame,
    load_processed_panel,
)
from dsm_project.monitoring.drift import (
    PSI_ALERT,
    PSI_WARN,
    drift_report,
    population_stability_index,
    reference_profile,
)
from dsm_project.monitoring.incident import VALUE_FEATURES, corrupt_value_units
from dsm_project.monitoring.logging import JSONFormatter
from dsm_project.monitoring.quarterly import quarterly_monitoring
from dsm_project.service import create_app

PANEL = Path(__file__).parents[1] / "data/processed/13f"
FEATURES = list(EXIT_FEATURES)


@pytest.fixture(scope="module")
def artifact(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("artifacts") / "v0.0.1-test"
    build_exit_artifact(
        PANEL,
        directory,
        "0.0.1-test",
        sizes=SampleSizes(train=3_000, validation=1_500, test=3_000),
        forest_params={"n_estimators": 5, "max_depth": 5},
        bootstrap_resamples=20,
    )
    return directory


@pytest.fixture(scope="module")
def production_batch() -> np.ndarray:
    panel = load_processed_panel(PANEL)
    batch = exit_scoring_frame(panel).sample(4_000, random_state=0)
    return batch[FEATURES].to_numpy(dtype=float)


# --- artifact identity and round trip -------------------------------------


def test_artifact_records_identity_provenance_and_thresholds(artifact: Path) -> None:
    metadata = json.loads((artifact / "metadata.json").read_text())
    manifest = PANEL / "manifest.json"

    assert metadata["version"] == "0.0.1-test"
    assert metadata["feature_names"] == FEATURES
    assert (
        metadata["data"]["manifest_sha256"]
        == hashlib.sha256(manifest.read_bytes()).hexdigest()
    )
    assert len(metadata["data"]["source_archives"]) == 8
    assert metadata["training"]["quarters"] == ["2025Q1", "2025Q2", "2025Q3", "2025Q4"]
    assert metadata["evaluation"]["test_quarter"] == ["2026Q2"]
    low, high = metadata["evaluation"]["test_average_precision_90ci"]
    assert low <= metadata["evaluation"]["test_average_precision"] <= high
    assert 0 < metadata["flag_threshold"] < 1
    assert [item["name"] for item in metadata["reference_profile"]] == FEATURES
    assert metadata["accepted_drift"] == ACCEPTED_DRIFT


def test_artifact_round_trip_preserves_scores(artifact: Path) -> None:
    bundle = load_bundle(artifact)
    rows = np.asarray(bundle.metadata["example_rows"])

    assert isinstance(bundle.estimator, ExitRiskModel)
    scores = bundle.estimator.score(rows)
    assert scores.shape == (3,)
    assert np.all((scores >= 0) & (scores <= 1))
    np.testing.assert_allclose(
        bundle.estimator.predict_proba(rows).sum(axis=1), 1.0, atol=1e-12
    )


def test_model_rejects_wrong_width_and_non_finite(artifact: Path) -> None:
    model = load_bundle(artifact).estimator
    with pytest.raises(ValueError, match="features per row"):
        model.score(np.zeros((2, 3)))
    bad = np.zeros((1, len(FEATURES)))
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        model.score(bad)


# --- API ------------------------------------------------------------------


def test_api_reports_identity_and_scores_positions(artifact: Path) -> None:
    client = TestClient(create_app(artifact))
    metadata = client.get("/model").json()

    assert client.get("/health").json() == {
        "status": "ok",
        "model": "exit_risk_random_forest",
        "version": "0.0.1-test",
    }
    response = client.post("/predict", json={"rows": metadata["example_rows"]})
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == "0.0.1-test"
    assert all(0 <= p <= 1 for p in body["predictions"])
    assert body["flagged"] == [
        p >= metadata["flag_threshold"] for p in body["predictions"]
    ]
    assert "Exit-risk watch list" in client.get("/").text


def test_api_validates_feature_count_and_payload(artifact: Path) -> None:
    client = TestClient(create_app(artifact))
    assert client.post("/predict", json={"rows": [[1.0, 2.0]]}).status_code == 422
    assert client.post("/predict", json={"rows": []}).status_code == 422
    assert (
        client.post("/predict", json={"rows": [[0.0] * 12], "x": 1}).status_code == 422
    )


def test_rollback_serves_the_previous_version(artifact: Path, tmp_path: Path) -> None:
    """Rollback = restart the service on the previous version's directory."""

    candidate = tmp_path / "v0.0.2-test"
    shutil.copytree(artifact, candidate)
    metadata = json.loads((candidate / "metadata.json").read_text())
    metadata["version"] = "0.0.2-test"
    (candidate / "metadata.json").write_text(json.dumps(metadata))

    rows = {"rows": metadata["example_rows"]}
    current = TestClient(create_app(candidate))
    previous = TestClient(create_app(artifact))
    assert current.get("/health").json()["version"] == "0.0.2-test"
    assert previous.get("/health").json()["version"] == "0.0.1-test"
    assert (
        current.post("/predict", json=rows).json()["predictions"]
        == previous.post("/predict", json=rows).json()["predictions"]
    )


# --- drift monitoring -----------------------------------------------------


def test_psi_is_zero_for_identical_shares_and_positive_otherwise() -> None:
    shares = np.full(10, 0.1)
    assert population_stability_index(shares, shares) == pytest.approx(0.0)
    shifted = np.r_[np.full(5, 0.15), np.full(5, 0.05)]
    assert population_stability_index(shares, shifted) > 0


def test_reference_profile_calibrates_thresholds_to_period_variation() -> None:
    rng = np.random.default_rng(0)
    stable = rng.normal(size=4_000)
    moving = rng.normal(size=4_000) + np.repeat([0.0, 1.0, 2.0, 3.0], 1_000)
    groups = np.repeat(["q1", "q2", "q3", "q4"], 1_000)
    profile = reference_profile(
        np.c_[stable, moving], ["stable", "moving"], groups=groups
    )

    assert profile[0].psi_warn == PSI_WARN and profile[0].psi_alert == PSI_ALERT
    assert profile[1].psi_alert > PSI_ALERT
    # A new period like the training periods does not alert on "moving".
    report = drift_report(
        profile, np.c_[rng.normal(size=500), rng.normal(size=500) + 2]
    )
    assert report["status"] == "ok"


def test_drift_is_ok_on_production_and_alerts_on_unit_change(
    artifact: Path, production_batch: np.ndarray
) -> None:
    client = TestClient(create_app(artifact))
    healthy = client.post(
        "/monitoring/drift", json={"rows": production_batch.tolist()}
    ).json()
    assert healthy["status"] in {"ok", "warn"}
    assert healthy["alerts"] == []
    tenure = next(f for f in healthy["features"] if f["name"] == "tenure")
    assert tenure["status"] == "accepted"

    broken = corrupt_value_units(production_batch)
    report = client.post("/monitoring/drift", json={"rows": broken.tolist()}).json()
    assert report["status"] == "alert"
    assert set(report["alerts"]) == set(VALUE_FEATURES)


def test_drift_report_rejects_empty_or_misshapen_batches(artifact: Path) -> None:
    profile = load_bundle(artifact).metadata["reference_profile"]
    with pytest.raises(ValueError, match="empty"):
        drift_report(profile, np.zeros((0, len(FEATURES))))
    with pytest.raises(ValueError, match="2-D"):
        drift_report(profile, np.zeros((3, 2)))


def test_unit_corruption_shifts_only_dollar_features(
    production_batch: np.ndarray,
) -> None:
    broken = corrupt_value_units(production_batch)
    shift = broken - production_batch
    for column, name in enumerate(FEATURES):
        expected = -np.log(1_000.0) if name in VALUE_FEATURES else 0.0
        np.testing.assert_allclose(shift[:, column], expected)


def test_quarterly_monitoring_separates_roles_and_delayed_outcomes(
    artifact: Path,
) -> None:
    table = quarterly_monitoring(artifact, PANEL).set_index("quarter")

    assert list(table["role"]) == [
        "training",
        "training",
        "training",
        "training",
        "validation",
        "test",
        "production",
    ]
    assert np.isnan(table.loc["2026Q3", "model_ap"])
    assert table.loc["2026Q2", "model_ap"] > table.loc["2026Q2", "exit_rate"]


# --- production scoring frame and logs ------------------------------------


def test_scoring_frame_covers_latest_quarter_without_labels() -> None:
    panel = load_processed_panel(PANEL)
    frame = exit_feature_frame(panel)
    assert str(frame["period"].min()) == "2025Q1"
    latest = exit_scoring_frame(panel, features=frame)
    assert str(latest["period"].iloc[0]) == "2026Q3"
    assert "exit" not in latest
    assert latest[FEATURES].notna().all().all()

    labeled = exit_dataset(panel)
    q2 = labeled[labeled["period"] == labeled["period"].max()]
    scored = exit_scoring_frame(panel, "2026Q2", frame)
    merged = q2.merge(scored, on=["cik", "cusip", "period"], suffixes=("", "_s"))
    assert len(merged) == len(q2)
    np.testing.assert_allclose(merged["log_value"], merged["log_value_s"])
    with pytest.raises(ValueError, match="previous quarter"):
        exit_scoring_frame(panel, "2024Q4")


def test_json_logs_carry_operational_fields_but_no_payload() -> None:
    record = logging.LogRecord("svc", logging.INFO, __file__, 1, "done", None, None)
    record.request_id = "abc"
    record.artifact_version = "1.0.0"
    record.flagged_count = 3
    record.rows = [[1.0]]  # payloads are not in LOGGED_FIELDS
    document = json.loads(JSONFormatter().format(record))
    assert document["request_id"] == "abc"
    assert document["artifact_version"] == "1.0.0"
    assert document["flagged_count"] == 3
    assert "rows" not in document
