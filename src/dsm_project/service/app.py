"""FastAPI boundary for an approved model artifact.

The service's behavior is fixed by one artifact directory. For the
position-exit model (``metadata["output"] == "probability"``) it returns exit
probabilities plus a watch-list flag, and it can check a batch for input
drift against the artifact's training reference. Template example bundles
(class labels, no drift profile) are still served unchanged.
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from dsm_project.artifacts import load_bundle
from dsm_project.monitoring.drift import drift_report

LOGGER = logging.getLogger("dsm_project.service")


class PredictionRequest(BaseModel):
    """Validated numerical rows in the artifact's documented feature order."""

    model_config = ConfigDict(extra="forbid")

    rows: list[list[float]] = Field(min_length=1, max_length=1_000)


class DriftRequest(BaseModel):
    """A batch of raw feature rows to compare with the training reference."""

    model_config = ConfigDict(extra="forbid")

    rows: list[list[float]] = Field(min_length=1, max_length=200_000)


class PredictionResponse(BaseModel):
    """Predictions tied to one traceable request and artifact version."""

    request_id: str
    model_name: str
    model_version: str
    predictions: list[Any]
    flagged: list[bool] | None = None
    flag_threshold: float | None = None


def _check_rows(rows: list[list[float]], width: int) -> None:
    if any(len(row) != width for row in rows):
        raise HTTPException(
            status_code=422, detail=f"Every row must contain {width} features"
        )
    if not all(math.isfinite(value) for row in rows for value in row):
        raise HTTPException(status_code=422, detail="Features must be finite")


def create_app(artifact_directory: str | Path) -> FastAPI:
    """Create a service whose behavior is fixed by one model bundle."""

    bundle = load_bundle(artifact_directory)
    metadata = bundle.metadata
    feature_names = tuple(metadata["feature_names"])
    model_name = str(metadata["model_name"])
    version = str(metadata.get("version", "unversioned"))
    returns_probability = metadata.get("output") == "probability"
    threshold = metadata.get("flag_threshold")
    profile = metadata.get("reference_profile")
    app = FastAPI(title="Holder Fingerprints exit-risk API", version=version)

    @app.get("/", response_class=HTMLResponse)
    def analytical_client() -> str:
        """Return the watch-list client shipped with the package."""

        page = Path(__file__).parent / "static" / "index.html"
        return page.read_text()

    @app.get("/health")
    def health() -> dict[str, str]:
        """Liveness plus the identity of the artifact being served."""

        return {"status": "ok", "model": model_name, "version": version}

    @app.get("/model")
    def model_metadata() -> dict[str, Any]:
        """Full artifact metadata: provenance, metrics, threshold, features."""

        return dict(metadata)

    @app.post("/predict", response_model=PredictionResponse)
    def predict(request: PredictionRequest) -> PredictionResponse:
        """Score positions; rows are raw features in ``feature_names`` order."""

        _check_rows(request.rows, len(feature_names))
        started = time.perf_counter()
        request_id = str(uuid4())
        frame = pd.DataFrame(request.rows, columns=feature_names)
        if returns_probability:
            scores = np.asarray(bundle.estimator.predict_proba(frame))[:, 1]
            predictions: list[Any] = [round(float(s), 6) for s in scores]
        else:
            scores = None
            predictions = bundle.estimator.predict(frame).tolist()
        flagged = None
        if scores is not None and threshold is not None:
            flagged = [bool(s >= threshold) for s in scores]
        LOGGER.info(
            "prediction completed",
            extra={
                "request_id": request_id,
                "endpoint": "/predict",
                "model_name": model_name,
                "artifact_version": version,
                "row_count": len(frame),
                "latency_ms": round(1e3 * (time.perf_counter() - started), 2),
                "mean_score": None if scores is None else float(scores.mean()),
                "flagged_count": None if flagged is None else sum(flagged),
            },
        )
        return PredictionResponse(
            request_id=request_id,
            model_name=model_name,
            model_version=version,
            predictions=predictions,
            flagged=flagged,
            flag_threshold=threshold,
        )

    @app.post("/monitoring/drift")
    def drift(request: DriftRequest) -> dict[str, Any]:
        """Compare a batch with the training reference (PSI per feature)."""

        if profile is None:
            raise HTTPException(
                status_code=404, detail="This artifact has no drift reference"
            )
        _check_rows(request.rows, len(feature_names))
        request_id = str(uuid4())
        report = drift_report(
            profile,
            np.asarray(request.rows, dtype=float),
            accepted=metadata.get("accepted_drift"),
        )
        level = logging.WARNING if report["status"] != "ok" else logging.INFO
        LOGGER.log(
            level,
            "drift check completed",
            extra={
                "request_id": request_id,
                "endpoint": "/monitoring/drift",
                "model_name": model_name,
                "artifact_version": version,
                "row_count": report["rows"],
                "drift_status": report["status"],
                "drift_alerts": report["alerts"],
            },
        )
        return {"request_id": request_id, "model_version": version, **report}

    return app
