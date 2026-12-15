"""Versioned artifact for the promoted position-exit risk model.

Notebook 02 selected and promoted a student random forest. This module turns
that decision into a reproducible, servable artifact: it rebuilds the same
training, validation and test samples from the committed panel, refits the
same estimator with the same seed, re-checks the test result, and writes the
model together with everything needed to interpret, monitor and recover it.

Artifact layout (one directory per version)::

    model.joblib    ExitRiskModel: training standardization + fitted forest
    metadata.json   identity, data provenance, metrics, flag threshold,
                    drift reference profile, example rows
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import average_precision_score, roc_auc_score

from dsm_project.algorithms.student import RandomForestClassifier
from dsm_project.data.thirteenf import (
    EXIT_FEATURES,
    HoldingsPanel,
    exit_dataset,
    load_processed_panel,
    time_split,
)
from dsm_project.evaluation.bootstrap import cluster_bootstrap
from dsm_project.monitoring.drift import reference_profile

MODEL_NAME = "exit_risk_random_forest"
SCHEMA_VERSION = 1
SEED = 438

FOREST_PARAMS: dict[str, Any] = {
    "n_estimators": 150,
    "max_depth": 10,
    "min_samples_leaf": 20,
    "random_state": SEED,
}
"""Hyperparameters of the forest promoted in notebook 02 (frozen)."""


ACCEPTED_DRIFT: dict[str, str] = {
    "tenure": (
        "Left-censored at the first panel quarter, so it grows by one every "
        "quarter by construction; production values exceed the training "
        "maximum of 5. Trees send every value above the largest training "
        "split to the same branch, so the model treats them as 5+ quarters. "
        "Cap tenure in the feature definition at the next retrain."
    )
}
"""Drift that is understood and accepted for this artifact (see OPERATIONS)."""


@dataclass(frozen=True)
class SampleSizes:
    """Rows sampled (seed 438) from each time partition, as in notebook 02."""

    train: int = 30_000
    validation: int = 15_000
    test: int = 30_000


@dataclass
class ExitRiskModel:
    """Standardize raw exit features, then score them with a fitted forest.

    The forest was trained on standardized features, so the training means
    and scales travel with it: callers send features in raw units, in
    :data:`~dsm_project.data.thirteenf.EXIT_FEATURES` order.

    Attributes
    ----------
    feature_names
        Expected column order.
    mean_, scale_
        Training-sample mean and standard deviation of each feature
        (population form; zero scales replaced by one).
    forest
        Fitted :class:`~dsm_project.algorithms.student.RandomForestClassifier`.
    """

    feature_names: tuple[str, ...]
    mean_: NDArray[np.float64]
    scale_: NDArray[np.float64]
    forest: RandomForestClassifier

    def _standardize(self, X: ArrayLike) -> NDArray[np.float64]:
        matrix = np.asarray(X, dtype=float)
        if matrix.ndim != 2 or matrix.shape[1] != len(self.feature_names):
            raise ValueError(
                f"expected {len(self.feature_names)} features per row, "
                f"got shape {matrix.shape}"
            )
        if not np.isfinite(matrix).all():
            raise ValueError("features must be finite")
        return (matrix - self.mean_) / self.scale_

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Class probabilities ``[P(hold), P(exit)]`` for each row."""

        return self.forest.predict_proba(self._standardize(X))

    def score(self, X: ArrayLike) -> NDArray[np.float64]:
        """Probability that each position is fully exited next quarter."""

        return self.predict_proba(X)[:, 1]

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Alias for :meth:`score`; the product output is a probability."""

        return self.score(X)


def fit_exit_model(
    train: pd.DataFrame, forest_params: dict[str, Any] | None = None
) -> ExitRiskModel:
    """Fit standardization and the forest on a training frame.

    Parameters
    ----------
    train
        Rows of :func:`~dsm_project.data.thirteenf.exit_dataset`.
    forest_params
        Overrides for :data:`FOREST_PARAMS` (tests use small forests).
    """

    features = list(EXIT_FEATURES)
    X = train[features].to_numpy(dtype=float)
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale == 0] = 1.0
    params = {**FOREST_PARAMS, **(forest_params or {})}
    forest = RandomForestClassifier(**params).fit(
        (X - mean) / scale, train["exit"].to_numpy()
    )
    return ExitRiskModel(tuple(features), mean, scale, forest)


def exit_samples(
    panel: HoldingsPanel, sizes: SampleSizes | None = None
) -> dict[str, pd.DataFrame]:
    """Training, validation and test samples exactly as drawn in notebook 02."""

    sizes = sizes or SampleSizes()
    train_all, valid_all, test_all = time_split(
        exit_dataset(panel), validation_periods=1, test_periods=1
    )
    return {
        "train": train_all.sample(sizes.train, random_state=SEED),
        "validation": valid_all.sample(sizes.validation, random_state=SEED),
        "test": test_all.sample(sizes.test, random_state=SEED),
    }


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _quarters(frame: pd.DataFrame) -> list[str]:
    return [str(period) for period in sorted(frame["period"].unique())]


@dataclass
class BuildReport:
    """What :func:`build_exit_artifact` wrote and measured."""

    directory: Path
    metadata: dict[str, Any] = field(default_factory=dict)


def build_exit_artifact(
    panel_directory: str | Path,
    output_directory: str | Path,
    version: str,
    *,
    sizes: SampleSizes | None = None,
    forest_params: dict[str, Any] | None = None,
    bootstrap_resamples: int = 200,
) -> BuildReport:
    """Refit the promoted model and write a versioned artifact directory.

    The flag threshold (top 10% of positions) is frozen from the validation
    quarter, never from the test quarter. The test quarter is re-scored only
    to confirm that the artifact reproduces the promotion evidence.

    Parameters
    ----------
    panel_directory
        Processed panel (``data/processed/13f``).
    output_directory
        Directory to create, conventionally ``artifacts/exit-risk/<version>``.
    version
        Artifact version, matching the release tag (for example ``"1.0.0"``).
    sizes, forest_params, bootstrap_resamples
        Defaults reproduce notebook 02; tests pass smaller values.
    """

    panel_path = Path(panel_directory)
    panel = load_processed_panel(panel_path)
    samples = exit_samples(panel, sizes)
    model = fit_exit_model(samples["train"], forest_params)
    features = list(EXIT_FEATURES)

    validation_scores = model.score(samples["validation"][features])
    flag_threshold = float(np.quantile(validation_scores, 0.9))
    test = samples["test"]
    y_test = test["exit"].to_numpy()
    test_scores = model.score(test[features])
    interval = cluster_bootstrap(
        average_precision_score,
        y_test,
        test_scores,
        test["cik"].to_numpy(),
        n_resamples=bootstrap_resamples,
    )
    flagged = test_scores >= flag_threshold

    manifest_path = panel_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    params = {**FOREST_PARAMS, **(forest_params or {})}
    metadata: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_name": MODEL_NAME,
        "version": version,
        "task_name": "position_exit_classification",
        "output": "probability",
        "output_meaning": (
            "probability that the filer reports no shares of this security "
            "at the next quarter end"
        ),
        "created_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "estimator": "dsm_project.algorithms.student.RandomForestClassifier",
        "hyperparameters": params,
        "preprocessing": "standardize with training-sample mean and std",
        "feature_names": features,
        "flag_threshold": flag_threshold,
        "flag_rule": "score >= 90th percentile of validation-quarter scores",
        "training": {
            "quarters": _quarters(samples["train"]),
            "rows": int(len(samples["train"])),
            "exit_rate": float(samples["train"]["exit"].mean()),
            "sample_seed": SEED,
        },
        "evaluation": {
            "validation_quarter": _quarters(samples["validation"]),
            "validation_average_precision": float(
                average_precision_score(
                    samples["validation"]["exit"], validation_scores
                )
            ),
            "test_quarter": _quarters(test),
            "test_rows": int(len(test)),
            "test_average_precision": interval.estimate,
            "test_average_precision_90ci": [interval.lower, interval.upper],
            "test_roc_auc": float(roc_auc_score(y_test, test_scores)),
            "test_base_rate": float(y_test.mean()),
            "test_turnover_rule_average_precision": float(
                average_precision_score(y_test, test["fund_turnover_prev"])
            ),
            "test_flag_precision": float(y_test[flagged].mean()),
            "test_flag_recall": float(flagged[y_test == 1].mean()),
        },
        "data": {
            "panel": str(panel_path),
            "quarters": [str(period) for period in panel.periods],
            "manifest_sha256": _file_digest(manifest_path),
            "source_archives": [
                {"name": Path(item["url"]).name, "sha256": item["sha256"]}
                for item in manifest["sources"]
            ],
        },
        "source_commit": _git_commit(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "reference_profile": [
            asdict(item)
            for item in reference_profile(
                samples["train"][features].to_numpy(dtype=float),
                features,
                groups=samples["train"]["period"].astype(str).to_numpy(),
            )
        ],
        "accepted_drift": ACCEPTED_DRIFT,
        "example_rows": test[features].head(3).round(6).to_numpy().tolist(),
    }

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output / "model.joblib")
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    return BuildReport(directory=output, metadata=metadata)
