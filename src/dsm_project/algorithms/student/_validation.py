"""Input validation shared by the student estimators.

Every public estimator validates its arrays with these helpers so error
messages and conventions are identical across the package:

* features are a finite, nonempty, two-dimensional float array;
* targets have exactly one entry per row;
* calling ``predict``/``transform`` before ``fit`` raises :class:`NotFittedError`;
* randomness flows through a single :class:`numpy.random.Generator`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


class NotFittedError(RuntimeError):
    """Raised when an estimator is used before :meth:`fit` has been called."""


def check_features(
    features: ArrayLike, *, n_features: int | None = None, name: str = "X"
) -> NDArray[np.float64]:
    """Return ``features`` as a finite 2-D float array or raise ``ValueError``."""

    array = np.asarray(features, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional, got shape {array.shape}")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must be nonempty, got shape {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    if n_features is not None and array.shape[1] != n_features:
        raise ValueError(
            f"{name} has {array.shape[1]} features, but the estimator was fitted "
            f"with {n_features}"
        )
    return array


def check_targets(
    targets: ArrayLike, n_samples: int, *, numeric: bool = True
) -> NDArray[Any]:
    """Return a 1-D target vector with one entry per sample."""

    array = np.asarray(targets, dtype=float if numeric else None)
    if array.ndim != 1 or array.shape[0] != n_samples:
        raise ValueError(
            f"y must be one-dimensional with {n_samples} entries, got {array.shape}"
        )
    if numeric and not np.isfinite(array).all():
        raise ValueError("y must contain only finite values")
    return array


def check_is_fitted(estimator: object, attribute: str) -> None:
    """Raise :class:`NotFittedError` unless ``estimator`` has ``attribute``."""

    if not hasattr(estimator, attribute):
        name = type(estimator).__name__
        raise NotFittedError(f"{name} is not fitted; call fit before using it")


def check_random_state(seed: int | np.random.Generator | None) -> np.random.Generator:
    """Return a NumPy Generator from an integer seed, Generator, or ``None``."""

    if isinstance(seed, np.random.Generator):
        return seed
    if seed is None or isinstance(seed, (int, np.integer)):
        return np.random.default_rng(seed)
    raise ValueError("random_state must be None, an int, or a numpy Generator")


def check_positive(value: float, name: str, *, integer: bool = False) -> None:
    """Raise ``ValueError`` unless ``value`` is strictly positive."""

    if integer and (
        not isinstance(value, (int, np.integer)) or isinstance(value, bool)
    ):
        raise ValueError(f"{name} must be a positive integer")
    if not value > 0:
        raise ValueError(f"{name} must be positive")


def check_nonnegative(value: float, name: str) -> None:
    """Raise ``ValueError`` if ``value`` is negative or not a number."""

    if not value >= 0:
        raise ValueError(f"{name} must be nonnegative")


def encode_labels(targets: ArrayLike, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Map arbitrary class labels to ``0..K-1``.

    Returns
    -------
    classes, encoded
        Sorted unique labels and the integer code of every sample.
    """

    array = check_targets(targets, n_samples, numeric=False)
    classes, encoded = np.unique(array, return_inverse=True)
    if classes.shape[0] < 2:
        raise ValueError("classification requires at least two classes")
    return classes, encoded.astype(np.int64)
