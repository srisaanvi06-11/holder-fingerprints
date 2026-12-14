"""Nearest-neighbor classification and regression."""

from dsm_project.algorithms.student.neighbors.knn import (
    KNNClassifier,
    KNNRegressor,
    pairwise_distances,
)

__all__ = ["KNNClassifier", "KNNRegressor", "pairwise_distances"]
