"""Deterministic classification metrics and cluster-bootstrap uncertainty."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)


def expected_calibration_error(
    y_true: Sequence[int], probabilities: Sequence[float], *, bins: int = 10
) -> float:
    if bins < 2:
        raise ValueError("bins must be at least 2")
    y = np.asarray(y_true, dtype=np.int64)
    probability = np.asarray(probabilities, dtype=np.float64)
    if y.size == 0 or y.shape != probability.shape:
        raise ValueError("labels and probabilities must be non-empty and have the same shape")
    edges = np.linspace(0.0, 1.0, bins + 1)
    bin_ids = np.minimum(np.digitize(probability, edges[1:-1], right=False), bins - 1)
    error = 0.0
    for bin_id in range(bins):
        mask = bin_ids == bin_id
        if np.any(mask):
            observed = float(np.mean(y[mask]))
            predicted = float(np.mean(probability[mask]))
            error += float(np.mean(mask)) * abs(observed - predicted)
    return error


def classification_metrics(
    y_true: Sequence[int], probabilities: Sequence[float]
) -> dict[str, float | int | None]:
    y = np.asarray(y_true, dtype=np.int64)
    probability = np.asarray(probabilities, dtype=np.float64)
    if y.size == 0 or y.shape != probability.shape:
        raise ValueError("labels and probabilities must be non-empty and have the same shape")
    if np.any((probability < 0.0) | (probability > 1.0)):
        raise ValueError("probabilities must lie in [0, 1]")
    predictions = (probability >= 0.5).astype(np.int64)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "brier_score": float(brier_score_loss(y, probability)),
        "event_count": int(y.size),
        "expected_calibration_error": expected_calibration_error(y, probability),
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
        "matthews_correlation": float(matthews_corrcoef(y, predictions)),
        "positive_rate": float(np.mean(y)),
        "roc_auc": float(roc_auc_score(y, probability)) if len(np.unique(y)) == 2 else None,
    }


def cluster_bootstrap_interval(
    y_true: Sequence[int],
    probabilities: Sequence[float],
    groups: Sequence[str],
    metric: Callable[[np.ndarray, np.ndarray], float],
    *,
    resamples: int = 500,
    seed: int = 0,
) -> dict[str, float | int | None]:
    if resamples < 1:
        raise ValueError("resamples must be positive")
    y = np.asarray(y_true, dtype=np.int64)
    probability = np.asarray(probabilities, dtype=np.float64)
    group_array = np.asarray(groups, dtype=object)
    if y.size == 0 or y.shape != probability.shape or y.shape != group_array.shape:
        raise ValueError("labels, probabilities, and groups must be non-empty and aligned")
    cluster_indices: dict[str, list[int]] = defaultdict(list)
    for index, group in enumerate(group_array):
        cluster_indices[str(group)].append(index)
    clusters = sorted(cluster_indices)
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(resamples):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        indices = np.asarray(
            [index for cluster in sampled for index in cluster_indices[str(cluster)]],
            dtype=np.int64,
        )
        estimate = float(metric(y[indices], probability[indices]))
        if np.isfinite(estimate):
            estimates.append(estimate)
    if not estimates:
        return {"cluster_count": len(clusters), "lower": None, "upper": None, "valid_resamples": 0}
    return {
        "cluster_count": len(clusters),
        "lower": float(np.quantile(estimates, 0.025)),
        "upper": float(np.quantile(estimates, 0.975)),
        "valid_resamples": len(estimates),
    }


def metrics_with_uncertainty(
    y_true: Sequence[int],
    probabilities: Sequence[float],
    groups: Sequence[str],
    *,
    bootstrap_resamples: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    metrics = classification_metrics(y_true, probabilities)
    brier_interval = cluster_bootstrap_interval(
        y_true,
        probabilities,
        groups,
        lambda y, probability: float(brier_score_loss(y, probability)),
        resamples=bootstrap_resamples,
        seed=seed,
    )
    log_loss_interval = cluster_bootstrap_interval(
        y_true,
        probabilities,
        groups,
        lambda y, probability: float(log_loss(y, probability, labels=[0, 1])),
        resamples=bootstrap_resamples,
        seed=seed + 1,
    )
    return {
        "metrics": metrics,
        "uncertainty_95": {
            "brier_score": brier_interval,
            "log_loss": log_loss_interval,
        },
    }
