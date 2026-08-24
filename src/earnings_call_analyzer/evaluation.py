"""Deterministic classification metrics and cluster-bootstrap uncertainty."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)


def _validated_binary_probabilities(
    y_true: Sequence[int], probabilities: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    raw_y = np.asarray(y_true)
    probability = np.asarray(probabilities, dtype=np.float64)
    if raw_y.ndim != 1 or raw_y.size == 0 or raw_y.shape != probability.shape:
        raise ValueError("labels and probabilities must be non-empty aligned vectors")
    if not np.all(np.isin(raw_y, (0, 1))):
        raise ValueError("labels must be binary")
    if not np.all(np.isfinite(probability)) or np.any(
        (probability < 0.0) | (probability > 1.0)
    ):
        raise ValueError("probabilities must be finite and lie in [0, 1]")
    return raw_y.astype(np.int64), probability


def expected_calibration_error(
    y_true: Sequence[int], probabilities: Sequence[float], *, bins: int = 10
) -> float:
    if bins < 2:
        raise ValueError("bins must be at least 2")
    y, probability = _validated_binary_probabilities(y_true, probabilities)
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


def calibration_diagnostics(
    y_true: Sequence[int], probabilities: Sequence[float], *, bins: int = 10
) -> dict[str, Any]:
    """Return a fixed-width reliability table without fitting to evaluation outcomes."""

    if bins < 2:
        raise ValueError("bins must be at least 2")
    y, probability = _validated_binary_probabilities(y_true, probabilities)
    edges = np.linspace(0.0, 1.0, bins + 1)
    bin_ids = np.minimum(np.digitize(probability, edges[1:-1], right=False), bins - 1)
    reliability: list[dict[str, float | int | None]] = []
    weighted_error = 0.0
    maximum_error = 0.0
    for bin_id in range(bins):
        mask = bin_ids == bin_id
        event_count = int(np.sum(mask))
        if event_count == 0:
            predicted_mean = None
            observed_rate = None
            absolute_gap = None
        else:
            predicted_mean = float(np.mean(probability[mask]))
            observed_rate = float(np.mean(y[mask]))
            absolute_gap = abs(predicted_mean - observed_rate)
            weighted_error += event_count / y.size * absolute_gap
            maximum_error = max(maximum_error, absolute_gap)
        reliability.append(
            {
                "absolute_gap": absolute_gap,
                "event_count": event_count,
                "lower_bound": float(edges[bin_id]),
                "observed_positive_rate": observed_rate,
                "predicted_probability_mean": predicted_mean,
                "upper_bound": float(edges[bin_id + 1]),
            }
        )
    observed_positive_rate = float(np.mean(y))
    mean_probability = float(np.mean(probability))
    return {
        "binning_policy": "fixed_equal_width_left_closed_final_bin_includes_one",
        "expected_calibration_error": weighted_error,
        "interpretation_policy": "descriptive_not_for_recalibration_on_same_evaluation_set",
        "maximum_calibration_error": maximum_error,
        "mean_probability": mean_probability,
        "mean_probability_minus_observed_rate": mean_probability - observed_positive_rate,
        "observed_positive_rate": observed_positive_rate,
        "reliability_bins": reliability,
        "requested_bins": bins,
    }


def classification_metrics(
    y_true: Sequence[int], probabilities: Sequence[float]
) -> dict[str, float | int | None]:
    y, probability = _validated_binary_probabilities(y_true, probabilities)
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


def paired_cluster_bootstrap_difference(
    y_true: Sequence[int],
    reference_probabilities: Sequence[float],
    candidate_probabilities: Sequence[float],
    groups: Sequence[str],
    metric: Callable[[np.ndarray, np.ndarray], float],
    *,
    resamples: int = 500,
    seed: int = 0,
) -> dict[str, float | int | None]:
    """Estimate candidate-minus-reference loss using paired company resamples."""

    if resamples < 1:
        raise ValueError("resamples must be positive")
    y = np.asarray(y_true, dtype=np.int64)
    reference = np.asarray(reference_probabilities, dtype=np.float64)
    candidate = np.asarray(candidate_probabilities, dtype=np.float64)
    group_array = np.asarray(groups, dtype=object)
    if (
        y.size == 0
        or y.shape != reference.shape
        or y.shape != candidate.shape
        or y.shape != group_array.shape
    ):
        raise ValueError("paired labels, probabilities, and groups must be non-empty and aligned")
    if np.any((reference < 0.0) | (reference > 1.0)) or np.any(
        (candidate < 0.0) | (candidate > 1.0)
    ):
        raise ValueError("paired probabilities must lie in [0, 1]")

    cluster_indices: dict[str, list[int]] = defaultdict(list)
    for index, group in enumerate(group_array):
        cluster_indices[str(group)].append(index)
    clusters = sorted(cluster_indices)
    rng = np.random.default_rng(seed)
    differences: list[float] = []
    for _ in range(resamples):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        indices = np.asarray(
            [index for cluster in sampled for index in cluster_indices[str(cluster)]],
            dtype=np.int64,
        )
        difference = float(
            metric(y[indices], candidate[indices]) - metric(y[indices], reference[indices])
        )
        if np.isfinite(difference):
            differences.append(difference)
    estimate = float(metric(y, candidate) - metric(y, reference))
    if not differences:
        return {
            "cluster_count": len(clusters),
            "estimate": estimate,
            "lower": None,
            "upper": None,
            "valid_resamples": 0,
        }
    return {
        "cluster_count": len(clusters),
        "estimate": estimate,
        "lower": float(np.quantile(differences, 0.025)),
        "upper": float(np.quantile(differences, 0.975)),
        "valid_resamples": len(differences),
    }


def paired_loss_comparison(
    y_true: Sequence[int],
    reference_probabilities: Sequence[float],
    candidate_probabilities: Sequence[float],
    groups: Sequence[str],
    *,
    bootstrap_resamples: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare two aligned models; negative differences favor the candidate."""

    return {
        "brier_score": paired_cluster_bootstrap_difference(
            y_true,
            reference_probabilities,
            candidate_probabilities,
            groups,
            lambda y, probability: float(brier_score_loss(y, probability)),
            resamples=bootstrap_resamples,
            seed=seed,
        ),
        "difference_definition": "candidate_minus_reference_negative_favors_candidate",
        "log_loss": paired_cluster_bootstrap_difference(
            y_true,
            reference_probabilities,
            candidate_probabilities,
            groups,
            lambda y, probability: float(log_loss(y, probability, labels=[0, 1])),
            resamples=bootstrap_resamples,
            seed=seed + 1,
        ),
    }


def utc_calendar_quarter(timestamp: datetime) -> str:
    """Return a stable UTC calendar-quarter cluster key."""

    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("calendar-cluster timestamps must be timezone-aware")
    utc_timestamp = timestamp.astimezone(UTC)
    quarter = (utc_timestamp.month - 1) // 3 + 1
    return f"{utc_timestamp.year}-Q{quarter}"


def calendar_cluster_uncertainty(
    y_true: Sequence[int],
    probabilities: Sequence[float],
    calendar_groups: Sequence[str],
    *,
    bootstrap_resamples: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate loss-interval sensitivity to clustering by calendar quarter."""

    y, probability = _validated_binary_probabilities(y_true, probabilities)
    groups = np.asarray(calendar_groups, dtype=object)
    if groups.shape != y.shape or any(not str(group) for group in groups):
        raise ValueError("calendar groups must be non-empty and aligned")
    cluster_count = len({str(group) for group in groups})
    base: dict[str, Any] = {
        "assessment_status": "reported",
        "cluster_count": cluster_count,
        "cluster_definition": "UTC_calendar_quarter_of_label_start",
        "interpretation_policy": "secondary_sensitivity_not_primary_interval",
    }
    if cluster_count < 2:
        return {
            **base,
            "assessment_status": "not_assessable_fewer_than_two_calendar_clusters",
            "uncertainty_95": None,
        }
    group_values = [str(group) for group in groups]
    return {
        **base,
        "uncertainty_95": {
            "brier_score": cluster_bootstrap_interval(
                y,
                probability,
                group_values,
                lambda labels, values: float(brier_score_loss(labels, values)),
                resamples=bootstrap_resamples,
                seed=seed,
            ),
            "log_loss": cluster_bootstrap_interval(
                y,
                probability,
                group_values,
                lambda labels, values: float(log_loss(labels, values, labels=[0, 1])),
                resamples=bootstrap_resamples,
                seed=seed + 1,
            ),
        },
    }


def paired_calendar_cluster_loss_comparison(
    y_true: Sequence[int],
    reference_probabilities: Sequence[float],
    candidate_probabilities: Sequence[float],
    calendar_groups: Sequence[str],
    *,
    bootstrap_resamples: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """Recompute paired loss differences under calendar-quarter resampling."""

    y, _ = _validated_binary_probabilities(y_true, reference_probabilities)
    _, _ = _validated_binary_probabilities(y_true, candidate_probabilities)
    groups = np.asarray(calendar_groups, dtype=object)
    if groups.shape != y.shape or any(not str(group) for group in groups):
        raise ValueError("calendar groups must be non-empty and aligned")
    cluster_count = len({str(group) for group in groups})
    base = {
        "assessment_status": "reported",
        "cluster_count": cluster_count,
        "cluster_definition": "UTC_calendar_quarter_of_label_start",
        "interpretation_policy": "secondary_sensitivity_not_primary_comparison",
    }
    if cluster_count < 2:
        return {
            **base,
            "assessment_status": "not_assessable_fewer_than_two_calendar_clusters",
            "loss_differences": None,
        }
    return {
        **base,
        "loss_differences": paired_loss_comparison(
            y_true,
            reference_probabilities,
            candidate_probabilities,
            [str(group) for group in groups],
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        ),
    }


def company_generalization_report(
    y_true: Sequence[int],
    probabilities_by_model: Mapping[str, Sequence[float]],
    test_company_ids: Sequence[str],
    training_company_ids: Sequence[str],
    *,
    bootstrap_resamples: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """Report model behavior separately for seen and unseen test companies."""

    y = np.asarray(y_true, dtype=np.int64)
    companies = np.asarray(test_company_ids, dtype=object)
    if y.size == 0 or y.shape != companies.shape:
        raise ValueError("generalization labels and test companies must be non-empty and aligned")
    if not probabilities_by_model:
        raise ValueError("generalization report requires at least one model")
    training_companies = {str(item) for item in training_company_ids}
    if not training_companies:
        raise ValueError("generalization report requires training companies")
    if any(not str(item) for item in companies):
        raise ValueError("test company IDs must be non-empty")
    seen_mask = np.asarray([str(item) in training_companies for item in companies])
    slices = {
        "seen_company": seen_mask,
        "unseen_company": ~seen_mask,
    }

    model_reports: dict[str, Any] = {}
    for model_offset, (model_name, values) in enumerate(
        sorted(probabilities_by_model.items())
    ):
        probability = np.asarray(values, dtype=np.float64)
        if probability.shape != y.shape:
            raise ValueError(f"model {model_name!r} probabilities do not align")
        slice_reports: dict[str, Any] = {}
        for slice_offset, (slice_name, mask) in enumerate(slices.items()):
            event_count = int(np.sum(mask))
            if event_count == 0:
                slice_reports[slice_name] = {
                    "event_count": 0,
                    "status": "unavailable_no_events",
                }
                continue
            slice_reports[slice_name] = {
                **metrics_with_uncertainty(
                    y[mask],
                    probability[mask],
                    [str(item) for item in companies[mask]],
                    bootstrap_resamples=bootstrap_resamples,
                    seed=seed + model_offset * 100 + slice_offset * 10,
                ),
                "status": "reported",
            }
        model_reports[model_name] = slice_reports

    test_companies = {str(item) for item in companies}
    unseen_companies = test_companies - training_companies
    return {
        "assessment_status": (
            "reported"
            if unseen_companies
            else "not_assessable_no_unseen_test_companies"
        ),
        "coverage": {
            "seen_test_company_count": len(test_companies & training_companies),
            "seen_test_event_count": int(np.sum(seen_mask)),
            "test_company_count": len(test_companies),
            "training_company_count": len(training_companies),
            "unseen_test_company_count": len(unseen_companies),
            "unseen_test_event_count": int(np.sum(~seen_mask)),
        },
        "models": model_reports,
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
        "calibration": calibration_diagnostics(y_true, probabilities),
        "metrics": metrics,
        "uncertainty_95": {
            "brier_score": brier_interval,
            "log_loss": log_loss_interval,
        },
    }
