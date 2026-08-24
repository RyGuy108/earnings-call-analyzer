"""Train-referenced temporal distribution-shift diagnostics."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from earnings_call_analyzer.dataset import ResearchExample


def population_stability_index(
    reference: Iterable[float],
    target: Iterable[float],
    *,
    requested_bins: int = 10,
    smoothing: float = 1e-6,
) -> dict[str, Any]:
    """Compute PSI using quantile boundaries learned exclusively from the reference."""

    if requested_bins < 2:
        raise ValueError("requested_bins must be at least two")
    if not math.isfinite(smoothing) or smoothing <= 0.0:
        raise ValueError("smoothing must be finite and positive")
    reference_values = np.asarray(tuple(reference), dtype=np.float64)
    target_values = np.asarray(tuple(target), dtype=np.float64)
    if reference_values.ndim != 1 or reference_values.size == 0:
        raise ValueError("PSI reference values must be a non-empty vector")
    if target_values.ndim != 1 or target_values.size == 0:
        raise ValueError("PSI target values must be a non-empty vector")
    if not np.all(np.isfinite(reference_values)) or not np.all(np.isfinite(target_values)):
        raise ValueError("PSI values must be finite")
    if np.min(reference_values) == np.max(reference_values):
        return {
            "effective_bins": 0,
            "psi": None,
            "requested_bins": requested_bins,
            "status": "unavailable_constant_training_distribution",
        }

    training_bin_count = min(requested_bins, int(reference_values.size))
    probabilities = np.linspace(0.0, 1.0, training_bin_count + 1)[1:-1]
    internal_edges = np.unique(np.quantile(reference_values, probabilities))
    edges = np.concatenate(([-np.inf], internal_edges, [np.inf]))
    reference_counts, _ = np.histogram(reference_values, bins=edges)
    target_counts, _ = np.histogram(target_values, bins=edges)
    effective_bins = len(reference_counts)
    reference_proportions = (reference_counts + smoothing) / (
        reference_counts.sum() + smoothing * effective_bins
    )
    target_proportions = (target_counts + smoothing) / (
        target_counts.sum() + smoothing * effective_bins
    )
    contributions = (target_proportions - reference_proportions) * np.log(
        target_proportions / reference_proportions
    )
    return {
        "effective_bins": effective_bins,
        "psi": float(np.sum(contributions)),
        "reference_proportions": reference_proportions.tolist(),
        "requested_bins": requested_bins,
        "status": "available",
        "target_proportions": target_proportions.tolist(),
        "training_quantile_boundaries": internal_edges.tolist(),
    }


def categorical_total_variation(
    reference: Iterable[object], target: Iterable[object]
) -> dict[str, Any]:
    """Compare categorical mass without treating category labels as ordered values."""

    reference_values = tuple(str(value) for value in reference)
    target_values = tuple(str(value) for value in target)
    if not reference_values or not target_values:
        raise ValueError("categorical shift inputs must both be non-empty")
    reference_counts = Counter(reference_values)
    target_counts = Counter(target_values)
    categories = sorted(reference_counts.keys() | target_counts.keys())
    reference_distribution = {
        category: reference_counts[category] / len(reference_values) for category in categories
    }
    target_distribution = {
        category: target_counts[category] / len(target_values) for category in categories
    }
    total_variation = 0.5 * sum(
        abs(target_distribution[category] - reference_distribution[category])
        for category in categories
    )
    return {
        "reference_distribution": reference_distribution,
        "target_distribution": target_distribution,
        "total_variation": total_variation,
    }


def _company_novelty(
    training: Sequence[ResearchExample], target: Sequence[ResearchExample]
) -> dict[str, Any]:
    training_companies = {item.company_id for item in training}
    target_companies = {item.company_id for item in target}
    unseen_companies = target_companies - training_companies
    unseen_events = sum(item.company_id in unseen_companies for item in target)
    return {
        "target_unique_company_count": len(target_companies),
        "unseen_company_count": len(unseen_companies),
        "unseen_event_rate": unseen_events / len(target),
    }


def temporal_shift_report(
    training: Sequence[ResearchExample],
    validation: Sequence[ResearchExample],
    test: Sequence[ResearchExample],
    *,
    requested_bins: int = 10,
) -> dict[str, Any]:
    """Describe validation/test drift relative to immutable training distributions."""

    if not training or not validation or not test:
        raise ValueError("temporal shift diagnostics require non-empty train/validation/test")

    def comparison(target: Sequence[ResearchExample]) -> dict[str, Any]:
        training_positive_rate = sum(item.direction for item in training) / len(training)
        target_positive_rate = sum(item.direction for item in target) / len(target)
        return {
            "categorical": {
                "direction": categorical_total_variation(
                    (item.direction for item in training),
                    (item.direction for item in target),
                ),
                "fiscal_quarter": categorical_total_variation(
                    (item.fiscal_quarter for item in training),
                    (item.fiscal_quarter for item in target),
                ),
            },
            "company_novelty": _company_novelty(training, target),
            "event_count": len(target),
            "label_positive_rate": {
                "absolute_delta_from_training": abs(
                    target_positive_rate - training_positive_rate
                ),
                "target": target_positive_rate,
                "training": training_positive_rate,
            },
            "numeric": {
                "availability_lag_seconds": population_stability_index(
                    (item.availability_lag_seconds for item in training),
                    (item.availability_lag_seconds for item in target),
                    requested_bins=requested_bins,
                ),
                "transcript_characters": population_stability_index(
                    (float(len(item.text)) for item in training),
                    (float(len(item.text)) for item in target),
                    requested_bins=requested_bins,
                ),
            },
        }

    return {
        "comparisons": {
            "test": comparison(test),
            "validation": comparison(validation),
        },
        "reference_event_count": len(training),
        "reference_split": "train",
        "usage_policy": (
            "diagnostic_only_never_used_for_model_selection_calibration_or_threshold_tuning"
        ),
    }
