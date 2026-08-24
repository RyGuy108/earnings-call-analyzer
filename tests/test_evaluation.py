from __future__ import annotations

from datetime import UTC, datetime

import pytest

from earnings_call_analyzer.evaluation import (
    calendar_cluster_uncertainty,
    calibration_diagnostics,
    classification_metrics,
    cluster_bootstrap_interval,
    company_generalization_report,
    paired_calendar_cluster_loss_comparison,
    paired_cluster_bootstrap_difference,
    utc_calendar_quarter,
)


def test_classification_metrics_reward_correct_probabilities() -> None:
    metrics = classification_metrics([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])

    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["matthews_correlation"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["brier_score"] == pytest.approx(0.025)


def test_calibration_diagnostics_emit_fixed_complete_reliability_table() -> None:
    diagnostics = calibration_diagnostics(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
        bins=5,
    )

    assert diagnostics["expected_calibration_error"] == pytest.approx(0.15)
    assert diagnostics["maximum_calibration_error"] == pytest.approx(0.2)
    assert diagnostics["mean_probability_minus_observed_rate"] == pytest.approx(0.0)
    assert len(diagnostics["reliability_bins"]) == 5
    assert sum(item["event_count"] for item in diagnostics["reliability_bins"]) == 4
    assert diagnostics["interpretation_policy"].startswith("descriptive_not_for_recalibration")


def test_probability_metrics_reject_non_finite_values_and_non_binary_labels() -> None:
    with pytest.raises(ValueError, match="finite"):
        calibration_diagnostics([0, 1], [0.2, float("nan")])
    with pytest.raises(ValueError, match="binary"):
        classification_metrics([0, 2], [0.2, 0.8])


def test_cluster_bootstrap_is_seeded_and_group_aware() -> None:
    arguments = {
        "y_true": [0, 1, 0, 1, 0, 1],
        "probabilities": [0.2, 0.8, 0.3, 0.7, 0.4, 0.6],
        "groups": ["A", "A", "B", "B", "C", "C"],
        "metric": lambda y, probability: float(((y - probability) ** 2).mean()),
        "resamples": 30,
        "seed": 7,
    }

    first = cluster_bootstrap_interval(**arguments)
    second = cluster_bootstrap_interval(**arguments)

    assert first == second
    assert first["cluster_count"] == 3
    assert first["valid_resamples"] == 30


def test_paired_cluster_difference_is_seeded_and_candidate_minus_reference() -> None:
    arguments = {
        "y_true": [0, 1, 0, 1, 0, 1],
        "reference_probabilities": [0.4, 0.6, 0.4, 0.6, 0.4, 0.6],
        "candidate_probabilities": [0.1, 0.9, 0.2, 0.8, 0.1, 0.9],
        "groups": ["A", "A", "B", "B", "C", "C"],
        "metric": lambda y, probability: float(((y - probability) ** 2).mean()),
        "resamples": 30,
        "seed": 17,
    }

    first = paired_cluster_bootstrap_difference(**arguments)
    second = paired_cluster_bootstrap_difference(**arguments)

    assert first == second
    assert first["estimate"] < 0.0
    assert first["cluster_count"] == 3
    assert first["valid_resamples"] == 30


def test_calendar_quarter_uncertainty_is_a_deterministic_secondary_sensitivity() -> None:
    groups = ["2025-Q1", "2025-Q1", "2025-Q2", "2025-Q2"]
    report = calendar_cluster_uncertainty(
        [0, 1, 0, 1],
        [0.2, 0.8, 0.3, 0.7],
        groups,
        bootstrap_resamples=20,
        seed=5,
    )
    repeated = calendar_cluster_uncertainty(
        [0, 1, 0, 1],
        [0.2, 0.8, 0.3, 0.7],
        groups,
        bootstrap_resamples=20,
        seed=5,
    )

    assert report == repeated
    assert report["assessment_status"] == "reported"
    assert report["cluster_count"] == 2
    assert report["uncertainty_95"]["log_loss"]["valid_resamples"] == 20
    assert utc_calendar_quarter(datetime(2025, 4, 1, tzinfo=UTC)) == "2025-Q2"


def test_paired_calendar_comparison_reports_insufficient_time_coverage() -> None:
    report = paired_calendar_cluster_loss_comparison(
        [0, 1],
        [0.4, 0.6],
        [0.2, 0.8],
        ["2025-Q1", "2025-Q1"],
        bootstrap_resamples=5,
    )

    assert report["assessment_status"] == "not_assessable_fewer_than_two_calendar_clusters"
    assert report["loss_differences"] is None


def test_company_generalization_separates_seen_and_unseen_events() -> None:
    report = company_generalization_report(
        [0, 1, 0, 1],
        {"model": [0.2, 0.8, 0.3, 0.7]},
        ["A", "C", "C", "A"],
        ["A", "B"],
        bootstrap_resamples=5,
        seed=3,
    )

    assert report["assessment_status"] == "reported"
    assert report["coverage"] == {
        "seen_test_company_count": 1,
        "seen_test_event_count": 2,
        "test_company_count": 2,
        "training_company_count": 2,
        "unseen_test_company_count": 1,
        "unseen_test_event_count": 2,
    }
    assert report["models"]["model"]["seen_company"]["status"] == "reported"
    assert report["models"]["model"]["unseen_company"]["status"] == "reported"
