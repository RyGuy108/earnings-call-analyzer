from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from earnings_call_analyzer.dataset import ResearchExample
from earnings_call_analyzer.shift import (
    categorical_total_variation,
    population_stability_index,
    temporal_shift_report,
)


def _example(
    event_id: str,
    company_id: str,
    *,
    quarter: int,
    direction: int,
    characters: int,
    lag: float,
) -> ResearchExample:
    available = datetime(2025, quarter, 1, tzinfo=UTC)
    return ResearchExample(
        event_id=event_id,
        company_id=company_id,
        ticker=company_id.upper(),
        fiscal_year=2025,
        fiscal_quarter=quarter,
        feature_available_at=available,
        label_started_at=available + timedelta(hours=1),
        label_ended_at=available + timedelta(hours=7),
        text="x" * characters,
        direction=direction,
        abnormal_return=0.01 if direction else -0.01,
        availability_lag_seconds=lag,
    )


def test_population_stability_index_is_zero_for_identical_data_and_detects_shift() -> None:
    reference = tuple(float(value) for value in range(1, 101))

    identical = population_stability_index(reference, reference, requested_bins=5)
    shifted = population_stability_index(reference, range(101, 201), requested_bins=5)

    assert identical["psi"] == pytest.approx(0.0)
    assert shifted["psi"] > 1.0
    assert shifted["training_quantile_boundaries"] == pytest.approx([20.8, 40.6, 60.4, 80.2])


def test_shift_helpers_handle_constant_training_values_and_new_categories() -> None:
    numeric = population_stability_index([2.0, 2.0], [2.0, 3.0])
    categorical = categorical_total_variation(["Q1", "Q1"], ["Q1", "Q2"])

    assert numeric["status"] == "unavailable_constant_training_distribution"
    assert numeric["psi"] is None
    assert categorical["total_variation"] == pytest.approx(0.5)


def test_temporal_shift_report_tracks_company_novelty_and_forbids_tuning_use() -> None:
    training = (
        _example("train-1", "a", quarter=1, direction=0, characters=10, lag=1.0),
        _example("train-2", "b", quarter=2, direction=1, characters=20, lag=2.0),
        _example("train-3", "a", quarter=3, direction=0, characters=30, lag=3.0),
    )
    validation = (
        _example("validation-1", "a", quarter=2, direction=1, characters=25, lag=2.5),
    )
    test = (
        _example("test-1", "a", quarter=3, direction=0, characters=35, lag=3.5),
        _example("test-2", "c", quarter=4, direction=1, characters=45, lag=4.5),
    )

    report = temporal_shift_report(training, validation, test, requested_bins=3)

    assert report["reference_split"] == "train"
    assert "never_used_for_model_selection" in report["usage_policy"]
    assert report["comparisons"]["test"]["company_novelty"] == {
        "target_unique_company_count": 2,
        "unseen_company_count": 1,
        "unseen_event_rate": 0.5,
    }
    assert report["comparisons"]["test"]["label_positive_rate"]["target"] == 0.5
