from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from earnings_call_analyzer.baselines import (
    BaselineConfig,
    build_tfidf_model,
    build_tfidf_surprise_model,
    run_baseline_experiment,
)
from earnings_call_analyzer.controls import EarningsSurprise
from earnings_call_analyzer.dataset import ResearchExample
from earnings_call_analyzer.splits import TemporalSplitPolicy


def _examples() -> tuple[ResearchExample, ...]:
    examples: list[ResearchExample] = []
    periods = [
        (datetime(2025, 1, 2, tzinfo=UTC), 12),
        (datetime(2025, 2, 2, tzinfo=UTC), 6),
        (datetime(2025, 3, 2, tzinfo=UTC), 6),
    ]
    index = 0
    for start, count in periods:
        for offset in range(count):
            direction = offset % 2
            text = (
                "Strong growth improved opportunity and confident outlook."
                if direction
                else "Weak demand decline delay risk and uncertainty."
            )
            available = start + timedelta(days=offset)
            examples.append(
                ResearchExample(
                    event_id=f"event-{index:02d}",
                    company_id=f"company-{offset % 3}",
                    ticker="TEST",
                    fiscal_year=2025,
                    fiscal_quarter=1,
                    feature_available_at=available,
                    label_started_at=available + timedelta(hours=1),
                    label_ended_at=available + timedelta(hours=6),
                    text=text,
                    direction=direction,
                    abnormal_return=0.01 if direction else -0.01,
                    availability_lag_seconds=120.0,
                )
            )
            index += 1
    return tuple(examples)


def test_baseline_suite_is_temporal_calibrated_and_deterministic() -> None:
    examples = _examples()
    assignments = TemporalSplitPolicy(
        validation_start=datetime(2025, 2, 1, tzinfo=UTC),
        test_start=datetime(2025, 3, 1, tzinfo=UTC),
    ).assign(examples)
    config = BaselineConfig(
        min_document_frequency=1,
        maximum_tfidf_features=100,
        bootstrap_resamples=30,
        random_seed=11,
    )

    first_report, first_predictions = run_baseline_experiment(
        examples, assignments, config=config
    )
    second_report, second_predictions = run_baseline_experiment(
        examples, assignments, config=config
    )

    assert first_report == second_report
    assert first_predictions == second_predictions
    assert set(first_report["models"]) == {
        "financial_lexicon_logistic",
        "historical_prior",
        "tfidf_logistic",
    }
    assert first_report["split_counts"] == {"test": 6, "train": 12, "validation": 6}
    assert first_report["test_set_used_for_fitting"] is False
    calibration = first_report["models"]["tfidf_logistic"]["calibration"]
    assert calibration["requested_bins"] == 10
    assert "not_for_recalibration" in calibration["interpretation_policy"]
    calendar_sensitivity = first_report["models"]["tfidf_logistic"][
        "calendar_time_cluster_sensitivity"
    ]
    assert calendar_sensitivity["assessment_status"].startswith("not_assessable")
    assert (
        first_report["company_generalization"]["assessment_status"]
        == "not_assessable_no_unseen_test_companies"
    )
    assert len(first_predictions) == 18


def test_tfidf_vocabulary_is_fit_on_training_text_only() -> None:
    config = BaselineConfig(min_document_frequency=1, bootstrap_resamples=1)
    model = build_tfidf_model(config)
    model.fit(["known positive", "known negative"], [1, 0])

    vocabulary = model.named_steps["features"].vocabulary_
    assert "known" in vocabulary
    assert "futuretoken" not in vocabulary


def test_combined_tfidf_vocabulary_is_fit_on_training_text_only() -> None:
    config = BaselineConfig(min_document_frequency=1, bootstrap_resamples=1)
    model = build_tfidf_surprise_model(config)
    training = [["known positive", 1.0], ["known negative", -1.0]]
    model.fit(training, [1, 0])

    vectorizer = model.named_steps["features"].named_transformers_["text"]
    assert "known" in vectorizer.vocabulary_
    assert "futuretoken" not in vectorizer.vocabulary_


def test_baselines_reject_stale_split_timestamps() -> None:
    examples = _examples()
    assignments = list(
        TemporalSplitPolicy(
            validation_start=datetime(2025, 2, 1, tzinfo=UTC),
            test_start=datetime(2025, 3, 1, tzinfo=UTC),
        ).assign(examples)
    )
    assignments[0] = replace(
        assignments[0], label_ended_at=assignments[0].label_ended_at + timedelta(hours=1)
    )

    with pytest.raises(ValueError, match="stale split timestamps"):
        run_baseline_experiment(examples, assignments, config=BaselineConfig(bootstrap_resamples=1))


def _surprises(examples: tuple[ResearchExample, ...]) -> tuple[EarningsSurprise, ...]:
    return tuple(
        EarningsSurprise(
            event_id=item.event_id,
            company_id=item.company_id,
            available_at=item.feature_available_at - timedelta(minutes=5),
            standardized_surprise=1.0 if item.direction else -1.0,
            definition="vendor_sue_v1",
            source="synthetic-test-controls",
            revision="1",
            actual_eps=1.1 if item.direction else 0.9,
            consensus_eps=1.0,
            estimate_count=10,
        )
        for item in examples
    )


def test_earnings_surprise_control_is_temporal_and_reported_separately() -> None:
    examples = _examples()
    assignments = TemporalSplitPolicy(
        validation_start=datetime(2025, 2, 1, tzinfo=UTC),
        test_start=datetime(2025, 3, 1, tzinfo=UTC),
    ).assign(examples)

    report, predictions = run_baseline_experiment(
        examples,
        assignments,
        _surprises(examples),
        config=BaselineConfig(
            min_document_frequency=1,
            bootstrap_resamples=3,
            random_seed=4,
        ),
    )

    assert "earnings_surprise_logistic" in report["models"]
    assert "tfidf_plus_earnings_surprise_logistic" in report["models"]
    assert report["non_text_control"]["enabled"] is True
    assert report["non_text_control"]["standardization_definition"] == "vendor_sue_v1"
    control_predictions = [
        item for item in predictions if item["model"] == "earnings_surprise_logistic"
    ]
    assert len(control_predictions) == 6
    comparison = report["incremental_text_over_surprise"]
    assert comparison["reference_model"] == "earnings_surprise_logistic"
    assert comparison["candidate_model"] == "tfidf_plus_earnings_surprise_logistic"
    assert (
        comparison["paired_company_cluster_bootstrap_95"]["difference_definition"]
        == "candidate_minus_reference_negative_favors_candidate"
    )
    assert comparison["paired_calendar_quarter_cluster_bootstrap_95"][
        "interpretation_policy"
    ] == "secondary_sensitivity_not_primary_comparison"


def test_earnings_surprise_control_rejects_post_transcript_availability() -> None:
    examples = _examples()
    assignments = TemporalSplitPolicy(
        validation_start=datetime(2025, 2, 1, tzinfo=UTC),
        test_start=datetime(2025, 3, 1, tzinfo=UTC),
    ).assign(examples)
    surprises = list(_surprises(examples))
    surprises[0] = replace(
        surprises[0], available_at=examples[0].feature_available_at + timedelta(seconds=1)
    )

    with pytest.raises(ValueError, match="is late"):
        run_baseline_experiment(
            examples,
            assignments,
            surprises,
            config=BaselineConfig(min_document_frequency=1, bootstrap_resamples=1),
        )
