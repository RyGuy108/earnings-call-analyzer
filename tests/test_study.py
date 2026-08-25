from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from earnings_call_analyzer.baselines import BaselineConfig
from earnings_call_analyzer.controls import EarningsSurprise
from earnings_call_analyzer.dataset import ResearchExample
from earnings_call_analyzer.splits import TemporalSplitPolicy
from earnings_call_analyzer.storage import atomic_write_json
from earnings_call_analyzer.study import (
    EvidenceTier,
    PrimaryMetric,
    create_study_lock,
    load_study_lock,
    validate_study_alignment,
    verify_study_context,
)


def _inputs() -> tuple[
    tuple[ResearchExample, ...], tuple[object, ...], tuple[EarningsSurprise, ...]
]:
    examples: list[ResearchExample] = []
    starts = (
        datetime(2025, 1, 1, tzinfo=UTC),
        datetime(2025, 2, 1, tzinfo=UTC),
        datetime(2025, 3, 1, tzinfo=UTC),
    )
    for index, start in enumerate(starts):
        for offset in range(2):
            available = start + timedelta(days=offset)
            examples.append(
                ResearchExample(
                    event_id=f"event-{index}-{offset}",
                    company_id=f"company-{offset}",
                    ticker="TEST",
                    fiscal_year=2025,
                    fiscal_quarter=index + 1,
                    feature_available_at=available,
                    label_started_at=available + timedelta(hours=1),
                    label_ended_at=available + timedelta(hours=6),
                    text="synthetic text",
                    direction=offset,
                    abnormal_return=0.01 if offset else -0.01,
                    availability_lag_seconds=60.0,
                )
            )
    example_tuple = tuple(examples)
    assignments = TemporalSplitPolicy(
        validation_start=starts[1],
        test_start=starts[2],
    ).assign(example_tuple)
    surprises = tuple(
        EarningsSurprise(
            event_id=item.event_id,
            company_id=item.company_id,
            available_at=item.feature_available_at - timedelta(minutes=1),
            standardized_surprise=1.0 if item.direction else -1.0,
            definition="synthetic_sue_v1",
            source="test",
            revision="1",
        )
        for item in example_tuple
    )
    return example_tuple, assignments, surprises


def _hashes() -> dict[str, str]:
    return {
        "dataset_manifest_sha256": "1" * 64,
        "earnings_surprises_sha256": "2" * 64,
        "labeled_events_sha256": "3" * 64,
        "normalized_text_events_sha256": "4" * 64,
        "split_assignments_sha256": "5" * 64,
    }


def test_study_lock_is_deterministic_self_hashed_and_configuration_checked(
    tmp_path: Path,
) -> None:
    examples, assignments, surprises = _inputs()
    counts = validate_study_alignment(examples, assignments, surprises)
    config = BaselineConfig(min_document_frequency=1, bootstrap_resamples=10)
    arguments = {
        "study_id": "synthetic-study",
        "evidence_tier": EvidenceTier.SYNTHETIC,
        "primary_metric": PrimaryMetric.LOG_LOSS,
        "dataset_build_id": "a" * 64,
        "input_hashes": _hashes(),
        "split_counts": counts,
        "surprise_definition": "synthetic_sue_v1",
        "baseline_config": config,
    }

    first = create_study_lock(**arguments)
    second = create_study_lock(**arguments)

    assert first == second
    assert first["governance"]["automated_research_claim_allowed"] is False
    path = tmp_path / "study_lock.json"
    atomic_write_json(path, first)
    assert load_study_lock(path) == first
    verify_study_context(
        first,
        dataset_build_id="a" * 64,
        input_hashes=_hashes(),
        baseline_config=config,
    )
    with pytest.raises(ValueError, match="configuration"):
        verify_study_context(
            first,
            dataset_build_id="a" * 64,
            input_hashes=_hashes(),
            baseline_config=replace(config, random_seed=9),
        )


def test_study_lock_detects_tampering(tmp_path: Path) -> None:
    examples, assignments, surprises = _inputs()
    record = create_study_lock(
        study_id="synthetic-study",
        evidence_tier=EvidenceTier.SYNTHETIC,
        primary_metric=PrimaryMetric.BRIER_SCORE,
        dataset_build_id="a" * 64,
        input_hashes=_hashes(),
        split_counts=validate_study_alignment(examples, assignments, surprises),
        surprise_definition="synthetic_sue_v1",
        baseline_config=BaselineConfig(min_document_frequency=1),
    )
    record["study_id"] = "tampered"
    path = tmp_path / "study_lock.json"
    atomic_write_json(path, record)

    with pytest.raises(ValueError, match="does not match its digest"):
        load_study_lock(path)
