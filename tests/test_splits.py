from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from earnings_call_analyzer.dataset import ResearchExample
from earnings_call_analyzer.splits import SplitName, TemporalSplitPolicy


def _example(event_id: str, available: datetime, label_end: datetime) -> ResearchExample:
    return ResearchExample(
        event_id=event_id,
        company_id=f"company-{event_id}",
        ticker="TEST",
        fiscal_year=2025,
        fiscal_quarter=1,
        feature_available_at=available,
        label_started_at=available,
        label_ended_at=label_end,
        text="Synthetic text for split testing.",
        direction=int(event_id.endswith("1")),
        abnormal_return=0.01,
        availability_lag_seconds=60.0,
    )


def test_explicit_time_split_purges_boundary_crossing_labels() -> None:
    policy = TemporalSplitPolicy(
        validation_start=datetime(2025, 2, 1, tzinfo=UTC),
        test_start=datetime(2025, 3, 1, tzinfo=UTC),
    )
    examples = [
        _example(
            "train-1",
            datetime(2025, 1, 1, tzinfo=UTC),
            datetime(2025, 1, 2, tzinfo=UTC),
        ),
        _example(
            "purged-0",
            datetime(2025, 1, 31, tzinfo=UTC),
            datetime(2025, 2, 1, 1, tzinfo=UTC),
        ),
        _example(
            "validation-1",
            datetime(2025, 2, 2, tzinfo=UTC),
            datetime(2025, 2, 3, tzinfo=UTC),
        ),
        _example(
            "test-0",
            datetime(2025, 3, 2, tzinfo=UTC),
            datetime(2025, 3, 3, tzinfo=UTC),
        ),
    ]

    assignments = policy.assign(examples)

    assert {item.event_id: item.split for item in assignments} == {
        "train-1": SplitName.TRAIN,
        "purged-0": SplitName.PURGED,
        "validation-1": SplitName.VALIDATION,
        "test-0": SplitName.TEST,
    }
    assert policy.manifest(assignments)["grouping_unit"] == "event_id"


def test_embargo_and_duplicate_groups_are_enforced() -> None:
    policy = TemporalSplitPolicy(
        validation_start=datetime(2025, 2, 1, tzinfo=UTC),
        test_start=datetime(2025, 3, 1, tzinfo=UTC),
        embargo=timedelta(days=2),
    )
    example = _example(
        "event-1",
        datetime(2025, 1, 28, tzinfo=UTC),
        datetime(2025, 1, 31, tzinfo=UTC),
    )
    assert policy.assign([example])[0].split == SplitName.PURGED

    with pytest.raises(ValueError, match="duplicate event_id"):
        policy.assign([example, replace(example)])
