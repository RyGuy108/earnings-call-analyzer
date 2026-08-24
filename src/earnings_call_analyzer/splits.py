"""Explicit chronological and purged research split policies."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any

from earnings_call_analyzer.dataset import ResearchExample
from earnings_call_analyzer.domain import format_timestamp, parse_timestamp


class SplitName(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"
    PURGED = "purged"
    EXCLUDED = "excluded"


@dataclass(frozen=True, slots=True)
class SplitAssignment:
    event_id: str
    group_id: str
    split: SplitName
    reason: str
    feature_available_at: datetime
    label_ended_at: datetime

    def to_dict(self) -> dict[str, str]:
        return {
            "event_id": self.event_id,
            "feature_available_at": format_timestamp(self.feature_available_at),
            "group_id": self.group_id,
            "label_ended_at": format_timestamp(self.label_ended_at),
            "reason": self.reason,
            "split": self.split.value,
        }


def _as_utc(value: datetime, field: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class TemporalSplitPolicy:
    validation_start: datetime
    test_start: datetime
    test_end: datetime | None = None
    embargo: timedelta = timedelta(0)

    def __post_init__(self) -> None:
        validation_start = _as_utc(self.validation_start, "validation_start")
        test_start = _as_utc(self.test_start, "test_start")
        test_end = _as_utc(self.test_end, "test_end") if self.test_end else None
        object.__setattr__(self, "validation_start", validation_start)
        object.__setattr__(self, "test_start", test_start)
        object.__setattr__(self, "test_end", test_end)
        if validation_start >= test_start:
            raise ValueError("validation_start must be earlier than test_start")
        if test_end is not None and test_start >= test_end:
            raise ValueError("test_start must be earlier than test_end")
        if self.embargo < timedelta(0):
            raise ValueError("embargo must be non-negative")

    def assign(self, examples: Iterable[ResearchExample]) -> tuple[SplitAssignment, ...]:
        seen: set[str] = set()
        assignments: list[SplitAssignment] = []
        validation_cutoff = self.validation_start - self.embargo
        test_cutoff = self.test_start - self.embargo
        ordered = sorted(examples, key=lambda item: (item.feature_available_at, item.event_id))
        for example in ordered:
            if example.event_id in seen:
                raise ValueError(f"duplicate event_id {example.event_id!r}")
            seen.add(example.event_id)
            available = example.feature_available_at.astimezone(UTC)
            label_end = example.label_ended_at.astimezone(UTC)
            if available < self.validation_start:
                if label_end < validation_cutoff:
                    split, reason = SplitName.TRAIN, "before_validation_boundary"
                else:
                    split, reason = SplitName.PURGED, "train_label_overlaps_validation_embargo"
            elif available < self.test_start:
                if label_end < test_cutoff:
                    split, reason = SplitName.VALIDATION, "within_validation_interval"
                else:
                    split, reason = SplitName.PURGED, "validation_label_overlaps_test_embargo"
            elif self.test_end is None or available < self.test_end:
                if self.test_end is None or label_end < self.test_end:
                    split, reason = SplitName.TEST, "within_test_interval"
                else:
                    split, reason = SplitName.PURGED, "test_label_exceeds_test_end"
            else:
                split, reason = SplitName.EXCLUDED, "after_test_interval"
            assignments.append(
                SplitAssignment(
                    event_id=example.event_id,
                    group_id=example.event_id,
                    split=split,
                    reason=reason,
                    feature_available_at=example.feature_available_at,
                    label_ended_at=example.label_ended_at,
                )
            )
        return tuple(assignments)

    def manifest(self, assignments: Iterable[SplitAssignment]) -> dict[str, Any]:
        assignments = tuple(assignments)
        counts = Counter(item.split.value for item in assignments)
        return {
            "counts": dict(sorted(counts.items())),
            "embargo_seconds": self.embargo.total_seconds(),
            "grouping_unit": "event_id",
            "policy": "explicit_chronological_purged",
            "test_end": format_timestamp(self.test_end) if self.test_end else None,
            "test_start": format_timestamp(self.test_start),
            "validation_start": format_timestamp(self.validation_start),
        }


def load_split_assignments(path: Path) -> tuple[SplitAssignment, ...]:
    assignments: list[SplitAssignment] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                assignment = SplitAssignment(
                    event_id=record["event_id"],
                    group_id=record["group_id"],
                    split=SplitName(record["split"]),
                    reason=record["reason"],
                    feature_available_at=parse_timestamp(
                        record["feature_available_at"], field="feature_available_at"
                    ),
                    label_ended_at=parse_timestamp(
                        record["label_ended_at"], field="label_ended_at"
                    ),
                )
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid split assignment: {exc}") from exc
            if assignment.event_id in seen:
                raise ValueError(
                    f"{path}:{line_number}: duplicate event_id {assignment.event_id!r}"
                )
            if assignment.group_id != assignment.event_id:
                raise ValueError(f"{path}:{line_number}: group_id must equal event_id")
            seen.add(assignment.event_id)
            assignments.append(assignment)
    return tuple(assignments)
