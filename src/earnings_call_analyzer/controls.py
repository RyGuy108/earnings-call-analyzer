"""Point-in-time non-text controls for incremental-value experiments."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from earnings_call_analyzer.dataset import ResearchExample
from earnings_call_analyzer.domain import parse_timestamp

CONTROL_SCHEMA_VERSION = "1"
_FIELDS = {
    "actual_eps",
    "available_at",
    "company_id",
    "consensus_eps",
    "definition",
    "estimate_count",
    "event_id",
    "revision",
    "schema_version",
    "source",
    "standardized_surprise",
}


@dataclass(frozen=True, slots=True)
class EarningsSurprise:
    event_id: str
    company_id: str
    available_at: datetime
    standardized_surprise: float
    definition: str
    source: str
    revision: str
    actual_eps: float | None = None
    consensus_eps: float | None = None
    estimate_count: int | None = None
    schema_version: str = CONTROL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for field_name in ("event_id", "company_id", "definition", "source", "revision"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"earnings surprise {field_name} must be non-empty")
        if self.schema_version != CONTROL_SCHEMA_VERSION:
            raise ValueError("unsupported earnings-surprise schema_version")
        if self.available_at.tzinfo is None or self.available_at.utcoffset() is None:
            raise ValueError("earnings surprise available_at must be timezone-aware")
        if (
            isinstance(self.standardized_surprise, bool)
            or not isinstance(self.standardized_surprise, (int, float))
            or not math.isfinite(self.standardized_surprise)
        ):
            raise ValueError("standardized_surprise must be finite")
        if (self.actual_eps is None) != (self.consensus_eps is None):
            raise ValueError("actual_eps and consensus_eps must both be present or both be null")
        for field_name in ("actual_eps", "consensus_eps"):
            value = getattr(self, field_name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{field_name} must be finite when supplied")
        if self.estimate_count is not None and (
            not isinstance(self.estimate_count, int)
            or isinstance(self.estimate_count, bool)
            or self.estimate_count < 1
        ):
            raise ValueError("estimate_count must be a positive integer when supplied")


def load_earnings_surprises(path: Path) -> tuple[EarningsSurprise, ...]:
    controls: list[EarningsSurprise] = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict) or set(record) != _FIELDS:
                raise ValueError(f"{path}:{line_number}: invalid earnings-surprise fields")
            try:
                controls.append(_surprise_from_record(record))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not controls:
        raise ValueError(f"{path}: no earnings-surprise records found")
    event_ids = [item.event_id for item in controls]
    if len(set(event_ids)) != len(event_ids):
        raise ValueError("earnings surprises contain duplicate event_id values")
    return tuple(controls)


def _surprise_from_record(record: Mapping[str, Any]) -> EarningsSurprise:
    actual = record["actual_eps"]
    consensus = record["consensus_eps"]
    standardized = record["standardized_surprise"]
    if isinstance(standardized, bool) or not isinstance(standardized, (int, float)):
        raise ValueError("standardized_surprise must be numeric")
    for name, value in (("actual_eps", actual), ("consensus_eps", consensus)):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, float))
        ):
            raise ValueError(f"{name} must be numeric or null")
    return EarningsSurprise(
        event_id=record["event_id"],
        company_id=record["company_id"],
        available_at=parse_timestamp(record["available_at"], field="available_at"),
        standardized_surprise=float(standardized),
        definition=record["definition"],
        source=record["source"],
        revision=record["revision"],
        actual_eps=float(actual) if actual is not None else None,
        consensus_eps=float(consensus) if consensus is not None else None,
        estimate_count=record["estimate_count"],
        schema_version=record["schema_version"],
    )


def align_earnings_surprises(
    examples: Iterable[ResearchExample],
    controls: Iterable[EarningsSurprise],
) -> dict[str, EarningsSurprise]:
    """Require complete, one-to-one, timely controls for every modeling event."""

    examples = tuple(examples)
    example_by_id = {item.event_id: item for item in examples}
    if len(example_by_id) != len(examples):
        raise ValueError("research examples contain duplicate event_id values")
    controls = tuple(controls)
    control_by_id = {item.event_id: item for item in controls}
    if len(control_by_id) != len(controls):
        raise ValueError("earnings surprises contain duplicate event_id values")
    if set(control_by_id) != set(example_by_id):
        missing = sorted(set(example_by_id) - set(control_by_id))
        unknown = sorted(set(control_by_id) - set(example_by_id))
        raise ValueError(
            f"earnings surprises must cover every research event; missing={missing}, "
            f"unknown={unknown}"
        )
    definitions = {item.definition for item in controls}
    if len(definitions) != 1:
        raise ValueError("earnings surprises must use one standardization definition")
    for event_id, example in example_by_id.items():
        control = control_by_id[event_id]
        if control.company_id != example.company_id:
            raise ValueError(f"earnings-surprise company mismatch for event_id {event_id!r}")
        if control.available_at > example.feature_available_at:
            raise ValueError(f"earnings surprise is late for event_id {event_id!r}")
    return control_by_id
