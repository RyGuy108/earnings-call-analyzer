"""Point-in-time SEC filing controls that are distinct from analyst surprises."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from earnings_call_analyzer.dataset import ResearchExample
from earnings_call_analyzer.domain import parse_timestamp

FILING_CONTROL_SCHEMA_VERSION = "1"
_ACCESSION_PATTERN = re.compile(r"^\d{10}-\d{2}-\d{6}$")
_AVAILABILITY_BASES = frozenset({"acceptance_plus_buffer", "observed_at"})
_FORM_TYPES = frozenset(
    {
        "6-K",
        "6-K/A",
        "8-K",
        "8-K/A",
        "10-K",
        "10-K/A",
        "10-Q",
        "10-Q/A",
        "20-F",
        "20-F/A",
        "40-F",
        "40-F/A",
    }
)
_FIELDS = {
    "accepted_at",
    "amends_accession",
    "availability_basis",
    "available_at",
    "company_id",
    "comparison_period_end",
    "comparison_value",
    "current_period_end",
    "current_value",
    "definition",
    "event_id",
    "filing_accession",
    "form_type",
    "metric",
    "schema_version",
    "source",
    "source_uri",
    "change_value",
    "taxonomy",
    "unit",
}


def _required_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"filing control {field} must be non-empty")
    return value.strip()


def _finite_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"filing control {field} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"filing control {field} must be finite")
    return result


@dataclass(frozen=True, slots=True)
class FilingFundamentalControl:
    """A filing-derived change known before an event's transcript cutoff.

    This record intentionally has no estimate or surprise field. It captures reported fundamentals,
    not the gap between reported results and a point-in-time analyst consensus.
    """

    event_id: str
    company_id: str
    filing_accession: str
    form_type: str
    accepted_at: datetime
    available_at: datetime
    availability_basis: str
    current_period_end: date
    comparison_period_end: date
    taxonomy: str
    metric: str
    unit: str
    current_value: float
    comparison_value: float
    change_value: float
    definition: str
    source: str
    source_uri: str
    amends_accession: str | None = None
    schema_version: str = FILING_CONTROL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for field_name in (
            "event_id",
            "company_id",
            "filing_accession",
            "form_type",
            "availability_basis",
            "taxonomy",
            "metric",
            "unit",
            "definition",
            "source",
            "source_uri",
        ):
            _required_string(getattr(self, field_name), field_name)
        if self.schema_version != FILING_CONTROL_SCHEMA_VERSION:
            raise ValueError("unsupported filing-control schema_version")
        if len(self.company_id) != 10 or not self.company_id.isdigit():
            raise ValueError("filing control company_id must be a zero-padded SEC CIK")
        if not _ACCESSION_PATTERN.fullmatch(self.filing_accession):
            raise ValueError("filing control filing_accession has an invalid format")
        if self.form_type not in _FORM_TYPES:
            raise ValueError(f"unsupported filing control form_type {self.form_type!r}")
        if self.availability_basis not in _AVAILABILITY_BASES:
            raise ValueError("unsupported filing control availability_basis")
        for field_name in ("accepted_at", "available_at"):
            value = getattr(self, field_name)
            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError(f"filing control {field_name} must be timezone-aware")
        if self.available_at <= self.accepted_at:
            raise ValueError("filing control available_at must follow accepted_at")
        if self.current_period_end <= self.comparison_period_end:
            raise ValueError("current_period_end must follow comparison_period_end")
        for field_name in ("current_value", "comparison_value", "change_value"):
            _finite_number(getattr(self, field_name), field_name)
        if not self.source_uri.startswith("https://www.sec.gov/Archives/"):
            raise ValueError("filing control source_uri must be an SEC Archives HTTPS URL")
        if self.form_type.endswith("/A"):
            if self.amends_accession is None:
                raise ValueError("amended filing controls require amends_accession")
            if not _ACCESSION_PATTERN.fullmatch(self.amends_accession):
                raise ValueError("filing control amends_accession has an invalid format")
            if self.amends_accession == self.filing_accession:
                raise ValueError("filing control cannot amend its own accession")
        elif self.amends_accession is not None:
            raise ValueError("non-amended filing controls cannot set amends_accession")


def _control_from_record(record: Mapping[str, Any]) -> FilingFundamentalControl:
    amends_accession = record["amends_accession"]
    if amends_accession is not None and not isinstance(amends_accession, str):
        raise ValueError("filing control amends_accession must be a string or null")
    return FilingFundamentalControl(
        event_id=record["event_id"],
        company_id=record["company_id"],
        filing_accession=record["filing_accession"],
        form_type=record["form_type"],
        accepted_at=parse_timestamp(record["accepted_at"], field="accepted_at"),
        available_at=parse_timestamp(record["available_at"], field="available_at"),
        availability_basis=record["availability_basis"],
        current_period_end=date.fromisoformat(
            _required_string(record["current_period_end"], "current_period_end")
        ),
        comparison_period_end=date.fromisoformat(
            _required_string(record["comparison_period_end"], "comparison_period_end")
        ),
        taxonomy=record["taxonomy"],
        metric=record["metric"],
        unit=record["unit"],
        current_value=_finite_number(record["current_value"], "current_value"),
        comparison_value=_finite_number(record["comparison_value"], "comparison_value"),
        change_value=_finite_number(record["change_value"], "change_value"),
        definition=record["definition"],
        source=record["source"],
        source_uri=record["source_uri"],
        amends_accession=amends_accession,
        schema_version=record["schema_version"],
    )


def load_filing_fundamental_controls(path: Path) -> tuple[FilingFundamentalControl, ...]:
    controls: list[FilingFundamentalControl] = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict) or set(record) != _FIELDS:
                raise ValueError(f"{path}:{line_number}: invalid filing-control fields")
            try:
                controls.append(_control_from_record(record))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not controls:
        raise ValueError(f"{path}: no filing fundamental controls found")
    event_ids = [item.event_id for item in controls]
    if len(event_ids) != len(set(event_ids)):
        raise ValueError("filing fundamental controls contain duplicate event_id values")
    accessions = [item.filing_accession for item in controls]
    if len(accessions) != len(set(accessions)):
        raise ValueError("filing fundamental controls contain duplicate filing accessions")
    return tuple(controls)


def align_filing_fundamental_controls(
    examples: Iterable[ResearchExample],
    controls: Iterable[FilingFundamentalControl],
) -> dict[str, FilingFundamentalControl]:
    """Require a complete, one-to-one, common-definition, timely control sample."""

    examples = tuple(examples)
    example_by_id = {item.event_id: item for item in examples}
    if len(example_by_id) != len(examples):
        raise ValueError("research examples contain duplicate event_id values")
    controls = tuple(controls)
    control_by_id = {item.event_id: item for item in controls}
    if len(control_by_id) != len(controls):
        raise ValueError("filing fundamental controls contain duplicate event_id values")
    if set(control_by_id) != set(example_by_id):
        missing = sorted(set(example_by_id) - set(control_by_id))
        unknown = sorted(set(control_by_id) - set(example_by_id))
        raise ValueError(
            "filing fundamental controls must cover every research event; "
            f"missing={missing}, unknown={unknown}"
        )
    signatures = {
        (item.taxonomy, item.metric, item.unit, item.definition) for item in controls
    }
    if len(signatures) != 1:
        raise ValueError("filing fundamental controls must use one metric definition")
    for event_id, example in example_by_id.items():
        control = control_by_id[event_id]
        if control.company_id != example.company_id:
            raise ValueError(f"filing-control company mismatch for event_id {event_id!r}")
        if control.available_at > example.feature_available_at:
            raise ValueError(f"filing control is late for event_id {event_id!r}")
    return control_by_id
