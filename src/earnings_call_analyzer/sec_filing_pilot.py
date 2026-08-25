"""Deterministic universe selection and coverage checks for the public SEC filing pilot."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from earnings_call_analyzer.sec_filings import FilingTextEvent

SEC_FILING_PILOT_SCHEMA_VERSION = "1"
_ALLOWED_FORMS = frozenset({"10-K", "10-Q"})
_ALLOWED_EXCHANGES = frozenset({"Nasdaq", "NYSE"})
_TICKER_PATTERN = re.compile(r"[A-Z][A-Z0-9.-]*")
_SPEC_FIELDS = {
    "availability_buffer_seconds",
    "candidate_company_count",
    "end_date",
    "forms",
    "minimum_calendar_quarters",
    "minimum_company_count",
    "minimum_text_characters",
    "pilot_id",
    "sampling_seed",
    "schema_version",
    "start_date",
    "target_event_maximum",
    "target_event_minimum",
}


def _required_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _strict_int(value: object, field: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{field} must be an integer")
    return value


@dataclass(frozen=True, slots=True)
class SecFilingPilotSpec:
    pilot_id: str
    start_date: date
    end_date: date
    candidate_company_count: int
    minimum_company_count: int
    target_event_minimum: int
    target_event_maximum: int
    minimum_calendar_quarters: int
    sampling_seed: int
    availability_buffer_seconds: int
    minimum_text_characters: int
    forms: frozenset[str]
    schema_version: str = SEC_FILING_PILOT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _required_string(self.pilot_id, "pilot_id")
        if self.schema_version != SEC_FILING_PILOT_SCHEMA_VERSION:
            raise ValueError("unsupported SEC filing pilot schema_version")
        if self.start_date > self.end_date:
            raise ValueError("SEC filing pilot start_date must not follow end_date")
        if not 100 <= self.target_event_minimum <= self.target_event_maximum <= 300:
            raise ValueError("SEC filing pilot event target must remain within 100 to 300")
        if not 20 <= self.minimum_company_count <= self.candidate_company_count:
            raise ValueError("SEC filing pilot company counts are inconsistent")
        if self.candidate_company_count > 50:
            raise ValueError("SEC filing pilot candidate_company_count must not exceed 50")
        if self.minimum_calendar_quarters < 8:
            raise ValueError("SEC filing pilot must require at least eight calendar quarters")
        start_quarter = self.start_date.year * 4 + (self.start_date.month - 1) // 3
        end_quarter = self.end_date.year * 4 + (self.end_date.month - 1) // 3
        if end_quarter - start_quarter + 1 < self.minimum_calendar_quarters:
            raise ValueError("SEC filing pilot interval does not span enough calendar quarters")
        if self.availability_buffer_seconds < 60:
            raise ValueError("SEC filing pilot availability buffer must be at least 60 seconds")
        if self.minimum_text_characters < 1_000:
            raise ValueError("SEC filing pilot minimum text length must be at least 1000")
        if self.forms != _ALLOWED_FORMS:
            raise ValueError("SEC filing pilot forms must be exactly 10-Q and 10-K")


def sec_filing_pilot_spec_from_dict(record: Mapping[str, object]) -> SecFilingPilotSpec:
    if set(record) != _SPEC_FIELDS:
        missing = sorted(_SPEC_FIELDS - set(record))
        extra = sorted(set(record) - _SPEC_FIELDS)
        raise ValueError(f"SEC filing pilot fields do not match: missing={missing} extra={extra}")
    forms = record["forms"]
    if not isinstance(forms, list) or any(not isinstance(item, str) for item in forms):
        raise ValueError("SEC filing pilot forms must be an array of strings")
    return SecFilingPilotSpec(
        pilot_id=_required_string(record["pilot_id"], "pilot_id"),
        start_date=date.fromisoformat(_required_string(record["start_date"], "start_date")),
        end_date=date.fromisoformat(_required_string(record["end_date"], "end_date")),
        candidate_company_count=_strict_int(
            record["candidate_company_count"], "candidate_company_count"
        ),
        minimum_company_count=_strict_int(
            record["minimum_company_count"], "minimum_company_count"
        ),
        target_event_minimum=_strict_int(
            record["target_event_minimum"], "target_event_minimum"
        ),
        target_event_maximum=_strict_int(
            record["target_event_maximum"], "target_event_maximum"
        ),
        minimum_calendar_quarters=_strict_int(
            record["minimum_calendar_quarters"], "minimum_calendar_quarters"
        ),
        sampling_seed=_strict_int(record["sampling_seed"], "sampling_seed"),
        availability_buffer_seconds=_strict_int(
            record["availability_buffer_seconds"], "availability_buffer_seconds"
        ),
        minimum_text_characters=_strict_int(
            record["minimum_text_characters"], "minimum_text_characters"
        ),
        forms=frozenset(forms),
        schema_version=_required_string(record["schema_version"], "schema_version"),
    )


def load_sec_filing_pilot_spec(path: Path) -> SecFilingPilotSpec:
    with path.open("r", encoding="utf-8") as source:
        record = json.load(source)
    if not isinstance(record, Mapping):
        raise ValueError("SEC filing pilot spec must be a JSON object")
    return sec_filing_pilot_spec_from_dict(record)


@dataclass(frozen=True, slots=True)
class SecCompanyCandidate:
    company_id: str
    name: str
    ticker: str
    exchange: str

    def __post_init__(self) -> None:
        if len(self.company_id) != 10 or not self.company_id.isdigit():
            raise ValueError("SEC candidate company_id must be a zero-padded CIK")
        _required_string(self.name, "candidate.name")
        if not _TICKER_PATTERN.fullmatch(self.ticker):
            raise ValueError("SEC candidate ticker must be an uppercase market symbol")
        if self.exchange not in _ALLOWED_EXCHANGES:
            raise ValueError("SEC candidate exchange is outside the pilot")


def parse_sec_company_ticker_exchange(payload: bytes) -> tuple[SecCompanyCandidate, ...]:
    try:
        record = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("SEC company ticker file must be UTF-8 JSON") from exc
    if not isinstance(record, Mapping):
        raise ValueError("SEC company ticker file must be a JSON object")
    fields = record.get("fields")
    data = record.get("data")
    if fields != ["cik", "name", "ticker", "exchange"] or not isinstance(data, list):
        raise ValueError("SEC company ticker file has an unsupported schema")
    by_cik: dict[str, list[SecCompanyCandidate]] = {}
    for index, row in enumerate(data):
        if not isinstance(row, list) or len(row) != 4:
            raise ValueError(f"SEC company ticker row {index} is malformed")
        cik_raw, name_raw, ticker_raw, exchange_raw = row
        if type(cik_raw) is not int or cik_raw < 1 or cik_raw > 9_999_999_999:
            raise ValueError(f"SEC company ticker row {index} has an invalid CIK")
        if exchange_raw not in _ALLOWED_EXCHANGES:
            continue
        candidate = SecCompanyCandidate(
            company_id=str(cik_raw).zfill(10),
            name=_required_string(name_raw, f"data[{index}].name"),
            ticker=_required_string(ticker_raw, f"data[{index}].ticker").upper(),
            exchange=exchange_raw,
        )
        by_cik.setdefault(candidate.company_id, []).append(candidate)
    unique = [items[0] for items in by_cik.values() if len(items) == 1]
    if not unique:
        raise ValueError("SEC company ticker file has no single-listing candidates")
    return tuple(sorted(unique, key=lambda item: item.company_id))


def select_sec_filing_candidates(
    candidates: Iterable[SecCompanyCandidate],
    spec: SecFilingPilotSpec,
) -> tuple[SecCompanyCandidate, ...]:
    candidates = tuple(candidates)
    if len(candidates) < spec.candidate_company_count:
        raise ValueError("SEC candidate universe is smaller than the predeclared sample")

    def rank(item: SecCompanyCandidate) -> tuple[str, str]:
        digest = hashlib.sha256(f"{spec.sampling_seed}:{item.company_id}".encode()).hexdigest()
        return digest, item.company_id

    return tuple(sorted(candidates, key=rank)[: spec.candidate_company_count])


def _quantile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def audit_sec_filing_pilot(
    spec: SecFilingPilotSpec,
    candidates: Iterable[SecCompanyCandidate],
    events: Iterable[FilingTextEvent],
    rejections: Iterable[Mapping[str, str]],
) -> dict[str, object]:
    candidates = tuple(candidates)
    events = tuple(events)
    rejections = tuple(rejections)
    expected_ids = {item.company_id for item in candidates}
    if len(expected_ids) != spec.candidate_company_count:
        raise ValueError("SEC filing audit candidate sample is incomplete or duplicated")
    if any(event.company_id not in expected_ids for event in events):
        raise ValueError("SEC filing audit contains an event outside the fixed candidate sample")
    event_ids = [event.event_id for event in events]
    if len(event_ids) != len(set(event_ids)):
        raise ValueError("SEC filing audit contains duplicate event IDs")
    company_ids = {event.company_id for event in events}
    calendar_quarters = {
        f"{event.available_at.year}-Q{(event.available_at.month - 1) // 3 + 1}"
        for event in events
    }
    form_counts = Counter(event.form_type for event in events)
    rejection_counts = Counter(item.get("reason", "unknown") for item in rejections)
    text_lengths = [float(len(event.text)) for event in events]
    availability_lags = [
        (event.available_at - event.accepted_at).total_seconds() for event in events
    ]
    event_count_passed = spec.target_event_minimum <= len(events) <= spec.target_event_maximum
    company_count_passed = len(company_ids) >= spec.minimum_company_count
    quarter_count_passed = len(calendar_quarters) >= spec.minimum_calendar_quarters
    metadata_coverage = {
        "accepted_timestamp_count": len(events),
        "availability_timestamp_count": len(events),
        "revision_sha256_count": len(events),
        "sec_archives_uri_count": len(events),
        "stable_company_id_count": len(events),
    }
    metadata_coverage_complete = bool(events) and all(
        count == len(events) for count in metadata_coverage.values()
    )
    return {
        "acceptance": {
            "audit_passed": (
                event_count_passed
                and company_count_passed
                and quarter_count_passed
                and metadata_coverage_complete
            ),
            "calendar_quarter_count_passed": quarter_count_passed,
            "company_count_passed": company_count_passed,
            "event_count_passed": event_count_passed,
            "required_metadata_coverage_passed": metadata_coverage_complete,
        },
        "availability_buffer_seconds": {
            "maximum": max(availability_lags, default=None),
            "minimum": min(availability_lags, default=None),
        },
        "candidate_company_count": len(candidates),
        "event_count": len(events),
        "forms": dict(sorted(form_counts.items())),
        "modeling_allowed": False,
        "required_metadata_coverage": metadata_coverage,
        "pilot_id": spec.pilot_id,
        "predictive_performance_claims_allowed": False,
        "rejection_count": len(rejections),
        "rejection_counts": dict(sorted(rejection_counts.items())),
        "schema_version": spec.schema_version,
        "text_characters": {
            "median": _quantile(text_lengths, 0.5),
            "p05": _quantile(text_lengths, 0.05),
            "p95": _quantile(text_lengths, 0.95),
        },
        "unique_calendar_quarter_count": len(calendar_quarters),
        "unique_calendar_quarters": sorted(calendar_quarters),
        "unique_company_count": len(company_ids),
    }
