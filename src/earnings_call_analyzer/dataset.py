"""Join normalized transcript text to point-in-time labels for research."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from earnings_call_analyzer.domain import TranscriptEvent, parse_timestamp
from earnings_call_analyzer.labels import transcript_sha256
from earnings_call_analyzer.transcripts import load_transcripts


@dataclass(frozen=True, slots=True)
class ResearchExample:
    event_id: str
    company_id: str
    ticker: str
    fiscal_year: int
    fiscal_quarter: int
    feature_available_at: datetime
    label_started_at: datetime
    label_ended_at: datetime
    text: str
    direction: int
    abnormal_return: float
    availability_lag_seconds: float

    def __post_init__(self) -> None:
        if not self.event_id or not self.company_id or not self.ticker or not self.text:
            raise ValueError("research example identifiers and text must be non-empty")
        if self.direction not in {0, 1}:
            raise ValueError("direction must be binary")
        for field_name in ("feature_available_at", "label_started_at", "label_ended_at"):
            value = getattr(self, field_name)
            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError(f"{field_name} must be timezone-aware")
        if not self.feature_available_at <= self.label_started_at < self.label_ended_at:
            raise ValueError(
                "timestamps must satisfy feature_available_at <= label_started_at "
                "< label_ended_at"
            )
        if not math.isfinite(self.abnormal_return):
            raise ValueError("abnormal_return must be finite")
        if not math.isfinite(self.availability_lag_seconds) or self.availability_lag_seconds < 0:
            raise ValueError("availability_lag_seconds must be non-negative")


def _read_label_records(path: Path) -> tuple[dict[str, Any], ...]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: label must be a JSON object")
            event_id = record.get("event_id")
            if not isinstance(event_id, str) or not event_id:
                raise ValueError(f"{path}:{line_number}: event_id must be a non-empty string")
            if event_id in seen:
                raise ValueError(f"{path}:{line_number}: duplicate event_id {event_id!r}")
            seen.add(event_id)
            records.append(record)
    return tuple(records)


def join_research_examples(
    transcripts: Iterable[TranscriptEvent],
    label_records: Iterable[Mapping[str, Any]],
) -> tuple[ResearchExample, ...]:
    """Perform a checked one-to-one join while preserving rejected unlabeled events."""

    transcript_by_id: dict[str, TranscriptEvent] = {}
    for event in transcripts:
        if event.event_id in transcript_by_id:
            raise ValueError(f"duplicate transcript event_id {event.event_id!r}")
        transcript_by_id[event.event_id] = event

    examples: list[ResearchExample] = []
    seen_labels: set[str] = set()
    for record in label_records:
        event_id = record.get("event_id")
        if not isinstance(event_id, str) or not event_id:
            raise ValueError("label event_id must be a non-empty string")
        if event_id in seen_labels:
            raise ValueError(f"duplicate label event_id {event_id!r}")
        seen_labels.add(event_id)
        try:
            event = transcript_by_id[event_id]
        except KeyError as exc:
            raise ValueError(f"label references unknown event_id {event_id!r}") from exc
        if record.get("transcript_sha256") != transcript_sha256(event):
            raise ValueError(f"transcript hash mismatch for event_id {event_id!r}")
        if record.get("company_id") != event.company_id or record.get("ticker") != event.ticker:
            raise ValueError(f"identifier mismatch for event_id {event_id!r}")
        if "label_started_at" not in record:
            raise ValueError(
                f"label_started_at is missing for event_id {event_id!r}; rebuild the dataset"
            )
        feature_available_at = parse_timestamp(
            record["feature_available_at"], field="feature_available_at"
        )
        if feature_available_at != event.available_at:
            raise ValueError(f"availability timestamp mismatch for event_id {event_id!r}")
        raw_direction = record["direction"]
        if not isinstance(raw_direction, int) or isinstance(raw_direction, bool):
            raise ValueError(f"direction must be an integer for event_id {event_id!r}")
        examples.append(
            ResearchExample(
                event_id=event.event_id,
                company_id=event.company_id,
                ticker=event.ticker,
                fiscal_year=event.fiscal_year,
                fiscal_quarter=event.fiscal_quarter,
                feature_available_at=feature_available_at,
                label_started_at=parse_timestamp(
                    record["label_started_at"], field="label_started_at"
                ),
                label_ended_at=parse_timestamp(record["label_ended_at"], field="label_ended_at"),
                text=event.text,
                direction=raw_direction,
                abnormal_return=float(record["abnormal_return"]),
                availability_lag_seconds=(event.available_at - event.call_ended_at).total_seconds(),
            )
        )
    return tuple(sorted(examples, key=lambda item: (item.feature_available_at, item.event_id)))


def load_research_examples(build_dir: Path) -> tuple[ResearchExample, ...]:
    transcripts = load_transcripts(build_dir / "transcripts.normalized.jsonl")
    labels = _read_label_records(build_dir / "labeled_events.jsonl")
    return join_research_examples(transcripts, labels)


def _quantile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def audit_research_examples(examples: Iterable[ResearchExample]) -> dict[str, Any]:
    ordered = tuple(sorted(examples, key=lambda item: (item.feature_available_at, item.event_id)))
    by_year = Counter(str(item.feature_available_at.year) for item in ordered)
    by_direction = Counter(str(item.direction) for item in ordered)
    tickers_by_company: dict[str, set[str]] = defaultdict(set)
    companies_by_ticker: dict[str, set[str]] = defaultdict(set)
    for item in ordered:
        tickers_by_company[item.company_id].add(item.ticker)
        companies_by_ticker[item.ticker].add(item.company_id)
    text_lengths = [float(len(item.text)) for item in ordered]
    lags = [item.availability_lag_seconds for item in ordered]
    return {
        "availability_lag_seconds": {
            "median": _quantile(lags, 0.5),
            "p95": _quantile(lags, 0.95),
        },
        "companies_with_ticker_changes": {
            company_id: sorted(tickers)
            for company_id, tickers in sorted(tickers_by_company.items())
            if len(tickers) > 1
        },
        "direction_counts": dict(sorted(by_direction.items())),
        "event_count": len(ordered),
        "events_by_available_year": dict(sorted(by_year.items())),
        "survivorship_status": "not_available",
        "ticker_company_collisions": {
            ticker: sorted(company_ids)
            for ticker, company_ids in sorted(companies_by_ticker.items())
            if len(company_ids) > 1
        },
        "transcript_characters": {
            "median": _quantile(text_lengths, 0.5),
            "p95": _quantile(text_lengths, 0.95),
        },
        "unique_company_count": len(tickers_by_company),
    }
