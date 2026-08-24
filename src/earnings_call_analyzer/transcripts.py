"""Parsing and canonical serialization for normalized transcript events."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from earnings_call_analyzer.domain import (
    SpeakerRole,
    TranscriptEvent,
    TranscriptSection,
    TranscriptSegment,
    format_timestamp,
    parse_timestamp,
)

_EVENT_FIELDS = {
    "schema_version",
    "event_id",
    "company_id",
    "ticker",
    "fiscal_year",
    "fiscal_quarter",
    "call_started_at",
    "call_ended_at",
    "available_at",
    "retrieved_at",
    "source",
    "source_uri",
    "license",
    "revision",
    "segments",
}
_SEGMENT_FIELDS = {"speaker", "role", "section", "text"}


def _require_mapping(value: Any, *, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a JSON object")
    return value


def _require_exact_fields(record: Mapping[str, Any], expected: set[str], *, field: str) -> None:
    missing = expected - record.keys()
    unknown = record.keys() - expected
    if missing:
        raise ValueError(f"{field} is missing required fields: {sorted(missing)}")
    if unknown:
        raise ValueError(f"{field} contains unknown fields: {sorted(unknown)}")


def transcript_from_dict(record: Mapping[str, Any]) -> TranscriptEvent:
    """Construct and validate a transcript event from its interchange representation."""

    _require_exact_fields(record, _EVENT_FIELDS, field="transcript")
    raw_segments = record["segments"]
    if not isinstance(raw_segments, list):
        raise ValueError("transcript.segments must be a JSON array")
    segments: list[TranscriptSegment] = []
    for index, raw_segment in enumerate(raw_segments):
        segment = _require_mapping(raw_segment, field=f"transcript.segments[{index}]")
        _require_exact_fields(segment, _SEGMENT_FIELDS, field=f"transcript.segments[{index}]")
        try:
            role = SpeakerRole(segment["role"])
            section = TranscriptSection(segment["section"])
        except ValueError as exc:
            raise ValueError(f"transcript.segments[{index}] has an unsupported enum value") from exc
        segments.append(
            TranscriptSegment(
                speaker=segment["speaker"],
                role=role,
                section=section,
                text=segment["text"],
            )
        )

    return TranscriptEvent(
        schema_version=record["schema_version"],
        event_id=record["event_id"],
        company_id=record["company_id"],
        ticker=record["ticker"],
        fiscal_year=record["fiscal_year"],
        fiscal_quarter=record["fiscal_quarter"],
        call_started_at=parse_timestamp(record["call_started_at"], field="call_started_at"),
        call_ended_at=parse_timestamp(record["call_ended_at"], field="call_ended_at"),
        available_at=parse_timestamp(record["available_at"], field="available_at"),
        retrieved_at=parse_timestamp(record["retrieved_at"], field="retrieved_at"),
        source=record["source"],
        source_uri=record["source_uri"],
        license=record["license"],
        revision=record["revision"],
        segments=tuple(segments),
    )


def transcript_to_dict(event: TranscriptEvent) -> dict[str, Any]:
    return {
        "available_at": format_timestamp(event.available_at),
        "call_ended_at": format_timestamp(event.call_ended_at),
        "call_started_at": format_timestamp(event.call_started_at),
        "company_id": event.company_id,
        "event_id": event.event_id,
        "fiscal_quarter": event.fiscal_quarter,
        "fiscal_year": event.fiscal_year,
        "license": event.license,
        "retrieved_at": format_timestamp(event.retrieved_at),
        "revision": event.revision,
        "schema_version": event.schema_version,
        "segments": [
            {
                "role": segment.role.value,
                "section": segment.section.value,
                "speaker": segment.speaker,
                "text": segment.text,
            }
            for segment in event.segments
        ],
        "source": event.source,
        "source_uri": event.source_uri,
        "ticker": event.ticker,
    }


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def load_transcripts(path: Path) -> tuple[TranscriptEvent, ...]:
    """Load strict normalized transcript JSONL and reject duplicate event IDs."""

    events: list[TranscriptEvent] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                raw_record = json.loads(line)
                record = _require_mapping(raw_record, field="transcript")
                event = transcript_from_dict(record)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            if event.event_id in seen:
                raise ValueError(f"{path}:{line_number}: duplicate event_id {event.event_id!r}")
            seen.add(event.event_id)
            events.append(event)
    if not events:
        raise ValueError(f"{path}: no transcript events found")
    return tuple(events)
