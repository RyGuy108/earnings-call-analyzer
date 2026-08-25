"""Shared helpers for transcript and SEC-filing text events."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from earnings_call_analyzer.domain import TranscriptEvent
from earnings_call_analyzer.sec_filings import (
    FilingTextEvent,
    filing_text_event_to_dict,
    load_filing_text_events,
)
from earnings_call_analyzer.transcripts import canonical_json, load_transcripts, transcript_to_dict

TextEvent = TranscriptEvent | FilingTextEvent


def text_event_to_dict(event: TextEvent) -> dict[str, Any]:
    if isinstance(event, TranscriptEvent):
        return transcript_to_dict(event)
    if isinstance(event, FilingTextEvent):
        return filing_text_event_to_dict(event)
    raise TypeError(f"unsupported text event type {type(event).__name__}")


def text_event_sha256(event: TextEvent) -> str:
    payload = canonical_json(text_event_to_dict(event)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def normalized_text_artifact(build_dir: Path) -> tuple[str, Path]:
    candidates = (
        ("normalized_filings", build_dir / "filings.normalized.jsonl"),
        ("normalized_transcripts", build_dir / "transcripts.normalized.jsonl"),
    )
    existing = tuple(item for item in candidates if item[1].is_file())
    if len(existing) != 1:
        raise ValueError(
            f"{build_dir}: expected exactly one normalized filing or transcript artifact"
        )
    return existing[0]


def load_build_text_events(build_dir: Path) -> tuple[TextEvent, ...]:
    key, path = normalized_text_artifact(build_dir)
    if key == "normalized_filings":
        return load_filing_text_events(path)
    return load_transcripts(path)
