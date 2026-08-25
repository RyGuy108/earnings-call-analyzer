"""Immutable domain records and correctness-critical invariants."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime
from enum import StrEnum

SCHEMA_VERSION = "1"
_TICKER_PATTERN = re.compile(r"[A-Z][A-Z0-9.-]*")
_SECRET_QUERY_PATTERN = re.compile(r"(?:api[_-]?key|token|secret|password)=", re.IGNORECASE)


class SpeakerRole(StrEnum):
    MANAGEMENT = "management"
    ANALYST = "analyst"
    OPERATOR = "operator"
    UNKNOWN = "unknown"


class TranscriptSection(StrEnum):
    PREPARED_REMARKS = "prepared_remarks"
    QA = "qa"
    UNKNOWN = "unknown"


def parse_timestamp(value: str, *, field: str) -> datetime:
    """Parse an ISO-8601 timestamp and normalize it to UTC."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty ISO-8601 string")
    normalized = value.strip().replace("Z", "+00:00")
    try:
        timestamp = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"{field} is not a valid ISO-8601 timestamp: {value!r}") from exc
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError(f"{field} must include a timezone offset")
    return timestamp.astimezone(UTC)


def format_timestamp(value: datetime) -> str:
    """Return a stable UTC representation suitable for canonical JSON."""

    _require_aware(value, "timestamp")
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _require_non_empty(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")


def _require_aware(value: datetime, field: str) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")


def _require_ticker(value: str, field: str = "ticker") -> None:
    if not _TICKER_PATTERN.fullmatch(value):
        raise ValueError(f"{field} must be an uppercase market symbol: {value!r}")


@dataclass(frozen=True, slots=True)
class TranscriptSegment:
    speaker: str
    role: SpeakerRole
    section: TranscriptSection
    text: str

    def __post_init__(self) -> None:
        _require_non_empty(self.speaker, "segment.speaker")
        _require_non_empty(self.text, "segment.text")


@dataclass(frozen=True, slots=True)
class TranscriptEvent:
    event_id: str
    company_id: str
    ticker: str
    fiscal_year: int
    fiscal_quarter: int
    call_started_at: datetime
    call_ended_at: datetime
    available_at: datetime
    retrieved_at: datetime
    source: str
    source_uri: str
    license: str
    revision: str
    segments: tuple[TranscriptSegment, ...]
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        for field_name in ("event_id", "company_id", "source", "source_uri", "license", "revision"):
            _require_non_empty(getattr(self, field_name), field_name)
        _require_ticker(self.ticker)
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"unsupported transcript schema_version {self.schema_version!r}; "
                f"expected {SCHEMA_VERSION!r}"
            )
        if not isinstance(self.fiscal_year, int) or self.fiscal_year < 1900:
            raise ValueError("fiscal_year must be an integer of at least 1900")
        if self.fiscal_quarter not in {1, 2, 3, 4}:
            raise ValueError("fiscal_quarter must be one of 1, 2, 3, or 4")
        for field_name in ("call_started_at", "call_ended_at", "available_at", "retrieved_at"):
            _require_aware(getattr(self, field_name), field_name)
        if not (
            self.call_started_at
            <= self.call_ended_at
            <= self.available_at
            <= self.retrieved_at
        ):
            raise ValueError(
                "timestamps must satisfy call_started_at <= call_ended_at <= "
                "available_at <= retrieved_at"
            )
        if not self.segments:
            raise ValueError("segments must contain at least one transcript segment")
        if _SECRET_QUERY_PATTERN.search(self.source_uri):
            raise ValueError("source_uri must not contain credentials or secret query parameters")

    @property
    def text(self) -> str:
        return "\n".join(segment.text for segment in self.segments)

    @property
    def event_reference_at(self) -> datetime:
        return self.call_ended_at


@dataclass(frozen=True, slots=True)
class MarketBar:
    symbol: str
    session_date: date
    open_at: datetime
    close_at: datetime
    adjusted_open: float
    adjusted_close: float

    def __post_init__(self) -> None:
        _require_ticker(self.symbol, "symbol")
        _require_aware(self.open_at, "open_at")
        _require_aware(self.close_at, "close_at")
        if self.open_at >= self.close_at:
            raise ValueError("open_at must be earlier than close_at")
        if self.open_at.date() != self.session_date or self.close_at.date() != self.session_date:
            raise ValueError("open_at and close_at UTC dates must match session_date")
        for field_name in ("adjusted_open", "adjusted_close"):
            value = getattr(self, field_name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{field_name} must be finite and strictly positive")


@dataclass(frozen=True, slots=True)
class LabeledEvent:
    event_id: str
    company_id: str
    ticker: str
    feature_available_at: datetime
    session_date: date
    label_started_at: datetime
    label_ended_at: datetime
    text_sha256: str
    stock_return: float
    benchmark_symbol: str
    benchmark_return: float
    abnormal_return: float
    direction: int

    def __post_init__(self) -> None:
        _require_non_empty(self.event_id, "event_id")
        _require_non_empty(self.company_id, "company_id")
        _require_ticker(self.ticker)
        _require_ticker(self.benchmark_symbol, "benchmark_symbol")
        _require_aware(self.feature_available_at, "feature_available_at")
        _require_aware(self.label_started_at, "label_started_at")
        _require_aware(self.label_ended_at, "label_ended_at")
        if not self.feature_available_at <= self.label_started_at < self.label_ended_at:
            raise ValueError(
                "timestamps must satisfy feature_available_at <= label_started_at "
                "< label_ended_at"
            )
        if not re.fullmatch(r"[0-9a-f]{64}", self.text_sha256):
            raise ValueError("text_sha256 must be a lowercase SHA-256 hex digest")
        if self.direction not in {0, 1}:
            raise ValueError("direction must be binary")
        for field_name in ("stock_return", "benchmark_return", "abnormal_return"):
            if not math.isfinite(getattr(self, field_name)):
                raise ValueError(f"{field_name} must be finite")
