"""Point-in-time security identity and corporate-action audit contracts."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from earnings_call_analyzer.domain import TranscriptEvent, parse_timestamp

REFERENCE_SCHEMA_VERSION = "1"
_TICKER_PATTERN = re.compile(r"[A-Z][A-Z0-9.-]*")


class SecurityType(StrEnum):
    COMMON_STOCK = "common_stock"
    ADR = "adr"
    ETF = "etf"
    OTHER = "other"


class CorporateActionType(StrEnum):
    SPLIT = "split"
    CASH_DIVIDEND = "cash_dividend"
    SYMBOL_CHANGE = "symbol_change"
    DELISTING = "delisting"


def _non_empty(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")


def _ticker(value: str, field: str) -> None:
    if not isinstance(value, str) or not _TICKER_PATTERN.fullmatch(value):
        raise ValueError(f"{field} must be an uppercase market symbol")


@dataclass(frozen=True, slots=True)
class SecurityMasterRecord:
    security_id: str
    company_id: str
    ticker: str
    exchange_calendar: str
    security_type: SecurityType
    effective_from: date
    effective_to: date | None
    available_at: datetime
    source: str
    revision: str
    schema_version: str = REFERENCE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for field_name in ("security_id", "company_id", "exchange_calendar", "source", "revision"):
            _non_empty(getattr(self, field_name), field_name)
        _ticker(self.ticker, "ticker")
        if not isinstance(self.security_type, SecurityType):
            raise ValueError("security_type must be a SecurityType value")
        if self.schema_version != REFERENCE_SCHEMA_VERSION:
            raise ValueError("unsupported security-master schema_version")
        if self.effective_to is not None and self.effective_to <= self.effective_from:
            raise ValueError("effective_to must follow effective_from")
        if self.available_at.tzinfo is None or self.available_at.utcoffset() is None:
            raise ValueError("security-master available_at must be timezone-aware")

    def effective_on(self, day: date) -> bool:
        return self.effective_from <= day and (
            self.effective_to is None or day < self.effective_to
        )


@dataclass(frozen=True, slots=True)
class CorporateAction:
    action_id: str
    security_id: str
    action_type: CorporateActionType
    effective_date: date
    available_at: datetime
    source: str
    revision: str
    factor: float | None = None
    cash_amount: float | None = None
    old_ticker: str | None = None
    new_ticker: str | None = None
    schema_version: str = REFERENCE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for field_name in ("action_id", "security_id", "source", "revision"):
            _non_empty(getattr(self, field_name), field_name)
        if not isinstance(self.action_type, CorporateActionType):
            raise ValueError("action_type must be a CorporateActionType value")
        if self.schema_version != REFERENCE_SCHEMA_VERSION:
            raise ValueError("unsupported corporate-action schema_version")
        if self.available_at.tzinfo is None or self.available_at.utcoffset() is None:
            raise ValueError("corporate-action available_at must be timezone-aware")
        if self.factor is not None and (not math.isfinite(self.factor) or self.factor <= 0.0):
            raise ValueError("corporate-action factor must be finite and positive")
        if self.cash_amount is not None and (
            not math.isfinite(self.cash_amount) or self.cash_amount <= 0.0
        ):
            raise ValueError("corporate-action cash_amount must be finite and positive")
        if self.action_type is CorporateActionType.SPLIT:
            if self.factor is None or self.cash_amount is not None:
                raise ValueError("split actions require only factor")
        elif self.action_type is CorporateActionType.CASH_DIVIDEND:
            if self.cash_amount is None or self.factor is not None:
                raise ValueError("cash-dividend actions require only cash_amount")
        elif self.factor is not None or self.cash_amount is not None:
            raise ValueError("symbol-change and delisting actions cannot define value fields")
        if self.action_type is CorporateActionType.SYMBOL_CHANGE:
            if self.old_ticker is None or self.new_ticker is None:
                raise ValueError("symbol-change actions require old_ticker and new_ticker")
            _ticker(self.old_ticker, "old_ticker")
            _ticker(self.new_ticker, "new_ticker")
            if self.old_ticker == self.new_ticker:
                raise ValueError("symbol-change tickers must differ")
        elif self.old_ticker is not None or self.new_ticker is not None:
            raise ValueError("only symbol-change actions may define ticker fields")


class ReferenceDataUnavailable(ValueError):
    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def _intervals_overlap(left: SecurityMasterRecord, right: SecurityMasterRecord) -> bool:
    left_end = left.effective_to or date.max
    right_end = right.effective_to or date.max
    return left.effective_from < right_end and right.effective_from < left_end


class SecurityMasterIndex:
    def __init__(self, records: Iterable[SecurityMasterRecord]) -> None:
        self.records = tuple(records)
        if not self.records:
            raise ValueError("security master requires at least one record")
        keys: set[tuple[object, ...]] = set()
        company_by_security: dict[str, str] = {}
        intervals_by_security: dict[str, dict[tuple[date, date | None], SecurityMasterRecord]] = {}
        for record in self.records:
            key = (
                record.security_id,
                record.effective_from,
                record.effective_to,
                record.available_at,
                record.revision,
            )
            if key in keys:
                raise ValueError(f"duplicate security-master revision {key!r}")
            keys.add(key)
            previous_company = company_by_security.setdefault(
                record.security_id, record.company_id
            )
            if previous_company != record.company_id:
                raise ValueError(
                    f"security_id {record.security_id!r} maps to multiple company IDs"
                )
            intervals_by_security.setdefault(record.security_id, {}).setdefault(
                (record.effective_from, record.effective_to), record
            )
        for security_id, interval_map in intervals_by_security.items():
            intervals = sorted(interval_map.values(), key=lambda item: item.effective_from)
            for left, right in zip(intervals, intervals[1:], strict=False):
                if _intervals_overlap(left, right):
                    raise ValueError(
                        f"security_id {security_id!r} has overlapping effective intervals"
                    )
        self.security_ids = frozenset(company_by_security)

    def resolve(
        self,
        *,
        company_id: str,
        ticker: str,
        effective_at: datetime,
        known_at: datetime,
        require_common_stock: bool = True,
    ) -> SecurityMasterRecord:
        if effective_at.tzinfo is None or effective_at.utcoffset() is None:
            raise ValueError("effective_at must be timezone-aware")
        if known_at.tzinfo is None or known_at.utcoffset() is None:
            raise ValueError("known_at must be timezone-aware")
        candidates = [
            record
            for record in self.records
            if record.company_id == company_id
            and record.effective_on(effective_at.date())
            and record.available_at <= known_at
        ]
        if not candidates:
            raise ReferenceDataUnavailable(
                "missing_point_in_time_security_record",
                f"no security-master record was known for company_id {company_id!r}",
            )
        intervals = {(item.effective_from, item.effective_to) for item in candidates}
        if len(intervals) != 1:
            raise ReferenceDataUnavailable(
                "ambiguous_security_record",
                f"multiple security-master intervals match company_id {company_id!r}",
            )
        record = max(candidates, key=lambda item: (item.available_at, item.revision))
        if record.ticker != ticker:
            raise ReferenceDataUnavailable(
                "ticker_mismatch",
                f"event ticker {ticker!r} does not match point-in-time ticker {record.ticker!r}",
            )
        if require_common_stock and record.security_type is not SecurityType.COMMON_STOCK:
            raise ReferenceDataUnavailable(
                "out_of_scope_security_type",
                f"security type {record.security_type.value!r} is outside common-stock scope",
            )
        return record


_SECURITY_FIELDS = {
    "available_at",
    "company_id",
    "effective_from",
    "effective_to",
    "exchange_calendar",
    "revision",
    "schema_version",
    "security_id",
    "security_type",
    "source",
    "ticker",
}
_ACTION_FIELDS = {
    "action_id",
    "action_type",
    "available_at",
    "cash_amount",
    "effective_date",
    "factor",
    "new_ticker",
    "old_ticker",
    "revision",
    "schema_version",
    "security_id",
    "source",
}


def _load_records(
    path: Path,
    expected_fields: set[str],
    *,
    allow_empty: bool = False,
) -> tuple[Mapping[str, Any], ...]:
    records: list[Mapping[str, Any]] = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict) or set(record) != expected_fields:
                raise ValueError(f"{path}:{line_number}: invalid reference-data fields")
            records.append(record)
    if not records and not allow_empty:
        raise ValueError(f"{path}: no reference-data records found")
    return tuple(records)


def load_security_master(path: Path) -> tuple[SecurityMasterRecord, ...]:
    records: list[SecurityMasterRecord] = []
    for record in _load_records(path, _SECURITY_FIELDS):
        try:
            records.append(
                SecurityMasterRecord(
                    security_id=record["security_id"],
                    company_id=record["company_id"],
                    ticker=record["ticker"],
                    exchange_calendar=record["exchange_calendar"],
                    security_type=SecurityType(record["security_type"]),
                    effective_from=date.fromisoformat(record["effective_from"]),
                    effective_to=(
                        date.fromisoformat(record["effective_to"])
                        if record["effective_to"] is not None
                        else None
                    ),
                    available_at=parse_timestamp(record["available_at"], field="available_at"),
                    source=record["source"],
                    revision=record["revision"],
                    schema_version=record["schema_version"],
                )
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}: invalid security-master record: {exc}") from exc
    return tuple(records)


def load_corporate_actions(path: Path) -> tuple[CorporateAction, ...]:
    actions: list[CorporateAction] = []
    for record in _load_records(path, _ACTION_FIELDS, allow_empty=True):
        try:
            actions.append(
                CorporateAction(
                    action_id=record["action_id"],
                    security_id=record["security_id"],
                    action_type=CorporateActionType(record["action_type"]),
                    effective_date=date.fromisoformat(record["effective_date"]),
                    available_at=parse_timestamp(record["available_at"], field="available_at"),
                    source=record["source"],
                    revision=record["revision"],
                    factor=_optional_number(record["factor"], "factor"),
                    cash_amount=_optional_number(record["cash_amount"], "cash_amount"),
                    old_ticker=record["old_ticker"],
                    new_ticker=record["new_ticker"],
                    schema_version=record["schema_version"],
                )
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}: invalid corporate-action record: {exc}") from exc
    action_ids = [item.action_id for item in actions]
    if len(set(action_ids)) != len(action_ids):
        raise ValueError("corporate actions contain duplicate action_id values")
    return tuple(actions)


def _optional_number(value: Any, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric or null")
    return float(value)


def audit_reference_data(
    events: Iterable[TranscriptEvent],
    security_records: Iterable[SecurityMasterRecord],
    corporate_actions: Iterable[CorporateAction],
) -> dict[str, Any]:
    events = tuple(events)
    index = SecurityMasterIndex(security_records)
    actions = tuple(corporate_actions)
    unknown = sorted({item.security_id for item in actions} - index.security_ids)
    if unknown:
        raise ValueError(f"corporate actions reference unknown security IDs: {unknown}")
    action_ids = [item.action_id for item in actions]
    if len(set(action_ids)) != len(action_ids):
        raise ValueError("corporate actions contain duplicate action_id values")

    resolved = 0
    rejection_counts: Counter[str] = Counter()
    rejections: list[dict[str, str]] = []
    for event in sorted(events, key=lambda item: (item.available_at, item.event_id)):
        try:
            index.resolve(
                company_id=event.company_id,
                ticker=event.ticker,
                effective_at=event.available_at,
                known_at=event.available_at,
            )
            resolved += 1
        except ReferenceDataUnavailable as exc:
            rejection_counts[exc.reason] += 1
            rejections.append(
                {"event_id": event.event_id, "message": str(exc), "reason": exc.reason}
            )
    action_counts = Counter(item.action_type.value for item in actions)
    return {
        "corporate_actions": {
            "action_counts": dict(sorted(action_counts.items())),
            "action_count": len(actions),
            "price_policy": "audit_only_input_bars_must_already_be_consistently_adjusted",
        },
        "event_coverage": {
            "event_count": len(events),
            "rejection_counts": dict(sorted(rejection_counts.items())),
            "rejections": rejections,
            "resolved_event_count": resolved,
        },
        "schema_version": REFERENCE_SCHEMA_VERSION,
        "security_master": {
            "record_count": len(index.records),
            "security_count": len(index.security_ids),
        },
        "survivorship_status": (
            "point_in_time_reference_records_checked_provider_coverage_unverified"
        ),
    }
