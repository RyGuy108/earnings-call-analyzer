"""Strict SEC periodic-filing text extraction and normalized event contracts."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from earnings_call_analyzer.affordable_providers import SecFilingMetadata
from earnings_call_analyzer.domain import format_timestamp, parse_timestamp

FILING_TEXT_SCHEMA_VERSION = "1"
_CIK_PATTERN = re.compile(r"\d{10}")
_TICKER_PATTERN = re.compile(r"[A-Z][A-Z0-9.-]*")
_DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")
_ALLOWED_FORMS = frozenset({"10-K", "10-K/A", "10-Q", "10-Q/A"})
_FISCAL_PERIOD_TO_QUARTER = {"Q1": 1, "Q2": 2, "Q3": 3, "FY": 4}
_FACT_NAMES = {
    "dei:documentfiscalperiodfocus": "fiscal_period",
    "dei:documentfiscalyearfocus": "fiscal_year",
    "dei:documenttype": "document_type",
}
_SKIP_VISIBLE_TAGS = frozenset(
    {"head", "ix:header", "ix:hidden", "noscript", "script", "style", "template"}
)
_BLOCK_TAGS = frozenset(
    {
        "br",
        "dd",
        "div",
        "dl",
        "dt",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "li",
        "p",
        "section",
        "table",
        "td",
        "th",
        "tr",
    }
)
_EVENT_FIELDS = {
    "accepted_at",
    "available_at",
    "company_id",
    "event_id",
    "fiscal_quarter",
    "fiscal_year",
    "form_type",
    "license",
    "period_end",
    "retrieved_at",
    "revision",
    "schema_version",
    "source",
    "source_uri",
    "text",
    "ticker",
}


def _required_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


class _SecHtmlTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.visible_parts: list[str] = []
        self.fact_values: dict[str, list[str]] = {name: [] for name in _FACT_NAMES.values()}
        self._skip_visible_depth = 0
        self._active_facts: list[tuple[str, list[str]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.casefold()
        if tag in _SKIP_VISIBLE_TAGS:
            self._skip_visible_depth += 1
        attributes = {name.casefold(): value for name, value in attrs}
        if tag in {"ix:nonnumeric", "ix:nonfraction"}:
            raw_name = attributes.get("name")
            if raw_name is not None:
                field = _FACT_NAMES.get(raw_name.casefold())
                if field is not None:
                    self._active_facts.append((field, []))
        if tag == "br" and self._skip_visible_depth == 0:
            self.visible_parts.append("\n")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.casefold()
        if tag in {"ix:nonnumeric", "ix:nonfraction"} and self._active_facts:
            field, parts = self._active_facts.pop()
            value = " ".join(parts).strip()
            if value:
                self.fact_values[field].append(value)
        if tag in _BLOCK_TAGS and self._skip_visible_depth == 0:
            self.visible_parts.append("\n")
        if tag in _SKIP_VISIBLE_TAGS:
            if self._skip_visible_depth < 1:
                raise ValueError("SEC filing HTML has unbalanced hidden-content tags")
            self._skip_visible_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._active_facts:
            for _, parts in self._active_facts:
                parts.append(data)
        if self._skip_visible_depth == 0:
            self.visible_parts.append(data)


@dataclass(frozen=True, slots=True)
class ParsedSecFilingText:
    document_type: str
    fiscal_year: int
    fiscal_period: str
    text: str

    @property
    def fiscal_quarter(self) -> int:
        return _FISCAL_PERIOD_TO_QUARTER[self.fiscal_period]


def _one_fact(values: list[str], field: str) -> str:
    normalized = {re.sub(r"\s+", " ", value).strip() for value in values if value.strip()}
    if len(normalized) != 1:
        raise ValueError(f"SEC filing must contain one unambiguous {field} fact")
    return next(iter(normalized))


def parse_sec_filing_html(
    payload: bytes,
    *,
    minimum_text_characters: int = 5_000,
) -> ParsedSecFilingText:
    """Extract visible filing text and required inline-XBRL document metadata."""

    if not isinstance(payload, bytes) or not payload:
        raise ValueError("SEC filing payload must be non-empty bytes")
    if minimum_text_characters < 1:
        raise ValueError("minimum_text_characters must be positive")
    decoded = payload.decode("utf-8", errors="replace")
    parser = _SecHtmlTextParser()
    try:
        parser.feed(decoded)
        parser.close()
    except (AssertionError, ValueError) as exc:
        raise ValueError(f"SEC filing HTML could not be parsed: {exc}") from exc
    document_type = _one_fact(parser.fact_values["document_type"], "DocumentType").upper()
    if document_type not in _ALLOWED_FORMS:
        raise ValueError(f"unsupported SEC periodic filing type {document_type!r}")
    fiscal_period = _one_fact(
        parser.fact_values["fiscal_period"], "DocumentFiscalPeriodFocus"
    ).upper()
    if fiscal_period not in _FISCAL_PERIOD_TO_QUARTER:
        raise ValueError(f"unsupported SEC fiscal period {fiscal_period!r}")
    try:
        fiscal_year = int(
            _one_fact(parser.fact_values["fiscal_year"], "DocumentFiscalYearFocus")
        )
    except ValueError as exc:
        raise ValueError("SEC DocumentFiscalYearFocus must be an integer") from exc
    if fiscal_year < 1900:
        raise ValueError("SEC DocumentFiscalYearFocus is outside the supported range")
    if document_type.startswith("10-Q") and fiscal_period == "FY":
        raise ValueError("10-Q filing cannot use fiscal period FY")
    if document_type.startswith("10-K") and fiscal_period != "FY":
        raise ValueError("10-K filing must use fiscal period FY")
    lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in parser.visible_parts]
    text = "\n".join(line for line in lines if line)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) < minimum_text_characters:
        raise ValueError(
            f"SEC filing visible text has {len(text)} characters; "
            f"minimum is {minimum_text_characters}"
        )
    return ParsedSecFilingText(
        document_type=document_type,
        fiscal_year=fiscal_year,
        fiscal_period=fiscal_period,
        text=text,
    )


@dataclass(frozen=True, slots=True)
class FilingTextEvent:
    event_id: str
    company_id: str
    ticker: str
    fiscal_year: int
    fiscal_quarter: int
    form_type: str
    period_end: date
    accepted_at: datetime
    available_at: datetime
    retrieved_at: datetime
    source: str
    source_uri: str
    license: str
    revision: str
    text: str
    schema_version: str = FILING_TEXT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for field in ("event_id", "source", "source_uri", "license", "text"):
            _required_string(getattr(self, field), field)
        if self.schema_version != FILING_TEXT_SCHEMA_VERSION:
            raise ValueError("unsupported filing-text schema_version")
        if not _CIK_PATTERN.fullmatch(self.company_id):
            raise ValueError("filing company_id must be a zero-padded SEC CIK")
        if not _TICKER_PATTERN.fullmatch(self.ticker):
            raise ValueError("filing ticker must be an uppercase market symbol")
        if self.form_type not in _ALLOWED_FORMS:
            raise ValueError("unsupported filing form_type")
        if self.fiscal_year < 1900 or self.fiscal_quarter not in {1, 2, 3, 4}:
            raise ValueError("filing fiscal period is invalid")
        if self.form_type.startswith("10-K") and self.fiscal_quarter != 4:
            raise ValueError("10-K filing must map to fiscal quarter 4")
        if self.form_type.startswith("10-Q") and self.fiscal_quarter == 4:
            raise ValueError("10-Q filing cannot map to fiscal quarter 4")
        for field in ("accepted_at", "available_at", "retrieved_at"):
            value = getattr(self, field)
            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError(f"filing {field} must be timezone-aware")
        if not self.accepted_at < self.available_at <= self.retrieved_at:
            raise ValueError(
                "filing timestamps must satisfy accepted_at < available_at <= retrieved_at"
            )
        if not _DIGEST_PATTERN.fullmatch(self.revision):
            raise ValueError("filing revision must be a lowercase SHA-256 digest")
        if not self.source_uri.startswith("https://www.sec.gov/Archives/"):
            raise ValueError("filing source_uri must be an SEC Archives HTTPS URL")

    @property
    def event_reference_at(self) -> datetime:
        return self.accepted_at


def build_filing_text_event(
    metadata: SecFilingMetadata,
    *,
    ticker: str,
    payload: bytes,
    retrieved_at: datetime,
    availability_buffer: timedelta = timedelta(minutes=5),
    minimum_text_characters: int = 5_000,
) -> FilingTextEvent:
    if availability_buffer <= timedelta(0):
        raise ValueError("availability_buffer must be positive")
    parsed = parse_sec_filing_html(
        payload,
        minimum_text_characters=minimum_text_characters,
    )
    if parsed.document_type != metadata.form_type:
        raise ValueError("SEC filing document type disagrees with submissions metadata")
    if metadata.report_date is None:
        raise ValueError("SEC periodic filing requires report_date")
    return FilingTextEvent(
        event_id=f"sec:{metadata.company_id}:{metadata.accession}",
        company_id=metadata.company_id,
        ticker=ticker,
        fiscal_year=parsed.fiscal_year,
        fiscal_quarter=parsed.fiscal_quarter,
        form_type=metadata.form_type,
        period_end=metadata.report_date,
        accepted_at=metadata.accepted_at,
        available_at=metadata.accepted_at + availability_buffer,
        retrieved_at=retrieved_at,
        source="SEC EDGAR",
        source_uri=metadata.archive_url,
        license="SEC public filing content",
        revision=hashlib.sha256(payload).hexdigest(),
        text=parsed.text,
    )


def filing_text_event_to_dict(event: FilingTextEvent) -> dict[str, Any]:
    return {
        "accepted_at": format_timestamp(event.accepted_at),
        "available_at": format_timestamp(event.available_at),
        "company_id": event.company_id,
        "event_id": event.event_id,
        "fiscal_quarter": event.fiscal_quarter,
        "fiscal_year": event.fiscal_year,
        "form_type": event.form_type,
        "license": event.license,
        "period_end": event.period_end.isoformat(),
        "retrieved_at": format_timestamp(event.retrieved_at),
        "revision": event.revision,
        "schema_version": event.schema_version,
        "source": event.source,
        "source_uri": event.source_uri,
        "text": event.text,
        "ticker": event.ticker,
    }


def filing_text_event_from_dict(record: Mapping[str, Any]) -> FilingTextEvent:
    if set(record) != _EVENT_FIELDS:
        missing = sorted(_EVENT_FIELDS - set(record))
        extra = sorted(set(record) - _EVENT_FIELDS)
        raise ValueError(f"filing-text fields do not match schema: missing={missing} extra={extra}")
    return FilingTextEvent(
        event_id=record["event_id"],
        company_id=record["company_id"],
        ticker=record["ticker"],
        fiscal_year=record["fiscal_year"],
        fiscal_quarter=record["fiscal_quarter"],
        form_type=record["form_type"],
        period_end=date.fromisoformat(_required_string(record["period_end"], "period_end")),
        accepted_at=parse_timestamp(record["accepted_at"], field="accepted_at"),
        available_at=parse_timestamp(record["available_at"], field="available_at"),
        retrieved_at=parse_timestamp(record["retrieved_at"], field="retrieved_at"),
        source=record["source"],
        source_uri=record["source_uri"],
        license=record["license"],
        revision=record["revision"],
        text=record["text"],
        schema_version=record["schema_version"],
    )


def load_filing_text_events(path: Path) -> tuple[FilingTextEvent, ...]:
    events: list[FilingTextEvent] = []
    seen_ids: set[str] = set()
    seen_periods: set[tuple[str, int, int]] = set()
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                if not isinstance(raw, Mapping):
                    raise ValueError("filing-text record must be a JSON object")
                event = filing_text_event_from_dict(raw)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            if event.event_id in seen_ids:
                raise ValueError(f"{path}:{line_number}: duplicate event_id {event.event_id!r}")
            period = (event.company_id, event.fiscal_year, event.fiscal_quarter)
            if period in seen_periods:
                raise ValueError(
                    f"{path}:{line_number}: duplicate company fiscal period {period!r}"
                )
            seen_ids.add(event.event_id)
            seen_periods.add(period)
            events.append(event)
    if not events:
        raise ValueError(f"{path}: no SEC filing text events found")
    return tuple(events)
