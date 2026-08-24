"""Offline-testable contracts for the selected commercial data providers.

The module deliberately has no concrete network transport.  A caller must inject one after the
license gate is approved.  This keeps credentials, HTTP behavior, vendor payload validation, and
research-domain normalization at separate boundaries.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime
from time import sleep as default_sleep
from typing import Any, Protocol
from urllib.parse import urlsplit

from earnings_call_analyzer.domain import format_timestamp, parse_timestamp

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_EARNINGS_RELEASE_CODES = frozenset({"AMC", "BTO", "DTM"})


class VendorContractError(ValueError):
    """A vendor payload violated the checked response contract."""


class PaginationError(VendorContractError):
    """A paginated response repeated a cursor, record, or inconsistent identity."""


class ProviderHttpError(RuntimeError):
    """An HTTP request failed without exposing headers or credentials in its message."""

    def __init__(self, *, url: str, status_code: int | None, attempts: int) -> None:
        status = "transport error" if status_code is None else f"HTTP {status_code}"
        super().__init__(f"GET {url} failed with {status} after {attempts} attempt(s)")
        self.url = url
        self.status_code = status_code
        self.attempts = attempts


@dataclass(frozen=True, slots=True)
class HttpRequest:
    """Immutable HTTP request metadata; query parameters stay out of the logged URL."""

    url: str
    params: tuple[tuple[str, str], ...] = ()
    headers: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        parsed = urlsplit(self.url)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError("provider request URL must be absolute HTTPS")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("provider request URL must not contain credentials")
        if parsed.query or parsed.fragment:
            raise ValueError("provider request query parameters must use params")
        for name, value in (*self.params, *self.headers):
            if not isinstance(name, str) or not name.strip():
                raise ValueError("provider request names must be non-empty strings")
            if not isinstance(value, str):
                raise ValueError("provider request values must be strings")

    def with_param(self, name: str, value: str | None) -> HttpRequest:
        retained = tuple((key, item) for key, item in self.params if key != name)
        if value is None:
            return replace(self, params=retained)
        return replace(self, params=(*retained, (name, value)))


@dataclass(frozen=True, slots=True)
class HttpResponse:
    status_code: int
    body: bytes
    headers: Mapping[str, str]

    def __post_init__(self) -> None:
        if not 100 <= self.status_code <= 599:
            raise ValueError("HTTP status_code is outside the valid range")
        if not isinstance(self.body, bytes):
            raise ValueError("HTTP response body must be bytes")


class HttpTransport(Protocol):
    """Production and tests provide the transport; this project supplies no implicit network I/O."""

    def get(self, request: HttpRequest) -> HttpResponse: ...


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 5
    base_delay_seconds: float = 0.5
    maximum_delay_seconds: float = 8.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        if self.base_delay_seconds < 0:
            raise ValueError("base_delay_seconds must be non-negative")
        if self.maximum_delay_seconds < self.base_delay_seconds:
            raise ValueError("maximum_delay_seconds must be at least base_delay_seconds")


@dataclass(frozen=True, slots=True)
class FetchedJsonObject:
    """Exact response bytes plus credential-free request provenance and decoded JSON."""

    request_url: str
    request_params: tuple[tuple[str, str], ...]
    body: bytes
    payload: Mapping[str, object]


def _header(headers: Mapping[str, str], name: str) -> str | None:
    lowered = name.casefold()
    for key, value in headers.items():
        if key.casefold() == lowered:
            return value
    return None


def _retry_delay(response: HttpResponse | None, policy: RetryPolicy, retry_index: int) -> float:
    if response is not None:
        retry_after = _header(response.headers, "retry-after")
        if retry_after is not None:
            try:
                parsed = float(retry_after)
            except ValueError:
                parsed = -1.0
            if math.isfinite(parsed) and parsed >= 0:
                return min(parsed, policy.maximum_delay_seconds)
    exponential = policy.base_delay_seconds * (2**retry_index)
    return min(exponential, policy.maximum_delay_seconds)


class JsonHttpClient:
    """Small retrying JSON boundary with deterministic, injected sleeping for tests."""

    def __init__(
        self,
        transport: HttpTransport,
        *,
        retry_policy: RetryPolicy | None = None,
        sleeper: Callable[[float], None] = default_sleep,
    ) -> None:
        self._transport = transport
        self._retry_policy = retry_policy or RetryPolicy()
        self._sleeper = sleeper

    def get(self, request: HttpRequest) -> FetchedJsonObject:
        response: HttpResponse | None = None
        for attempt in range(1, self._retry_policy.max_attempts + 1):
            try:
                response = self._transport.get(request)
            except (ConnectionError, TimeoutError):
                if attempt == self._retry_policy.max_attempts:
                    raise ProviderHttpError(
                        url=request.url,
                        status_code=None,
                        attempts=attempt,
                    ) from None
                self._sleeper(_retry_delay(None, self._retry_policy, attempt - 1))
                continue

            if response.status_code == 200:
                return FetchedJsonObject(
                    request_url=request.url,
                    request_params=request.params,
                    body=response.body,
                    payload=_decode_json_object(response.body),
                )
            if response.status_code not in _RETRYABLE_STATUS_CODES:
                raise ProviderHttpError(
                    url=request.url,
                    status_code=response.status_code,
                    attempts=attempt,
                )
            if attempt == self._retry_policy.max_attempts:
                raise ProviderHttpError(
                    url=request.url,
                    status_code=response.status_code,
                    attempts=attempt,
                )
            self._sleeper(_retry_delay(response, self._retry_policy, attempt - 1))
        raise AssertionError("retry loop exhausted without returning or raising")


def _decode_json_object(body: bytes) -> Mapping[str, object]:
    try:
        decoded = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise VendorContractError("provider response is not valid UTF-8 JSON") from error
    if not isinstance(decoded, Mapping):
        raise VendorContractError("provider response root must be a JSON object")
    return decoded


def _field(record: Mapping[str, object], name: str, path: str) -> object:
    if name not in record:
        raise VendorContractError(f"{path}.{name} is required")
    return record[name]


def _object(value: object, path: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise VendorContractError(f"{path} must be an object")
    return value


def _array(value: object, path: str) -> list[object]:
    if not isinstance(value, list):
        raise VendorContractError(f"{path} must be an array")
    return value


def _string(value: object, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise VendorContractError(f"{path} must be a non-empty string")
    return value.strip()


def _optional_string(value: object, path: str) -> str | None:
    if value is None:
        return None
    return _string(value, path)


def _integer(value: object, path: str, *, minimum: int | None = None) -> int:
    if type(value) is not int:
        raise VendorContractError(f"{path} must be an integer")
    if minimum is not None and value < minimum:
        raise VendorContractError(f"{path} must be at least {minimum}")
    return value


def _integral_number(value: object, path: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VendorContractError(f"{path} must be an integer-valued number")
    converted = float(value)
    if not math.isfinite(converted) or not converted.is_integer():
        raise VendorContractError(f"{path} must be an integer-valued number")
    return _integer(int(converted), path, minimum=minimum)


def _number(value: object, path: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VendorContractError(f"{path} must be a finite number")
    converted = float(value)
    if not math.isfinite(converted):
        raise VendorContractError(f"{path} must be a finite number")
    if minimum is not None and converted < minimum:
        raise VendorContractError(f"{path} must be at least {minimum}")
    return converted


def _optional_number(value: object, path: str, *, minimum: float | None = None) -> float | None:
    if value is None:
        return None
    return _number(value, path, minimum=minimum)


def _boolean(value: object, path: str) -> bool:
    if type(value) is not bool:
        raise VendorContractError(f"{path} must be a boolean")
    return value


def _timestamp(value: object, path: str) -> datetime:
    try:
        return parse_timestamp(_string(value, path), field=path)
    except ValueError as error:
        raise VendorContractError(str(error)) from error


def _date(value: object, path: str) -> date:
    try:
        return date.fromisoformat(_string(value, path))
    except ValueError as error:
        raise VendorContractError(f"{path} must be an ISO-8601 date") from error


@dataclass(frozen=True, slots=True)
class QuartrTranscriptDocument:
    document_id: int
    type_id: int
    company_id: int
    event_id: int
    file_url: str
    created_at: datetime
    updated_at: datetime
    event_date: datetime
    event_type_id: int
    fiscal_year: int
    fiscal_period: str
    language: str
    title: str

    def __post_init__(self) -> None:
        if self.updated_at < self.created_at:
            raise VendorContractError("Quartr updatedAt cannot precede createdAt")
        if urlsplit(self.file_url).scheme != "https":
            raise VendorContractError("Quartr fileUrl must use HTTPS")

    @property
    def revision_id(self) -> str:
        return f"quartr:{self.document_id}:{format_timestamp(self.updated_at)}"


@dataclass(frozen=True, slots=True)
class QuartrTranscriptPage:
    documents: tuple[QuartrTranscriptDocument, ...]
    next_cursor: int | None


def _parse_quartr_document(value: object, path: str) -> QuartrTranscriptDocument:
    record = _object(value, path)
    event = _object(_field(record, "event", path), f"{path}.event")
    return QuartrTranscriptDocument(
        document_id=_integer(_field(record, "id", path), f"{path}.id", minimum=1),
        type_id=_integer(_field(record, "typeId", path), f"{path}.typeId", minimum=1),
        company_id=_integer(
            _field(record, "companyId", path), f"{path}.companyId", minimum=1
        ),
        event_id=_integer(_field(record, "eventId", path), f"{path}.eventId", minimum=1),
        file_url=_string(_field(record, "fileUrl", path), f"{path}.fileUrl"),
        created_at=_timestamp(_field(record, "createdAt", path), f"{path}.createdAt"),
        updated_at=_timestamp(_field(record, "updatedAt", path), f"{path}.updatedAt"),
        event_date=_timestamp(_field(event, "date", f"{path}.event"), f"{path}.event.date"),
        event_type_id=_integer(
            _field(event, "typeId", f"{path}.event"),
            f"{path}.event.typeId",
            minimum=1,
        ),
        fiscal_year=_integer(
            _field(event, "fiscalYear", f"{path}.event"),
            f"{path}.event.fiscalYear",
            minimum=1900,
        ),
        fiscal_period=_string(
            _field(event, "fiscalPeriod", f"{path}.event"),
            f"{path}.event.fiscalPeriod",
        ),
        language=_string(
            _field(event, "language", f"{path}.event"), f"{path}.event.language"
        ),
        title=_string(_field(event, "title", f"{path}.event"), f"{path}.event.title"),
    )


def parse_quartr_transcript_page(payload: Mapping[str, object]) -> QuartrTranscriptPage:
    """Validate the documented Quartr list-transcripts response subset."""

    data = _array(_field(payload, "data", "response"), "response.data")
    pagination = _object(_field(payload, "pagination", "response"), "response.pagination")
    cursor_raw = _field(pagination, "nextCursor", "response.pagination")
    next_cursor = (
        None
        if cursor_raw is None
        else _integer(cursor_raw, "response.pagination.nextCursor", minimum=0)
    )
    documents = tuple(
        _parse_quartr_document(item, f"response.data[{index}]")
        for index, item in enumerate(data)
    )
    return QuartrTranscriptPage(documents=documents, next_cursor=next_cursor)


@dataclass(frozen=True, slots=True)
class QuartrRevision:
    document_id: int
    previous_revision_id: str
    current_revision_id: str


def detect_quartr_revisions(
    previous: tuple[QuartrTranscriptDocument, ...],
    current: tuple[QuartrTranscriptDocument, ...],
) -> tuple[QuartrRevision, ...]:
    """Compare two retrieval snapshots without treating newly discovered documents as revisions."""

    previous_by_id = _unique_by(previous, lambda item: item.document_id, "Quartr document_id")
    current_by_id = _unique_by(current, lambda item: item.document_id, "Quartr document_id")
    revisions: list[QuartrRevision] = []
    for document_id in sorted(previous_by_id.keys() & current_by_id.keys()):
        before = previous_by_id[document_id]
        after = current_by_id[document_id]
        if (before.company_id, before.event_id) != (after.company_id, after.event_id):
            raise VendorContractError("Quartr document identity changed across retrievals")
        if after.updated_at < before.updated_at:
            raise VendorContractError("Quartr updatedAt regressed across retrievals")
        if after.updated_at == before.updated_at:
            if after != before:
                raise VendorContractError("Quartr document changed without an updatedAt change")
            continue
        revisions.append(
            QuartrRevision(
                document_id=document_id,
                previous_revision_id=before.revision_id,
                current_revision_id=after.revision_id,
            )
        )
    return tuple(revisions)


@dataclass(frozen=True, slots=True)
class IntrinioSecurityIdentity:
    security_id: str
    company_id: str
    ticker: str
    composite_ticker: str | None
    figi: str | None
    composite_figi: str | None
    share_class_figi: str | None
    primary_listing: bool


def _parse_intrinio_security(value: object, path: str) -> IntrinioSecurityIdentity:
    record = _object(value, path)
    return IntrinioSecurityIdentity(
        security_id=_string(_field(record, "id", path), f"{path}.id"),
        company_id=_string(_field(record, "company_id", path), f"{path}.company_id"),
        ticker=_string(_field(record, "ticker", path), f"{path}.ticker"),
        composite_ticker=_optional_string(
            record.get("composite_ticker"), f"{path}.composite_ticker"
        ),
        figi=_optional_string(record.get("figi"), f"{path}.figi"),
        composite_figi=_optional_string(record.get("composite_figi"), f"{path}.composite_figi"),
        share_class_figi=_optional_string(
            record.get("share_class_figi"), f"{path}.share_class_figi"
        ),
        primary_listing=_boolean(
            _field(record, "primary_listing", path), f"{path}.primary_listing"
        ),
    )


@dataclass(frozen=True, slots=True)
class IntrinioAdjustedDailyPrice:
    price_date: date
    adjusted_open: float
    adjusted_high: float
    adjusted_low: float
    adjusted_close: float
    adjusted_volume: float
    adjustment_factor: float
    split_ratio: float | None
    dividend: float | None

    def __post_init__(self) -> None:
        tolerance = 1e-9 * max(1.0, abs(self.adjusted_high))
        if self.adjusted_low > self.adjusted_high + tolerance:
            raise VendorContractError("adjusted low exceeds adjusted high")
        if self.adjusted_open < self.adjusted_low - tolerance or self.adjusted_open > (
            self.adjusted_high + tolerance
        ):
            raise VendorContractError("adjusted open is outside the adjusted low/high range")
        if self.adjusted_close < self.adjusted_low - tolerance or self.adjusted_close > (
            self.adjusted_high + tolerance
        ):
            raise VendorContractError("adjusted close is outside the adjusted low/high range")
        if self.adjustment_factor <= 0:
            raise VendorContractError("adjustment factor must be positive")


def _parse_intrinio_price(value: object, path: str) -> IntrinioAdjustedDailyPrice:
    record = _object(value, path)
    if _string(_field(record, "frequency", path), f"{path}.frequency") != "daily":
        raise VendorContractError(f"{path}.frequency must be daily")
    if _boolean(_field(record, "intraperiod", path), f"{path}.intraperiod"):
        raise VendorContractError(f"{path} must be a completed daily price")
    return IntrinioAdjustedDailyPrice(
        price_date=_date(_field(record, "date", path), f"{path}.date"),
        adjusted_open=_number(_field(record, "adj_open", path), f"{path}.adj_open", minimum=0),
        adjusted_high=_number(_field(record, "adj_high", path), f"{path}.adj_high", minimum=0),
        adjusted_low=_number(_field(record, "adj_low", path), f"{path}.adj_low", minimum=0),
        adjusted_close=_number(
            _field(record, "adj_close", path), f"{path}.adj_close", minimum=0
        ),
        adjusted_volume=_number(
            _field(record, "adj_volume", path), f"{path}.adj_volume", minimum=0
        ),
        adjustment_factor=_number(_field(record, "factor", path), f"{path}.factor"),
        split_ratio=_optional_number(record.get("split_ratio"), f"{path}.split_ratio", minimum=0),
        dividend=_optional_number(record.get("dividend"), f"{path}.dividend", minimum=0),
    )


@dataclass(frozen=True, slots=True)
class IntrinioPricePage:
    prices: tuple[IntrinioAdjustedDailyPrice, ...]
    security: IntrinioSecurityIdentity
    next_page: str | None


def parse_intrinio_price_page(payload: Mapping[str, object]) -> IntrinioPricePage:
    """Validate adjusted completed daily bars and the resolved stable security identity."""

    raw_prices = _array(_field(payload, "stock_prices", "response"), "response.stock_prices")
    next_page = _optional_string(payload.get("next_page"), "response.next_page")
    return IntrinioPricePage(
        prices=tuple(
            _parse_intrinio_price(item, f"response.stock_prices[{index}]")
            for index, item in enumerate(raw_prices)
        ),
        security=_parse_intrinio_security(
            _field(payload, "security", "response"), "response.security"
        ),
        next_page=next_page,
    )


@dataclass(frozen=True, slots=True)
class IntrinioEpsSurprise:
    surprise_id: str
    fiscal_year: int
    fiscal_quarter: str
    actual_reported_date: date
    actual_reported_time: str
    actual_reported_code: str
    eps_actual: float
    eps_mean_estimate: float
    eps_amount_diff: float
    eps_percent_diff: float
    estimate_count: int
    estimate_std_dev: float


def _parse_intrinio_eps_surprise(value: object, path: str) -> IntrinioEpsSurprise:
    record = _object(value, path)
    code = _string(_field(record, "actual_reported_code", path), f"{path}.actual_reported_code")
    if code not in _EARNINGS_RELEASE_CODES:
        raise VendorContractError(f"{path}.actual_reported_code is unsupported")
    return IntrinioEpsSurprise(
        surprise_id=_string(_field(record, "id", path), f"{path}.id"),
        fiscal_year=_integral_number(
            _field(record, "fiscal_year", path), f"{path}.fiscal_year", minimum=1900
        ),
        fiscal_quarter=_string(
            _field(record, "fiscal_quarter", path), f"{path}.fiscal_quarter"
        ),
        actual_reported_date=_date(
            _field(record, "actual_reported_date", path), f"{path}.actual_reported_date"
        ),
        actual_reported_time=_string(
            _field(record, "actual_reported_time", path), f"{path}.actual_reported_time"
        ),
        actual_reported_code=code,
        eps_actual=_number(_field(record, "eps_actual", path), f"{path}.eps_actual"),
        eps_mean_estimate=_number(
            _field(record, "eps_mean_estimate", path), f"{path}.eps_mean_estimate"
        ),
        eps_amount_diff=_number(
            _field(record, "eps_amount_diff", path), f"{path}.eps_amount_diff"
        ),
        eps_percent_diff=_number(
            _field(record, "eps_percent_diff", path), f"{path}.eps_percent_diff"
        ),
        estimate_count=_integral_number(
            _field(record, "eps_count_estimate", path),
            f"{path}.eps_count_estimate",
            minimum=1,
        ),
        estimate_std_dev=_number(
            _field(record, "eps_std_dev_estimate", path),
            f"{path}.eps_std_dev_estimate",
            minimum=0,
        ),
    )


@dataclass(frozen=True, slots=True)
class IntrinioEpsPage:
    surprises: tuple[IntrinioEpsSurprise, ...]
    security: IntrinioSecurityIdentity
    next_page: str | None


def parse_intrinio_eps_page(payload: Mapping[str, object]) -> IntrinioEpsPage:
    """Validate the point-in-time control fields documented by Intrinio/Zacks."""

    raw_surprises = _array(
        _field(payload, "eps_surprises", "response"), "response.eps_surprises"
    )
    return IntrinioEpsPage(
        surprises=tuple(
            _parse_intrinio_eps_surprise(item, f"response.eps_surprises[{index}]")
            for index, item in enumerate(raw_surprises)
        ),
        security=_parse_intrinio_security(
            _field(payload, "security", "response"), "response.security"
        ),
        next_page=_optional_string(payload.get("next_page"), "response.next_page"),
    )


def _unique_by(items: tuple[Any, ...], key: Callable[[Any], object], name: str) -> dict[Any, Any]:
    result: dict[Any, Any] = {}
    for item in items:
        item_key = key(item)
        if item_key in result:
            raise PaginationError(f"duplicate {name} {item_key!r}")
        result[item_key] = item
    return result


def _ensure_param_absent(request: HttpRequest, name: str) -> None:
    if any(key == name for key, _ in request.params):
        raise ValueError(f"initial request must not define pagination parameter {name!r}")


@dataclass(frozen=True, slots=True)
class QuartrTranscriptCollection:
    documents: tuple[QuartrTranscriptDocument, ...]
    page_count: int
    source_pages: tuple[FetchedJsonObject, ...]


def fetch_quartr_transcripts(
    client: JsonHttpClient,
    request: HttpRequest,
    *,
    maximum_pages: int = 10_000,
) -> QuartrTranscriptCollection:
    """Fetch all Quartr cursor pages, rejecting loops and duplicate documents."""

    _ensure_param_absent(request, "cursor")
    if maximum_pages < 1:
        raise ValueError("maximum_pages must be positive")
    cursor = 0
    seen_cursors: set[int] = set()
    documents: list[QuartrTranscriptDocument] = []
    source_pages: list[FetchedJsonObject] = []
    seen_documents: set[int] = set()
    page_count = 0
    while True:
        if cursor in seen_cursors:
            raise PaginationError(f"Quartr cursor repeated: {cursor}")
        seen_cursors.add(cursor)
        fetched = client.get(request.with_param("cursor", str(cursor)))
        source_pages.append(fetched)
        page = parse_quartr_transcript_page(fetched.payload)
        page_count += 1
        for document in page.documents:
            if document.document_id in seen_documents:
                raise PaginationError(f"duplicate Quartr document_id {document.document_id}")
            seen_documents.add(document.document_id)
            documents.append(document)
        if page.next_cursor is None:
            return QuartrTranscriptCollection(
                tuple(documents), page_count, tuple(source_pages)
            )
        if page_count >= maximum_pages:
            raise PaginationError("Quartr pagination exceeded maximum_pages")
        cursor = page.next_cursor


@dataclass(frozen=True, slots=True)
class IntrinioPriceCollection:
    prices: tuple[IntrinioAdjustedDailyPrice, ...]
    security: IntrinioSecurityIdentity
    page_count: int
    source_pages: tuple[FetchedJsonObject, ...]


def fetch_intrinio_prices(
    client: JsonHttpClient,
    request: HttpRequest,
    *,
    maximum_pages: int = 10_000,
) -> IntrinioPriceCollection:
    """Fetch all Intrinio price pages while preserving one resolved security identity."""

    _ensure_param_absent(request, "next_page")
    pages, source_pages = _fetch_intrinio_pages(
        client,
        request,
        parse_page=parse_intrinio_price_page,
        maximum_pages=maximum_pages,
    )
    first = pages[0]
    prices = tuple(price for page in pages for price in page.prices)
    _unique_by(prices, lambda item: item.price_date, "Intrinio price date")
    return IntrinioPriceCollection(
        prices, first.security, len(pages), source_pages
    )


@dataclass(frozen=True, slots=True)
class IntrinioEpsCollection:
    surprises: tuple[IntrinioEpsSurprise, ...]
    security: IntrinioSecurityIdentity
    page_count: int
    source_pages: tuple[FetchedJsonObject, ...]


def fetch_intrinio_eps_surprises(
    client: JsonHttpClient,
    request: HttpRequest,
    *,
    maximum_pages: int = 10_000,
) -> IntrinioEpsCollection:
    """Fetch all Intrinio/Zacks pages and reject duplicate surprise records."""

    _ensure_param_absent(request, "next_page")
    pages, source_pages = _fetch_intrinio_pages(
        client,
        request,
        parse_page=parse_intrinio_eps_page,
        maximum_pages=maximum_pages,
    )
    first = pages[0]
    surprises = tuple(item for page in pages for item in page.surprises)
    _unique_by(surprises, lambda item: item.surprise_id, "Intrinio surprise ID")
    return IntrinioEpsCollection(
        surprises, first.security, len(pages), source_pages
    )


def _fetch_intrinio_pages(
    client: JsonHttpClient,
    request: HttpRequest,
    *,
    parse_page: Callable[[Mapping[str, object]], Any],
    maximum_pages: int,
) -> tuple[tuple[Any, ...], tuple[FetchedJsonObject, ...]]:
    if maximum_pages < 1:
        raise ValueError("maximum_pages must be positive")
    pages: list[Any] = []
    source_pages: list[FetchedJsonObject] = []
    cursor: str | None = None
    seen_cursors: set[str] = set()
    expected_security: IntrinioSecurityIdentity | None = None
    while True:
        fetched = client.get(request.with_param("next_page", cursor))
        source_pages.append(fetched)
        page = parse_page(fetched.payload)
        pages.append(page)
        if expected_security is None:
            expected_security = page.security
        elif page.security != expected_security:
            raise PaginationError("Intrinio security identity changed across pages")
        if page.next_page is None:
            return tuple(pages), tuple(source_pages)
        if page.next_page in seen_cursors:
            raise PaginationError(f"Intrinio next_page repeated: {page.next_page!r}")
        seen_cursors.add(page.next_page)
        if len(pages) >= maximum_pages:
            raise PaginationError("Intrinio pagination exceeded maximum_pages")
        cursor = page.next_page
