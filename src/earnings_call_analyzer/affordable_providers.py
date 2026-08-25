"""Offline-testable contracts for Alpaca historical bars and SEC filing metadata."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from urllib.parse import urlsplit
from uuid import UUID

from earnings_call_analyzer.commercial_providers import (
    FetchedJsonObject,
    HttpRequest,
    JsonHttpClient,
    PaginationError,
    VendorContractError,
)
from earnings_call_analyzer.domain import parse_timestamp

_ALPACA_BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"
_ALPACA_REQUIRED_PARAMS = {
    "adjustment": "all",
    "currency": "USD",
    "feed": "sip",
    "sort": "asc",
    "timeframe": "1Day",
}
_ALPACA_ALLOWED_PARAMS = frozenset(
    {
        "adjustment",
        "asof",
        "currency",
        "end",
        "feed",
        "limit",
        "sort",
        "start",
        "symbols",
        "timeframe",
    }
)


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


def _number(value: object, path: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VendorContractError(f"{path} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise VendorContractError(f"{path} must be a finite number")
    if minimum is not None and result < minimum:
        raise VendorContractError(f"{path} must be at least {minimum}")
    return result


def _integer(value: object, path: str, *, minimum: int | None = None) -> int:
    if type(value) is not int:
        raise VendorContractError(f"{path} must be an integer")
    if minimum is not None and value < minimum:
        raise VendorContractError(f"{path} must be at least {minimum}")
    return value


def _flag(value: object, path: str) -> bool:
    if value not in (0, 1) or isinstance(value, bool):
        raise VendorContractError(f"{path} must be 0 or 1")
    return bool(value)


def _timestamp(value: object, path: str) -> datetime:
    try:
        return parse_timestamp(_string(value, path), field=path)
    except ValueError as exc:
        raise VendorContractError(str(exc)) from exc


def _date(value: object, path: str) -> date:
    try:
        return date.fromisoformat(_string(value, path))
    except ValueError as exc:
        raise VendorContractError(f"{path} must be an ISO-8601 date") from exc


def _optional_date(value: object, path: str) -> date | None:
    if value == "" or value is None:
        return None
    return _date(value, path)


def _unique_params(request: HttpRequest) -> dict[str, str]:
    params: dict[str, str] = {}
    for name, value in request.params:
        if name in params:
            raise ValueError(f"provider request repeats parameter {name!r}")
        params[name] = value
    return params


def validate_alpaca_daily_bar_request(request: HttpRequest) -> tuple[str, ...]:
    """Require explicit adjusted SIP daily-bar semantics before any transport is called."""

    if request.url != _ALPACA_BARS_URL:
        raise ValueError(f"Alpaca historical bars request must use {_ALPACA_BARS_URL}")
    params = _unique_params(request)
    unknown = set(params) - _ALPACA_ALLOWED_PARAMS
    if unknown:
        raise ValueError(f"unsupported Alpaca request parameters: {sorted(unknown)}")
    for name, expected in _ALPACA_REQUIRED_PARAMS.items():
        if params.get(name) != expected:
            raise ValueError(f"Alpaca request requires {name}={expected}")
    for name in ("asof", "end", "start", "symbols"):
        if name not in params:
            raise ValueError(f"Alpaca request requires parameter {name}")
    start = _date(params["start"], "request.start")
    end = _date(params["end"], "request.end")
    _date(params["asof"], "request.asof")
    if start > end:
        raise ValueError("Alpaca request start must not follow end")
    symbols = tuple(params["symbols"].split(","))
    if not symbols or any(not symbol or symbol != symbol.upper() for symbol in symbols):
        raise ValueError("Alpaca request symbols must be non-empty uppercase values")
    if tuple(sorted(set(symbols))) != symbols:
        raise ValueError("Alpaca request symbols must be sorted and unique")
    if "limit" in params:
        try:
            limit = int(params["limit"])
        except ValueError as exc:
            raise ValueError("Alpaca request limit must be an integer") from exc
        if not 1 <= limit <= 10_000:
            raise ValueError("Alpaca request limit must be between 1 and 10000")
    return symbols


@dataclass(frozen=True, slots=True)
class AlpacaAdjustedDailyBar:
    symbol: str
    timestamp: datetime
    adjusted_open: float
    adjusted_high: float
    adjusted_low: float
    adjusted_close: float
    adjusted_volume: float
    trade_count: int
    adjusted_vwap: float

    def __post_init__(self) -> None:
        if self.symbol != self.symbol.upper() or not self.symbol:
            raise VendorContractError("Alpaca bar symbol must be uppercase")
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise VendorContractError("Alpaca bar timestamp must be timezone-aware")
        for name in (
            "adjusted_open",
            "adjusted_high",
            "adjusted_low",
            "adjusted_close",
            "adjusted_vwap",
        ):
            if getattr(self, name) <= 0:
                raise VendorContractError(f"Alpaca {name} must be positive")
        tolerance = 1e-9 * max(1.0, abs(self.adjusted_high))
        if self.adjusted_low > self.adjusted_high + tolerance:
            raise VendorContractError("Alpaca adjusted low exceeds adjusted high")
        for name in ("adjusted_open", "adjusted_close", "adjusted_vwap"):
            value = getattr(self, name)
            if value < self.adjusted_low - tolerance or value > self.adjusted_high + tolerance:
                raise VendorContractError(f"Alpaca {name} is outside the adjusted range")


def _parse_alpaca_bar(value: object, symbol: str, path: str) -> AlpacaAdjustedDailyBar:
    record = _object(value, path)
    return AlpacaAdjustedDailyBar(
        symbol=symbol,
        timestamp=_timestamp(_field(record, "t", path), f"{path}.t"),
        adjusted_open=_number(_field(record, "o", path), f"{path}.o", minimum=0.0),
        adjusted_high=_number(_field(record, "h", path), f"{path}.h", minimum=0.0),
        adjusted_low=_number(_field(record, "l", path), f"{path}.l", minimum=0.0),
        adjusted_close=_number(_field(record, "c", path), f"{path}.c", minimum=0.0),
        adjusted_volume=_number(_field(record, "v", path), f"{path}.v", minimum=0.0),
        trade_count=_integer(_field(record, "n", path), f"{path}.n", minimum=0),
        adjusted_vwap=_number(_field(record, "vw", path), f"{path}.vw", minimum=0.0),
    )


@dataclass(frozen=True, slots=True)
class AlpacaBarPage:
    bars: tuple[AlpacaAdjustedDailyBar, ...]
    next_page_token: str | None
    currency: str


def parse_alpaca_bar_page(payload: Mapping[str, object]) -> AlpacaBarPage:
    raw_bars = _object(_field(payload, "bars", "response"), "response.bars")
    currency = _string(_field(payload, "currency", "response"), "response.currency")
    if currency != "USD":
        raise VendorContractError("response.currency must be USD")
    bars: list[AlpacaAdjustedDailyBar] = []
    for symbol, values in raw_bars.items():
        checked_symbol = _string(symbol, "response.bars symbol")
        if checked_symbol != checked_symbol.upper():
            raise VendorContractError("response.bars symbols must be uppercase")
        bars.extend(
            _parse_alpaca_bar(item, checked_symbol, f"response.bars.{checked_symbol}[{index}]")
            for index, item in enumerate(_array(values, f"response.bars.{checked_symbol}"))
        )
    return AlpacaBarPage(
        bars=tuple(bars),
        next_page_token=_optional_string(
            payload.get("next_page_token"), "response.next_page_token"
        ),
        currency=currency,
    )


@dataclass(frozen=True, slots=True)
class AlpacaBarCollection:
    bars: tuple[AlpacaAdjustedDailyBar, ...]
    page_count: int
    source_pages: tuple[FetchedJsonObject, ...]


def fetch_alpaca_adjusted_daily_bars(
    client: JsonHttpClient,
    request: HttpRequest,
    *,
    maximum_pages: int = 10_000,
) -> AlpacaBarCollection:
    expected_symbols = set(validate_alpaca_daily_bar_request(request))
    if maximum_pages < 1:
        raise ValueError("maximum_pages must be positive")
    if any(name == "page_token" for name, _ in request.params):
        raise ValueError("initial Alpaca request must not define page_token")
    bars: list[AlpacaAdjustedDailyBar] = []
    pages: list[FetchedJsonObject] = []
    seen_tokens: set[str] = set()
    seen_bars: set[tuple[str, datetime]] = set()
    token: str | None = None
    while True:
        fetched = client.get(request.with_param("page_token", token))
        page = parse_alpaca_bar_page(fetched.payload)
        pages.append(fetched)
        for bar in page.bars:
            if bar.symbol not in expected_symbols:
                raise VendorContractError(f"Alpaca returned unrequested symbol {bar.symbol!r}")
            key = (bar.symbol, bar.timestamp)
            if key in seen_bars:
                raise PaginationError(
                    f"duplicate Alpaca bar {bar.symbol} {bar.timestamp.isoformat()}"
                )
            seen_bars.add(key)
            bars.append(bar)
        if page.next_page_token is None:
            return AlpacaBarCollection(tuple(bars), len(pages), tuple(pages))
        if page.next_page_token in seen_tokens:
            raise PaginationError(f"Alpaca page token repeated: {page.next_page_token!r}")
        seen_tokens.add(page.next_page_token)
        if len(pages) >= maximum_pages:
            raise PaginationError("Alpaca pagination exceeded maximum_pages")
        token = page.next_page_token


@dataclass(frozen=True, slots=True)
class AlpacaAssetIdentity:
    asset_id: str
    asset_class: str
    exchange: str
    symbol: str
    name: str
    status: str


def parse_alpaca_asset(payload: Mapping[str, object]) -> AlpacaAssetIdentity:
    asset_id = _string(_field(payload, "id", "response"), "response.id")
    try:
        UUID(asset_id)
    except ValueError as exc:
        raise VendorContractError("response.id must be a UUID") from exc
    asset_class = _string(_field(payload, "class", "response"), "response.class")
    if asset_class != "us_equity":
        raise VendorContractError("response.class must be us_equity")
    symbol = _string(_field(payload, "symbol", "response"), "response.symbol")
    if symbol != symbol.upper():
        raise VendorContractError("response.symbol must be uppercase")
    status = _string(_field(payload, "status", "response"), "response.status")
    if status not in {"active", "inactive"}:
        raise VendorContractError("response.status must be active or inactive")
    return AlpacaAssetIdentity(
        asset_id=asset_id,
        asset_class=asset_class,
        exchange=_string(_field(payload, "exchange", "response"), "response.exchange"),
        symbol=symbol,
        name=_string(_field(payload, "name", "response"), "response.name"),
        status=status,
    )


def _normalized_cik(value: object, path: str) -> str:
    if isinstance(value, int) and not isinstance(value, bool):
        digits = str(value)
    else:
        digits = _string(value, path)
    if not digits.isdigit() or len(digits) > 10:
        raise VendorContractError(f"{path} must be a CIK with at most 10 digits")
    return digits.zfill(10)


def _accession(value: object, path: str) -> str:
    result = _string(value, path)
    pieces = result.split("-")
    if (
        len(pieces) != 3
        or len(pieces[0]) != 10
        or len(pieces[1]) != 2
        or len(pieces[2]) != 6
        or not all(piece.isdigit() for piece in pieces)
    ):
        raise VendorContractError(f"{path} has an invalid accession format")
    return result


@dataclass(frozen=True, slots=True)
class SecFilingMetadata:
    company_id: str
    accession: str
    filing_date: date
    report_date: date | None
    accepted_at: datetime
    form_type: str
    primary_document: str
    is_xbrl: bool
    is_inline_xbrl: bool

    @property
    def archive_url(self) -> str:
        cik_without_zeroes = str(int(self.company_id))
        accession_without_hyphens = self.accession.replace("-", "")
        return (
            f"https://www.sec.gov/Archives/edgar/data/{cik_without_zeroes}/"
            f"{accession_without_hyphens}/{self.primary_document}"
        )

    def __post_init__(self) -> None:
        _normalized_cik(self.company_id, "filing.company_id")
        _accession(self.accession, "filing.accession")
        if self.accepted_at.tzinfo is None or self.accepted_at.utcoffset() is None:
            raise VendorContractError("filing.accepted_at must be timezone-aware")
        if self.report_date is not None and self.report_date > self.filing_date:
            raise VendorContractError("filing.report_date cannot follow filing_date")
        parsed = urlsplit(self.primary_document)
        if (
            parsed.scheme
            or parsed.netloc
            or "/" in self.primary_document
            or "\\" in self.primary_document
            or ".." in self.primary_document
        ):
            raise VendorContractError("filing.primary_document must be a safe file name")


@dataclass(frozen=True, slots=True)
class SecCompanySubmissions:
    company_id: str
    entity_name: str
    ticker_exchange_pairs: tuple[tuple[str, str], ...]
    filings: tuple[SecFilingMetadata, ...]


def parse_sec_submissions_recent(
    payload: Mapping[str, object],
    *,
    accepted_forms: frozenset[str] | None = None,
) -> SecCompanySubmissions:
    if accepted_forms is not None and (
        not accepted_forms
        or any(not isinstance(form, str) or not form for form in accepted_forms)
    ):
        raise ValueError("accepted_forms must contain non-empty strings")
    company_id = _normalized_cik(_field(payload, "cik", "response"), "response.cik")
    tickers = _array(_field(payload, "tickers", "response"), "response.tickers")
    exchanges = _array(_field(payload, "exchanges", "response"), "response.exchanges")
    if len(tickers) != len(exchanges):
        raise VendorContractError("SEC ticker and exchange arrays must have equal lengths")
    pairs = tuple(
        (
            _string(ticker, f"response.tickers[{index}]").upper(),
            _string(exchanges[index], f"response.exchanges[{index}]"),
        )
        for index, ticker in enumerate(tickers)
    )
    filings = _object(_field(payload, "filings", "response"), "response.filings")
    recent = _object(_field(filings, "recent", "response.filings"), "response.filings.recent")
    fields = {
        "accessionNumber": _array(
            _field(recent, "accessionNumber", "response.filings.recent"),
            "response.filings.recent.accessionNumber",
        ),
        "acceptanceDateTime": _array(
            _field(recent, "acceptanceDateTime", "response.filings.recent"),
            "response.filings.recent.acceptanceDateTime",
        ),
        "filingDate": _array(
            _field(recent, "filingDate", "response.filings.recent"),
            "response.filings.recent.filingDate",
        ),
        "form": _array(
            _field(recent, "form", "response.filings.recent"),
            "response.filings.recent.form",
        ),
        "isInlineXBRL": _array(
            _field(recent, "isInlineXBRL", "response.filings.recent"),
            "response.filings.recent.isInlineXBRL",
        ),
        "isXBRL": _array(
            _field(recent, "isXBRL", "response.filings.recent"),
            "response.filings.recent.isXBRL",
        ),
        "primaryDocument": _array(
            _field(recent, "primaryDocument", "response.filings.recent"),
            "response.filings.recent.primaryDocument",
        ),
        "reportDate": _array(
            _field(recent, "reportDate", "response.filings.recent"),
            "response.filings.recent.reportDate",
        ),
    }
    lengths = {len(values) for values in fields.values()}
    if len(lengths) != 1:
        raise VendorContractError("SEC recent filing arrays must have equal lengths")
    parsed_filings: list[SecFilingMetadata] = []
    seen_accessions: set[str] = set()
    for index in range(next(iter(lengths), 0)):
        path = f"response.filings.recent[{index}]"
        accession = _accession(fields["accessionNumber"][index], f"{path}.accessionNumber")
        if accession in seen_accessions:
            raise VendorContractError(f"duplicate SEC accession {accession!r}")
        seen_accessions.add(accession)
        form_type = _string(fields["form"][index], f"{path}.form")
        if accepted_forms is not None and form_type not in accepted_forms:
            continue
        parsed_filings.append(
            SecFilingMetadata(
                company_id=company_id,
                accession=accession,
                filing_date=_date(fields["filingDate"][index], f"{path}.filingDate"),
                report_date=_optional_date(fields["reportDate"][index], f"{path}.reportDate"),
                accepted_at=_timestamp(
                    fields["acceptanceDateTime"][index], f"{path}.acceptanceDateTime"
                ),
                form_type=form_type,
                primary_document=_string(
                    fields["primaryDocument"][index], f"{path}.primaryDocument"
                ),
                is_xbrl=_flag(fields["isXBRL"][index], f"{path}.isXBRL"),
                is_inline_xbrl=_flag(
                    fields["isInlineXBRL"][index], f"{path}.isInlineXBRL"
                ),
            )
        )
    return SecCompanySubmissions(
        company_id=company_id,
        entity_name=_string(_field(payload, "name", "response"), "response.name"),
        ticker_exchange_pairs=pairs,
        filings=tuple(parsed_filings),
    )


@dataclass(frozen=True, slots=True)
class SecXbrlDurationFact:
    company_id: str
    taxonomy: str
    metric: str
    unit: str
    start: date
    end: date
    value: float
    accession: str
    fiscal_year: int
    fiscal_period: str
    form_type: str
    filed: date
    frame: str | None


def parse_sec_xbrl_duration_facts(
    payload: Mapping[str, object],
    *,
    taxonomy: str,
    metric: str,
    unit: str,
) -> tuple[SecXbrlDurationFact, ...]:
    company_id = _normalized_cik(_field(payload, "cik", "response"), "response.cik")
    facts = _object(_field(payload, "facts", "response"), "response.facts")
    taxonomy_record = _object(
        _field(facts, taxonomy, "response.facts"), f"response.facts.{taxonomy}"
    )
    metric_record = _object(
        _field(taxonomy_record, metric, f"response.facts.{taxonomy}"),
        f"response.facts.{taxonomy}.{metric}",
    )
    units = _object(
        _field(metric_record, "units", f"response.facts.{taxonomy}.{metric}"),
        f"response.facts.{taxonomy}.{metric}.units",
    )
    values = _array(
        _field(units, unit, f"response.facts.{taxonomy}.{metric}.units"),
        f"response.facts.{taxonomy}.{metric}.units.{unit}",
    )
    result: list[SecXbrlDurationFact] = []
    seen_contexts: set[tuple[str, date, date]] = set()
    for index, item in enumerate(values):
        path = f"response.facts.{taxonomy}.{metric}.units.{unit}[{index}]"
        record = _object(item, path)
        start = _date(_field(record, "start", path), f"{path}.start")
        end = _date(_field(record, "end", path), f"{path}.end")
        if start >= end:
            raise VendorContractError(f"{path} must have start before end")
        accession = _accession(_field(record, "accn", path), f"{path}.accn")
        context = (accession, start, end)
        if context in seen_contexts:
            raise VendorContractError(f"duplicate SEC XBRL context {context!r}")
        seen_contexts.add(context)
        fiscal_period = _string(_field(record, "fp", path), f"{path}.fp")
        result.append(
            SecXbrlDurationFact(
                company_id=company_id,
                taxonomy=taxonomy,
                metric=metric,
                unit=unit,
                start=start,
                end=end,
                value=_number(_field(record, "val", path), f"{path}.val"),
                accession=accession,
                fiscal_year=_integer(_field(record, "fy", path), f"{path}.fy", minimum=1900),
                fiscal_period=fiscal_period,
                form_type=_string(_field(record, "form", path), f"{path}.form"),
                filed=_date(_field(record, "filed", path), f"{path}.filed"),
                frame=_optional_string(record.get("frame"), f"{path}.frame"),
            )
        )
    return tuple(result)


@dataclass(frozen=True, slots=True)
class SecPointInTimeFact:
    fact: SecXbrlDurationFact
    filing: SecFilingMetadata


def join_sec_facts_to_filings(
    submissions: SecCompanySubmissions,
    facts: tuple[SecXbrlDurationFact, ...],
) -> tuple[SecPointInTimeFact, ...]:
    filing_by_accession = {filing.accession: filing for filing in submissions.filings}
    result: list[SecPointInTimeFact] = []
    for fact in facts:
        if fact.company_id != submissions.company_id:
            raise VendorContractError("SEC XBRL fact company does not match submissions company")
        if fact.accession not in filing_by_accession:
            raise VendorContractError(
                f"SEC XBRL fact accession {fact.accession!r} has no filing metadata"
            )
        filing = filing_by_accession[fact.accession]
        if fact.form_type != filing.form_type or fact.filed != filing.filing_date:
            raise VendorContractError(
                f"SEC XBRL fact metadata disagrees for accession {fact.accession!r}"
            )
        result.append(SecPointInTimeFact(fact=fact, filing=filing))
    return tuple(result)
