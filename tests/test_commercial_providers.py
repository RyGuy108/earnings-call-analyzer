from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import pytest

from earnings_call_analyzer.commercial_providers import (
    HttpRequest,
    HttpResponse,
    JsonHttpClient,
    PaginationError,
    ProviderHttpError,
    RetryPolicy,
    VendorContractError,
    detect_quartr_revisions,
    fetch_intrinio_eps_surprises,
    fetch_intrinio_prices,
    fetch_quartr_transcripts,
    parse_intrinio_eps_page,
    parse_intrinio_price_page,
    parse_quartr_transcript_page,
)


class QueueTransport:
    def __init__(self, outcomes: list[HttpResponse | Exception]) -> None:
        self.outcomes = list(outcomes)
        self.requests: list[HttpRequest] = []

    def get(self, request: HttpRequest) -> HttpResponse:
        self.requests.append(request)
        if not self.outcomes:
            raise AssertionError("unexpected HTTP request")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _response(
    payload: object,
    *,
    status: int = 200,
    headers: dict[str, str] | None = None,
) -> HttpResponse:
    return HttpResponse(
        status_code=status,
        body=json.dumps(payload).encode("utf-8"),
        headers=headers or {},
    )


def _quartr_document(
    document_id: int = 101,
    *,
    company_id: int = 11,
    event_id: int = 21,
    updated_at: str = "2025-01-15T22:00:00Z",
) -> dict[str, object]:
    return {
        "fileUrl": f"https://vendor.test/transcripts/{document_id}.pdf",
        "id": document_id,
        "typeId": 7,
        "updatedAt": updated_at,
        "createdAt": "2025-01-15T21:00:00Z",
        "companyId": company_id,
        "eventId": event_id,
        "event": {
            "title": "Q4 2024 earnings call",
            "typeId": 26,
            "fiscalYear": 2024,
            "fiscalPeriod": "Q4",
            "language": "en",
            "date": "2025-01-15T20:00:00Z",
        },
    }


def _quartr_page(
    documents: list[dict[str, object]], next_cursor: int | None
) -> dict[str, object]:
    return {"data": documents, "pagination": {"nextCursor": next_cursor}}


def _security(*, security_id: str = "sec-1", company_id: str = "com-1") -> dict[str, object]:
    return {
        "id": security_id,
        "company_id": company_id,
        "ticker": "AAA",
        "composite_ticker": "AAA:US",
        "figi": "BBG000TEST01",
        "composite_figi": "BBG000TEST02",
        "share_class_figi": "BBG000TEST03",
        "primary_listing": True,
        "exchange_mic": "XNAS",
    }


def _price(price_date: str) -> dict[str, object]:
    return {
        "date": price_date,
        "intraperiod": False,
        "frequency": "daily",
        "adj_open": 100.0,
        "adj_high": 102.0,
        "adj_low": 99.0,
        "adj_close": 101.0,
        "adj_volume": 1_000_000.0,
        "factor": 1.0,
        "split_ratio": None,
        "dividend": 0.0,
    }


def _price_page(
    prices: list[dict[str, object]],
    next_page: str | None,
    *,
    security: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "stock_prices": prices,
        "security": security or _security(),
        "next_page": next_page,
    }


def _eps(surprise_id: str = "eps-1") -> dict[str, object]:
    return {
        "id": surprise_id,
        "fiscal_year": 2024,
        "fiscal_quarter": "Q4",
        "actual_reported_date": "2025-01-15",
        "actual_reported_time": "16:05:00",
        "actual_reported_code": "AMC",
        "eps_actual": 1.25,
        "eps_mean_estimate": 1.10,
        "eps_amount_diff": 0.15,
        "eps_percent_diff": 13.636,
        "eps_count_estimate": 12.0,
        "eps_std_dev_estimate": 0.04,
    }


def _eps_page(
    surprises: list[dict[str, object]], next_page: str | None
) -> dict[str, object]:
    return {
        "eps_surprises": surprises,
        "security": _security(),
        "next_page": next_page,
    }


def _client(transport: QueueTransport) -> JsonHttpClient:
    return JsonHttpClient(
        transport,
        retry_policy=RetryPolicy(
            max_attempts=5,
            base_delay_seconds=1.0,
            maximum_delay_seconds=5.0,
        ),
        sleeper=lambda _: None,
    )


def test_http_client_retries_rate_limits_transport_errors_and_server_errors() -> None:
    transport = QueueTransport(
        [
            _response({"message": "limited"}, status=429, headers={"Retry-After": "2"}),
            TimeoutError("synthetic timeout"),
            _response({"message": "busy"}, status=503),
            _response({"data": "ok"}),
        ]
    )
    delays: list[float] = []
    client = JsonHttpClient(
        transport,
        retry_policy=RetryPolicy(
            max_attempts=5,
            base_delay_seconds=1.0,
            maximum_delay_seconds=5.0,
        ),
        sleeper=delays.append,
    )

    fetched = client.get(HttpRequest("https://vendor.test/data"))

    assert fetched.payload == {"data": "ok"}
    assert fetched.body == b'{"data": "ok"}'
    assert delays == [2.0, 2.0, 4.0]
    assert len(transport.requests) == 4


def test_http_client_does_not_retry_permission_errors_or_expose_headers() -> None:
    transport = QueueTransport([_response({"message": "forbidden"}, status=403)])
    request = HttpRequest(
        "https://vendor.test/data",
        headers=(("x-api-key", "do-not-log-this"),),
    )

    with pytest.raises(ProviderHttpError, match="HTTP 403") as caught:
        _client(transport).get(request)

    assert len(transport.requests) == 1
    assert "do-not-log-this" not in str(caught.value)


@pytest.mark.parametrize("body", [b"not-json", b"[]", b'"scalar"'])
def test_http_client_rejects_malformed_or_non_object_json(body: bytes) -> None:
    transport = QueueTransport([HttpResponse(200, body, {})])

    with pytest.raises(VendorContractError):
        _client(transport).get(HttpRequest("https://vendor.test/data"))


def test_quartr_collection_follows_numeric_cursors() -> None:
    transport = QueueTransport(
        [
            _response(_quartr_page([_quartr_document(101)], 500)),
            _response(_quartr_page([_quartr_document(102)], None)),
        ]
    )

    collection = fetch_quartr_transcripts(
        _client(transport),
        HttpRequest(
            "https://api.quartr.com/public/v3/documents/transcripts",
            params=(("expand", "event"), ("direction", "asc")),
        ),
    )

    assert [item.document_id for item in collection.documents] == [101, 102]
    assert collection.page_count == 2
    assert len(collection.source_pages) == 2
    assert collection.source_pages[0].request_url == (
        "https://api.quartr.com/public/v3/documents/transcripts"
    )
    assert all(page.body for page in collection.source_pages)
    assert dict(transport.requests[0].params)["cursor"] == "0"
    assert dict(transport.requests[1].params)["cursor"] == "500"


def test_quartr_parser_rejects_missing_expanded_event_and_bad_timestamp_order() -> None:
    missing_event = _quartr_document()
    del missing_event["event"]
    with pytest.raises(VendorContractError, match="event is required"):
        parse_quartr_transcript_page(_quartr_page([missing_event], None))

    bad_order = _quartr_document(updated_at="2025-01-15T20:00:00Z")
    with pytest.raises(VendorContractError, match="updatedAt"):
        parse_quartr_transcript_page(_quartr_page([bad_order], None))


def test_quartr_collection_rejects_duplicate_records_and_cursor_loops() -> None:
    duplicate_transport = QueueTransport(
        [
            _response(_quartr_page([_quartr_document(101)], 1)),
            _response(_quartr_page([_quartr_document(101)], None)),
        ]
    )
    with pytest.raises(PaginationError, match="duplicate Quartr document_id"):
        fetch_quartr_transcripts(
            _client(duplicate_transport), HttpRequest("https://vendor.test/transcripts")
        )

    loop_transport = QueueTransport([_response(_quartr_page([], 0))])
    with pytest.raises(PaginationError, match="cursor repeated"):
        fetch_quartr_transcripts(
            _client(loop_transport), HttpRequest("https://vendor.test/transcripts")
        )


def test_quartr_revision_detection_requires_monotonic_explicit_updates() -> None:
    before = parse_quartr_transcript_page(
        _quartr_page([_quartr_document(updated_at="2025-01-15T22:00:00Z")], None)
    ).documents
    after = parse_quartr_transcript_page(
        _quartr_page([_quartr_document(updated_at="2025-01-16T09:00:00Z")], None)
    ).documents

    revisions = detect_quartr_revisions(before, after)

    assert len(revisions) == 1
    assert revisions[0].document_id == 101
    assert revisions[0].previous_revision_id != revisions[0].current_revision_id

    changed_without_timestamp = (replace(before[0], title="changed title"),)
    with pytest.raises(VendorContractError, match="without an updatedAt change"):
        detect_quartr_revisions(before, changed_without_timestamp)


def test_intrinio_price_collection_follows_tokens_and_keeps_identity_stable() -> None:
    transport = QueueTransport(
        [
            _response(_price_page([_price("2025-01-16")], "token-2")),
            _response(_price_page([_price("2025-01-15")], None)),
        ]
    )

    collection = fetch_intrinio_prices(
        _client(transport),
        HttpRequest("https://api-v2.intrinio.com/securities/sec-1/prices"),
    )

    assert [item.price_date.isoformat() for item in collection.prices] == [
        "2025-01-16",
        "2025-01-15",
    ]
    assert collection.security.security_id == "sec-1"
    assert len(collection.source_pages) == 2
    assert "next_page" not in dict(transport.requests[0].params)
    assert dict(transport.requests[1].params)["next_page"] == "token-2"


def test_intrinio_price_parser_rejects_missing_adjustments_and_unfinished_bars() -> None:
    missing_adjustment = _price("2025-01-16")
    del missing_adjustment["adj_close"]
    with pytest.raises(VendorContractError, match="adj_close is required"):
        parse_intrinio_price_page(_price_page([missing_adjustment], None))

    unfinished = _price("2025-01-16")
    unfinished["intraperiod"] = True
    with pytest.raises(VendorContractError, match="completed daily price"):
        parse_intrinio_price_page(_price_page([unfinished], None))


def test_intrinio_price_collection_rejects_duplicate_dates_and_identity_changes() -> None:
    duplicate_transport = QueueTransport(
        [
            _response(_price_page([_price("2025-01-16")], "next")),
            _response(_price_page([_price("2025-01-16")], None)),
        ]
    )
    with pytest.raises(PaginationError, match="duplicate Intrinio price date"):
        fetch_intrinio_prices(
            _client(duplicate_transport), HttpRequest("https://vendor.test/prices")
        )

    identity_transport = QueueTransport(
        [
            _response(_price_page([_price("2025-01-16")], "next")),
            _response(
                _price_page(
                    [_price("2025-01-15")],
                    None,
                    security=_security(security_id="sec-2"),
                )
            ),
        ]
    )
    with pytest.raises(PaginationError, match="identity changed"):
        fetch_intrinio_prices(
            _client(identity_transport), HttpRequest("https://vendor.test/prices")
        )


def test_intrinio_eps_parser_requires_point_in_time_control_fields() -> None:
    parsed = parse_intrinio_eps_page(_eps_page([_eps()], None))

    assert parsed.surprises[0].eps_mean_estimate == pytest.approx(1.10)
    assert parsed.surprises[0].estimate_count == 12
    assert parsed.surprises[0].actual_reported_code == "AMC"

    missing_estimate = _eps()
    del missing_estimate["eps_mean_estimate"]
    with pytest.raises(VendorContractError, match="eps_mean_estimate is required"):
        parse_intrinio_eps_page(_eps_page([missing_estimate], None))

    unsupported_time = _eps()
    unsupported_time["actual_reported_code"] = "UNKNOWN"
    with pytest.raises(VendorContractError, match="unsupported"):
        parse_intrinio_eps_page(_eps_page([unsupported_time], None))


def test_intrinio_eps_collection_rejects_duplicate_ids_and_cursor_loops() -> None:
    duplicate_transport = QueueTransport(
        [
            _response(_eps_page([_eps("eps-1")], "next")),
            _response(_eps_page([_eps("eps-1")], None)),
        ]
    )
    with pytest.raises(PaginationError, match="duplicate Intrinio surprise ID"):
        fetch_intrinio_eps_surprises(
            _client(duplicate_transport), HttpRequest("https://vendor.test/eps")
        )

    loop_transport = QueueTransport(
        [
            _response(_eps_page([], "same")),
            _response(_eps_page([], "same")),
        ]
    )
    with pytest.raises(PaginationError, match="next_page repeated"):
        fetch_intrinio_eps_surprises(
            _client(loop_transport), HttpRequest("https://vendor.test/eps")
        )


def test_vendor_parsers_allow_additive_fields_but_reject_missing_required_fields() -> None:
    payload: dict[str, Any] = _quartr_page([_quartr_document()], None)
    payload["future_additive_field"] = {"ignored": True}
    document = payload["data"][0]
    assert isinstance(document, dict)
    document["future_additive_field"] = "ignored"

    parsed = parse_quartr_transcript_page(payload)

    assert parsed.documents[0].document_id == 101
