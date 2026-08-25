"""Resumable fair-access acquisition for the public SEC periodic-filing pilot."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import ssl
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import certifi

from earnings_call_analyzer.affordable_providers import parse_sec_submissions_recent
from earnings_call_analyzer.domain import format_timestamp, parse_timestamp
from earnings_call_analyzer.sec_filing_pilot import (
    SecCompanyCandidate,
    SecFilingPilotSpec,
    audit_sec_filing_pilot,
    parse_sec_company_ticker_exchange,
    select_sec_filing_candidates,
)
from earnings_call_analyzer.sec_filings import (
    FilingTextEvent,
    build_filing_text_event,
    filing_text_event_to_dict,
)
from earnings_call_analyzer.storage import (
    archive_bytes,
    atomic_write_json,
    atomic_write_jsonl,
    sha256_file,
)

SEC_COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers_exchange.json"
_SEC_HOSTS = frozenset({"data.sec.gov", "www.sec.gov"})
_EMAIL_PATTERN = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SecFetchResult:
    payload: bytes
    retrieved_at: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.payload, bytes) or not self.payload:
            raise ValueError("SEC fetch payload must be non-empty bytes")
        if self.retrieved_at.tzinfo is None or self.retrieved_at.utcoffset() is None:
            raise ValueError("SEC fetch retrieved_at must be timezone-aware")


class SecFetcher(Protocol):
    def fetch(self, url: str) -> SecFetchResult: ...


class SecFairAccessFetcher:
    """Small SEC-only downloader with a declared identity, throttling, and bounded retry."""

    def __init__(
        self,
        user_agent: str,
        *,
        requests_per_second: float = 4.0,
        maximum_attempts: int = 5,
        timeout_seconds: float = 30.0,
        sleeper: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if not isinstance(user_agent, str) or not _EMAIL_PATTERN.search(user_agent):
            raise ValueError("SEC user agent must contain a contact email address")
        if not 0 < requests_per_second <= 5:
            raise ValueError("SEC requests_per_second must be in (0, 5]")
        if maximum_attempts < 1:
            raise ValueError("SEC maximum_attempts must be positive")
        if timeout_seconds <= 0:
            raise ValueError("SEC timeout_seconds must be positive")
        self._user_agent = user_agent.strip()
        self._minimum_interval = 1.0 / requests_per_second
        self._maximum_attempts = maximum_attempts
        self._timeout_seconds = timeout_seconds
        self._sleeper = sleeper
        self._monotonic = monotonic
        self._now = now
        self._last_request_at: float | None = None
        self._ssl_context = ssl.create_default_context(cafile=certifi.where())

    def _throttle(self) -> None:
        current = self._monotonic()
        if self._last_request_at is not None:
            wait = self._minimum_interval - (current - self._last_request_at)
            if wait > 0:
                self._sleeper(wait)
                current = self._monotonic()
        self._last_request_at = current

    def fetch(self, url: str) -> SecFetchResult:
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.hostname not in _SEC_HOSTS:
            raise ValueError("SEC fetch URL must use an approved SEC HTTPS host")
        if parsed.username is not None or parsed.password is not None or parsed.fragment:
            raise ValueError("SEC fetch URL must not contain credentials or a fragment")
        for attempt in range(1, self._maximum_attempts + 1):
            self._throttle()
            request = Request(
                url,
                headers={
                    "User-Agent": self._user_agent,
                },
                method="GET",
            )
            try:
                with urlopen(
                    request,
                    timeout=self._timeout_seconds,
                    context=self._ssl_context,
                ) as response:
                    status = response.getcode()
                    payload = response.read()
            except HTTPError as exc:
                if exc.code not in _RETRYABLE_STATUS or attempt == self._maximum_attempts:
                    raise OSError(f"SEC GET failed with HTTP {exc.code}: {url}") from exc
            except (TimeoutError, URLError) as exc:
                if attempt == self._maximum_attempts:
                    raise OSError(f"SEC GET failed after {attempt} attempts: {url}") from exc
            else:
                if status != 200:
                    raise OSError(f"SEC GET returned HTTP {status}: {url}")
                return SecFetchResult(payload=payload, retrieved_at=self._now())
            self._sleeper(min(2 ** (attempt - 1), 8))
        raise AssertionError("SEC retry loop exhausted")


@dataclass(frozen=True, slots=True)
class CachedSecArtifact:
    payload: bytes
    retrieved_at: datetime
    sha256: str
    archive_path: Path
    cache_manifest_path: Path


class SecArtifactCache:
    def __init__(self, root: Path) -> None:
        self.root = root

    def load_or_fetch(
        self,
        fetcher: SecFetcher,
        *,
        url: str,
        kind: str,
        suffix: str,
    ) -> CachedSecArtifact:
        cache_key = hashlib.sha256(url.encode("utf-8")).hexdigest()
        manifest_path = self.root / "http_cache" / f"{cache_key}.json"
        if manifest_path.exists():
            record = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(record, Mapping) or record.get("source_uri") != url:
                raise OSError(f"SEC cache manifest is corrupt: {manifest_path}")
            archive_path = self.root / str(record["archive_path"])
            expected_sha256 = str(record["sha256"])
            if not archive_path.is_file() or sha256_file(archive_path) != expected_sha256:
                raise OSError(f"SEC cached artifact is missing or corrupt: {archive_path}")
            return CachedSecArtifact(
                payload=archive_path.read_bytes(),
                retrieved_at=parse_timestamp(record["retrieved_at"], field="retrieved_at"),
                sha256=expected_sha256,
                archive_path=archive_path,
                cache_manifest_path=manifest_path,
            )
        fetched = fetcher.fetch(url)
        archived = archive_bytes(
            fetched.payload,
            self.root / "raw",
            kind=kind,
            source_name=Path(urlsplit(url).path).name or f"{kind}{suffix}",
            suffix=suffix,
        )
        record = {
            "archive_path": archived.path.relative_to(self.root).as_posix(),
            "retrieved_at": format_timestamp(fetched.retrieved_at),
            "sha256": archived.sha256,
            "source_uri": url,
        }
        atomic_write_json(manifest_path, record)
        return CachedSecArtifact(
            payload=fetched.payload,
            retrieved_at=fetched.retrieved_at,
            sha256=archived.sha256,
            archive_path=archived.path,
            cache_manifest_path=manifest_path,
        )


@dataclass(frozen=True, slots=True)
class SecFilingPilotBuildResult:
    event_count: int
    rejection_count: int
    candidate_count: int
    coverage_path: Path
    events_path: Path
    manifest_path: Path


def _candidate_to_dict(candidate: SecCompanyCandidate) -> dict[str, str]:
    return {
        "company_id": candidate.company_id,
        "exchange": candidate.exchange,
        "name": candidate.name,
        "ticker": candidate.ticker,
    }


def _decode_json_object(payload: bytes, context: str) -> Mapping[str, object]:
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{context} must be UTF-8 JSON") from exc
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be a JSON object")
    return value


def build_sec_filing_pilot(
    spec: SecFilingPilotSpec,
    *,
    output_dir: Path,
    fetcher: SecFetcher,
) -> SecFilingPilotBuildResult:
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = SecArtifactCache(output_dir)
    ticker_artifact = cache.load_or_fetch(
        fetcher,
        url=SEC_COMPANY_TICKERS_URL,
        kind="sec_company_universe",
        suffix=".json",
    )
    candidate_universe = parse_sec_company_ticker_exchange(ticker_artifact.payload)
    candidates = select_sec_filing_candidates(candidate_universe, spec)
    LOGGER.info(
        "fixed %d SEC candidates from %d eligible single-listing companies",
        len(candidates),
        len(candidate_universe),
    )
    candidates_path = output_dir / "candidate_companies.jsonl"
    atomic_write_jsonl(candidates_path, map(_candidate_to_dict, candidates))

    events: list[FilingTextEvent] = []
    rejections: list[dict[str, str]] = []
    seen_periods: set[tuple[str, int, int]] = set()
    for candidate_index, candidate in enumerate(candidates, start=1):
        LOGGER.info(
            "processing SEC candidate %d/%d: %s (%s)",
            candidate_index,
            len(candidates),
            candidate.ticker,
            candidate.company_id,
        )
        submissions_url = (
            f"https://data.sec.gov/submissions/CIK{candidate.company_id}.json"
        )
        try:
            submissions_artifact = cache.load_or_fetch(
                fetcher,
                url=submissions_url,
                kind="sec_submissions",
                suffix=".json",
            )
            submissions = parse_sec_submissions_recent(
                _decode_json_object(submissions_artifact.payload, "SEC submissions response"),
                accepted_forms=spec.forms,
            )
            if submissions.company_id != candidate.company_id:
                raise ValueError("SEC submissions CIK disagrees with fixed candidate")
            if candidate.ticker not in {ticker for ticker, _ in submissions.ticker_exchange_pairs}:
                raise ValueError("SEC current ticker disagrees with fixed candidate")
        except (OSError, TypeError, ValueError) as exc:
            rejections.append(
                {
                    "company_id": candidate.company_id,
                    "event_id": "",
                    "message": str(exc),
                    "reason": "submissions_rejected",
                }
            )
            continue
        filing_metadata = sorted(
            (
                filing
                for filing in submissions.filings
                if filing.form_type in spec.forms
                and spec.start_date <= filing.accepted_at.date() <= spec.end_date
            ),
            key=lambda item: (item.accepted_at, item.accession),
        )
        if not filing_metadata:
            rejections.append(
                {
                    "company_id": candidate.company_id,
                    "event_id": "",
                    "message": "no 10-Q or 10-K accepted inside the pilot interval",
                    "reason": "no_periodic_filings",
                }
            )
            continue
        for metadata in filing_metadata:
            event_id = f"sec:{metadata.company_id}:{metadata.accession}"
            try:
                filing_artifact = cache.load_or_fetch(
                    fetcher,
                    url=metadata.archive_url,
                    kind="sec_primary_filings",
                    suffix=Path(metadata.primary_document).suffix or ".htm",
                )
                event = build_filing_text_event(
                    metadata,
                    ticker=candidate.ticker,
                    payload=filing_artifact.payload,
                    retrieved_at=filing_artifact.retrieved_at,
                    availability_buffer=timedelta(
                        seconds=spec.availability_buffer_seconds
                    ),
                    minimum_text_characters=spec.minimum_text_characters,
                )
                period = (event.company_id, event.fiscal_year, event.fiscal_quarter)
                if period in seen_periods:
                    raise ValueError(f"duplicate company fiscal period {period!r}")
                seen_periods.add(period)
                events.append(event)
            except (OSError, TypeError, ValueError) as exc:
                rejections.append(
                    {
                        "company_id": candidate.company_id,
                        "event_id": event_id,
                        "message": str(exc),
                        "reason": "filing_rejected",
                    }
                )

    events.sort(key=lambda item: (item.available_at, item.event_id))
    rejections.sort(key=lambda item: (item["company_id"], item["event_id"], item["reason"]))
    events_path = output_dir / "filings.normalized.jsonl"
    rejections_path = output_dir / "rejections.jsonl"
    atomic_write_jsonl(events_path, map(filing_text_event_to_dict, events))
    atomic_write_jsonl(rejections_path, rejections)
    coverage = audit_sec_filing_pilot(spec, candidates, events, rejections)
    coverage["inputs"] = {
        "candidate_companies_sha256": sha256_file(candidates_path),
        "company_universe_sha256": ticker_artifact.sha256,
        "filings_sha256": sha256_file(events_path),
        "rejections_sha256": sha256_file(rejections_path),
    }
    coverage_path = output_dir / "coverage.json"
    atomic_write_json(coverage_path, coverage)
    manifest: dict[str, Any] = {
        "candidate_count": len(candidates),
        "event_count": len(events),
        "license": "SEC public filing content",
        "modeling_allowed": False,
        "outputs": {
            "candidate_companies": sha256_file(candidates_path),
            "coverage": sha256_file(coverage_path),
            "filings": sha256_file(events_path),
            "rejections": sha256_file(rejections_path),
        },
        "pilot_id": spec.pilot_id,
        "predictive_performance_claims_allowed": False,
        "rejection_count": len(rejections),
        "schema_version": spec.schema_version,
    }
    manifest_path = output_dir / "manifest.json"
    atomic_write_json(manifest_path, manifest)
    LOGGER.info(
        "SEC filing pilot produced %d events and %d rejections",
        len(events),
        len(rejections),
    )
    return SecFilingPilotBuildResult(
        event_count=len(events),
        rejection_count=len(rejections),
        candidate_count=len(candidates),
        coverage_path=coverage_path,
        events_path=events_path,
        manifest_path=manifest_path,
    )
