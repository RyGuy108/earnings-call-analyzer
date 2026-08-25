"""Deterministic orchestration for the local dataset build."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from earnings_call_analyzer.calendar import ExchangeSessionCalendar
from earnings_call_analyzer.dataset import audit_research_examples, join_research_examples
from earnings_call_analyzer.domain import SCHEMA_VERSION
from earnings_call_analyzer.labels import (
    LabelUnavailable,
    MarketBarIndex,
    label_event,
    labeled_event_to_dict,
)
from earnings_call_analyzer.market_data import load_market_bars
from earnings_call_analyzer.sec_filings import (
    filing_text_event_to_dict,
    load_filing_text_events,
)
from earnings_call_analyzer.storage import (
    archive_source,
    atomic_write_json,
    atomic_write_jsonl,
    sha256_file,
    sha256_json,
)
from earnings_call_analyzer.transcripts import load_transcripts, transcript_to_dict

PIPELINE_VERSION = "1.0.0"
LABEL_DEFINITION = "sign(stock_open_to_close_return_minus_benchmark_same_session_return)"


@dataclass(frozen=True, slots=True)
class DatasetBuildResult:
    build_id: str
    build_dir: Path
    manifest_path: Path
    text_event_count: int
    text_event_kind: str
    labeled_count: int
    rejected_count: int

    @property
    def transcript_count(self) -> int:
        """Compatibility accessor for the original transcript fixture pipeline."""

        return self.text_event_count


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _build_text_dataset(
    *,
    text_event_path: Path,
    market_bar_path: Path,
    output_dir: Path,
    text_event_kind: str,
    normalized_filename: str,
    loader: Callable[[Path], tuple[Any, ...]],
    serializer: Callable[[Any], dict[str, Any]],
    benchmark_symbol: str = "SPY",
    calendar_name: str = "XNYS",
) -> DatasetBuildResult:
    """Archive, validate, normalize, and label local source files reproducibly."""

    output_dir.mkdir(parents=True, exist_ok=True)
    text_source = archive_source(
        text_event_path,
        output_dir / "raw",
        kind=text_event_kind,
    )
    market_source = archive_source(market_bar_path, output_dir / "raw", kind="market_bars")

    build_identity = {
        "benchmark_symbol": benchmark_symbol,
        "calendar_name": calendar_name,
        "label_definition": LABEL_DEFINITION,
        "market_bars_sha256": market_source.sha256,
        "pipeline_version": PIPELINE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "text_event_kind": text_event_kind,
        "text_events_sha256": text_source.sha256,
    }
    build_id = sha256_json(build_identity)
    build_dir = output_dir / "builds" / build_id
    build_dir.mkdir(parents=True, exist_ok=True)

    # Parse the archived bytes, not the mutable caller paths.
    text_events = loader(text_source.path)
    market_bars = load_market_bars(market_source.path)
    calendar = ExchangeSessionCalendar(calendar_name)
    for bar in market_bars:
        calendar.validate_bar(bar)
    market_index = MarketBarIndex(market_bars)

    normalized_events = sorted(
        (serializer(event) for event in text_events),
        key=lambda record: (record["available_at"], record["event_id"]),
    )
    normalized_path = build_dir / normalized_filename
    atomic_write_jsonl(normalized_path, normalized_events)

    labeled_records: list[dict[str, Any]] = []
    rejected_records: list[dict[str, str]] = []
    for event in text_events:
        try:
            labeled_records.append(
                labeled_event_to_dict(
                    label_event(
                        event,
                        market_index,
                        benchmark_symbol=benchmark_symbol,
                        calendar=calendar,
                    )
                )
            )
        except LabelUnavailable as exc:
            rejected_records.append(
                {"event_id": event.event_id, "message": str(exc), "reason": exc.reason}
            )

    labeled_records.sort(key=lambda record: record["event_id"])
    rejected_records.sort(key=lambda record: record["event_id"])
    labels_path = build_dir / "labeled_events.jsonl"
    atomic_write_jsonl(labels_path, labeled_records)

    rejection_counts = Counter(record["reason"] for record in rejected_records)
    research_examples = join_research_examples(text_events, labeled_records)
    audit: dict[str, Any] = {
        "benchmark_symbol": benchmark_symbol,
        "calendar_name": calendar_name,
        "label_definition": LABEL_DEFINITION,
        "labeled_event_count": len(labeled_records),
        "market_bar_count": len(market_bars),
        "rejected_event_count": len(rejected_records),
        "rejection_counts": dict(sorted(rejection_counts.items())),
        "rejections": rejected_records,
        "research_dataset": audit_research_examples(research_examples),
        "text_event_count": len(text_events),
        "text_event_kind": text_event_kind,
    }
    audit_path = build_dir / "audit.json"
    atomic_write_json(audit_path, audit)

    manifest: dict[str, Any] = {
        "build_id": build_id,
        "configuration": build_identity,
        "counts": {
            "labeled_events": len(labeled_records),
            "market_bars": len(market_bars),
            "rejected_events": len(rejected_records),
            "text_events": len(text_events),
        },
        "inputs": {
            "market_bars": {
                "archive_path": _relative(market_source.path, output_dir),
                "sha256": market_source.sha256,
                "source_name": market_source.source_name,
            },
            "text_events": {
                "archive_path": _relative(text_source.path, output_dir),
                "sha256": text_source.sha256,
                "source_name": text_source.source_name,
            },
        },
        "outputs": {
            "audit": {
                "path": _relative(audit_path, output_dir),
                "sha256": sha256_file(audit_path),
            },
            "labeled_events": {
                "path": _relative(labels_path, output_dir),
                "sha256": sha256_file(labels_path),
            },
            "normalized_text_events": {
                "path": _relative(normalized_path, output_dir),
                "sha256": sha256_file(normalized_path),
            },
        },
    }
    manifest_path = build_dir / "manifest.json"
    # The manifest is the commit marker and is always written last.
    atomic_write_json(manifest_path, manifest)

    return DatasetBuildResult(
        build_id=build_id,
        build_dir=build_dir,
        manifest_path=manifest_path,
        text_event_count=len(text_events),
        text_event_kind=text_event_kind,
        labeled_count=len(labeled_records),
        rejected_count=len(rejected_records),
    )


def build_dataset(
    *,
    transcript_path: Path,
    market_bar_path: Path,
    output_dir: Path,
    benchmark_symbol: str = "SPY",
    calendar_name: str = "XNYS",
) -> DatasetBuildResult:
    return _build_text_dataset(
        text_event_path=transcript_path,
        market_bar_path=market_bar_path,
        output_dir=output_dir,
        text_event_kind="earnings_call_transcript",
        normalized_filename="transcripts.normalized.jsonl",
        loader=load_transcripts,
        serializer=transcript_to_dict,
        benchmark_symbol=benchmark_symbol,
        calendar_name=calendar_name,
    )


def build_filing_dataset(
    *,
    filing_path: Path,
    market_bar_path: Path,
    output_dir: Path,
    benchmark_symbol: str = "SPY",
    calendar_name: str = "XNYS",
) -> DatasetBuildResult:
    return _build_text_dataset(
        text_event_path=filing_path,
        market_bar_path=market_bar_path,
        output_dir=output_dir,
        text_event_kind="sec_periodic_filing",
        normalized_filename="filings.normalized.jsonl",
        loader=load_filing_text_events,
        serializer=filing_text_event_to_dict,
        benchmark_symbol=benchmark_symbol,
        calendar_name=calendar_name,
    )
