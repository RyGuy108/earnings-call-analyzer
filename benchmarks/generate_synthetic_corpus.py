"""Generate a deterministic, redistributable corpus for software benchmarks."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import timedelta
from pathlib import Path

import exchange_calendars as xcals

from earnings_call_analyzer.calendar import ExchangeSessionCalendar
from earnings_call_analyzer.domain import format_timestamp


def generate(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    calendar = ExchangeSessionCalendar("XNYS")
    raw_calendar = xcals.get_calendar("XNYS")
    periods = ((2025, 1, 12), (2025, 2, 6), (2025, 3, 6), (2025, 4, 6))
    events: list[dict[str, object]] = []
    bars: list[dict[str, object]] = []
    surprises: list[dict[str, object]] = []
    event_index = 0
    for year, month, count in periods:
        session_labels = raw_calendar.sessions_in_range(
            f"{year}-{month:02d}-01", f"{year}-{month:02d}-28"
        )[:count]
        for offset, session_label in enumerate(session_labels):
            session = calendar.session(session_label.date())
            direction = offset % 2
            available = session.open_at - timedelta(hours=2)
            events.append(
                {
                    "available_at": format_timestamp(available),
                    "call_ended_at": format_timestamp(available - timedelta(hours=1)),
                    "call_started_at": format_timestamp(available - timedelta(hours=2)),
                    "company_id": f"synthetic-company-{offset % 3}",
                    "event_id": f"WALK-{event_index:03d}",
                    "fiscal_quarter": month % 4 + 1,
                    "fiscal_year": year,
                    "license": "synthetic-redistributable",
                    "retrieved_at": format_timestamp(available + timedelta(minutes=30)),
                    "revision": "1",
                    "schema_version": "1",
                    "segments": [
                        {
                            "role": "management",
                            "section": "prepared_remarks",
                            "speaker": "Synthetic Executive",
                            "text": (
                                "Strong growth improved outlook and opportunity."
                                if direction
                                else "Weak demand decline risk and uncertainty."
                            ),
                        }
                    ],
                    "source": "synthetic-walk-fixture",
                    "source_uri": f"https://example.test/walk/{event_index}",
                    "ticker": "TEST",
                }
            )
            surprises.append(
                {
                    "actual_eps": 1.1 if direction else 0.9,
                    "available_at": format_timestamp(available - timedelta(minutes=30)),
                    "company_id": f"synthetic-company-{offset % 3}",
                    "consensus_eps": 1.0,
                    "definition": "synthetic_direction_encoded_software_fixture_v1",
                    "estimate_count": 10,
                    "event_id": f"WALK-{event_index:03d}",
                    "revision": "1",
                    "schema_version": "1",
                    "source": "synthetic-walk-fixture",
                    "standardized_surprise": 1.0 if direction else -1.0,
                }
            )
            for symbol, close in (
                ("TEST", 102.0 if direction else 98.0),
                ("SPY", 100.0),
            ):
                bars.append(
                    {
                        "adjusted_close": close,
                        "adjusted_open": 100.0,
                        "close_at": format_timestamp(session.close_at),
                        "open_at": format_timestamp(session.open_at),
                        "session_date": session.session_date.isoformat(),
                        "symbol": symbol,
                    }
                )
            event_index += 1

    with (output_dir / "transcripts.jsonl").open("w", encoding="utf-8") as destination:
        for event in events:
            destination.write(json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n")
    with (output_dir / "market_bars.csv").open(
        "w", encoding="utf-8", newline=""
    ) as destination:
        writer = csv.DictWriter(
            destination,
            fieldnames=(
                "symbol",
                "session_date",
                "open_at",
                "close_at",
                "adjusted_open",
                "adjusted_close",
            ),
        )
        writer.writeheader()
        writer.writerows(bars)
    with (output_dir / "earnings_surprises.jsonl").open(
        "w", encoding="utf-8"
    ) as destination:
        for surprise in surprises:
            destination.write(
                json.dumps(surprise, sort_keys=True, separators=(",", ":")) + "\n"
            )
    security_records = [
        {
            "available_at": "2024-01-01T00:00:00Z",
            "company_id": f"synthetic-company-{index}",
            "effective_from": "2024-01-01",
            "effective_to": None,
            "exchange_calendar": "XNYS",
            "revision": "1",
            "schema_version": "1",
            "security_id": f"synthetic-security-{index}",
            "security_type": "common_stock",
            "source": "synthetic-walk-fixture",
            "ticker": "TEST",
        }
        for index in range(3)
    ]
    with (output_dir / "security_master.jsonl").open(
        "w", encoding="utf-8"
    ) as destination:
        for record in security_records:
            destination.write(
                json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
            )
    (output_dir / "corporate_actions.jsonl").write_text("", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    generate(parser.parse_args().output_dir)


if __name__ == "__main__":
    main()
