from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

from earnings_call_analyzer.cli import main
from earnings_call_analyzer.dataset import load_research_examples
from earnings_call_analyzer.pipeline import build_filing_dataset
from earnings_call_analyzer.sec_filings import FilingTextEvent, filing_text_event_to_dict

FIXTURES = Path(__file__).parent / "fixtures"


def _filing_path(tmp_path: Path) -> Path:
    event = FilingTextEvent(
        event_id="sec:0000000001:0000000001-25-000001",
        company_id="0000000001",
        ticker="ACME",
        fiscal_year=2024,
        fiscal_quarter=4,
        form_type="10-K",
        period_end=date(2024, 12, 31),
        accepted_at=datetime(2025, 1, 2, 22, 50, tzinfo=UTC),
        available_at=datetime(2025, 1, 2, 22, 55, tzinfo=UTC),
        retrieved_at=datetime(2025, 1, 2, 23, 0, tzinfo=UTC),
        source="SEC EDGAR",
        source_uri=(
            "https://www.sec.gov/Archives/edgar/data/1/000000000125000001/example.htm"
        ),
        license="SEC public filing content",
        revision="1" * 64,
        text="Management discussion, results, liquidity, and risks. " * 120,
    )
    path = tmp_path / "filings.jsonl"
    path.write_text(json.dumps(filing_text_event_to_dict(event)) + "\n", encoding="utf-8")
    return path


def test_filing_dataset_stays_distinct_and_loads_downstream(tmp_path: Path) -> None:
    result = build_filing_dataset(
        filing_path=_filing_path(tmp_path),
        market_bar_path=FIXTURES / "market_bars.csv",
        output_dir=tmp_path / "dataset",
    )

    assert result.text_event_kind == "sec_periodic_filing"
    assert result.text_event_count == 1
    assert result.labeled_count == 1
    assert (result.build_dir / "filings.normalized.jsonl").is_file()
    assert not (result.build_dir / "transcripts.normalized.jsonl").exists()
    label = json.loads((result.build_dir / "labeled_events.jsonl").read_text())
    assert set(label) >= {"text_sha256", "feature_available_at", "label_started_at"}
    examples = load_research_examples(result.build_dir)
    assert len(examples) == 1
    assert examples[0].availability_lag_seconds == 300.0
    manifest = json.loads(result.manifest_path.read_text())
    assert manifest["configuration"]["text_event_kind"] == "sec_periodic_filing"
    assert "normalized_text_events" in manifest["outputs"]


def test_filing_dataset_cli_uses_filing_contract(tmp_path: Path) -> None:
    output_dir = tmp_path / "cli-dataset"
    status = main(
        [
            "build-filing-dataset",
            "--filings",
            str(_filing_path(tmp_path)),
            "--market-bars",
            str(FIXTURES / "market_bars.csv"),
            "--output-dir",
            str(output_dir),
        ]
    )

    assert status == 0
    manifests = tuple(output_dir.glob("builds/*/manifest.json"))
    assert len(manifests) == 1
