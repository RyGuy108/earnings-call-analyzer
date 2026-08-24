from __future__ import annotations

import json
from pathlib import Path

from earnings_call_analyzer.pipeline import LABEL_DEFINITION, build_dataset
from earnings_call_analyzer.storage import sha256_file

FIXTURES = Path(__file__).parent / "fixtures"


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_build_archives_normalizes_labels_and_manifests(tmp_path: Path) -> None:
    output_dir = tmp_path / "dataset"

    result = build_dataset(
        transcript_path=FIXTURES / "transcripts.jsonl",
        market_bar_path=FIXTURES / "market_bars.csv",
        output_dir=output_dir,
    )

    assert result.transcript_count == 2
    assert result.labeled_count == 2
    assert result.rejected_count == 0
    assert len(result.build_id) == 64
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["build_id"] == result.build_id
    assert manifest["configuration"]["label_definition"] == LABEL_DEFINITION
    audit = json.loads((result.build_dir / "audit.json").read_text(encoding="utf-8"))
    assert audit["calendar_name"] == "XNYS"
    assert audit["research_dataset"]["event_count"] == 2
    assert audit["research_dataset"]["survivorship_status"] == "not_available"
    for output in manifest["outputs"].values():
        artifact_path = output_dir / output["path"]
        assert sha256_file(artifact_path) == output["sha256"]
    for source in manifest["inputs"].values():
        artifact_path = output_dir / source["archive_path"]
        assert sha256_file(artifact_path) == source["sha256"]


def test_identical_build_is_byte_for_byte_idempotent(tmp_path: Path) -> None:
    output_dir = tmp_path / "dataset"
    arguments = {
        "transcript_path": FIXTURES / "transcripts.jsonl",
        "market_bar_path": FIXTURES / "market_bars.csv",
        "output_dir": output_dir,
    }

    first = build_dataset(**arguments)
    before = _snapshot(output_dir)
    second = build_dataset(**arguments)

    assert first.build_id == second.build_id
    assert before == _snapshot(output_dir)


def test_missing_eligible_bar_is_audited_not_silently_shifted(tmp_path: Path) -> None:
    market_lines = (FIXTURES / "market_bars.csv").read_text(encoding="utf-8").splitlines()
    incomplete_market = tmp_path / "incomplete_market.csv"
    incomplete_market.write_text(
        "\n".join(line for line in market_lines if not line.startswith("BETA,2025-01-06")) + "\n",
        encoding="utf-8",
    )

    result = build_dataset(
        transcript_path=FIXTURES / "transcripts.jsonl",
        market_bar_path=incomplete_market,
        output_dir=tmp_path / "dataset",
    )

    assert result.labeled_count == 1
    assert result.rejected_count == 1
    audit = json.loads((result.build_dir / "audit.json").read_text(encoding="utf-8"))
    assert audit["rejection_counts"] == {"missing_eligible_stock_bar": 1}
    assert audit["rejections"][0]["event_id"] == "SYNTH-BETA-2025-Q1-R1"
