from __future__ import annotations

from pathlib import Path

import pytest

from earnings_call_analyzer.storage import archive_source, atomic_write_json, sha256_file


def test_archives_exact_source_bytes_idempotently(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    source.write_bytes(b"first line\nsecond line\n")
    raw_root = tmp_path / "raw"

    first = archive_source(source, raw_root, kind="transcripts")
    second = archive_source(source, raw_root, kind="transcripts")

    assert first == second
    assert first.path.read_bytes() == source.read_bytes()
    assert first.sha256 == sha256_file(source)


def test_detects_corrupt_content_addressed_archive(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    source.write_text("header\nvalue\n", encoding="utf-8")
    archived = archive_source(source, tmp_path / "raw", kind="market_bars")
    archived.path.write_text("corrupted", encoding="utf-8")

    with pytest.raises(OSError, match="archive is corrupt"):
        archive_source(source, tmp_path / "raw", kind="market_bars")


def test_atomic_json_has_canonical_bytes(tmp_path: Path) -> None:
    output = tmp_path / "artifact.json"
    atomic_write_json(output, {"z": 2, "a": 1})

    assert output.read_bytes() == b'{"a":1,"z":2}\n'
