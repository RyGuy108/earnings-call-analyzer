from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, date, datetime

import pytest

from earnings_call_analyzer.providers import (
    ProviderArtifact,
    ProviderDataKind,
    ProviderRequest,
    stage_provider_artifact,
)
from earnings_call_analyzer.storage import sha256_file


def _request() -> ProviderRequest:
    return ProviderRequest(
        kind=ProviderDataKind.TRANSCRIPTS,
        period_start=date(2025, 1, 1),
        period_end=date(2025, 3, 31),
        as_of=datetime(2025, 4, 1, tzinfo=UTC),
        symbols=("AAA", "BBB"),
    )


def _artifact(request: ProviderRequest) -> ProviderArtifact:
    return ProviderArtifact(
        kind=request.kind,
        provider="licensed-test-provider",
        source_name="transcripts.jsonl",
        source_uri="https://provider.test/v1/transcripts",
        license="internal-research-only",
        retrieved_at=datetime(2025, 4, 1, 1, tzinfo=UTC),
        request_fingerprint=request.fingerprint,
        media_type="application/x-ndjson",
        suffix=".jsonl",
        payload=b'{"event_id":"one"}\n',
    )


def test_provider_artifact_staging_preserves_bytes_and_provenance(tmp_path) -> None:
    request = _request()
    artifact = _artifact(request)

    first = stage_provider_artifact(artifact, request=request, output_dir=tmp_path)
    second = stage_provider_artifact(artifact, request=request, output_dir=tmp_path)

    assert first == second
    assert first.archived.path.read_bytes() == artifact.payload
    assert sha256_file(first.archived.path) == first.archived.sha256
    manifest = json.loads(first.manifest_path.read_text(encoding="utf-8"))
    assert manifest["request_fingerprint"] == request.fingerprint
    assert manifest["artifact"]["sha256"] == first.archived.sha256
    assert "api_key" not in manifest["source_uri"]


def test_provider_artifact_rejects_request_mismatch_and_secrets(tmp_path) -> None:
    request = _request()
    other = ProviderRequest(
        kind=ProviderDataKind.MARKET_BARS,
        period_start=request.period_start,
        period_end=request.period_end,
        as_of=request.as_of,
        symbols=request.symbols,
    )
    with pytest.raises(ValueError, match="kind"):
        stage_provider_artifact(_artifact(request), request=other, output_dir=tmp_path)

    with pytest.raises(ValueError, match="credentials"):
        replace(
            _artifact(request),
            source_uri="https://provider.test/data?api_key=secret",
        )
