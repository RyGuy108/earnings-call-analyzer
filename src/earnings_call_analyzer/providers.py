"""Vendor-neutral requests and immutable raw-artifact staging."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from earnings_call_analyzer.domain import format_timestamp
from earnings_call_analyzer.storage import (
    ArchivedSource,
    archive_bytes,
    atomic_write_json,
    sha256_json,
)

_DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")
_SECRET_PATTERN = re.compile(r"(?:api[_-]?key|token|secret|password)=", re.IGNORECASE)


class ProviderDataKind(StrEnum):
    TRANSCRIPTS = "transcripts"
    MARKET_BARS = "market_bars"
    SECURITY_MASTER = "security_master"
    CORPORATE_ACTIONS = "corporate_actions"
    EARNINGS_SURPRISES = "earnings_surprises"


@dataclass(frozen=True, slots=True)
class ProviderRequest:
    kind: ProviderDataKind
    period_start: date
    period_end: date
    as_of: datetime
    symbols: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.period_start > self.period_end:
            raise ValueError("provider period_start must not follow period_end")
        if self.as_of.tzinfo is None or self.as_of.utcoffset() is None:
            raise ValueError("provider as_of must be timezone-aware")
        if tuple(sorted(set(self.symbols))) != self.symbols:
            raise ValueError("provider symbols must be sorted and unique")
        if any(not symbol or symbol != symbol.upper() for symbol in self.symbols):
            raise ValueError("provider symbols must be non-empty uppercase identifiers")

    def to_dict(self) -> dict[str, object]:
        return {
            "as_of": format_timestamp(self.as_of),
            "kind": self.kind.value,
            "period_end": self.period_end.isoformat(),
            "period_start": self.period_start.isoformat(),
            "symbols": list(self.symbols),
        }

    @property
    def fingerprint(self) -> str:
        return sha256_json(self.to_dict())


@dataclass(frozen=True, slots=True)
class ProviderArtifact:
    kind: ProviderDataKind
    provider: str
    source_name: str
    source_uri: str
    license: str
    retrieved_at: datetime
    request_fingerprint: str
    media_type: str
    suffix: str
    payload: bytes

    def __post_init__(self) -> None:
        for field_name in (
            "provider",
            "source_name",
            "source_uri",
            "license",
            "media_type",
            "suffix",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"provider artifact {field_name} must be non-empty")
        if self.retrieved_at.tzinfo is None or self.retrieved_at.utcoffset() is None:
            raise ValueError("provider artifact retrieved_at must be timezone-aware")
        if not _DIGEST_PATTERN.fullmatch(self.request_fingerprint):
            raise ValueError("provider artifact request_fingerprint must be a SHA-256 digest")
        if _SECRET_PATTERN.search(self.source_uri):
            raise ValueError("provider artifact source_uri must not contain credentials")
        if not isinstance(self.payload, bytes) or not self.payload:
            raise ValueError("provider artifact payload must be non-empty bytes")


class ProviderAdapter(Protocol):
    """Network clients implement this boundary; research code consumes staged bytes."""

    def fetch(self, request: ProviderRequest) -> ProviderArtifact: ...


@dataclass(frozen=True, slots=True)
class StagedProviderArtifact:
    archived: ArchivedSource
    manifest_path: Path


def stage_provider_artifact(
    artifact: ProviderArtifact,
    *,
    request: ProviderRequest,
    output_dir: Path,
) -> StagedProviderArtifact:
    """Verify request provenance and persist raw bytes plus a deterministic sidecar."""

    if artifact.kind != request.kind:
        raise ValueError("provider artifact kind does not match its request")
    if artifact.request_fingerprint != request.fingerprint:
        raise ValueError("provider artifact request fingerprint does not match")
    archived = archive_bytes(
        artifact.payload,
        output_dir / "raw",
        kind=artifact.kind.value,
        source_name=artifact.source_name,
        suffix=artifact.suffix,
    )
    manifest = {
        "artifact": {
            "archive_path": archived.path.relative_to(output_dir).as_posix(),
            "media_type": artifact.media_type,
            "sha256": archived.sha256,
            "source_name": artifact.source_name,
        },
        "license": artifact.license,
        "provider": artifact.provider,
        "request": request.to_dict(),
        "request_fingerprint": request.fingerprint,
        "retrieved_at": format_timestamp(artifact.retrieved_at),
        "source_uri": artifact.source_uri,
    }
    manifest_path = output_dir / "provider_manifests" / f"{sha256_json(manifest)}.json"
    if manifest_path.exists():
        if sha256_json(json.loads(manifest_path.read_text())) != sha256_json(manifest):
            raise OSError(f"provider manifest is corrupt at {manifest_path}")
    else:
        atomic_write_json(manifest_path, manifest)
    return StagedProviderArtifact(archived=archived, manifest_path=manifest_path)
