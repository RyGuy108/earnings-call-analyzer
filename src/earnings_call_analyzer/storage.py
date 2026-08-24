"""Deterministic storage primitives for local research artifacts."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from earnings_call_analyzer.transcripts import canonical_json

_COPY_CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True, slots=True)
class ArchivedSource:
    kind: str
    source_name: str
    sha256: str
    path: Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(_COPY_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _temporary_sibling(path: Path) -> tuple[int, Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    return descriptor, Path(temporary_name)


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Durably write bytes to a sibling temporary file, then atomically replace the target."""

    descriptor, temporary_path = _temporary_sibling(path)
    try:
        with os.fdopen(descriptor, "wb") as destination:
            destination.write(payload)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    atomic_write_bytes(path, f"{canonical_json(value)}\n".encode())


def atomic_write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    payload = "".join(f"{canonical_json(record)}\n" for record in records).encode("utf-8")
    atomic_write_bytes(path, payload)


def archive_source(source_path: Path, raw_root: Path, *, kind: str) -> ArchivedSource:
    """Archive exact source bytes under their digest without overwriting different content."""

    source_digest = sha256_file(source_path)
    suffix = source_path.suffix.lower() or ".bin"
    destination = raw_root / kind / f"{source_digest}{suffix}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        archived_digest = sha256_file(destination)
        if archived_digest != source_digest:
            raise OSError(
                f"content-addressed archive is corrupt: expected {source_digest}, "
                f"found {archived_digest} at {destination}"
            )
    else:
        descriptor, temporary_path = _temporary_sibling(destination)
        try:
            with source_path.open("rb") as source, os.fdopen(descriptor, "wb") as target:
                shutil.copyfileobj(source, target, length=_COPY_CHUNK_SIZE)
                target.flush()
                os.fsync(target.fileno())
            if sha256_file(temporary_path) != source_digest:
                raise OSError(f"source changed while it was being archived: {source_path}")
            os.replace(temporary_path, destination)
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise
    return ArchivedSource(
        kind=kind,
        source_name=source_path.name,
        sha256=source_digest,
        path=destination,
    )


def archive_bytes(
    payload: bytes,
    raw_root: Path,
    *,
    kind: str,
    source_name: str,
    suffix: str = ".bin",
) -> ArchivedSource:
    """Archive provider-returned bytes without introducing a mutable staging file."""

    if not isinstance(payload, bytes) or not payload:
        raise ValueError("archived payload must be non-empty bytes")
    if not kind.strip() or not source_name.strip():
        raise ValueError("archive kind and source_name must be non-empty")
    if not suffix.startswith(".") or "/" in suffix or "\\" in suffix:
        raise ValueError("archive suffix must be a simple file extension")
    digest = hashlib.sha256(payload).hexdigest()
    destination = raw_root / kind / f"{digest}{suffix.lower()}"
    if destination.exists():
        if sha256_file(destination) != digest:
            raise OSError(f"content-addressed archive is corrupt at {destination}")
    else:
        atomic_write_bytes(destination, payload)
        if sha256_file(destination) != digest:
            raise OSError(f"provider artifact failed archive verification at {destination}")
    return ArchivedSource(
        kind=kind,
        source_name=source_name,
        sha256=digest,
        path=destination,
    )


def sha256_json(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()
