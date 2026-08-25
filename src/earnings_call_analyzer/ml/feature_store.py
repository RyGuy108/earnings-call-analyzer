"""Content-addressed storage for frozen financial-text representations."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from earnings_call_analyzer.storage import (
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_jsonl,
    sha256_file,
    sha256_json,
)

FEATURE_SCHEMA_VERSION = "1"
_ARRAY_FILES = (
    "embeddings.npy",
    "sentiment_probabilities.npy",
    "token_counts.npy",
    "chunk_counts.npy",
)


class FeatureView(StrEnum):
    FULL = "full"
    EMBEDDING_ONLY = "embedding_only"
    SENTIMENT_ONLY = "sentiment_only"
    EMBEDDING_SENTIMENT = "embedding_sentiment"
    LENGTH_ONLY = "length_only"


@dataclass(frozen=True, slots=True)
class FeatureDocument:
    event_id: str
    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.event_id, str) or not self.event_id.strip():
            raise ValueError("event_id must be a non-empty string")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("text must be a non-empty string")

    @property
    def text_sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class EncodedTranscript:
    embedding: np.ndarray
    sentiment_probabilities: np.ndarray
    token_count: int
    chunk_count: int

    def __post_init__(self) -> None:
        embedding = np.asarray(self.embedding)
        sentiment = np.asarray(self.sentiment_probabilities)
        if embedding.ndim != 1 or embedding.size == 0:
            raise ValueError("embedding must be a non-empty one-dimensional array")
        if sentiment.shape != (3,):
            raise ValueError("sentiment_probabilities must have shape (3,)")
        if not np.all(np.isfinite(embedding)) or not np.all(np.isfinite(sentiment)):
            raise ValueError("encoded features must be finite")
        if np.any(sentiment < 0.0) or not np.isclose(float(sentiment.sum()), 1.0, atol=1e-5):
            raise ValueError("sentiment_probabilities must be non-negative and sum to one")
        if self.token_count < 1 or self.chunk_count < 1:
            raise ValueError("token_count and chunk_count must be positive")


class TranscriptFeatureEncoder(Protocol):
    @property
    def metadata(self) -> Mapping[str, Any]: ...

    def encode(self, text: str) -> EncodedTranscript: ...

    def encode_many(self, texts: tuple[str, ...]) -> tuple[EncodedTranscript, ...]: ...


@dataclass(frozen=True, slots=True)
class FrozenFeatureSet:
    directory: Path
    event_ids: tuple[str, ...]
    embeddings: np.ndarray
    sentiment_probabilities: np.ndarray
    token_counts: np.ndarray
    chunk_counts: np.ndarray
    manifest: Mapping[str, Any]

    @property
    def cache_key(self) -> str:
        return str(self.manifest["cache_key"])

    @property
    def model_matrix(self) -> np.ndarray:
        """Return embeddings, sentiment, and log-length controls in canonical order."""

        return self.matrix(FeatureView.FULL)

    def matrix(self, view: FeatureView | str) -> np.ndarray:
        """Materialize an explicit feature ablation without changing event rows."""

        view = FeatureView(view)
        length_features = np.column_stack(
            (np.log1p(self.token_counts), np.log1p(self.chunk_counts))
        ).astype(np.float32)
        components = {
            FeatureView.FULL: (self.embeddings, self.sentiment_probabilities, length_features),
            FeatureView.EMBEDDING_ONLY: (self.embeddings,),
            FeatureView.SENTIMENT_ONLY: (self.sentiment_probabilities,),
            FeatureView.EMBEDDING_SENTIMENT: (
                self.embeddings,
                self.sentiment_probabilities,
            ),
            FeatureView.LENGTH_ONLY: (length_features,),
        }
        return np.column_stack(components[view]).astype(np.float32)


def _npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def _validate_provenance(provenance: Mapping[str, str]) -> dict[str, str]:
    normalized: dict[str, str] = {}
    for key, value in provenance.items():
        if not isinstance(key, str) or not key:
            raise ValueError("provenance keys must be non-empty strings")
        if not isinstance(value, str) or not value:
            raise ValueError("provenance values must be non-empty strings")
        normalized[key] = value
    return dict(sorted(normalized.items()))


def _feature_spec(
    documents: tuple[FeatureDocument, ...],
    encoder_metadata: Mapping[str, Any],
    provenance: Mapping[str, str],
) -> dict[str, Any]:
    return {
        "documents": [
            {"event_id": document.event_id, "text_sha256": document.text_sha256}
            for document in documents
        ],
        "encoder": dict(encoder_metadata),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "provenance": _validate_provenance(provenance),
    }


def _write_feature_directory(
    directory: Path,
    *,
    cache_key: str,
    spec: Mapping[str, Any],
    event_ids: tuple[str, ...],
    embeddings: np.ndarray,
    sentiment: np.ndarray,
    token_counts: np.ndarray,
    chunk_counts: np.ndarray,
) -> None:
    atomic_write_jsonl(
        directory / "events.jsonl",
        ({"event_id": event_id, "row": row} for row, event_id in enumerate(event_ids)),
    )
    arrays = {
        "embeddings.npy": embeddings,
        "sentiment_probabilities.npy": sentiment,
        "token_counts.npy": token_counts,
        "chunk_counts.npy": chunk_counts,
    }
    for name, array in arrays.items():
        atomic_write_bytes(directory / name, _npy_bytes(array))
    artifact_names = ("events.jsonl", *_ARRAY_FILES)
    manifest = {
        "artifacts": {
            name: {"sha256": sha256_file(directory / name)} for name in artifact_names
        },
        "cache_key": cache_key,
        "dimensions": {
            "embedding": int(embeddings.shape[1]),
            "events": len(event_ids),
            "sentiment": int(sentiment.shape[1]),
        },
        **spec,
    }
    atomic_write_json(directory / "feature_manifest.json", manifest)


def build_frozen_feature_set(
    documents: Iterable[FeatureDocument],
    encoder: TranscriptFeatureEncoder,
    *,
    output_root: Path,
    provenance: Mapping[str, str] | None = None,
) -> FrozenFeatureSet:
    """Encode documents once and store them under a deterministic configuration digest."""

    ordered = tuple(sorted(documents, key=lambda item: item.event_id))
    if not ordered:
        raise ValueError("feature extraction requires at least one document")
    event_ids = tuple(document.event_id for document in ordered)
    if len(set(event_ids)) != len(event_ids):
        raise ValueError("feature documents contain duplicate event_id values")
    spec = _feature_spec(ordered, encoder.metadata, provenance or {})
    cache_key = sha256_json(spec)
    destination = output_root / cache_key
    if destination.exists():
        return load_frozen_feature_set(destination, expected_cache_key=cache_key)

    batch_encoder = getattr(encoder, "encode_many", None)
    if callable(batch_encoder):
        encoded = tuple(batch_encoder(tuple(document.text for document in ordered)))
    else:
        encoded = tuple(encoder.encode(document.text) for document in ordered)
    if len(encoded) != len(ordered):
        raise ValueError("encoder returned the wrong number of document representations")
    embedding_dimension = encoded[0].embedding.size
    if any(item.embedding.size != embedding_dimension for item in encoded):
        raise ValueError("encoder returned inconsistent embedding dimensions")
    embeddings = np.stack([item.embedding for item in encoded]).astype(np.float32)
    sentiment = np.stack([item.sentiment_probabilities for item in encoded]).astype(np.float32)
    token_counts = np.asarray([item.token_count for item in encoded], dtype=np.int64)
    chunk_counts = np.asarray([item.chunk_count for item in encoded], dtype=np.int64)

    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{cache_key}.", dir=output_root))
    try:
        _write_feature_directory(
            temporary,
            cache_key=cache_key,
            spec=spec,
            event_ids=event_ids,
            embeddings=embeddings,
            sentiment=sentiment,
            token_counts=token_counts,
            chunk_counts=chunk_counts,
        )
        try:
            os.replace(temporary, destination)
        except OSError:
            if not destination.exists():
                raise
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return load_frozen_feature_set(destination, expected_cache_key=cache_key)


def _load_event_ids(path: Path) -> tuple[str, ...]:
    event_ids: list[str] = []
    with path.open("r", encoding="utf-8") as source:
        for expected_row, line in enumerate(source):
            try:
                record = json.loads(line)
                event_id, row = record["event_id"], record["row"]
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{expected_row + 1}: invalid event index") from exc
            if not isinstance(event_id, str) or not event_id or row != expected_row:
                raise ValueError(f"{path}:{expected_row + 1}: invalid event index")
            event_ids.append(event_id)
    if len(set(event_ids)) != len(event_ids):
        raise ValueError("feature event index contains duplicate event_id values")
    return tuple(event_ids)


def load_frozen_feature_set(
    directory: Path, *, expected_cache_key: str | None = None
) -> FrozenFeatureSet:
    manifest_path = directory / "feature_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"unable to read feature manifest at {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("feature manifest must be a JSON object")
    cache_key = manifest.get("cache_key")
    if not isinstance(cache_key, str) or (expected_cache_key and cache_key != expected_cache_key):
        raise ValueError("feature cache key does not match the requested configuration")
    if manifest.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
        raise ValueError("unsupported frozen-feature schema version")
    documents = manifest.get("documents")
    encoder = manifest.get("encoder")
    provenance = manifest.get("provenance")
    if (
        not isinstance(documents, list)
        or any(not isinstance(item, dict) for item in documents)
        or not isinstance(encoder, dict)
        or not isinstance(provenance, dict)
    ):
        raise ValueError("feature manifest has invalid specification fields")
    spec = {
        "documents": documents,
        "encoder": encoder,
        "feature_schema_version": manifest.get("feature_schema_version"),
        "provenance": provenance,
    }
    if sha256_json(spec) != cache_key:
        raise ValueError("feature manifest content does not match its cache key")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("feature manifest is missing artifact hashes")
    for name in ("events.jsonl", *_ARRAY_FILES):
        expected_hash = artifacts.get(name, {}).get("sha256")
        artifact_path = directory / name
        if not isinstance(expected_hash, str) or sha256_file(artifact_path) != expected_hash:
            raise ValueError(f"feature artifact hash mismatch: {name}")

    event_ids = _load_event_ids(directory / "events.jsonl")
    arrays = {
        name: np.load(directory / name, allow_pickle=False) for name in _ARRAY_FILES
    }
    embeddings = arrays["embeddings.npy"]
    sentiment = arrays["sentiment_probabilities.npy"]
    token_counts = arrays["token_counts.npy"]
    chunk_counts = arrays["chunk_counts.npy"]
    event_count = len(event_ids)
    if any(not np.issubdtype(array.dtype, np.number) for array in arrays.values()):
        raise ValueError("frozen feature arrays must have numeric dtypes")
    if embeddings.ndim != 2 or embeddings.shape[0] != event_count or embeddings.shape[1] < 1:
        raise ValueError("invalid frozen embedding array shape")
    if sentiment.shape != (event_count, 3):
        raise ValueError("invalid frozen sentiment array shape")
    if token_counts.shape != (event_count,) or chunk_counts.shape != (event_count,):
        raise ValueError("invalid frozen count array shape")
    if not np.all(np.isfinite(embeddings)) or not np.all(np.isfinite(sentiment)):
        raise ValueError("frozen features contain non-finite values")
    if np.any(sentiment < 0.0) or not np.allclose(sentiment.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("frozen sentiment probabilities are invalid")
    if np.any(token_counts < 1) or np.any(chunk_counts < 1):
        raise ValueError("frozen token and chunk counts must be positive")
    manifest_event_ids = tuple(item.get("event_id") for item in documents)
    if event_ids != manifest_event_ids:
        raise ValueError("feature event index does not match the manifest documents")
    expected_dimensions = {
        "embedding": int(embeddings.shape[1]),
        "events": event_count,
        "sentiment": int(sentiment.shape[1]),
    }
    if manifest.get("dimensions") != expected_dimensions:
        raise ValueError("feature array dimensions do not match the manifest")
    return FrozenFeatureSet(
        directory=directory,
        event_ids=event_ids,
        embeddings=embeddings.astype(np.float32, copy=False),
        sentiment_probabilities=sentiment.astype(np.float32, copy=False),
        token_counts=token_counts.astype(np.int64, copy=False),
        chunk_counts=chunk_counts.astype(np.int64, copy=False),
        manifest=manifest,
    )
