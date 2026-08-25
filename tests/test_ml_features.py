from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from earnings_call_analyzer.ml.chunking import chunk_token_ids, unique_token_weights
from earnings_call_analyzer.ml.feature_store import (
    EncodedTranscript,
    FeatureDocument,
    build_frozen_feature_set,
    load_frozen_feature_set,
)


class FakeEncoder:
    def __init__(self, *, variant: str = "reference") -> None:
        self.calls = 0
        self.variant = variant

    @property
    def metadata(self) -> dict[str, object]:
        return {
            "model_id": "test/fake",
            "model_revision": "0" * 40,
            "sentiment_order": ["negative", "neutral", "positive"],
            "variant": self.variant,
        }

    def encode(self, text: str) -> EncodedTranscript:
        self.calls += 1
        token_count = len(text.split())
        return EncodedTranscript(
            embedding=np.asarray([token_count, len(text)], dtype=np.float32),
            sentiment_probabilities=np.asarray([0.2, 0.3, 0.5], dtype=np.float32),
            token_count=token_count,
            chunk_count=1,
        )


class FakeBatchEncoder(FakeEncoder):
    def __init__(self) -> None:
        super().__init__()
        self.batch_calls = 0

    def encode_many(self, texts: tuple[str, ...]) -> tuple[EncodedTranscript, ...]:
        self.batch_calls += 1
        encode_one = super().encode
        return tuple(encode_one(text) for text in texts)


def test_chunking_preserves_order_and_unique_token_count() -> None:
    tokens = list(range(14))

    windows = chunk_token_ids(tokens, content_capacity=6, stride=2)
    weights = unique_token_weights(windows, stride=2)

    assert windows == ((0, 1, 2, 3, 4, 5), (4, 5, 6, 7, 8, 9), (8, 9, 10, 11, 12, 13))
    assert weights == (6, 4, 4)
    assert sum(weights) == len(tokens)


@pytest.mark.parametrize("stride", [-1, 4])
def test_chunking_rejects_invalid_stride(stride: int) -> None:
    with pytest.raises(ValueError, match="stride"):
        chunk_token_ids([1, 2], content_capacity=4, stride=stride)


def test_feature_store_is_content_addressed_verified_and_reused(tmp_path: Path) -> None:
    documents = (
        FeatureDocument("event-b", "one two three"),
        FeatureDocument("event-a", "one two"),
    )
    encoder = FakeEncoder()

    first = build_frozen_feature_set(
        documents,
        encoder,
        output_root=tmp_path,
        provenance={"normalized_text_events_sha256": "a" * 64},
    )
    second = build_frozen_feature_set(
        documents,
        encoder,
        output_root=tmp_path,
        provenance={"normalized_text_events_sha256": "a" * 64},
    )

    assert encoder.calls == 2
    assert first.cache_key == second.cache_key
    assert first.event_ids == ("event-a", "event-b")
    assert first.model_matrix.shape == (2, 7)
    assert first.manifest["documents"][0]["event_id"] == "event-a"
    assert np.array_equal(first.embeddings, second.embeddings)

    (first.directory / "embeddings.npy").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        load_frozen_feature_set(first.directory)


def test_feature_cache_key_changes_with_encoder_configuration(tmp_path: Path) -> None:
    document = FeatureDocument("event", "one two")
    first_encoder = FakeEncoder()
    second_encoder = FakeEncoder(variant="changed")

    first = build_frozen_feature_set((document,), first_encoder, output_root=tmp_path)
    second = build_frozen_feature_set((document,), second_encoder, output_root=tmp_path)

    assert first.cache_key != second.cache_key


def test_feature_extraction_uses_encoder_batch_path_once(tmp_path: Path) -> None:
    encoder = FakeBatchEncoder()

    features = build_frozen_feature_set(
        (
            FeatureDocument("event-b", "three four five"),
            FeatureDocument("event-a", "one two"),
        ),
        encoder,
        output_root=tmp_path,
    )

    assert encoder.batch_calls == 1
    assert encoder.calls == 2
    assert features.event_ids == ("event-a", "event-b")
