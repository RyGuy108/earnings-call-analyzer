from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from earnings_call_analyzer.ml.finbert import FinBertConfig, FrozenFinBertEncoder

torch = pytest.importorskip("torch")


class FakeTokenizer:
    cls_token_id = 101
    sep_token_id = 102
    model_input_names = ("input_ids", "token_type_ids", "attention_mask")

    def encode(self, text: str, **_: object) -> list[int]:
        return [int(token) for token in text.split()]

    def pad(
        self, records: list[dict[str, list[int]]], **_: object
    ) -> dict[str, torch.Tensor]:
        maximum = max(len(record["input_ids"]) for record in records)
        padded: dict[str, list[list[int]]] = {
            "input_ids": [],
            "attention_mask": [],
            "token_type_ids": [],
        }
        for record in records:
            padding = maximum - len(record["input_ids"])
            for key in padded:
                padded[key].append(record[key] + [0] * padding)
        return {key: torch.tensor(value) for key, value in padded.items()}


class FakeModel:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, *, input_ids: torch.Tensor, **_: object) -> SimpleNamespace:
        self.calls += 1
        value = input_ids.float().sum(dim=1)
        hidden = torch.zeros((input_ids.shape[0], input_ids.shape[1], 4))
        hidden[:, 0, :] = torch.column_stack((value, value + 1, value + 2, value + 3))
        logits = torch.column_stack((-value / 100, torch.zeros_like(value), value / 100))
        return SimpleNamespace(hidden_states=(hidden,), logits=logits)


def _encoder() -> FrozenFinBertEncoder:
    encoder = object.__new__(FrozenFinBertEncoder)
    encoder.config = FinBertConfig(maximum_length=6, stride=1, batch_size=2)
    encoder._torch = torch
    encoder._tokenizer = FakeTokenizer()
    encoder._model = FakeModel()
    encoder._device = torch.device("cpu")
    encoder._sentiment_indices = (0, 1, 2)
    encoder._content_capacity = 4
    encoder._embedding_dimension = 4
    return encoder


def test_cross_document_batching_matches_per_document_reference() -> None:
    texts = ("1 2 3 4 5 6", "7 8", "9 10 11 12 13", "14 15")
    reference_encoder = _encoder()
    reference = tuple(reference_encoder.encode(text) for text in texts)
    reference_calls = reference_encoder._model.calls
    batched_encoder = _encoder()

    batched = batched_encoder.encode_many(texts)

    assert batched_encoder._model.calls < reference_calls
    for expected, actual in zip(reference, batched, strict=True):
        assert expected.token_count == actual.token_count
        assert expected.chunk_count == actual.chunk_count
        assert np.allclose(expected.embedding, actual.embedding, atol=1e-6)
        assert np.allclose(
            expected.sentiment_probabilities,
            actual.sentiment_probabilities,
            atol=1e-6,
        )
