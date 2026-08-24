"""Frozen FinBERT inference with deterministic long-document aggregation."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from earnings_call_analyzer.ml.chunking import chunk_token_ids, unique_token_weights
from earnings_call_analyzer.ml.feature_store import EncodedTranscript

DEFAULT_FINBERT_MODEL_ID = "ProsusAI/finbert"
DEFAULT_FINBERT_REVISION = "f210365adea9d5d19ff6a99f8658d1d94f58f584"
SENTIMENT_ORDER = ("negative", "neutral", "positive")
_COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True, slots=True)
class FinBertConfig:
    model_id: str = DEFAULT_FINBERT_MODEL_ID
    revision: str = DEFAULT_FINBERT_REVISION
    maximum_length: int = 512
    stride: int = 64
    batch_size: int = 8
    device: str = "cpu"
    local_files_only: bool = False

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id must be non-empty")
        if not _COMMIT_PATTERN.fullmatch(self.revision):
            raise ValueError("revision must be a full 40-character model commit hash")
        if self.maximum_length < 3:
            raise ValueError("maximum_length must leave room for content and special tokens")
        if self.stride < 0:
            raise ValueError("stride must be non-negative")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.device not in {"cpu", "cuda", "mps"}:
            raise ValueError("device must be one of: cpu, cuda, mps")


def _optional_stack() -> tuple[Any, Any, Any, str]:
    try:
        import torch
        import transformers
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise ValueError(
            'FinBERT extraction requires the optional dependencies: pip install -e ".[ml]"'
        ) from exc
    return torch, AutoModelForSequenceClassification, AutoTokenizer, transformers.__version__


def _sentiment_indices(id_to_label: Mapping[Any, Any], label_count: int) -> tuple[int, int, int]:
    normalized = {int(index): str(label).strip().lower() for index, label in id_to_label.items()}
    if set(normalized) != set(range(label_count)):
        raise ValueError("model id2label mapping does not cover every output label")
    indices: list[int] = []
    for sentiment in SENTIMENT_ORDER:
        matches = [index for index, label in normalized.items() if label == sentiment]
        if len(matches) != 1:
            raise ValueError(
                "model labels must contain exactly one negative, neutral, and positive class"
            )
        indices.append(matches[0])
    return tuple(indices)  # type: ignore[return-value]


class FrozenFinBertEncoder:
    """Use a pinned classifier checkpoint as an inference-only feature extractor."""

    def __init__(self, config: FinBertConfig | None = None) -> None:
        self.config = config or FinBertConfig()
        torch, model_factory, tokenizer_factory, transformers_version = _optional_stack()
        self._torch = torch
        self._transformers_version = transformers_version
        self._tokenizer = tokenizer_factory.from_pretrained(
            self.config.model_id,
            revision=self.config.revision,
            local_files_only=self.config.local_files_only,
            trust_remote_code=False,
        )
        self._model = model_factory.from_pretrained(
            self.config.model_id,
            revision=self.config.revision,
            local_files_only=self.config.local_files_only,
            trust_remote_code=False,
        )
        if self.config.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        if self.config.device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS was requested but is not available")
        self._device = torch.device(self.config.device)
        self._model.to(self._device)
        self._model.eval()
        for parameter in self._model.parameters():
            parameter.requires_grad_(False)

        label_count = int(self._model.config.num_labels)
        if label_count != 3:
            raise ValueError(f"FinBERT classifier must expose 3 labels, found {label_count}")
        self._sentiment_indices = _sentiment_indices(self._model.config.id2label, label_count)
        special_tokens = int(self._tokenizer.num_special_tokens_to_add(pair=False))
        if special_tokens != 2:
            raise ValueError("FinBERT tokenizer must add exactly CLS and SEP for one sequence")
        if not isinstance(self._tokenizer.cls_token_id, int) or not isinstance(
            self._tokenizer.sep_token_id, int
        ):
            raise ValueError("FinBERT tokenizer must define integer CLS and SEP token IDs")
        self._content_capacity = self.config.maximum_length - special_tokens
        if self._content_capacity < 1 or self.config.stride >= self._content_capacity:
            raise ValueError("maximum_length and stride leave no forward progress for content")
        self._embedding_dimension = int(self._model.config.hidden_size)

    @property
    def metadata(self) -> Mapping[str, Any]:
        return {
            "aggregation": "unique-token-weighted-mean",
            "batch_size": self.config.batch_size,
            "device": self.config.device,
            "document_batching": "cross-document-chunk-batching-v1",
            "embedding_dimension": self._embedding_dimension,
            "embedding_pooling": "last-hidden-state-first-token",
            "maximum_length": self.config.maximum_length,
            "model_id": self.config.model_id,
            "model_revision": self.config.revision,
            "sentiment_order": list(SENTIMENT_ORDER),
            "stride": self.config.stride,
            "torch_interop_threads": self._torch.get_num_interop_threads(),
            "torch_threads": self._torch.get_num_threads(),
            "torch_version": self._torch.__version__,
            "transformers_version": self._transformers_version,
        }

    def _prepare(self, window: tuple[int, ...]) -> dict[str, list[int]]:
        input_ids = [self._tokenizer.cls_token_id, *window, self._tokenizer.sep_token_id]
        prepared = {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
        }
        if "token_type_ids" in self._tokenizer.model_input_names:
            prepared["token_type_ids"] = [0] * len(input_ids)
        return prepared

    def _token_windows(
        self, text: str
    ) -> tuple[list[int], tuple[tuple[int, ...], ...], tuple[int, ...]]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("FinBERT input text must be non-empty")
        token_ids = self._tokenizer.encode(text, add_special_tokens=False, verbose=False)
        windows = chunk_token_ids(
            token_ids,
            content_capacity=self._content_capacity,
            stride=self.config.stride,
        )
        weights = unique_token_weights(windows, stride=self.config.stride)
        return token_ids, windows, weights

    def encode_many(self, texts: Sequence[str]) -> tuple[EncodedTranscript, ...]:
        """Batch chunks across transcripts while preserving event-level aggregation."""

        if isinstance(texts, (str, bytes)) or not texts:
            raise ValueError("FinBERT batch input must be a non-empty text sequence")
        documents = tuple(self._token_windows(text) for text in texts)
        flat_windows: list[tuple[int, ...]] = []
        locations: list[tuple[int, int]] = []
        for document_index, (_, windows, weights) in enumerate(documents):
            for window, weight in zip(windows, weights, strict=True):
                flat_windows.append(window)
                locations.append((document_index, weight))

        embedding_sums = np.zeros(
            (len(documents), self._embedding_dimension), dtype=np.float64
        )
        sentiment_sums = np.zeros((len(documents), 3), dtype=np.float64)
        with self._torch.inference_mode():
            for start in range(0, len(flat_windows), self.config.batch_size):
                batch_windows = flat_windows[start : start + self.config.batch_size]
                prepared = [self._prepare(window) for window in batch_windows]
                batch = self._tokenizer.pad(prepared, padding=True, return_tensors="pt")
                batch = {key: value.to(self._device) for key, value in batch.items()}
                output = self._model(
                    **batch,
                    output_hidden_states=True,
                    return_dict=True,
                )
                hidden = output.hidden_states[-1][:, 0, :]
                probability = self._torch.softmax(output.logits, dim=-1)
                probability = probability[:, list(self._sentiment_indices)]
                batch_embeddings = hidden.float().cpu().numpy().astype(np.float64)
                batch_sentiment = probability.float().cpu().numpy().astype(np.float64)
                batch_locations = locations[start : start + len(batch_windows)]
                for row, (document_index, weight) in enumerate(batch_locations):
                    embedding_sums[document_index] += weight * batch_embeddings[row]
                    sentiment_sums[document_index] += weight * batch_sentiment[row]

        return tuple(
            EncodedTranscript(
                embedding=(embedding_sums[index] / len(token_ids)).astype(np.float32),
                sentiment_probabilities=(sentiment_sums[index] / len(token_ids)).astype(
                    np.float32
                ),
                token_count=len(token_ids),
                chunk_count=len(windows),
            )
            for index, (token_ids, windows, _) in enumerate(documents)
        )

    def encode(self, text: str) -> EncodedTranscript:
        return self.encode_many((text,))[0]
