from __future__ import annotations

from typing import Any

import numpy as np

from earnings_call_analyzer.benchmarking import (
    BenchmarkConfig,
    benchmark_event_model_batching,
    benchmark_finbert_document_batching,
)
from earnings_call_analyzer.ml.feature_store import EncodedTranscript


class FakeBenchmarkEncoder:
    @property
    def metadata(self) -> dict[str, Any]:
        return {"batch_size": 4, "device": "cpu", "model_id": "fake"}

    def encode(self, text: str) -> EncodedTranscript:
        return self.encode_many((text,))[0]

    def encode_many(self, texts: tuple[str, ...]) -> tuple[EncodedTranscript, ...]:
        return tuple(
            EncodedTranscript(
                embedding=np.asarray([len(text), len(text.split())], dtype=np.float32),
                sentiment_probabilities=np.asarray([0.2, 0.3, 0.5], dtype=np.float32),
                token_count=len(text.split()),
                chunk_count=1,
            )
            for text in texts
        )


class FakeEventModelBundle:
    def predict_probabilities(
        self, features: np.ndarray, *, batch_size: int = 256
    ) -> np.ndarray:
        del batch_size
        return 1.0 / (1.0 + np.exp(-features[:, 0].astype(np.float64)))


def test_finbert_benchmark_records_parity_and_strategy_metadata() -> None:
    report = benchmark_finbert_document_batching(
        FakeBenchmarkEncoder(),
        ("one two", "three four five", "six"),
        config=BenchmarkConfig(warmup_runs=0, measured_runs=3),
    )

    assert report["correctness"]["passed"] is True
    assert report["inputs"] == {
        "document_count": 3,
        "total_chunk_count": 3,
        "total_token_count": 6,
    }
    assert set(report["strategies"]) == {
        "cross_document_batching",
        "per_document_reference",
    }
    assert report["strategies"]["cross_document_batching"]["runs"] == 3


def test_event_model_benchmark_records_probability_parity() -> None:
    features = np.asarray([[0.0, 1.0], [1.0, 2.0], [-1.0, 3.0]], dtype=np.float32)

    report = benchmark_event_model_batching(
        FakeEventModelBundle(),
        features,
        optimized_batch_size=2,
        config=BenchmarkConfig(warmup_runs=0, measured_runs=3),
    )

    assert report["correctness"] == {
        "maximum_probability_absolute_difference": 0.0,
        "passed": True,
    }
    assert report["inputs"] == {"event_count": 3, "feature_dimension": 2}
    assert report["strategies"]["per_event_reference"]["runs"] == 3
