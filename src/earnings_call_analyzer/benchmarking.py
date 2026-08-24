"""Reproducible before/after inference benchmarks with correctness gates."""

from __future__ import annotations

import platform
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from earnings_call_analyzer.ml.feature_store import EncodedTranscript

BENCHMARK_SCHEMA_VERSION = "1"


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    warmup_runs: int = 2
    measured_runs: int = 7

    def __post_init__(self) -> None:
        if self.warmup_runs < 0 or self.measured_runs < 3:
            raise ValueError("warmup_runs must be non-negative and measured_runs at least three")


def _environment() -> dict[str, str]:
    return {
        "machine": platform.machine(),
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "python": sys.version.split()[0],
    }


def _latency_summary(seconds: Sequence[float], item_count: int) -> dict[str, float | int]:
    values = np.asarray(seconds, dtype=np.float64)
    median = float(np.median(values))
    return {
        "documents_per_second_at_median": item_count / median,
        "maximum_milliseconds": float(values.max() * 1_000.0),
        "median_milliseconds": median * 1_000.0,
        "minimum_milliseconds": float(values.min() * 1_000.0),
        "p95_milliseconds": float(np.quantile(values, 0.95) * 1_000.0),
        "runs": len(seconds),
    }


def _measure(
    operation: Callable[[], object],
    *,
    runs: int,
    synchronize: Callable[[], None],
) -> list[float]:
    durations: list[float] = []
    for _ in range(runs):
        synchronize()
        started = time.perf_counter_ns()
        operation()
        synchronize()
        durations.append((time.perf_counter_ns() - started) / 1_000_000_000.0)
    return durations


def _device_synchronizer(device: str) -> Callable[[], None]:
    if device == "cpu":
        return lambda: None
    try:
        import torch
    except ImportError as exc:
        raise ValueError("accelerator benchmarking requires PyTorch") from exc
    if device == "cuda":
        return torch.cuda.synchronize
    if device == "mps" and hasattr(torch, "mps"):
        return torch.mps.synchronize
    raise ValueError(f"unsupported benchmark device {device!r}")


def _feature_differences(
    reference: Sequence[EncodedTranscript], optimized: Sequence[EncodedTranscript]
) -> dict[str, float | bool]:
    if len(reference) != len(optimized):
        raise ValueError("benchmark strategies returned different document counts")
    embedding_difference = max(
        float(np.max(np.abs(left.embedding - right.embedding)))
        for left, right in zip(reference, optimized, strict=True)
    )
    sentiment_difference = max(
        float(
            np.max(
                np.abs(left.sentiment_probabilities - right.sentiment_probabilities)
            )
        )
        for left, right in zip(reference, optimized, strict=True)
    )
    counts_equal = all(
        left.token_count == right.token_count and left.chunk_count == right.chunk_count
        for left, right in zip(reference, optimized, strict=True)
    )
    if not counts_equal or embedding_difference > 1e-5 or sentiment_difference > 1e-6:
        raise ValueError("optimized FinBERT batching failed correctness parity")
    return {
        "chunk_and_token_counts_equal": counts_equal,
        "maximum_embedding_absolute_difference": embedding_difference,
        "maximum_sentiment_absolute_difference": sentiment_difference,
        "passed": True,
    }


def benchmark_finbert_document_batching(
    encoder: Any,
    texts: Sequence[str],
    *,
    config: BenchmarkConfig | None = None,
) -> dict[str, Any]:
    config = config or BenchmarkConfig()
    if isinstance(texts, (str, bytes)) or not texts:
        raise ValueError("FinBERT benchmark requires a non-empty text sequence")
    texts = tuple(texts)
    metadata = dict(encoder.metadata)
    device = str(metadata.get("device", "cpu"))
    synchronize = _device_synchronizer(device)

    def per_document() -> tuple[EncodedTranscript, ...]:
        return tuple(encoder.encode(text) for text in texts)

    def cross_document() -> tuple[EncodedTranscript, ...]:
        return tuple(encoder.encode_many(texts))

    reference = per_document()
    optimized = cross_document()
    correctness = _feature_differences(reference, optimized)
    for _ in range(config.warmup_runs):
        per_document()
        cross_document()

    baseline_durations: list[float] = []
    optimized_durations: list[float] = []
    for run in range(config.measured_runs):
        ordered = (
            ((per_document, baseline_durations), (cross_document, optimized_durations))
            if run % 2 == 0
            else ((cross_document, optimized_durations), (per_document, baseline_durations))
        )
        for operation, destination in ordered:
            destination.extend(_measure(operation, runs=1, synchronize=synchronize))

    baseline = _latency_summary(baseline_durations, len(texts))
    optimized_summary = _latency_summary(optimized_durations, len(texts))
    total_chunks = sum(item.chunk_count for item in optimized)
    batch_size = int(metadata["batch_size"])
    baseline_forward_passes = sum(
        (item.chunk_count + batch_size - 1) // batch_size for item in optimized
    )
    optimized_forward_passes = (total_chunks + batch_size - 1) // batch_size
    return {
        "benchmark": "finbert_cross_document_chunk_batching",
        "comparison": {
            "median_speedup": (
                baseline["median_milliseconds"] / optimized_summary["median_milliseconds"]
            ),
            "model_forward_pass_reduction": baseline_forward_passes
            - optimized_forward_passes,
        },
        "configuration": asdict(config),
        "correctness": correctness,
        "encoder": metadata,
        "environment": _environment(),
        "inputs": {
            "document_count": len(texts),
            "total_chunk_count": total_chunks,
            "total_token_count": sum(item.token_count for item in optimized),
        },
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "strategies": {
            "cross_document_batching": {
                **optimized_summary,
                "estimated_model_forward_passes": optimized_forward_passes,
            },
            "per_document_reference": {
                **baseline,
                "estimated_model_forward_passes": baseline_forward_passes,
            },
        },
    }


def benchmark_event_model_batching(
    bundle: Any,
    features: np.ndarray,
    *,
    optimized_batch_size: int = 256,
    config: BenchmarkConfig | None = None,
) -> dict[str, Any]:
    config = config or BenchmarkConfig()
    matrix = np.asarray(features, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] < 1:
        raise ValueError("event-model benchmark requires a non-empty feature matrix")
    if optimized_batch_size < 2:
        raise ValueError("optimized_batch_size must be at least two")

    def per_event() -> np.ndarray:
        return bundle.predict_probabilities(matrix, batch_size=1)

    def batched() -> np.ndarray:
        return bundle.predict_probabilities(matrix, batch_size=optimized_batch_size)

    reference = per_event()
    optimized = batched()
    maximum_difference = float(np.max(np.abs(reference - optimized)))
    if maximum_difference > 1e-6:
        raise ValueError("batched event-model inference failed correctness parity")
    for _ in range(config.warmup_runs):
        per_event()
        batched()
    per_event_durations: list[float] = []
    batched_durations: list[float] = []
    for run in range(config.measured_runs):
        ordered = (
            ((per_event, per_event_durations), (batched, batched_durations))
            if run % 2 == 0
            else ((batched, batched_durations), (per_event, per_event_durations))
        )
        for operation, destination in ordered:
            destination.extend(_measure(operation, runs=1, synchronize=lambda: None))
    per_event_summary = _latency_summary(per_event_durations, matrix.shape[0])
    batched_summary = _latency_summary(batched_durations, matrix.shape[0])
    return {
        "benchmark": "event_model_batching",
        "comparison": {
            "median_speedup": (
                per_event_summary["median_milliseconds"]
                / batched_summary["median_milliseconds"]
            )
        },
        "configuration": {
            **asdict(config),
            "optimized_batch_size": optimized_batch_size,
        },
        "correctness": {
            "maximum_probability_absolute_difference": maximum_difference,
            "passed": True,
        },
        "environment": _environment(),
        "inputs": {
            "event_count": int(matrix.shape[0]),
            "feature_dimension": int(matrix.shape[1]),
        },
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "strategies": {
            "batched": batched_summary,
            "per_event_reference": per_event_summary,
        },
    }
