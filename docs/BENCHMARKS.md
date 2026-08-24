# Inference benchmarks

## Decision and implementation

CPU profiling of the correct reference feature path showed that model forwards dominated runtime
and that one short document caused one forward call. The implemented change tokenizes every event,
flattens its chunks into shared batches, performs fewer FinBERT calls, and scatters outputs back to
event-level unique-token-weighted aggregates. The cache key records this batching policy.

The benchmark alternates reference and optimized runs after warmup. A run is rejected unless token
and chunk counts match and embeddings/sentiment probabilities remain within fixed tolerances.

## Measured results

Environment: Apple arm64 CPU, macOS 26.5.2, Python 3.14.7, PyTorch 2.13.0, Transformers 5.15.1,
six PyTorch compute threads and eight interop threads. FinBERT batch size was eight.

| Workload | Reference median | Batched median | Speedup | Forward calls | Parity |
| --- | ---: | ---: | ---: | ---: | ---: |
| 30 short synthetic docs, 210 tokens | 833.63 ms | 136.37 ms | 6.11× | 30 → 4 | pass |
| 12 expanded synthetic docs, 8,400 tokens | 2,486.14 ms | 2,127.85 ms | 1.17× | 12 → 3 | pass |
| 30-row, 773-feature event MLP | 0.476 ms | 0.087 ms | 5.47× | n/a | pass |

The short-text result primarily measures removed per-forward overhead. The expanded workload averages
700 tokens per document and shows that transformer compute dominates for longer text. It repeats
synthetic sentences and is a stress test, not a substitute for a representative real-transcript
corpus. The MLP measurement is sub-millisecond and should not be extrapolated to larger systems.

Raw reports are in `benchmarks/results/`; reproduction instructions are in `benchmarks/README.md`.
No predictive or economic result is implied by these measurements.
