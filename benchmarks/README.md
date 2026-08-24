# Reproducing the inference benchmark

Generate the deterministic 30-event software corpus and build it:

```bash
python benchmarks/generate_synthetic_corpus.py --output-dir outputs/benchmark-input
earnings-call-analyzer build-dataset \
  --transcripts outputs/benchmark-input/transcripts.jsonl \
  --market-bars outputs/benchmark-input/market_bars.csv \
  --output-dir outputs/benchmark-dataset
```

The generator also writes matching security-master, empty corporate-action, and earnings-surprise
files for exercising the audit and control-model commands. The synthetic surprise deliberately
encodes the synthetic direction; it validates software behavior and must never be presented as a
research result.

Use the printed build directory in the benchmark command:

```bash
earnings-call-analyzer benchmark-inference \
  --build-dir <build-directory> \
  --output outputs/inference-benchmark.json \
  --maximum-documents 30 --warmup-runs 2 --measured-runs 7 \
  --batch-size 8 --device cpu --local-files-only
```

Remove `--local-files-only` on the first run if the pinned FinBERT checkpoint is not cached. Add
`--synthetic-text-repetitions 100 --maximum-documents 12` to reproduce the disclosed long-text
stress workload. The raw checked-in reports record input hashes, library versions, thread counts,
hardware family, run counts, latency distributions, and numerical parity.

These corpora are for software benchmarking only. They are not market evidence.
