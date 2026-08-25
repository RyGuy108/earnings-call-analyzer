# Earnings Call Analyzer

[![CI](https://github.com/RyGuy108/earnings-call-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/RyGuy108/earnings-call-analyzer/actions/workflows/ci.yml)

A leakage-aware research pipeline for testing whether earnings-call language helps predict a
stock's post-call, market-adjusted direction.

## What it does

- Validates and archives transcript and market data using content hashes.
- Stages provider artifacts and audits point-in-time security identity without storing credentials.
- Validates NYSE sessions and aligns each transcript to the first eligible market open.
- Labels the stock's open-to-close return relative to SPY for the same session.
- Creates chronological, purged train/validation/test assignments.
- Evaluates historical-prior, earnings-surprise, financial-lexicon, and TF-IDF baselines.
- Measures incremental text value with paired company-cluster comparisons and generalization slices.
- Freezes study inputs, verifies output hashes, and reports train-referenced temporal drift.
- Catalogs verified runs in append-only SQLite and audits calibration and calendar-time sensitivity.
- Extracts pinned frozen-FinBERT features and trains a small event-level PyTorch classifier.
- Runs expanding-window ablations, error analysis, and a gated proxy-cost simulation.
- Profiles and benchmarks numerically checked batched inference.

The checked-in fixtures are synthetic. No empirical performance or profitability result is claimed.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest
earnings-call-analyzer build-dataset \
  --transcripts tests/fixtures/transcripts.jsonl \
  --market-bars tests/fixtures/market_bars.csv \
  --output-dir outputs/fixture
```

Install `.[dev,ml]` to use the optional FinBERT and PyTorch commands.

## Documentation

- [Project charter](docs/PROJECT_CHARTER.md)
- [Data contract](docs/DATA_CONTRACT.md)
- [Real-data pilot decision](docs/REAL_DATA_PILOT.md)
- [Affordable data fallback](docs/AFFORDABLE_DATA_FALLBACK.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Modeling contract](docs/MODELING.md)
- [Evaluation and simulation](docs/EVALUATION.md)
- [Benchmarks](docs/BENCHMARKS.md)
- [Interview guide](docs/INTERVIEW_GUIDE.md)
