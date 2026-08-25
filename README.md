# SEC Filing Language Analyzer

[![CI](https://github.com/RyGuy108/earnings-call-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/RyGuy108/earnings-call-analyzer/actions/workflows/ci.yml)

A point-in-time NLP research pipeline for testing whether 10-Q/10-K language helps predict a
stock's next eligible session, market-adjusted direction.

It downloads a deterministic SEC EDGAR sample, preserves acceptance times and revisions, validates
and hashes every artifact, builds leakage-aware labels and temporal splits, evaluates classical and
frozen-FinBERT models, and keeps prediction results separate from a cost-aware simulation.

The public coverage audit passed with 208 filings from 28 companies across eight calendar quarters.
No predictive or profitability result is claimed: the real adjusted-price input still requires an
authorized market-data account.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest

export SEC_USER_AGENT="Independent Student Research your-email@example.com"
earnings-call-analyzer build-sec-filing-pilot \
  --spec configs/sec_filing_pilot.json \
  --output-dir outputs/sec-filing-pilot
```

Use `build-filing-dataset` after supplying adjusted daily bars in the documented CSV contract.
Install `.[dev,ml]` for FinBERT and PyTorch commands.

## Documentation

- [Project charter](docs/PROJECT_CHARTER.md)
- [Data contract](docs/DATA_CONTRACT.md)
- [SEC pilot results](docs/SEC_FILING_PILOT_RESULTS.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Modeling and evaluation](docs/MODELING.md)
- [Interview guide](docs/INTERVIEW_GUIDE.md)
