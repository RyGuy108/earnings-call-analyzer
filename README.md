# SEC Filing Language Analyzer

This project asks whether language in SEC 10-Q and 10-K filings improves prediction of a stock's next eligible session direction after adjusting for the market.

## How it works

The Python pipeline archives SEC EDGAR filings with acceptance timestamps, revisions, and content hashes. The dataset builder uses those timestamps to align each filing with the next eligible trading session, then splits the data chronologically. The modeling code compares classical text features and frozen FinBERT features. The cost-aware trading simulation is reported separately from prediction metrics.

The [public data audit](docs/SEC_FILING_PILOT_RESULTS.md) covers 208 filings from 28 companies across eight quarters. Evaluating the prediction task requires a separate adjusted-price dataset.

## Run locally

Use Python 3.11+. SEC requests require a user agent with your contact information.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest

export SEC_USER_AGENT="Your Name your-email@example.com"
earnings-call-analyzer build-sec-filing-pilot \
  --spec configs/sec_filing_pilot.json \
  --output-dir outputs/sec-filing-pilot
```

With market data available, run `earnings-call-analyzer build-filing-dataset --help`. See the [CSV contract](docs/DATA_CONTRACT.md) and [modeling notes](docs/MODELING.md). Install `.[dev,ml]` for FinBERT and PyTorch.
