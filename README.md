# SEC Filing Language Analyzer

This project asks whether language in SEC 10-Q and 10-K filings improves prediction of a stock's next eligible session direction after adjusting for the market.

## See it run

Both images use the synthetic inputs shipped in the repo (`tests/fixtures/` and `benchmarks/generate_synthetic_corpus.py`). No SEC requests, paid data or FinBERT model were used, so the scores below check that the software works and are not research results.

![Terminal output of the test suite and the label-events fixture](docs/images/fixture-labeling.png)

1. **Tests:** the suite passes; the three skipped tests need the optional PyTorch extra.
2. **Released after the close:** ACME's synthetic call becomes available at 23:00 UTC on Jan 2.
3. **Released during a session:** BETA's call becomes available at 15:00 UTC on Jan 3, while that session is open, so its label moves to the next session (Monday, Jan 6).
4. **Market adjustment:** the label uses the stock's session return minus the SPY return.
5. **Direction:** a positive abnormal return becomes label 1 and a negative one becomes 0.

![Terminal output of the synthetic corpus going through build-dataset, create-splits and run-baselines](docs/images/synthetic-pipeline.png)

1. **Dataset build:** all 30 synthetic events are archived, aligned to a session and labeled, with none rejected.
2. **Chronological splits:** events are assigned to train, validation and test by date.
3. **Baselines:** the report, test predictions and a manifest are written for the run.
4. **Model comparison:** balanced accuracy and Brier score on the test split. The historical prior is the 0.5 reference; the other models score near perfect because the synthetic corpus is built so its text and surprise encode the direction.
5. **Guards:** the test split is not used for fitting, and the report marks any text-over-surprise claim as needing frozen licensed data.

Reproduce with `make fixture` and the commands in [benchmarks/README.md](benchmarks/README.md) followed by `create-splits` and `run-baselines` as shown above.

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
