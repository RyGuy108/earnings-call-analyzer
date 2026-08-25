# SEC Filing Language Analyzer: Project Charter

## Objective

Build a point-in-time research system that measures language in public 10-Q and 10-K filings and
tests whether it adds information about a stock's next eligible regular-session, market-adjusted
direction. SEC filings replace the unavailable commercial earnings-call corpus; the project does
not describe filings as calls or retain call-specific claims.

## Primary research question

Given the complete visible filing text at a conservative availability timestamp, what is the
calibrated probability that the stock will outperform SPY from the first eligible regular-session
open through that session's close?

```text
stock_return(e)     = adjusted_close_stock(s) / adjusted_open_stock(s) - 1
benchmark_return(e) = adjusted_close_SPY(s)   / adjusted_open_SPY(s)   - 1
abnormal_return(e)  = stock_return(e) - benchmark_return(e)
label(e)            = 1 if abnormal_return(e) > 0 else 0
```

Session `s` is the first exchange session whose open is at or after `available_at`. The primary
benchmark, horizon, and zero threshold are fixed before real labels are inspected.

## Information set

The exact EDGAR primary-document bytes, accession, CIK, form, period end, acceptance time, retrieval
time, and SHA-256 revision are preserved. Historical availability is conservatively reconstructed
as acceptance plus five minutes. Features may use only information available by that cutoff.
Amendments and conflicting company/fiscal-period records are not silently substituted.

The passed SEC pilot is an ingestion and coverage result only. Model fitting remains blocked until
adjusted stock and SPY bars are obtained under acceptable usage terms and audited for identity,
adjustments, missing sessions, and delistings.

## Scope

- Public English-language 10-Q and 10-K primary documents from SEC EDGAR.
- Nasdaq/NYSE single-listing candidates identified by zero-padded CIK.
- 2024-01-01 through 2025-12-31 for the bounded public pilot.
- Event-level binary classification with chronological, grouped, purged splits.
- Local, reproducible batch research; no live trading or order submission.
- Classical baselines before frozen FinBERT features and the small PyTorch event model.

## Explicit non-goals

- Scraping commercial transcript sites or redistributing restricted market data.
- Calling SEC filings earnings-call transcripts.
- Predicting the pre-acceptance price gap.
- Random event splits, token/chunk-level samples, or test-set tuning.
- Treating a filing-derived EPS change as an analyst earnings surprise.
- Claiming predictive value before a frozen out-of-sample run with authorized prices.
- Claiming tradable alpha from daily bars or proxy transaction costs.

## Employer-facing evidence

The completed implementation demonstrates strict data contracts, bounded and respectful SEC access,
content-addressed caches, deterministic universe selection, point-in-time event labeling, temporal
evaluation, calibration, long-document NLP, safe model artifacts, diagnostics, and measured inference
benchmarking. The strongest design decision is the refusal to turn a data-access problem into an
unlicensed scrape or a mislabeled dataset.

## Evaluation policy

Model selection uses chronological training and validation intervals. A final chronological test
interval remains untouched until inputs, splits, features, and hyperparameters are frozen. Primary
metrics are log loss, Brier score, Matthews correlation coefficient, and balanced accuracy, with
company-clustered uncertainty and calendar-time sensitivity.

Economic simulation is secondary and must start no earlier than the recorded eligible open, account
for spread, slippage, fees, latency, overlapping positions, and risk limits, and remain explicitly
ineligible for an economic claim without quote/fill evidence.

## Evidence gate

The SEC text-source gate passed. A real predictive study requires all of the following before use:

1. Authorized, consistently adjusted stock and SPY open/close bars for the fixed period.
2. Stable point-in-time security identity and documented corporate-action treatment.
3. Measured missingness, delisting, and survivorship limitations.
4. Frozen train/validation/test intervals before final evaluation.
5. No performance interpretation from the coverage pilot itself.
