# Earnings Call Analyzer: Project Charter

## Objective

Build a point-in-time research system that measures earnings-call language and tests whether the
text adds incremental information about a stock's post-call market-adjusted direction.

This project is an event-level prediction study, not a claim that sentiment alone is a profitable
strategy. A trading claim is out of scope until transcript availability, execution timing, and
out-of-sample costs can be defended.

## Primary research question

Given the complete text of an earnings call at its verified availability timestamp, what is the
calibrated probability that the stock will outperform SPY from the first tradable regular-session
open through that session's close?

For event `e`, let `s(e)` be the first market session whose open is at or after the transcript's
`available_at` timestamp:

```text
stock_return(e)     = adjusted_close_stock(s) / adjusted_open_stock(s) - 1
benchmark_return(e) = adjusted_close_SPY(s)   / adjusted_open_SPY(s)   - 1
abnormal_return(e)  = stock_return(e) - benchmark_return(e)
label(e)            = 1 if abnormal_return(e) > 0 else 0
```

The zero threshold, SPY benchmark, and one-session horizon are frozen for the primary experiment.
Sector-adjusted and five-session labels are secondary analyses and must not replace the primary
result after its test set has been examined.

## Information set

Features may use only data with a timestamp less than or equal to `available_at`. The full
transcript must not be treated as available at the call date, call start, or call end unless the
data source proves that availability. Vendor revisions published later are separate artifacts.

The initial implementation uses synthetic fixtures. Real experiments are blocked until a source
provides acceptable usage rights, historical coverage, and a defensible availability timestamp.

## Initial scope

- U.S.-listed common stocks with a stable company identifier.
- English-language quarterly earnings calls.
- Complete calls with prepared remarks and Q&A where speaker metadata is available.
- SPY as the frozen primary benchmark.
- Event-level binary classification with calibrated probabilities.
- Python 3.11+ and standard-library ingestion for the first vertical slice.
- Local, reproducible batch research; no live trading or order submission.

## Explicit non-goals

- Scraping transcript websites without permission.
- Predicting the announcement gap using a transcript published after that gap.
- Random train/test splits or transcript-chunk-level splits.
- A stock dashboard, live signal service, or brokerage integration.
- Fine-tuning a transformer before classical and non-text baselines exist.
- Adding C++, CUDA, cloud services, or distributed systems without a measured bottleneck.
- Presenting historical association as deployable alpha.

## Employer-facing evidence

If completed, the project should demonstrate:

- Point-in-time event-study design and realistic information timing.
- Data contracts, immutable source artifacts, deterministic builds, and validation.
- Leakage-aware temporal evaluation and calibrated classification.
- NLP baselines, long-document aggregation, PyTorch inference, and ablation studies.
- Profiling and evidence-based optimization of tokenization and inference.
- Honest separation of prediction quality from economic simulation.

## Evaluation policy

Model selection will use chronological training and validation periods. A final chronological test
period will remain untouched until the pipeline and hyperparameters are frozen. All chunks from one
call belong to the same event and therefore the same split. Return horizons that cross a fold
boundary must be purged.

Primary metrics will be log loss, Brier score, Matthews correlation coefficient, and balanced
accuracy. ROC-AUC, calibration plots, and clustered confidence intervals are supporting evidence.
Accuracy alone is not sufficient.

Economic analysis is a later gate. If performed, it must begin trading no earlier than the first
tradable time after verified availability and include spread, slippage, fees, latency, overlapping
positions, and risk limits.

## Phase 0 decision log

| Decision | Status | Rationale |
| --- | --- | --- |
| Primary horizon | Frozen: first eligible open to same-session close | Excludes the announcement gap and keeps the first label auditable |
| Primary benchmark | Frozen: SPY | Simple baseline before sector or beta adjustments |
| Primary task | Frozen: binary sign of abnormal return | Supports calibration and a clear baseline |
| Transcript source | Blocked pending source audit | Licensing and historical `available_at` are hard requirements |
| Market-data source | Blocked pending source audit | Must provide consistently adjusted open/close and stable coverage |
| Initial fixtures | Synthetic only | Tests behavior without redistributing licensed text |

## Gate to model development

A real-data baseline experiment may not begin until the data audit confirms all of the following:

1. Transcript redistribution and derived-feature usage are permitted.
2. `available_at` has a documented meaning and is historically populated.
3. Company identifiers, revisions, and call periods can be deduplicated.
4. Price adjustment and exchange-session semantics are documented.
5. Coverage is sufficient for chronological train, validation, and test periods.
6. Coverage bias, delistings, and missing events have been measured.
