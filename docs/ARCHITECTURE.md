# Architecture

## Design principles

1. Timing correctness is enforced in domain objects, not left to notebook convention.
2. SEC filings and call transcripts are distinct event types behind a shared text-event boundary.
3. Raw bytes are immutable and content-addressed; normalized outputs are deterministic.
4. Acquisition, text normalization, market labeling, research, and simulation remain separate.
5. Models never choose price bars, event cutoffs, or split dates.
6. Optimization follows profiling and requires numerical parity plus measured latency.

## Pipeline

```text
SEC ticker universe ── deterministic CIK hash sample
                              │
SEC submissions ── accession/form/acceptance validation
                              │
SEC primary documents ── visible text + inline-XBRL metadata
                              │
              immutable cache + filing JSONL + coverage audit
                              │
authorized adjusted bars ─────┤
                              ▼
                first eligible exchange session label
                              │
             grouped chronological purged assignments
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
 historical/lexicon      TF-IDF logistic       frozen FinBERT
        │                     │                     │
        └─────────────────────┴────────────── small PyTorch MLP
                              │
               validation-only calibration + OOS metrics
                              │
        drift, slices, ablations, uncertainty, error analysis
                              │
           verified manifests + append-only experiment registry
                              │
                 separately gated proxy-cost simulation
```

The SEC coverage audit stops before market labels and model fitting. This makes it structurally
impossible for the public-data pilot to emit predictive performance.

## Module responsibilities

| Module | Responsibility |
| --- | --- |
| `sec_ingestion.py` | Fair-access HTTP, bounded retry, verified cache, pilot orchestration |
| `sec_filing_pilot.py` | Strict pilot spec, deterministic sample, coverage gates |
| `sec_filings.py` | Visible HTML extraction, DEI metadata checks, filing event contract |
| `text_events.py` | Honest shared boundary for filing and transcript text events |
| `market_data.py` | Strict adjusted-bar CSV parsing and unique session keys |
| `calendar.py` | Authoritative exchange sessions, holidays, and early closes |
| `labels.py` | First-eligible-session alignment and abnormal-direction label |
| `pipeline.py` | Transcript or filing dataset build, rejection audit, manifest commit |
| `dataset.py` | Hash-checked text/label join and coverage diagnostics |
| `splits.py` | Explicit chronological grouping, embargo, and outcome purging |
| `baselines.py` | Prior, lexicon, TF-IDF, and optional non-text control models |
| `ml/*` | Deterministic chunking, frozen FinBERT features, safe PyTorch model |
| `evaluation.py` | Metrics, calibration, clustered uncertainty, generalization slices |
| `shift.py` | Training-referenced temporal drift diagnostics |
| `simulation.py` | Frozen-prediction position/risk/cost proxy simulation |
| `artifacts.py` | Completion manifests and artifact-integrity verification |
| `registry.py` | Append-only SQLite experiment lineage |

## Correctness boundaries

- Historical filing availability is `accepted_at + 300 seconds`; it is not the report date.
- Visible text excludes scripts, styles, Inline XBRL headers, and hidden facts. Required DEI facts are
  read separately and must agree with submissions metadata.
- Duplicate accessions, event IDs, company/fiscal periods, and market session keys fail or reject.
- Missing eligible stock or benchmark bars reject an event; the pipeline never shifts to a later bar
  merely to retain a sample.
- Training-only preprocessing, validation-only selection/calibration, and final-test isolation are
  enforced by workflow structure.
- FinBERT remains frozen; token chunks are aggregated back to one event before splitting or modeling.
- Simulator outputs are explicitly ineligible for an economic claim without quote/fill evidence.

## Reproducibility and failure model

Canonical JSON uses sorted keys, stable separators, UTF-8, and one trailing newline per record.
Inputs, cache entries, normalized files, model outputs, and manifests are SHA-256 checked. Cache reuse
verifies current bytes before returning them. Dataset and experiment manifests are written last as
completion markers. Errors include the failing record or URL, retries are bounded, credentials are
accepted only from environment boundaries, and secrets never enter source URIs or manifests.
