# Interview Guide

## One-minute overview

I built a point-in-time NLP research system for SEC 10-Q/10-K language. It deterministically samples
issuers, downloads and content-hashes exact EDGAR documents under fair-access limits, reconstructs a
conservative availability cutoff, and keeps filings distinct from transcript types. The real public
audit passed with 208 filings from 28 companies over eight quarters. The rest of the system handles
exchange-calendar labels, purged temporal evaluation, classical and frozen-FinBERT models, safe model
artifacts, calibration and drift diagnostics, experiment lineage, and a simulator that blocks
economic claims when execution evidence is only proxy-based. I do not claim predictive performance
because authorized adjusted prices have not yet passed the data gate.

## Decisions to explain

- **Data substitution changed the question:** when Quartr access was not defensible, I chose public
  filing language and changed the types, artifacts, README, and claims rather than scraping or calling
  filings transcripts.
- **Availability precedes labels:** the cutoff is EDGAR acceptance plus five minutes; the label begins
  at the first exchange open at or after that cutoff, so the model cannot capture a pre-availability
  move.
- **Deterministic coverage sample:** candidates are hash-ranked by seed and CIK before text inspection.
  The initial 35-candidate audit missed the company gate by one; the documented v2 expanded the same
  outcome-independent rule to 50 and passed.
- **Strict parsing:** submissions metadata and Inline-XBRL document type/year/period must agree. Hidden
  facts validate metadata but do not leak into visible text. Duplicate company/fiscal periods reject.
- **Resumable, verified ingestion:** URL-keyed manifests point to content-addressed bytes; cache hits
  re-hash files before reuse. HTTPS remains verified with an explicit CA bundle.
- **Event-level modeling:** token chunks are aggregated back to one document, preventing split leakage
  and long-document overweighting.
- **Experiment boundaries:** preprocessing fits on train, selection/calibration use validation, and
  final labels are used only for out-of-sample metrics.
- **Claims are gated:** coverage is not prediction, daily-bar costs are not fills, and an internal
  study lock is not external preregistration.
- **Measured optimization:** profiling identified transformer forward overhead; cross-document chunk
  batching was accepted only after embedding, sentiment, token, and chunk parity checks.
- **Verifiable handoff:** completion manifests hash every output, and only verified manifests enter
  append-only SQLite experiment tables.

## Questions to expect

**Why filings instead of earnings calls?** Public filings have defensible reuse, accession identity,
acceptance timestamps, and revisions. They answer a different question—formal disclosure language,
without Q&A—so the project explicitly changed scope.

**What are the largest remaining biases?** The SEC current-ticker universe is not survivorship-free;
foreign issuers and funds often do not file 10-Q/10-K; availability is conservatively reconstructed;
and no real price-coverage audit exists yet. These are documented limits, not silently filtered facts.

**Why market-adjusted open-to-close direction?** It produces a timestamped reproducible target and
removes part of the broad market move. It does not remove sector exposure, beta, or intraday
confounders, so those are secondary analyses rather than claims hidden in the primary label.

**Why not fine-tune FinBERT?** Frozen features establish a lower-variance, cacheable baseline first.
Fine-tuning adds compute, leakage surfaces, and tuning degrees of freedom that are not justified by a
small 208-document coverage sample.

**What happens next?** Add authorized adjusted bars, audit identity/actions/missingness, freeze the
chronological intervals, run the study once, and report results only if the evidence supports them.

## Honest résumé bullets

- Built a deterministic SEC filing NLP pipeline with fair-access throttling, TLS-verified resumable
  content-addressed ingestion, strict Inline-XBRL validation, exchange-calendar labeling, purged
  temporal evaluation, and 134 automated tests.
- Audited 208 public 10-Q/10-K documents from 28 companies across eight calendar quarters, preserving
  accession-level provenance and a conservative five-minute availability buffer while explicitly
  disabling predictive claims in coverage outputs.
- Profiled and redesigned CPU FinBERT extraction to batch chunks across documents, reducing forward
  calls from 30 to 4 and median latency from 833.6 ms to 136.4 ms (6.11×) on the documented 30-document
  synthetic benchmark with numerical parity checks.

Do not claim predictive alpha, statistical significance, or profitability until the authorized
price-data evaluation exists.
