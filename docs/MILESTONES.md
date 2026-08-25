# Implementation Status

## Complete

- [x] Freeze the filing-language research question, eligible-session label, benchmark, and horizon.
- [x] Implement strict transcript, SEC filing, market-bar, reference-data, and control contracts.
- [x] Add respectful SEC acquisition with declared identity, TLS verification, throttling, retry,
  verified resumable cache, and content-addressed source bytes.
- [x] Deterministically sample public candidates before text inspection.
- [x] Extract visible filing text and validate form/fiscal metadata from Inline XBRL.
- [x] Run a real public audit: 208 filings, 28 companies, eight quarters, all gates passed.
- [x] Keep filing and transcript types/artifacts distinct behind one generic text-event interface.
- [x] Build authoritative exchange-session labels with explicit missing-bar rejections.
- [x] Implement chronological grouped/purged splits, classical baselines, calibration, clustered
  uncertainty, frozen FinBERT features, a safe PyTorch event model, walk-forward ablations, drift and
  error diagnostics, proxy-cost simulation, and inference benchmarks.
- [x] Add deterministic manifests, study locks, artifact verification, append-only SQLite registry,
  CI across Python 3.11–3.14, concise project documentation, and interview guidance.

## External evidence gates

- [ ] Supply authorized adjusted daily stock and SPY bars for 2024–2025.
- [ ] Audit stable security identity, corporate actions, missing sessions, delistings, and
  survivorship coverage on those real bars.
- [ ] Freeze train/validation/test intervals and execute the real out-of-sample study once.
- [ ] Publish predictive metrics only if the frozen evaluation supports them.
- [ ] Replace daily-bar transaction-cost proxies with quote/fill evidence before any economic claim.

The software implementation and public SEC ingestion audit are complete. The unchecked items are
external data/evidence requirements, not missing code that can be honestly filled with synthetic or
unlicensed data.
