# Affordable Data Boundary

## Selected language source

SEC EDGAR 10-Q and 10-K primary documents are the approved public language source. Quartr is no
longer part of the active pilot. The acquisition path is live, resumable, tested against real SEC
HTML, and governed by `configs/sec_filing_pilot.json`.

The SEC does not retain an exact historical first-availability timestamp. Each record therefore
stores its EDGAR acceptance time and uses `accepted_at + 300 seconds` as the conservative feature
cutoff. The exact accession and primary-document bytes determine the revision. Filing text is public,
but automated access must identify the project and contact email, cache responses, and respect SEC
fair-access limits.

## Adjusted-price boundary

Alpaca remains the preferred affordable price source. The checked adapter contract requires:

- daily SIP bars rather than the IEX-only subset;
- `adjustment=all` and USD;
- explicit `start`, `end`, and historical `asof` parameters;
- sorted unique symbols and every pagination token;
- stable asset UUID validation separately from ticker; and
- immutable raw responses with credential-free provenance.

Technical access is not publication permission. Before using a free account, confirm local research
caching and public non-reconstructive aggregate reporting. API keys and raw price rows must never be
committed. Tiingo remains a backup only if its ticker-centered identity limitations and terms are
resolved. Unofficial Yahoo/Stooq scraping is not an acceptable shortcut.

## Non-text controls

No affordable point-in-time analyst-consensus surprise source has been approved. The rejected
Intrinio/Zacks package must not be reconstructed from later estimates or replaced with an
unavailability timestamp guess. SEC filing facts are reported fundamentals, not analyst surprises,
and remain a distinct optional control type.

## Current authorization

The machine-readable fallback permits public SEC ingestion, documentation audits, schema validation,
and synthetic adapter tests. It forbids commercial live ingestion, model fitting on unaudited price
data, publication of restricted artifacts, surprise comparisons, and predictive claims.

```bash
earnings-call-analyzer verify-affordable-pilot \
  --spec configs/affordable_data_fallback.example.json
```

The public SEC coverage audit has passed. Real modeling begins only after the adjusted-price gate is
closed with authorized data and a documented identity/adjustment audit.
