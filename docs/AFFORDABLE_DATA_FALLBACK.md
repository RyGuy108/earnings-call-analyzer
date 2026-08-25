# Affordable Data Fallback

## Objective

Keep building the ingestion and point-in-time controls without buying an enterprise dataset. This
fallback is an engineering and coverage audit. It does not authorize model fitting, predictive
claims, or publication of restricted source data.

## Adjusted-price selection

Alpaca is the first candidate for a small pilot. Its Basic market-data plan is documented as free,
covers U.S. stocks and ETFs with history since 2016, and allows 200 historical calls per minute. The
historical-bars endpoint supports `1Day`, `feed=sip`, `adjustment=all`, pagination, and an `asof` date
that maps historical symbols across name changes. The asset endpoint accepts a symbol, asset UUID,
or CUSIP for U.S. equities.

The adapter must request and record all of the following rather than rely on defaults:

- `timeframe=1Day`
- `feed=sip`; IEX-only data is not accepted for the event label
- `adjustment=all`
- explicit `start`, `end`, and `asof`
- every pagination token and the exact raw successful response

Technical availability is not publication permission. Before access, obtain confirmation covering
local caching, non-commercial research, deletion/retention, and public non-reconstructive aggregate
coverage statistics. Until then, the license gate remains closed and only synthetic transport tests
are allowed.

`affordable_providers.py` enforces these query parameters before calling its injected transport,
preserves exact successful response pages, follows page tokens, and rejects duplicate bars or
unrequested symbols. It validates Alpaca's stable asset UUID separately from ticker.

Tiingo is the backup. It documents raw and adjusted OHLCV, dividend cash, and split factors, and its
free tier is large enough for this pilot. It is not the first choice because standard EOD metadata is
ticker-centered; stable point-in-time identity would need a separately audited CIK/security mapping.
Its terms also restrict redistribution, so public derived-audit permission must be confirmed.

Alpha Vantage is not selected: the required adjusted daily endpoint is premium and the identity
contract is weaker for this use case. An educational grant could change that decision, but no paid
plan is justified for an ingestion audit.

## SEC filing-derived control

EDGAR public filing content is free to access and reuse. The submissions API supplies issuer filing
history and CIK metadata, while the XBRL APIs expose issuer-wide facts from standard taxonomies. The
SEC states that the APIs update as filings are disseminated, typically in less than a second for
submissions and under a minute for XBRL, but it does not guarantee lag. Its FAQ says filing documents
are often available one to three minutes after acceptance and that no exact first-availability
timestamp is retained.

The project therefore stores both:

- `accepted_at`: the timezone-aware EDGAR acceptance timestamp for the exact accession; and
- `available_at`: either the time observed by a live collector or `accepted_at` plus a declared
  conservative buffer.

Historical reconstruction must use `availability_basis=acceptance_plus_buffer`. Start with a five-
minute buffer and report sensitivity at longer buffers before any later modeling. A control is late
and excluded when its conservative `available_at` follows the transcript feature cutoff.

Each control is tied to a unique accession and SEC Archives URL. An amendment is a new accession and
must identify the accession it amends; it never overwrites the original record. Use only a standard
taxonomy fact attributable to that accession, with explicit period ends and unit. Do not use the
cross-company frames endpoint because its last-filed selection can obscure filing-version history.

The initial candidate metric is year-over-year diluted EPS change using
`us-gaap:EarningsPerShareDiluted`, subject to a coverage audit. It must not be called an earnings
surprise because it has no point-in-time analyst estimate. If tags, units, periods, or pre-call
availability are inconsistent, the event is rejected rather than mapped heuristically.

For automated SEC access, declare a user agent containing the project identity and contact email,
cache responses, fetch only needed records, and remain below the SEC's current ten-request-per-second
limit. The implementation should use a lower internal limit and bounded retry.

The offline SEC parser validates the submissions API's parallel arrays, CIK, unique accessions,
timezone-aware acceptance times, safe archive paths, and XBRL facts for a caller-selected standard
taxonomy metric and unit. Facts obtain point-in-time metadata only through an exact accession join;
form or filing-date disagreement is rejected.

Validate the checked-in boundary without credentials or network access:

```bash
earnings-call-analyzer verify-affordable-pilot \
  --spec configs/affordable_data_fallback.example.json
```

## Stop/go boundary

Proceed with live ingestion only after the Quartr and market-data rights are documented. A passing
fallback audit establishes that the software can ingest and align a bounded sample. It does not
establish:

- complete or survivorship-free transcript coverage;
- a valid analyst-surprise comparison;
- a profitable or statistically useful language signal; or
- permission to publish raw commercial records.

If no affordable transcript API is approved, the next honest scope is a small issuer-permission or
public-filing language benchmark, clearly labeled non-tradable—not unauthorized transcript scraping.
