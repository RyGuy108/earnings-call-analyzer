# Data-Source Feasibility Report

## Status

The software-development gate is open for synthetic fixtures and provider adapters. Intrinio is
technically suitable but commercially rejected for this student project. The current no-cost path,
exact pilot scope, evidence, and license blockers are recorded in the
[real-data pilot decision](REAL_DATA_PILOT.md) and
[affordable fallback](AFFORDABLE_DATA_FALLBACK.md). The real-data modeling gate remains closed.

## Transcript candidates

### Licensed transcript API

A commercial transcript API is the preferred path because it can provide structured retrieval and
stable coverage. Quartr is the current candidate because its public documentation distinguishes event
time, record creation time, and update time and exposes stable identifiers. Before selection, an
approved pilot export must answer:

1. Does a timestamp mean call time, vendor publication time, last revision time, or retrieval time?
2. Is the historical value point-in-time, or was it backfilled later?
3. Are speaker roles and prepared/Q&A boundaries present?
4. How are corrections and duplicate fiscal periods represented?
5. Do the license and plan allow local research, cached text, derived features, and portfolio demos?
6. Which exchanges, years, active companies, and delisted companies are covered?

A call date without a defensible complete-text availability time fails the tradability requirement.
It may still support a clearly labeled retrospective NLP study.

### Company investor-relations pages

These may be useful for a small manually verified pilot, but formats, retention, timestamps, and
reuse terms vary by issuer. They are not assumed to form a complete or unbiased universe.

### SEC EDGAR

EDGAR is suitable for authoritative filing metadata, 8-K earnings releases, and identifiers. It is
not assumed to be a complete earnings-call transcript source. Automated clients must declare their
traffic, cache responses, and respect SEC fair-access guidance.

### Disallowed default

The project will not scrape or redistribute transcripts from sites whose terms do not authorize
that use. A convenient page is not evidence of a dataset license.

## Market-data candidates

The primary label needs consistently adjusted regular-session open and close prices for the stock
and SPY. A daily-bar API is enough for the first label engine. A later execution study needs quotes
or intraday bars around `available_at` and the selected entry time.

Alpaca is the preferred affordable pilot candidate. Its documentation covers adjusted historical
daily bars, explicit SIP/IEX feeds, pagination, and as-of symbol mapping. It still requires a local
adapter and written confirmation of caching and public aggregate-audit rights. Tiingo is the backup;
its adjusted EOD fields are sufficient, but its standard identity contract is weaker. A pilot must
audit adjustment semantics, exchange calendars, symbol changes, missing bars, delistings, and rate
limits before either provider is approved.

## Pilot acceptance report

For each candidate combination, produce:

- Count of unique events, companies, years, sectors, and revisions.
- Availability-time coverage and lag from call end to availability.
- Prepared/Q&A and speaker-role coverage.
- Transcript-length quantiles and malformed-record counts.
- Price-label match rate and rejection reasons.
- Active-versus-delisted coverage.
- Estimated download size, cost, and refresh limits.
- Written license/terms notes and a no-redistribution plan where needed.

Every pilot should use the provider request/artifact boundary, retain exact raw bytes, and record the
request's `as_of` cutoff. Security-master and surprise files must then pass their standalone audits
before being joined to modeling data. A passing software audit does not establish that a vendor's
historical data is genuinely point-in-time or survivorship-complete.

## Go/no-go rules

Proceed to classical modeling only when:

- At least three chronological periods can be formed without random splitting.
- Every included event has a documented feature cutoff and eligible price session.
- The final test period has adequate event and class counts after filtering.
- The data can be used and cached for this research purpose.
- Vendor coverage bias is measured and documented.

If availability timestamps are absent, the fallback is an event-language research benchmark. In that
case the README and results must state that the experiment does not establish a tradable signal.
