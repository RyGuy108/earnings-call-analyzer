# Data-Source Feasibility Report

## Decision

The language-source question is closed: use public SEC 10-Q/10-K primary documents. Commercial
earnings-call transcripts were rejected because affordable, dependable access and reuse rights were
not obtained. This changes the research question to filing language and avoids unauthorized scraping.

The real SEC audit passed with 208 documents from 28 companies across eight quarters. Exact results,
rejections, and the documented sample expansion are in
[SEC_FILING_PILOT_RESULTS.md](SEC_FILING_PILOT_RESULTS.md).

## Why SEC works

- Zero-padded CIK supplies stable company identity.
- Accession plus primary-document URL uniquely identifies a filing artifact.
- EDGAR acceptance timestamps support a conservative point-in-time cutoff.
- 10-Q/10-K form and fiscal metadata are available in submissions and Inline XBRL.
- Public filing content is reusable, subject to fair-access requirements.
- Raw bytes can be cached and hashed without commercial retention restrictions.

Limitations are explicit: the current ticker universe is not survivorship-free, foreign issuers and
funds may lack 10-Q/10-K, exact historical first availability is unavailable, and filing prose is not
equivalent to prepared remarks plus Q&A.

## Market data

The label requires consistently adjusted regular-session open and close prices for each stock and
SPY. Alpaca is the preferred account-based candidate because its historical-bar API documents SIP
data, explicit corporate-action adjustment, pagination, and historical symbol mapping. The code
validates those semantics offline, but no account credentials or live price license have been added.

A price pilot must measure adjustment consistency, session alignment, ticker changes, missing bars,
delistings, and coverage. Tiingo is a backup if identity and usage-right issues are resolved. Free
unofficial downloads without defensible terms are rejected.

## Go/no-go rules

Proceed from coverage to model fitting only when every included filing has an eligible adjusted stock
bar and matching SPY bar, security identity is point-in-time consistent, missingness is reported, and
the data may legally be cached for this research. Proceed to a final result only after chronological
splits and model choices are frozen. Proceed to an economic claim only with execution-quality evidence
rather than daily-bar cost proxies.
