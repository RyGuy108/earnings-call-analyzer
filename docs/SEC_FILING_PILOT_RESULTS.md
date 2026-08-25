# SEC Filing Pilot Results

## Decision

Public SEC 10-Q/10-K primary documents replace the unavailable Quartr transcript corpus. The revised
research object is filing language, not earnings-call dialogue. SEC content provides exact accession
identity, CIK, acceptance timestamps, revisions through immutable source bytes, and public reuse.

The deterministic pilot covers 2024-01-01 through 2025-12-31. It hash-ranks current Nasdaq/NYSE
single-listing candidates from the SEC company-ticker file using seed `20240101`, then processes the
first 50 candidates without looking at text, labels, returns, or outcomes.

## Measured coverage

The live audit executed on 2026-08-24 and passed every predeclared coverage gate:

| Measure | Result | Gate |
| --- | ---: | ---: |
| Valid filings | 208 | 100–300 |
| Companies represented | 28 | at least 20 |
| Calendar quarters | 8 | at least 8 |
| 10-Q documents | 157 | reported only |
| 10-K documents | 51 | reported only |
| Availability buffer | exactly 300 seconds | positive and declared |
| Median visible text | 169,704 characters | at least 5,000 per event |

Twenty-one candidates had no 10-Q/10-K inside the interval, one submissions record contained an
empty exchange field, and one filing was rejected because its inline-XBRL fiscal-year metadata
duplicated an already accepted company/fiscal period. Rejections are explicit and preserved in the
ignored local audit output.

The initial 35-candidate configuration produced 136 filings across 19 companies, missing the company
breadth gate by one. The revised `v2` specification expanded the same outcome-independent hash rule
to 50 candidates. This change is acceptable for an ingestion audit but is documented so it cannot be
mistaken for a preregistered predictive sample.

## Reproduce

```bash
export SEC_USER_AGENT="Independent Student Research your-email@example.com"
earnings-call-analyzer --verbose build-sec-filing-pilot \
  --spec configs/sec_filing_pilot.json \
  --output-dir outputs/sec-filing-pilot
```

The downloader permits only SEC HTTPS hosts, validates TLS with an explicit CA bundle, stays at four
requests per second, applies bounded retry, caches by request URL and content hash, verifies cached
bytes before reuse, and writes its manifest last.

## Interpretation boundary

This result establishes legal text availability, ingestion correctness, and sample coverage. It does
not establish sentiment quality, directional predictability, statistical significance, economic
value, or a usable trading strategy. Those claims remain disabled until authorized adjusted market
bars are supplied and the frozen out-of-sample workflow is executed.
