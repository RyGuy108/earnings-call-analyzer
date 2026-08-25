# Real-Data Pilot Decision

## Selected source

Quartr is retired from the active design because dependable transcript access and reuse rights were
not available. Public SEC 10-Q and 10-K primary documents are the replacement language corpus. The
project question and types now refer to filing language, not earnings calls.

SEC EDGAR was selected because it provides public reuse, stable CIK identity, unique accessions,
primary-document URLs, acceptance timestamps, form/period metadata, and immutable source bytes that
can serve as revisions. Historical first-availability is not recorded exactly, so the pilot uses the
declared conservative rule `accepted_at + 300 seconds`.

The checked-in specification is `configs/sec_filing_pilot.json`. The passed live audit contains 208
valid documents from 28 companies across every calendar quarter in 2024–2025. Full aggregate results
and the documented sample-size revision are in
[SEC_FILING_PILOT_RESULTS.md](SEC_FILING_PILOT_RESULTS.md).

## Price and control decision

Adjusted market bars are not replaced with an unofficial scrape. Alpaca remains the preferred
low-cost adapter contract because its API can request daily SIP bars with explicit `adjustment=all`,
historical `asof`, and stable asset UUIDs. It requires an account and usage-right confirmation; no
credentials are present in this repository.

The Intrinio/Zacks analyst-surprise package was rejected as unaffordable. SEC-reported fundamentals
may be studied as filing controls but cannot be called analyst surprises. Consequently, surprise-only
and incremental text-versus-surprise results remain optional and disabled without a legitimate
point-in-time estimate source.

## Commands

Run or resume the public pilot:

```bash
export SEC_USER_AGENT="Independent Student Research your-email@example.com"
earnings-call-analyzer --verbose build-sec-filing-pilot \
  --spec configs/sec_filing_pilot.json \
  --output-dir outputs/sec-filing-pilot
```

Build a labeled filing dataset only after supplying authorized adjusted bars:

```bash
earnings-call-analyzer build-filing-dataset \
  --filings outputs/sec-filing-pilot/filings.normalized.jsonl \
  --market-bars path/to/adjusted_market_bars.csv \
  --output-dir outputs/filing-dataset
```

Raw SEC output and any future restricted price rows remain under ignored `outputs/`. Public Git may
contain code, configuration, documentation, tests, and non-reconstructive aggregate coverage only.

## Interpretation gate

A passing text-source audit authorizes no predictive conclusion. Before model fitting, adjusted
prices must pass schema, identity, adjustment, session, missingness, and licensing checks. Before a
final claim, split dates and model choices must be frozen and evaluated out of sample. Before an
economic claim, daily-bar execution proxies must be replaced with defensible quote/fill evidence.
