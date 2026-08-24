.PHONY: build check test lint fixture

check: lint test

test:
	python -m pytest

lint:
	python -m ruff check .

build:
	python -m build --no-isolation

fixture:
	python -m earnings_call_analyzer.cli label-events \
		--transcripts tests/fixtures/transcripts.jsonl \
		--market-bars tests/fixtures/market_bars.csv \
		--output outputs/fixture/labeled_events.jsonl
