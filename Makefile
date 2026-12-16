.PHONY: setup ingest metar fit export all test lint check-sizes check

setup:
	uv sync

ingest:
	uv run sports-lab ingest

metar:
	uv run sports-lab enrich-metar

fit:
	uv run sports-lab fit

export:
	uv run sports-lab export --out ../apadgett-com/src/data/sports-decision-lab.json

all: ingest metar fit export

test:
	uv run pytest -v

lint:
	uv run ruff check src tests scripts

check-sizes:
	uv run python scripts/check_file_sizes.py

check: lint check-sizes test
