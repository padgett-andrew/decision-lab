.PHONY: setup list export-schemas nfl-ingest nfl-metar nfl-fit nfl-export nfl-all screening-export test lint format-check import-lint check-sizes verify verify-fast check

setup:
	uv sync

list:
	uv run decision-lab list

export-schemas:
	uv run decision-lab export-schemas

nfl-ingest:
	uv run decision-lab nfl ingest

nfl-metar:
	uv run decision-lab nfl enrich-metar

nfl-fit:
	uv run decision-lab nfl fit

nfl-export:
	uv run decision-lab nfl export --out ../apadgett-com/src/data/decision-lab-nfl.json

nfl-all: nfl-ingest nfl-metar nfl-fit nfl-export

screening-export:
	uv run decision-lab screening export --out ../apadgett-com/src/data/decision-lab-screening.json

lint:
	uv run ruff check src tests scripts

format-check:
	uv run ruff format --check src tests scripts

import-lint:
	uv run lint-imports

check-sizes:
	uv run python scripts/check_file_sizes.py

test:
	uv run pytest -v

verify-fast: lint format-check import-lint check-sizes
	uv run pytest -q -k "not end_to_end"

verify: lint format-check import-lint check-sizes test

check: verify
