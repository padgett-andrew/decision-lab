.PHONY: setup list nfl-ingest nfl-metar nfl-fit nfl-export nfl-all screening-export test lint check-sizes check

setup:
	uv sync

list:
	uv run decision-lab list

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

test:
	uv run pytest -v

lint:
	uv run ruff check src tests scripts

check-sizes:
	uv run python scripts/check_file_sizes.py

check: lint check-sizes test
