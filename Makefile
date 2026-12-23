OUT_DIR ?= exports
APADGETT_DIR ?= ../apadgett-com

.PHONY: setup list export-schemas sync-apadgett-schemas sync-apadgett-nfl sync-apadgett-screening sync-apadgett-spia sync-apadgett nfl-ingest nfl-metar nfl-fit nfl-export nfl-all screening-export spia-export refresh-state-taxes build-engine-pkg test lint format-check typecheck import-lint check-sizes rust-fmt-check rust-clippy rust-test rust-wasm-check rust-verify python-verify verify verify-fast check

setup:
	uv sync

list:
	uv run decision-lab list

export-schemas:
	uv run decision-lab export-schemas
	cargo run -p decision-engine-cli -- export-schema --out schemas/spia-annuities.v1.schema.json

sync-apadgett-schemas: export-schemas
	cp schemas/*.v1.schema.json $(APADGETT_DIR)/schemas/decision-lab/

nfl-ingest:
	uv run decision-lab nfl ingest

nfl-metar:
	uv run decision-lab nfl enrich-metar

nfl-fit:
	uv run decision-lab nfl fit

nfl-export:
	uv run decision-lab nfl export --out $(OUT_DIR)/decision-lab-nfl.json

nfl-all: nfl-ingest nfl-metar nfl-fit nfl-export

screening-export:
	uv run decision-lab screening export --out $(OUT_DIR)/decision-lab-screening.json

spia-export:
	cargo run -p decision-engine-cli -- spia-export --out $(OUT_DIR)/decision-lab-spia.json

refresh-state-taxes:
	uv run python scripts/refresh_state_taxes.py $(REFRESH_STATE_TAX_ARGS)

sync-apadgett-nfl:
	uv run decision-lab nfl export --out $(APADGETT_DIR)/src/data/decision-lab-nfl.json

sync-apadgett-screening:
	uv run decision-lab screening export --out $(APADGETT_DIR)/src/data/decision-lab-screening.json

sync-apadgett-spia:
	cargo run -p decision-engine-cli -- spia-export --out $(APADGETT_DIR)/src/data/decision-lab-spia.json

sync-apadgett: sync-apadgett-schemas sync-apadgett-nfl sync-apadgett-screening sync-apadgett-spia

build-engine-pkg:
	node scripts/build-engine-pkg.mjs

lint:
	uv run ruff check src tests scripts

format-check:
	uv run ruff format --check src tests scripts

typecheck:
	uv run mypy src scripts

import-lint:
	uv run lint-imports

check-sizes:
	uv run python scripts/check_file_sizes.py

test:
	uv run pytest -v

python-verify: lint format-check typecheck import-lint check-sizes test

rust-fmt-check:
	cargo fmt --all --check

rust-clippy:
	cargo clippy --workspace --all-targets --all-features -- -D warnings

rust-test:
	cargo test --workspace --all-features

rust-wasm-check:
	cargo check -p decision-engine-wasm --target wasm32-unknown-unknown

rust-verify: rust-fmt-check rust-clippy rust-test rust-wasm-check

verify-fast: lint format-check typecheck import-lint check-sizes rust-fmt-check rust-wasm-check
	uv run pytest -q -k "not end_to_end"

verify: python-verify rust-verify

check: verify
