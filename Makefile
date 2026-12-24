.PHONY: verify verify-fast python-verify rust-verify engine-verify format test export-schemas export-spia generate-ts-types demo list

# Full CI parity entrypoint across Python studies, Rust core, and TS contracts.
verify: python-verify rust-verify engine-verify

# Fast inner-loop check (lint + format + typecheck + architecture contracts + TS drift).
verify-fast:
	uv run ruff check src tests scripts
	uv run ruff format --check src tests scripts
	uv run mypy src scripts
	uv run lint-imports
	uv run python scripts/check_file_sizes.py
	uv run python scripts/refresh_state_taxes.py --check
	cargo fmt --all --check
	cargo clippy --workspace --all-targets --all-features -- -D warnings
	cargo check -p decision-engine-wasm --target wasm32-unknown-unknown --no-default-features --features "console_error_panic_hook,studies"
	cargo check -p decision-engine-wasm --target wasm32-unknown-unknown --all-features
	node scripts/generate-ts-types.mjs --check

python-verify:
	uv run ruff check src tests scripts
	uv run ruff format --check src tests scripts
	uv run mypy src scripts
	uv run lint-imports
	uv run python scripts/check_file_sizes.py
	uv run python scripts/refresh_state_taxes.py --check
	uv run pytest -v

rust-verify:
	cargo fmt --all --check
	cargo clippy --workspace --all-targets --all-features -- -D warnings
	cargo clippy -p decision-engine --no-default-features --features studies -- -D warnings
	cargo test --workspace --all-features
	cargo check -p decision-engine-wasm --target wasm32-unknown-unknown --no-default-features --features "console_error_panic_hook,studies"
	cargo check -p decision-engine-wasm --target wasm32-unknown-unknown --all-features

engine-verify:
	node scripts/generate-ts-types.mjs --check
	npm --prefix packages/decision-engine run typecheck

format:
	uv run ruff check --fix src tests scripts
	uv run ruff format src tests scripts
	cargo fmt --all

test:
	uv run pytest -v
	cargo test --workspace --all-features

generate-ts-types:
	node scripts/generate-ts-types.mjs

export-schemas:
	uv run decision-lab export-schemas --out-dir schemas
	cargo run -p decision-engine-cli -- export-schema --target spia-bundle --out schemas/spia-annuities.v1.schema.json

export-spia:
	cargo run -p decision-engine-cli -- spia-export --out exports/decision-lab-spia.json --summary

demo:
	cargo run -p decision-engine-cli -- demo

list:
	uv run decision-lab list
