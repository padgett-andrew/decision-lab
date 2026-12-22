"""Offline JSON Schema & Pydantic contract tests for the Study 03 (SPIA Annuities) web bundle."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from decision_lab.schemas import (
    SCHEMAS_DIR,
    SPIA_SCHEMA_FILENAME,
    SPIA_SCHEMA_VERSION,
    SpiaWebBundle,
)
from decision_lab.studies.spia_annuities import export_spia_bundle
from tests.helpers import reject_non_finite

SCHEMA_PATH = SCHEMAS_DIR / SPIA_SCHEMA_FILENAME
MAX_BUNDLE_BYTES = 77_824  # 76 KB ceiling


def _assert_invalid_bundle_cases(raw_json: str) -> None:
    """Verify tightened Pydantic contract rejects extra keys, unknown citations, and mismatched columns."""
    bad_extra = json.loads(raw_json)
    bad_extra["unexpected_field"] = True
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        SpiaWebBundle.model_validate(bad_extra)

    bad_cit = json.loads(raw_json)
    bad_cit["presets"][0]["citation_ids"].append("nonexistent_citation")
    with pytest.raises(ValueError, match="Unknown citation IDs"):
        SpiaWebBundle.model_validate(bad_cit)

    bad_prod_cit = json.loads(raw_json)
    bad_prod_cit["product_landscape"]["products"][0]["citation_ids"].append("missing_ref")
    with pytest.raises(ValueError, match="Unknown citation IDs"):
        SpiaWebBundle.model_validate(bad_prod_cit)

    bad_tax_acct = json.loads(raw_json)
    bad_tax_acct["asset_location_comparison"]["accounts"][2]["account_type"] = "traditional_ira"
    with pytest.raises(ValueError, match="asset_location_comparison must include"):
        SpiaWebBundle.model_validate(bad_tax_acct)

    bad_payoff = json.loads(raw_json)
    bad_payoff["product_landscape"]["payoff_curve"]["fia_0_floor"].pop()
    with pytest.raises(ValueError, match="at least 41 items"):
        SpiaWebBundle.model_validate(bad_payoff)

    bad_sweep = json.loads(raw_json)
    bad_sweep["health_sweep"]["by_preset"]["healthy_retiree_65"]["mwr_buyer"].pop()
    with pytest.raises(ValueError, match="column lengths mismatch"):
        SpiaWebBundle.model_validate(bad_sweep)


def test_spia_web_bundle_conforms_to_versioned_json_schema_offline(tmp_path: Path) -> None:
    """Export deterministic Study 03 bundle and validate against committed Draft 2020-12 JSON Schema."""
    assert SCHEMA_PATH.exists(), f"Missing committed JSON Schema contract at {SCHEMA_PATH}"
    schema_doc = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema_doc)
    validator = Draft202012Validator(schema_doc)

    out1 = tmp_path / "decision-lab-spia-1.json"
    out2 = tmp_path / "decision-lab-spia-2.json"
    export_spia_bundle(out1, generated_utc="2026-12-21T00:00:00Z")
    export_spia_bundle(out2, generated_utc="2026-12-21T00:00:00Z")

    raw1 = out1.read_text(encoding="utf-8")
    raw2 = out2.read_text(encoding="utf-8")
    assert raw1 == raw2
    assert out1.stat().st_size < MAX_BUNDLE_BYTES

    data = json.loads(raw1, parse_constant=reject_non_finite)
    assert data["meta"]["schema_version"] == SPIA_SCHEMA_VERSION
    assert data["meta"]["study_slug"] == "spia_annuities"
    assert data["meta"]["generated_utc"] == "2026-12-21T00:00:00Z"

    parsed = SpiaWebBundle.model_validate(data)
    validator.validate(data)
    assert len(parsed.meta.mortality_table_anchors.anchor_ages) == 16
    assert len(parsed.presets) == 7
    assert len(parsed.puzzle_waterfall) == 7
    assert len(parsed.social_security_bridge.claiming_options) == 3
    assert parsed.early_retirement_bridge.preset_id == "early_retiree_50"
    assert parsed.early_retirement_bridge.period_certain_mortality_credit_bps == 0.0
    assert parsed.asset_location_comparison.preset_id == "healthy_retiree_65"
    assert len(parsed.asset_location_comparison.accounts) == 3
    assert parsed.asset_location_comparison.qlac_limit_2026 == 210_000
    assert parsed.asset_location_comparison.qlac_limit_2027 == 220_000
    assert len(parsed.product_landscape.payoff_curve.sp500_total_return) == 41
    assert len(parsed.product_landscape.historical_backtest.strategies) == 4
    assert len(parsed.product_landscape.market_sales_mix.segments) == 7
    assert len(parsed.product_landscape.products) == 6

    out_live = tmp_path / "decision-lab-spia-live.json"
    export_spia_bundle(out_live)
    live_data = json.loads(out_live.read_text(encoding="utf-8"), parse_constant=reject_non_finite)
    assert live_data["meta"]["generated_utc"].endswith("Z")

    _assert_invalid_bundle_cases(raw1)
