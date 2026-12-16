"""Schema & sanity tests for the exported apadgett-com JSON artifact."""

import json
from pathlib import Path

import pytest

EXPORT_PATH = Path(__file__).resolve().parents[2] / "apadgett-com" / "src" / "data" / "sports-decision-lab.json"


def test_exported_web_bundle_contract():
    if not EXPORT_PATH.exists():
        pytest.skip("Exported JSON bundle not found yet; run `sports-lab export`.")

    data = json.loads(EXPORT_PATH.read_text(encoding="utf-8"))
    for key in ("meta", "flagship", "validation", "interactive", "season_2026_explorer"):
        assert key in data

    assert data["meta"]["total_kicks"] > 10000
    assert data["flagship"]["game_id"] == "2026_14_BUF_GB"
    assert len(data["interactive"]["kick_beta"]) == 10
    assert len(data["interactive"]["kick_cov_fixed"]) == 10
    assert len(data["interactive"]["wp_beta"]) == 13
    assert len(data["interactive"]["conv_beta"]) == 5
    assert "conv_walkforward" in data["validation"]
    assert len(data["season_2026_explorer"]) >= 10
    # Bundle stays compact for static bundling
    assert EXPORT_PATH.stat().st_size < 250_000
