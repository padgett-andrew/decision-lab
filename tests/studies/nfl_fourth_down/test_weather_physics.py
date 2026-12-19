"""Unit tests for weather string parsing, moist air density, and stadium wind-vector physics."""

from __future__ import annotations

import math

import pytest

from decision_lab.studies.nfl_fourth_down.ingest.nflverse import parse_weather_string
from decision_lab.studies.nfl_fourth_down.models.physics import (
    STANDARD_DOME_AIR_DENSITY,
    compute_air_density_kg_m3,
    decompose_wind_vectors,
)


def test_parse_weather_string_lambeau_negative_decimal_and_3letter_compass() -> None:
    parsed = parse_weather_string("Clear Temp: 31° F, Humidity: 58%, Wind: SW 6 mph")
    assert parsed["parsed_temp_f"] == 31.0
    assert parsed["parsed_humidity_pct"] == 58.0
    assert parsed["parsed_wind_mph"] == 6.0
    assert parsed["parsed_wind_dir_deg"] == 225.0

    arctic = parse_weather_string("Snow Temp: -4.5° F, Humidity: 72.5%, Wind: NNW 18.5 mph")
    assert arctic["parsed_temp_f"] == -4.5
    assert arctic["parsed_humidity_pct"] == 72.5
    assert arctic["parsed_wind_mph"] == 18.5
    assert arctic["parsed_wind_dir_deg"] == 337.5

    no_dir = parse_weather_string("Cloudy Temp: 35.4° F, Wind: 9 mph")
    assert no_dir["parsed_temp_f"] == pytest.approx(35.4)
    assert no_dir["parsed_wind_mph"] == 9.0
    assert no_dir["parsed_wind_dir_deg"] is None


def test_parse_weather_string_calm_and_empty() -> None:
    assert parse_weather_string(None)["parsed_temp_f"] is None
    assert parse_weather_string("   ")["parsed_wind_mph"] is None
    calm = parse_weather_string("Sunny Temp: 72° F, Wind: Calm")
    assert calm["parsed_temp_f"] == 72.0
    assert calm["parsed_wind_mph"] == 0.0


def test_air_density_physics_monotonicity() -> None:
    rho_dome = compute_air_density_kg_m3(70.0, 48.0, 29.92, 10.0)
    rho_cold_lambeau = compute_air_density_kg_m3(31.0, 20.0, 30.10, 640.0)
    rho_mile_high = compute_air_density_kg_m3(70.0, 40.0, 29.92, 5280.0)

    assert abs(rho_dome - STANDARD_DOME_AIR_DENSITY) < 0.015
    assert rho_cold_lambeau > rho_dome * 1.04
    assert rho_mile_high < rho_dome * 0.88


def test_wind_vector_decomposition() -> None:
    cw, aw = decompose_wind_vectors(10.0, 90.0, 0.0)
    assert math.isclose(cw, 10.0, abs_tol=1e-6)
    assert math.isclose(aw, 0.0, abs_tol=1e-6)

    cw_sw, aw_sw = decompose_wind_vectors(10.0, 225.0, 0.0)
    assert math.isclose(cw_sw, 10.0 * math.sqrt(0.5), abs_tol=1e-6)
    assert math.isclose(aw_sw, 10.0 * math.sqrt(0.5), abs_tol=1e-6)
