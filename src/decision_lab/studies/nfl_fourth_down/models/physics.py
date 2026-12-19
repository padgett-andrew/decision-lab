"""Pure atmospheric and stadium wind-vector physics for NFL kicking models."""

from __future__ import annotations

import math

# Physical constants for moist-air density calculation
R_DRY = 287.058  # J / (kg * K)
R_VAPOR = 461.495  # J / (kg * K)
STANDARD_DOME_AIR_DENSITY = 1.199  # kg/m^3 at 70°F, 45% RH, sea level (29.92 inHg)
DOME_REFERENCE_ELEVATION_FT = 10.0  # Canonical sea-level dome reference (shared with apadgett-com)

DEFAULT_ALTIMETER_INHG = 29.92
MIN_VALID_ALTIMETER_INHG = 25.0
MIN_VALID_MAGNUS_TEMP_C = -243.0
MIN_STATION_PRESSURE_PA = 1000.0
ISOTROPIC_WIND_FACTOR = 2.0 / math.pi  # E[|sin(theta)|] = E[|cos(theta)|] = 2 / pi


def compute_air_density_kg_m3(
    temp_f: float,
    dewpoint_f: float | None = None,
    altimeter_inhg: float | None = None,
    elevation_ft: float = 500.0,
) -> float:
    """Compute moist air density (kg/m^3) from temperature, dew point, altimeter, and elevation.

    Uses the barometric formula to convert sea-level altimeter setting to local station pressure,
    then Magnus-Tetens saturation vapor pressure for moisture correction.
    """
    if not math.isfinite(temp_f):
        raise ValueError(f"temp_f must be finite, got {temp_f}")
    if not math.isfinite(elevation_ft):
        raise ValueError(f"elevation_ft must be finite, got {elevation_ft}")

    temp_c = (temp_f - 32.0) * 5.0 / 9.0
    temp_k = temp_c + 273.15
    if temp_k <= 0.0 or temp_c <= MIN_VALID_MAGNUS_TEMP_C:
        raise ValueError(f"temp_f={temp_f} is outside the physically valid atmospheric range")

    # Sea-level pressure in Pa (default 29.92 inHg = 101325 Pa)
    valid_alti = (
        altimeter_inhg
        if altimeter_inhg is not None
        and math.isfinite(altimeter_inhg)
        and altimeter_inhg > MIN_VALID_ALTIMETER_INHG
        else DEFAULT_ALTIMETER_INHG
    )
    slp_pa = valid_alti * 3386.389
    elev_m = max(0.0, elevation_ft) * 0.3048
    baro_base = 1.0 - 2.25577e-5 * elev_m
    if baro_base <= 0.0:
        raise ValueError(f"elevation_ft={elevation_ft} exceeds the tropospheric barometric domain")

    # Station pressure adjusted for stadium elevation
    p_station_pa = slp_pa * (baro_base**5.25588)

    # Vapor pressure from dew point (default ~50% RH if missing or invalid)
    if dewpoint_f is not None and math.isfinite(dewpoint_f):
        td_raw_c = (dewpoint_f - 32.0) * 5.0 / 9.0
        if td_raw_c > MIN_VALID_MAGNUS_TEMP_C:
            td_c = min(temp_c, td_raw_c)
            p_vapor_pa = 610.94 * math.exp((17.625 * td_c) / (td_c + 243.04))
        else:
            e_sat_pa = 610.94 * math.exp((17.625 * temp_c) / (temp_c + 243.04))
            p_vapor_pa = 0.50 * e_sat_pa
    else:
        e_sat_pa = 610.94 * math.exp((17.625 * temp_c) / (temp_c + 243.04))
        p_vapor_pa = 0.50 * e_sat_pa

    p_dry_pa = max(MIN_STATION_PRESSURE_PA, p_station_pa - p_vapor_pa)
    rho = (p_dry_pa / (R_DRY * temp_k)) + (p_vapor_pa / (R_VAPOR * temp_k))
    return float(rho)


def decompose_wind_vectors(
    wind_mph: float | None,
    wind_dir_deg: float | None,
    stadium_azimuth_deg: float,
) -> tuple[float, float]:
    """Decompose wind speed into (crosswind_mph, axial_wind_mph) relative to stadium field axis.

    `stadium_azimuth_deg` is the compass heading (0..180) of the field's endzone-to-endzone axis.
    When wind direction is unknown, returns the exact isotropic expectation
    (E[|sin(theta)|] = E[|cos(theta)|] = 2/pi ≈ 0.6366) because crosswind and axial wind enter
    the logistic linear predictor linearly.
    """
    if wind_mph is None or not math.isfinite(wind_mph) or wind_mph <= 0.0:
        return (0.0, 0.0)
    if wind_dir_deg is None or not math.isfinite(wind_dir_deg) or not math.isfinite(stadium_azimuth_deg):
        iso = float(wind_mph) * ISOTROPIC_WIND_FACTOR
        return (iso, iso)

    delta_rad = math.radians(wind_dir_deg - stadium_azimuth_deg)
    crosswind = abs(float(wind_mph) * math.sin(delta_rad))
    axial = abs(float(wind_mph) * math.cos(delta_rad))
    return (crosswind, axial)


__all__ = [
    "DEFAULT_ALTIMETER_INHG",
    "DOME_REFERENCE_ELEVATION_FT",
    "ISOTROPIC_WIND_FACTOR",
    "MIN_VALID_ALTIMETER_INHG",
    "R_DRY",
    "R_VAPOR",
    "STANDARD_DOME_AIR_DENSITY",
    "compute_air_density_kg_m3",
    "decompose_wind_vectors",
]
