"""Pure atmospheric and stadium wind-vector physics for NFL kicking models."""

from __future__ import annotations

import math

import numpy as np

# Physical constants for moist-air density calculation
R_DRY = 287.058  # J / (kg * K)
R_VAPOR = 461.495  # J / (kg * K)
STANDARD_DOME_AIR_DENSITY = 1.199  # kg/m^3 at 70°F, 45% RH, sea level (29.92 inHg)

DEFAULT_ALTIMETER_INHG = 29.92
MIN_VALID_ALTIMETER_INHG = 25.0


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
    temp_c = (temp_f - 32.0) * 5.0 / 9.0
    temp_k = temp_c + 273.15

    # Sea-level pressure in Pa (default 29.92 inHg = 101325 Pa)
    valid_alti = (
        altimeter_inhg
        if altimeter_inhg is not None
        and not np.isnan(altimeter_inhg)
        and altimeter_inhg > MIN_VALID_ALTIMETER_INHG
        else DEFAULT_ALTIMETER_INHG
    )
    slp_pa = valid_alti * 3386.389
    elev_m = max(0.0, elevation_ft) * 0.3048

    # Station pressure adjusted for stadium elevation
    p_station_pa = slp_pa * (1.0 - 2.25577e-5 * elev_m) ** 5.25588

    # Vapor pressure from dew point (default ~50% RH if missing)
    if dewpoint_f is not None and not np.isnan(dewpoint_f):
        td_c = min(temp_c, (dewpoint_f - 32.0) * 5.0 / 9.0)
        p_vapor_pa = 610.94 * math.exp((17.625 * td_c) / (td_c + 243.04))
    else:
        e_sat_pa = 610.94 * math.exp((17.625 * temp_c) / (temp_c + 243.04))
        p_vapor_pa = 0.50 * e_sat_pa

    p_dry_pa = max(1000.0, p_station_pa - p_vapor_pa)
    rho = (p_dry_pa / (R_DRY * temp_k)) + (p_vapor_pa / (R_VAPOR * temp_k))
    return float(rho)


def decompose_wind_vectors(
    wind_mph: float | None,
    wind_dir_deg: float | None,
    stadium_azimuth_deg: float,
) -> tuple[float, float]:
    """Decompose wind speed into (crosswind_mph, axial_wind_mph) relative to stadium field axis.

    `stadium_azimuth_deg` is the compass heading (0..180) of the field's endzone-to-endzone axis.
    When wind direction is unknown, returns isotropic RMS expectation (w * sqrt(0.5), w * sqrt(0.5)).
    """
    if wind_mph is None or np.isnan(wind_mph) or wind_mph <= 0:
        return (0.0, 0.0)
    if wind_dir_deg is None or np.isnan(wind_dir_deg):
        iso = float(wind_mph) * math.sqrt(0.5)
        return (iso, iso)

    delta_rad = math.radians(wind_dir_deg - stadium_azimuth_deg)
    crosswind = abs(float(wind_mph) * math.sin(delta_rad))
    axial = abs(float(wind_mph) * math.cos(delta_rad))
    return (crosswind, axial)


__all__ = [
    "DEFAULT_ALTIMETER_INHG",
    "MIN_VALID_ALTIMETER_INHG",
    "R_DRY",
    "R_VAPOR",
    "STANDARD_DOME_AIR_DENSITY",
    "compute_air_density_kg_m3",
    "decompose_wind_vectors",
]
