//! Atmospheric air-density physics, stadium wind decomposition, 11-point Gauss-Hermite
//! posterior predictive expectation, and exact piecewise-linear dome-equivalent inversion.

use std::f64::consts::PI;

use crate::error::EngineError;
use crate::nfl::types::{NflKickFeatures, NflKickPosterior, NflKickerProfile, NflModelParams};

/// Gas constant for dry air (`J / (kg * K)`).
pub const R_DRY: f64 = 287.058;
/// Gas constant for water vapor (`J / (kg * K)`).
pub const R_VAPOR: f64 = 461.495;
/// Canonical sea-level 70°F dome air density (`kg / m^3`).
pub const STANDARD_DOME_AIR_DENSITY: f64 = 1.199;
/// Canonical sea-level dome reference elevation (`ft`).
pub const DOME_REFERENCE_ELEVATION_FT: f64 = 10.0;
/// Exact isotropic wind expectation `E[|sin(theta)|] = E[|cos(theta)|] = 2 / pi`.
pub const ISOTROPIC_WIND_FACTOR: f64 = 2.0 / PI;

const DEFAULT_ALTIMETER_INHG: f64 = 29.92;
const MIN_VALID_ALTIMETER_INHG: f64 = 25.0;
const MIN_VALID_MAGNUS_TEMP_C: f64 = -243.0;
const MIN_STATION_PRESSURE_PA: f64 = 1_000.0;
const LONG_FG_YARDS: f64 = 50.0;
const HINGE_DISTANCE_YARDS: f64 = 52.0;
const DOME_EQUIV_MIN_YARDS: f64 = 25.0;
const DOME_EQUIV_MAX_YARDS: f64 = 80.0;
const Z_90_ONE_SIDED: f64 = 1.644_853_626_951_472_2;

/// Exact 11-point Gauss-Hermite nodes `z_k = sqrt(2) * x_k` for standard normal expectations.
const GH11_NODES: [f64; 11] = [
    -5.188_001_224_374_871,
    -3.936_166_607_129_976_6,
    -2.865_123_160_643_645_6,
    -1.876_035_020_154_846,
    -0.928_868_997_381_064_1,
    0.0,
    0.928_868_997_381_064_1,
    1.876_035_020_154_846,
    2.865_123_160_643_645_6,
    3.936_166_607_129_976_6,
    5.188_001_224_374_871,
];

/// Normalized 11-point Gauss-Hermite weights `w_k / sqrt(pi)` summing to `1.0`.
const GH11_WEIGHTS: [f64; 11] = [
    8.121_849_790_214_923e-7,
    1.956_719_302_712_233_8e-4,
    6.720_285_235_537_264_5e-3,
    6.613_874_607_105_782e-2,
    2.422_402_998_739_699e-1,
    3.694_083_694_083_693_5e-1,
    2.422_402_998_739_699e-1,
    6.613_874_607_105_782e-2,
    6.720_285_235_537_264_5e-3,
    1.956_719_302_712_233_8e-4,
    8.121_849_790_214_923e-7,
];

/// Numerically stable logistic sigmoid `1 / (1 + exp(-x))`.
#[must_use]
pub fn expit(x: f64) -> f64 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

/// Compute moist air density (`kg / m^3`) with full barometric & Magnus-Tetens physics.
///
/// Mirrors `decision_lab/studies/nfl_fourth_down/models/physics.py::compute_air_density_kg_m3`.
pub fn compute_air_density_full(
    temp_f: f64,
    elevation_ft: f64,
    is_outdoor: bool,
    dewpoint_f: Option<f64>,
    altimeter_inhg: Option<f64>,
) -> Result<f64, EngineError> {
    if !temp_f.is_finite() {
        return Err(EngineError::InvalidInput(format!(
            "tempF must be finite, got {temp_f}"
        )));
    }
    if !elevation_ft.is_finite() {
        return Err(EngineError::InvalidInput(format!(
            "elevationFt must be finite, got {elevation_ft}"
        )));
    }
    let eff_temp = if is_outdoor { temp_f } else { 70.0 };
    let temp_c = (eff_temp - 32.0) * 5.0 / 9.0;
    let temp_k = temp_c + 273.15;
    if temp_k <= 0.0 || temp_c <= MIN_VALID_MAGNUS_TEMP_C {
        return Err(EngineError::InvalidInput(format!(
            "tempF={temp_f} is outside the physically valid atmospheric range"
        )));
    }

    let valid_alti = match altimeter_inhg {
        Some(a) if is_outdoor && a.is_finite() && a > MIN_VALID_ALTIMETER_INHG => a,
        _ => DEFAULT_ALTIMETER_INHG,
    };
    let slp_pa = valid_alti * 3386.389;
    let elev_m = elevation_ft.max(0.0) * 0.3048;
    let baro_base = 1.0 - 2.255_77e-5 * elev_m;
    if baro_base <= 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "elevationFt={elevation_ft} exceeds tropospheric barometric domain"
        )));
    }
    let p_station_pa = slp_pa * baro_base.powf(5.255_88);

    let p_vapor_pa = match dewpoint_f {
        Some(td) if td.is_finite() => {
            let td_raw_c = (td - 32.0) * 5.0 / 9.0;
            if td_raw_c > MIN_VALID_MAGNUS_TEMP_C {
                let td_c = temp_c.min(td_raw_c);
                610.94 * ((17.625 * td_c) / (td_c + 243.04)).exp()
            } else {
                let e_sat = 610.94 * ((17.625 * temp_c) / (temp_c + 243.04)).exp();
                (if is_outdoor { 0.50 } else { 0.45 }) * e_sat
            }
        }
        _ => {
            let e_sat = 610.94 * ((17.625 * temp_c) / (temp_c + 243.04)).exp();
            (if is_outdoor { 0.50 } else { 0.45 }) * e_sat
        }
    };

    let p_dry_pa = (p_station_pa - p_vapor_pa).max(MIN_STATION_PRESSURE_PA);
    Ok(p_dry_pa / (R_DRY * temp_k) + p_vapor_pa / (R_VAPOR * temp_k))
}

/// Interactive moist air density helper (standard 29.92 inHg sea-level pressure, 50% outdoor / 45% indoor RH).
pub fn compute_air_density(
    temp_f: f64,
    elevation_ft: f64,
    is_outdoor: bool,
) -> Result<f64, EngineError> {
    compute_air_density_full(temp_f, elevation_ft, is_outdoor, None, None)
}

/// Decompose wind speed into `(crosswind_mph, axial_wind_mph)` relative to stadium axis.
///
/// When `wind_angle_deg` is `None` or `< 0.0`, returns the exact isotropic expectation
/// `E[|sin(theta)|] = E[|cos(theta)|] = 2/pi`.
#[must_use]
pub fn decompose_wind_vectors(wind_mph: f64, wind_angle_deg: Option<f64>) -> (f64, f64) {
    if !wind_mph.is_finite() || wind_mph <= 0.0 {
        return (0.0, 0.0);
    }
    match wind_angle_deg {
        Some(deg) if deg.is_finite() && deg >= 0.0 => {
            let rad = deg.to_radians();
            ((wind_mph * rad.sin()).abs(), (wind_mph * rad.cos()).abs())
        }
        _ => {
            let iso = wind_mph * ISOTROPIC_WIND_FACTOR;
            (iso, iso)
        }
    }
}

/// Build the 10-feature kicking design vector matching `kicking_features.py`.
#[allow(clippy::too_many_arguments)]
pub fn build_kick_features(
    dist: f64,
    is_outdoor: bool,
    temp_f: f64,
    wind_mph: f64,
    wind_angle_deg: f64,
    elevation_ft: f64,
    has_precip: bool,
    standard_dome_air_density: f64,
    season_center: f64,
) -> Result<NflKickFeatures, EngineError> {
    let eff_temp = if is_outdoor { temp_f } else { 70.0 };
    let eff_wind = if is_outdoor { wind_mph.max(0.0) } else { 0.0 };
    let rho = compute_air_density(eff_temp, elevation_ft, is_outdoor)?;
    let (crosswind, axial) = if is_outdoor && eff_wind > 0.0 {
        let angle = if wind_angle_deg.is_finite() && wind_angle_deg >= 0.0 {
            Some(wind_angle_deg)
        } else {
            None
        };
        decompose_wind_vectors(eff_wind, angle)
    } else {
        (0.0, 0.0)
    };

    let dist_c = dist - LONG_FG_YARDS;
    let dist_long_hinge = (dist - HINGE_DISTANCE_YARDS).max(0.0);
    let outdoor_num = if is_outdoor { 1.0 } else { 0.0 };
    let air_density_delta = (rho - standard_dome_air_density) * 10.0;
    let cold_ball_stiffness = (outdoor_num * (45.0 - eff_temp).max(0.0)) / 10.0;
    let precip_num = if is_outdoor && has_precip { 1.0 } else { 0.0 };

    Ok(NflKickFeatures {
        x: [
            1.0,
            dist_c,
            dist_long_hinge,
            season_center,
            outdoor_num,
            air_density_delta,
            cold_ball_stiffness,
            crosswind,
            axial,
            precip_num,
        ],
        rho,
        crosswind,
        axial,
    })
}

/// Compute `E[expit(eta)]` for `eta ~ Normal(mean, sd^2)` via 11-point Gauss-Hermite quadrature.
#[must_use]
pub fn expected_expit_normal(mean: f64, sd: f64) -> f64 {
    if sd <= 0.0 {
        return expit(mean);
    }
    let mut total = 0.0;
    for i in 0..11 {
        total += GH11_WEIGHTS[i] * expit(mean + GH11_NODES[i] * sd);
    }
    total
}

/// Compute posterior predictive kick-make probability mean & 90% credible interval.
#[allow(clippy::too_many_arguments)]
pub fn predict_kick_posterior(
    model: &NflModelParams,
    dist: f64,
    is_outdoor: bool,
    temp_f: f64,
    wind_mph: f64,
    wind_angle_deg: f64,
    elevation_ft: f64,
    kicker: &NflKickerProfile,
    has_precip: bool,
) -> Result<NflKickPosterior, EngineError> {
    let feat = build_kick_features(
        dist,
        is_outdoor,
        temp_f,
        wind_mph,
        wind_angle_deg,
        elevation_ft,
        has_precip,
        model.standard_dome_air_density,
        model.season_center,
    )?;
    let x = &feat.x;

    let mut eta_fixed = 0.0;
    for (i, &bi) in model.kick_beta.iter().enumerate().take(x.len()) {
        eta_fixed += x[i] * bi;
    }

    let mut fixed_var = 0.0;
    for (i, &xi) in x.iter().enumerate() {
        if let Some(cov_row) = model.kick_cov_fixed.get(i) {
            for (j, &xj) in x.iter().enumerate() {
                if let Some(&cij) = cov_row.get(j) {
                    fixed_var += xi * cij * xj;
                }
            }
        }
    }

    let mut cross_cov = 0.0;
    if let Some(cov_bt) = kicker.cov_beta_theta.as_ref() {
        if cov_bt.len() == x.len() {
            for (i, &xi) in x.iter().enumerate() {
                cross_cov += xi * cov_bt[i];
            }
        }
    }

    let eta_total_mean = eta_fixed + kicker.theta_mean;
    let eta_var = (fixed_var + kicker.theta_sd * kicker.theta_sd + 2.0 * cross_cov).max(1e-8);
    let eta_sd = eta_var.sqrt();

    Ok(NflKickPosterior {
        mean: expected_expit_normal(eta_total_mean, eta_sd),
        p05: expit(eta_total_mean - Z_90_ONE_SIDED * eta_sd),
        p95: expit(eta_total_mean + Z_90_ONE_SIDED * eta_sd),
        eta_mean: eta_fixed,
        eta_total_mean,
        eta_sd,
        rho: feat.rho,
        crosswind: feat.crosswind,
        axial: feat.axial,
    })
}

/// Exact O(1) analytical inverse: 70°F sea-level dome distance matching fixed-effects log-odds.
pub fn dome_equivalent_distance(
    model: &NflModelParams,
    target_eta_fixed: f64,
) -> Result<f64, EngineError> {
    let ref_feat = build_kick_features(
        LONG_FG_YARDS,
        false,
        70.0,
        0.0,
        0.0,
        DOME_REFERENCE_ELEVATION_FT,
        false,
        model.standard_dome_air_density,
        model.season_center,
    )?;
    let dome_eta_50: f64 = ref_feat
        .x
        .iter()
        .zip(model.kick_beta.iter())
        .map(|(&xi, &bi)| xi * bi)
        .sum();
    let slope_lo = model.kick_beta.get(1).copied().unwrap_or(-0.1);
    let slope_hi = slope_lo + model.kick_beta.get(2).copied().unwrap_or(0.0);
    if slope_lo >= 0.0 || slope_hi >= 0.0 {
        return Ok(LONG_FG_YARDS);
    }
    let dome_eta_52 = dome_eta_50 + (HINGE_DISTANCE_YARDS - LONG_FG_YARDS) * slope_lo;
    let raw_dist = if target_eta_fixed >= dome_eta_52 {
        LONG_FG_YARDS + (target_eta_fixed - dome_eta_50) / slope_lo
    } else {
        HINGE_DISTANCE_YARDS + (target_eta_fixed - dome_eta_52) / slope_hi
    };
    Ok(raw_dist.clamp(DOME_EQUIV_MIN_YARDS, DOME_EQUIV_MAX_YARDS))
}
