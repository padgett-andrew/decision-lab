//! Strongly-typed `camelCase` wire contracts for Study 01 (`nfl_fourth_down`) WASM & Rust APIs.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::nfl::kicking::STANDARD_DOME_AIR_DENSITY;

const fn default_dome_air_density() -> f64 {
    STANDARD_DOME_AIR_DENSITY
}
const fn default_season_center() -> f64 {
    5.0 // 2026 - 2021
}
const fn default_down() -> u8 {
    1
}
const fn default_ydstogo() -> f64 {
    10.0
}
const fn default_total_line() -> f64 {
    45.0
}

/// Empirical punt landing distribution quantiles for a given `yardline100` bucket.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct NflPuntLookupEntry {
    pub opp_yl100_quantiles: Vec<f64>,
    pub median_opp_own: f64,
    pub tb_pct: f64,
}

/// Fitted Study 01 model coefficients supplied by the static `decision-lab-nfl.json` bundle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct NflModelParams {
    #[serde(default = "default_dome_air_density")]
    pub standard_dome_air_density: f64,
    #[serde(default = "default_season_center")]
    pub season_center: f64,
    pub kick_beta: Vec<f64>,
    pub kick_cov_fixed: Vec<Vec<f64>>,
    pub wp_beta: Vec<f64>,
    pub close_finish_beta: Vec<f64>,
    pub late_to_value_wp: f64,
    pub conv_beta: Vec<f64>,
    pub punt_lookup: BTreeMap<String, NflPuntLookupEntry>,
}

/// Partial-pooled hierarchical kicker posterior parameters.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct NflKickerProfile {
    pub theta_mean: f64,
    pub theta_sd: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cov_beta_theta: Option<Vec<f64>>,
}

/// Complete interactive 4th-down game state and atmospheric kicking conditions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct NflLabState {
    pub kick_distance: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yardline100: Option<f64>,
    pub is_outdoor: bool,
    pub temp_f: f64,
    pub wind_mph: f64,
    /// Angle relative to field axis in degrees (`< 0` = unknown/isotropic `2/pi`).
    pub wind_angle_deg: f64,
    pub elevation_ft: f64,
    #[serde(default)]
    pub has_precip: bool,
    pub score_diff: f64,
    /// Game seconds remaining (`0..=3600` across Q1..Q4).
    pub gsr: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hsr: Option<f64>,
    pub spread: f64,
    #[serde(default = "default_total_line")]
    pub total_line: f64,
    pub timeouts_before: u8,
    pub defteam_timeouts: u8,
    #[serde(default)]
    pub burned_timeout: bool,
    pub ydstogo: f64,
}

/// Constructed 10-element kick feature vector plus physical atmosphere & wind decompositions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NflKickFeatures {
    pub x: [f64; 10],
    pub rho: f64,
    pub crosswind: f64,
    pub axial: f64,
}

/// Posterior predictive field-goal make probability summary and decomposed atmosphere.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct NflKickPosterior {
    pub mean: f64,
    pub p05: f64,
    pub p95: f64,
    /// Fixed-effects log-odds (used for exact dome-equivalent distance inversion).
    pub eta_mean: f64,
    /// Total log-odds including kicker random effect `theta_k`.
    pub eta_total_mean: f64,
    pub eta_sd: f64,
    pub rho: f64,
    pub crosswind: f64,
    pub axial: f64,
}

/// Expected punt win probability and landing field-position summary.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct NflPuntSummary {
    pub ewp: f64,
    pub median_opp_own: f64,
    pub tb_pct: f64,
}

/// Advanced half-aware `(gsr, hsr)` clock state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct NflClockState {
    pub gsr: f64,
    pub hsr: f64,
}

/// One distance point along the interactive EWPA-vs-distance curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct NflEwpaCurvePoint {
    pub distance: f64,
    pub ewpa_mean: f64,
    pub ewpa_p05: f64,
    pub ewpa_p95: f64,
}

/// Optimal 4th-down decision recommendation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum NflRecommendedAction {
    Punt,
    DelayPunt,
    FieldGoal,
    GoForIt,
}

/// Complete Study 01 4th-down evaluation result.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct NflFourthDownEval {
    pub yardline100: f64,
    pub post: NflKickPosterior,
    pub dome_equiv: f64,
    pub weather_penalty: f64,
    pub ewp_kick_mean: f64,
    pub ewpa_mean: f64,
    pub ewpa_p05: f64,
    pub ewpa_p95: f64,
    pub punt_now: NflPuntSummary,
    pub punt_delay: NflPuntSummary,
    pub ewp_go: f64,
    pub p_conv: f64,
    pub wp_make: f64,
    pub wp_miss: f64,
    pub breakeven_active: f64,
    pub breakeven_keep: f64,
    pub breakeven_burn: f64,
    pub timeout_cost_pct: f64,
    pub close_finish_pct: f64,
    pub recommended: NflRecommendedAction,
}

/// Request payload for `evaluateNflFourthDown`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct NflEvalRequest {
    pub model: NflModelParams,
    pub state: NflLabState,
    pub kicker: NflKickerProfile,
}

/// Request payload for `evaluateNflEwpaCurve`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct NflEwpaCurveRequest {
    pub model: NflModelParams,
    pub state: NflLabState,
    pub kicker: NflKickerProfile,
    pub distances: Vec<f64>,
}

/// Request payload for `predictNflKickPosterior`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct NflKickPosteriorRequest {
    pub model: NflModelParams,
    pub kick_distance: f64,
    pub is_outdoor: bool,
    pub temp_f: f64,
    pub wind_mph: f64,
    pub wind_angle_deg: f64,
    pub elevation_ft: f64,
    #[serde(default)]
    pub has_precip: bool,
    pub kicker: NflKickerProfile,
}

/// Request payload for `computeNflAirDensity`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct NflAirDensityRequest {
    pub temp_f: f64,
    pub elevation_ft: f64,
    pub is_outdoor: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dewpoint_f: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub altimeter_inhg: Option<f64>,
}

/// Request payload for `nflDomeEquivalentDistance`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct NflDomeEquivRequest {
    pub model: NflModelParams,
    pub target_eta_fixed: f64,
}

/// Request payload for `predictNflWinProb`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct NflWinProbRequest {
    pub wp_beta: Vec<f64>,
    pub score_diff: f64,
    pub gsr: f64,
    pub yardline100: f64,
    pub posteam_spread: f64,
    pub posteam_to: u8,
    pub defteam_to: u8,
    #[serde(default = "default_down")]
    pub down: u8,
    #[serde(default = "default_ydstogo")]
    pub ydstogo: f64,
    #[serde(default = "default_total_line")]
    pub total_line: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hsr: Option<f64>,
}

/// Request payload for `nflTimeoutOptionValue` and `nflCloseFinishProb`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct NflTimeoutValueRequest {
    pub close_finish_beta: Vec<f64>,
    pub late_to_value_wp: f64,
    pub score_diff: f64,
    pub gsr: f64,
    pub posteam_spread: f64,
    pub timeouts_before: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hsr: Option<f64>,
}
