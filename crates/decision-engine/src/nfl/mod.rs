//! Study 01 (`nfl_fourth_down`): Atmospheric & wind-vector kicking physics,
//! Empirical-Bayes Laplace hierarchical kick posterior (11-pt Gauss-Hermite quadrature),
//! half-aware Win Probability & option-value timeout pricing, and 4th-down EWPA evaluation.
//!
//! Pure, deterministic, zero-I/O Rust kernel matching `src/decision_lab/studies/nfl_fourth_down/models/`
//! so `apadgett-com` runs the exact same audited math in WebAssembly.

pub mod ewpa;
pub mod kicking;
pub mod types;
pub mod win_prob;

pub use ewpa::{evaluate_ewpa_curve, evaluate_fourth_down, missed_fg_opp_yardline_100};
pub use kicking::{
    build_kick_features, compute_air_density, compute_air_density_full, decompose_wind_vectors,
    dome_equivalent_distance, expected_expit_normal, expit, predict_kick_posterior,
    DOME_REFERENCE_ELEVATION_FT, ISOTROPIC_WIND_FACTOR, STANDARD_DOME_AIR_DENSITY,
};
pub use types::{
    NflAirDensityRequest, NflClockState, NflDomeEquivRequest, NflEvalRequest, NflEwpaCurvePoint,
    NflEwpaCurveRequest, NflFourthDownEval, NflKickFeatures, NflKickPosterior,
    NflKickPosteriorRequest, NflKickerProfile, NflLabState, NflModelParams, NflPuntLookupEntry,
    NflPuntSummary, NflRecommendedAction, NflTimeoutValueRequest, NflWinProbRequest,
};
pub use win_prob::{
    advance_game_clock, close_finish_prob, expected_punt_wp, is_first_half_state, predict_wp,
    resolve_half_seconds, timeout_option_value, HALF_SECONDS,
};
