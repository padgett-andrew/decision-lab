//! Study 02 (`screening_thresholds`): Exact Bayesian diagnostic evaluation,
//! asymmetric-cost Pauker-Kassirer thresholds, piecewise-linear dominance regime maps,
//! and correlated two-stage testing via Plackett's identity (32-point Gauss-Legendre).
//!
//! Pure, deterministic, zero-I/O Rust kernel matching `src/decision_lab/studies/screening_thresholds/models.py`
//! to `< 1e-12`.

pub mod copula;
pub mod decision;

pub use copula::{bivariate_normal_joint_prob, normal_cdf, normal_inv_cdf, MAX_ABS_RHO};
pub use decision::{
    build_prevalence_curve, compute_diagnostic_metrics, evaluate_screening, regime_map_intervals,
    single_test_thresholds, two_stage_effective_chars, ConfusionMetrics, PrevalenceCurvePoint,
    PrevalenceCurveRequest, RegimeInterval, RegimeLosses, ScreeningEvaluation, ScreeningParams,
    ScreeningRegime, SingleTestThresholds, TwoStageMetrics, TwoStageOperatingChars,
    MAX_SCREENING_PREVALENCE, MIN_SCREENING_PREVALENCE,
};
