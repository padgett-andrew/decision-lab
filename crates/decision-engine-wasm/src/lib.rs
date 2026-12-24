//! `wasm-bindgen` v2.0 exports for `@apadgett/decision-engine`.
//!
//! - Feature `studies`: lean interactive kernels for Study 01 (`nfl`), Study 02 (`screening`),
//!   and Study 03 (`spia` + `mortality`), with zero `state_taxes_2026.json`, `serde_json`,
//!   or retirement planning code.
//! - Feature `planning`: full retirement & tax engine (`spia::couples`, `social_security`,
//!   `tax`, `monte_carlo`, 1928–2025 historical returns, `optimizer`) layered on `studies`.
//! - Every JS export uses strict `camelCase` (`js_name`).

#![forbid(unsafe_code)]

mod requests;

#[cfg(feature = "planning")]
use decision_engine::monte_carlo::{
    self, BucketProjectionInput, BucketProjectionResult, GuardrailYearInput,
    HistoricalBlendRequest, HistoricalPortfolioWeights, MonteCarloInput, RetirementAgeSolverInput,
};
#[cfg(feature = "studies")]
use decision_engine::mortality::{survival_curve, survival_curve_with_anchors};
#[cfg(feature = "studies")]
use decision_engine::nfl::{
    self, NflAirDensityRequest, NflDomeEquivRequest, NflEvalRequest, NflEwpaCurveRequest,
    NflKickPosteriorRequest, NflTimeoutValueRequest, NflWinProbRequest,
};
#[cfg(feature = "planning")]
use decision_engine::optimizer::{self, JointOptimizerInput};
#[cfg(feature = "studies")]
use decision_engine::screening::{self, PrevalenceCurveRequest, ScreeningParams};
#[cfg(feature = "planning")]
use decision_engine::social_security;
#[cfg(feature = "studies")]
use decision_engine::spia;
#[cfg(feature = "planning")]
use decision_engine::tax::{self, RothConversionLabInput};
use serde::Serialize;
use wasm_bindgen::prelude::*;

#[cfg(feature = "planning")]
use crate::requests::{EvaluateSpiaCouplesRequest, EvaluateSsLabRequest};
#[cfg(feature = "studies")]
use crate::requests::{
    EvaluateSpiaRequest, SpiaBatchRequest, SpiaParamsWithAnchors, SurvivalCurveRequest,
};

fn to_js_error(err: impl ToString) -> JsValue {
    JsValue::from_str(&err.to_string())
}

fn to_js_value<T: Serialize + ?Sized>(value: &T) -> Result<JsValue, JsValue> {
    let serializer =
        serde_wasm_bindgen::Serializer::json_compatible().serialize_maps_as_objects(true);
    value.serialize(&serializer).map_err(to_js_error)
}

fn from_js_value<T: serde::de::DeserializeOwned>(input: JsValue) -> Result<T, JsValue> {
    serde_wasm_bindgen::from_value(input).map_err(to_js_error)
}

// ---------------------------------------------------------------------------
// Runtime Lifecycle
// ---------------------------------------------------------------------------

/// Install `console_error_panic_hook` for readable Rust panic traces in JS runtimes.
#[wasm_bindgen(start)]
pub fn init_panic_hook() {
    #[cfg(feature = "console_error_panic_hook")]
    console_error_panic_hook::set_once();
}

// ---------------------------------------------------------------------------
// Study 03: Single-Life Mortality & SPIA Annuities (`studies` feature)
// ---------------------------------------------------------------------------

/// Compute a full single-life discrete survival curve from `purchaseAge` through age 115.
#[cfg(feature = "studies")]
#[wasm_bindgen(js_name = computeSurvivalCurve)]
pub fn compute_survival_curve(input: JsValue) -> Result<JsValue, JsValue> {
    let req: SurvivalCurveRequest = from_js_value(input)?;
    let curve = match req.anchors.as_ref() {
        Some(anc) => survival_curve_with_anchors(
            req.purchase_age,
            req.sex,
            req.basis,
            req.health_multiplier,
            anc,
        ),
        None => survival_curve(req.purchase_age, req.sex, req.basis, req.health_multiplier),
    }
    .map_err(to_js_error)?;
    to_js_value(&curve)
}

/// Evaluate full single-life SPIA pricing, 3-bucket optimal allocation, optional 5 strategies,
/// and early-retirement bridge (includes the `$10k`/zero-wealth interactive guard).
#[cfg(feature = "studies")]
#[wasm_bindgen(js_name = evaluateSpia)]
pub fn evaluate_spia(input: JsValue) -> Result<JsValue, JsValue> {
    let req: EvaluateSpiaRequest = from_js_value(input)?;
    let out = spia::evaluate_spia(&req.params, req.anchors.as_ref(), req.include_strategies)
        .map_err(to_js_error)?;
    to_js_value(&out)
}

/// Fast single-point recommended annuity dollars for slider sensitivity sparklines.
#[cfg(feature = "studies")]
#[wasm_bindgen(js_name = evaluateQuickAnnuityDollars)]
pub fn evaluate_quick_annuity_dollars(input: JsValue) -> Result<f64, JsValue> {
    let req: SpiaParamsWithAnchors = from_js_value(input)?;
    spia::evaluate_quick_annuity_dollars(&req.params, req.anchors.as_ref()).map_err(to_js_error)
}

/// Batch sparkline evaluator returning a native JS `Float64Array` in one WASM crossing.
#[cfg(feature = "studies")]
#[wasm_bindgen(js_name = evaluateQuickAnnuityDollarsBatch)]
pub fn evaluate_quick_annuity_dollars_batch(input: JsValue) -> Result<Vec<f64>, JsValue> {
    let req: SpiaBatchRequest = from_js_value(input)?;
    spia::evaluate_quick_annuity_dollars_batch(&req.params_list, req.anchors.as_ref())
        .map_err(to_js_error)
}

/// Compute single-life SPIA actuarial pricing, MWR decomposition, and after-tax factors.
#[cfg(feature = "studies")]
#[wasm_bindgen(js_name = priceSpia)]
pub fn price_spia(input: JsValue) -> Result<JsValue, JsValue> {
    let req: SpiaParamsWithAnchors = from_js_value(input)?;
    let pricing = match req.anchors.as_ref() {
        Some(anc) => spia::price_spia_with_anchors(&req.params, anc),
        None => spia::price_spia(&req.params),
    }
    .map_err(to_js_error)?;
    to_js_value(&pricing)
}

/// Evaluate pre-Social-Security early-retirement income bridge (returns `null` when ineligible).
#[cfg(feature = "studies")]
#[wasm_bindgen(js_name = evaluateEarlyRetirementBridge)]
pub fn evaluate_early_retirement_bridge(input: JsValue) -> Result<JsValue, JsValue> {
    let req: SpiaParamsWithAnchors = from_js_value(input)?;
    let bridge = spia::evaluate_early_retirement_bridge(&req.params, req.anchors.as_ref())
        .map_err(to_js_error)?;
    to_js_value(&bridge)
}

// ---------------------------------------------------------------------------
// Study 01: Weather, Timeouts & NFL 4th-Down Decisions (`studies` feature)
// ---------------------------------------------------------------------------

/// Compute moist air density (`kg / m^3`) from temperature, elevation, indoor/outdoor, and optional dewpoint/altimeter.
#[cfg(feature = "studies")]
#[wasm_bindgen(js_name = computeNflAirDensity)]
pub fn compute_nfl_air_density(input: JsValue) -> Result<f64, JsValue> {
    let req: NflAirDensityRequest = from_js_value(input)?;
    nfl::compute_air_density_full(
        req.temp_f,
        req.elevation_ft,
        req.is_outdoor,
        req.dewpoint_f,
        req.altimeter_inhg,
    )
    .map_err(to_js_error)
}

/// Compute 11-point Gauss-Hermite posterior predictive field-goal make probability & 90% CI.
#[cfg(feature = "studies")]
#[wasm_bindgen(js_name = predictNflKickPosterior)]
pub fn predict_nfl_kick_posterior(input: JsValue) -> Result<JsValue, JsValue> {
    let req: NflKickPosteriorRequest = from_js_value(input)?;
    let out = nfl::predict_kick_posterior(
        &req.model,
        req.kick_distance,
        req.is_outdoor,
        req.temp_f,
        req.wind_mph,
        req.wind_angle_deg,
        req.elevation_ft,
        &req.kicker,
        req.has_precip,
    )
    .map_err(to_js_error)?;
    to_js_value(&out)
}

/// Exact analytical inverse: 70°F sea-level dome kick distance matching fixed-effects log-odds.
#[cfg(feature = "studies")]
#[wasm_bindgen(js_name = nflDomeEquivalentDistance)]
pub fn nfl_dome_equivalent_distance(input: JsValue) -> Result<f64, JsValue> {
    let req: NflDomeEquivRequest = from_js_value(input)?;
    nfl::dome_equivalent_distance(&req.model, req.target_eta_fixed).map_err(to_js_error)
}

/// Predict possession team's calibrated Win Probability (`0..1`) from the 13-feature WP model.
#[cfg(feature = "studies")]
#[wasm_bindgen(js_name = predictNflWinProb)]
pub fn predict_nfl_win_prob(input: JsValue) -> Result<f64, JsValue> {
    let req: NflWinProbRequest = from_js_value(input)?;
    Ok(nfl::predict_wp(
        &req.wp_beta,
        req.score_diff,
        req.gsr,
        req.yardline100,
        req.posteam_spread,
        req.posteam_to,
        req.defteam_to,
        req.down,
        req.ydstogo,
        req.total_line,
        req.hsr,
    ))
}

/// Probability the game enters the final 4 minutes within one score (`<= 8` pts).
#[cfg(feature = "studies")]
#[wasm_bindgen(js_name = nflCloseFinishProb)]
pub fn nfl_close_finish_prob(input: JsValue) -> Result<f64, JsValue> {
    let req: NflTimeoutValueRequest = from_js_value(input)?;
    Ok(nfl::close_finish_prob(
        &req.close_finish_beta,
        req.score_diff,
        req.gsr,
        req.posteam_spread,
        req.hsr,
    ))
}

/// Option-value marginal Win Probability lost by burning 1 timeout in the 2nd half.
#[cfg(feature = "studies")]
#[wasm_bindgen(js_name = nflTimeoutOptionValue)]
pub fn nfl_timeout_option_value(input: JsValue) -> Result<f64, JsValue> {
    let req: NflTimeoutValueRequest = from_js_value(input)?;
    Ok(nfl::timeout_option_value(
        &req.close_finish_beta,
        req.late_to_value_wp,
        req.score_diff,
        req.gsr,
        req.posteam_spread,
        req.timeouts_before,
        req.hsr,
    ))
}

/// Opponent `yardline100` after a missed field goal (spot of kick or own 20-yard line).
#[cfg(feature = "studies")]
#[wasm_bindgen(js_name = nflMissedFgOppYardline100)]
#[must_use]
pub fn nfl_missed_fg_opp_yardline_100(yardline100: f64, kick_distance: f64) -> f64 {
    nfl::missed_fg_opp_yardline_100(yardline100, kick_distance)
}

/// Evaluate complete timeout-aware 4th-down decision (FG vs. Punt vs. Delay+Punt vs. Go For It).
#[cfg(feature = "studies")]
#[wasm_bindgen(js_name = evaluateNflFourthDown)]
pub fn evaluate_nfl_fourth_down(input: JsValue) -> Result<JsValue, JsValue> {
    let req: NflEvalRequest = from_js_value(input)?;
    let out =
        nfl::evaluate_fourth_down(&req.model, &req.state, &req.kicker).map_err(to_js_error)?;
    to_js_value(&out)
}

/// Evaluate EWPA across an array of kick distances in a single WASM crossing.
#[cfg(feature = "studies")]
#[wasm_bindgen(js_name = evaluateNflEwpaCurve)]
pub fn evaluate_nfl_ewpa_curve(input: JsValue) -> Result<JsValue, JsValue> {
    let req: NflEwpaCurveRequest = from_js_value(input)?;
    let out = nfl::evaluate_ewpa_curve(&req.model, &req.state, &req.kicker, &req.distances)
        .map_err(to_js_error)?;
    to_js_value(&out)
}

// ---------------------------------------------------------------------------
// Study 02: Bayesian Screening & Plackett Gaussian Copula (`studies` feature)
// ---------------------------------------------------------------------------

/// Exact 32-point Gauss-Legendre Plackett bivariate standard normal CDF `P(Z1 <= Phi^-1(p1), Z2 <= Phi^-1(p2))`.
#[cfg(feature = "studies")]
#[wasm_bindgen(js_name = bivariateNormalJointProb)]
pub fn bivariate_normal_joint_prob(p1: f64, p2: f64, rho: f64) -> Result<f64, JsValue> {
    screening::bivariate_normal_joint_prob(p1, p2, rho).map_err(to_js_error)
}

/// Evaluate single-stage & correlated two-stage screening confusion metrics, losses, thresholds, and dominance intervals.
#[cfg(feature = "studies")]
#[wasm_bindgen(js_name = evaluateScreening)]
pub fn evaluate_screening(input: JsValue) -> Result<JsValue, JsValue> {
    let req: ScreeningParams = from_js_value(input)?;
    let out = screening::evaluate_screening(&req).map_err(to_js_error)?;
    to_js_value(&out)
}

/// Evaluate a log-spaced prevalence curve across `[minPrevalence, maxPrevalence]` in one WASM call.
#[cfg(feature = "studies")]
#[wasm_bindgen(js_name = buildScreeningPrevalenceCurve)]
pub fn build_screening_prevalence_curve(input: JsValue) -> Result<JsValue, JsValue> {
    let req: PrevalenceCurveRequest = from_js_value(input)?;
    let out = screening::build_prevalence_curve(&req).map_err(to_js_error)?;
    to_js_value(&out)
}

// ---------------------------------------------------------------------------
// Planning: Couples SPIA, Social Security, 50-State Tax, Roth, Monte Carlo, Optimizer
// ---------------------------------------------------------------------------

/// Evaluate Couples Joint-and-Survivor (50%/75%/100%) SPIA with single-life fallback.
#[cfg(feature = "planning")]
#[wasm_bindgen(js_name = evaluateSpiaCouples)]
pub fn evaluate_spia_couples(input: JsValue) -> Result<JsValue, JsValue> {
    let req: EvaluateSpiaCouplesRequest = from_js_value(input)?;
    let (core_input, anchors) = req.into_core();
    let out = spia::evaluate_spia_couples(&core_input, anchors.as_ref()).map_err(to_js_error)?;
    to_js_value(&out)
}

/// Evaluate Single or Couples Social Security claiming ages (62–70), spousal/survivor rules,
/// break-even age, cumulative after-tax curves, age grid, and pre-SS bridge cost.
#[cfg(feature = "planning")]
#[wasm_bindgen(js_name = evaluateSocialSecurityLab)]
pub fn evaluate_social_security_lab(input: JsValue) -> Result<JsValue, JsValue> {
    let req: EvaluateSsLabRequest = from_js_value(input)?;
    let out = social_security::evaluate_social_security_lab(&req.input, req.anchors.as_ref())
        .map_err(to_js_error)?;
    to_js_value(&out)
}

/// Statutory SSA worker benefit factor for claiming ages 62–70 (FRA = 67).
#[cfg(feature = "planning")]
#[wasm_bindgen(js_name = ssBenefitFactor)]
#[must_use]
pub fn ss_benefit_factor(claim_age: u32) -> f64 {
    social_security::ss_benefit_factor(claim_age)
}

/// Return 2026 progressive/flat state income tax summaries for all 50 U.S. states and D.C.
#[cfg(feature = "planning")]
#[wasm_bindgen(js_name = listStateTaxSchedules)]
pub fn list_state_tax_schedules() -> Result<JsValue, JsValue> {
    to_js_value(&tax::list_state_tax_summaries())
}

/// Evaluate multi-year Roth conversion ladder, bracket sweep (`0/12/22/24/32%`), RMD drop,
/// Medicare IRMAA cliff avoidance, and age-90 after-tax wealth delta.
#[cfg(feature = "planning")]
#[wasm_bindgen(js_name = evaluateRothConversionLab)]
pub fn evaluate_roth_conversion_lab(input: JsValue) -> Result<JsValue, JsValue> {
    let req: RothConversionLabInput = from_js_value(input)?;
    let out = tax::evaluate_roth_conversion_lab(&req);
    to_js_value(&out)
}

/// Run multi-bucket retirement & FI Monte Carlo simulation (1928–2025 block bootstrap
/// or parametric, Guyton-Klinger guardrails, progressive/flat tax, adopted strategies).
#[cfg(feature = "planning")]
#[wasm_bindgen(js_name = runMonteCarloRetirement)]
pub fn run_monte_carlo_retirement(input: JsValue) -> Result<JsValue, JsValue> {
    let req: MonteCarloInput = from_js_value(input)?;
    let out = monte_carlo::run_monte_carlo_retirement(&req);
    to_js_value(&out)
}

/// Solve "When Could We Retire?" across candidate retirement ages using paired-CRN
/// full-lifecycle Monte Carlo simulations, pre-59.5 bridge coverage, and planning levers.
#[cfg(feature = "planning")]
#[wasm_bindgen(js_name = solveRetirementAge)]
pub fn solve_retirement_age(input: JsValue) -> Result<JsValue, JsValue> {
    let req: RetirementAgeSolverInput = from_js_value(input)?;
    let out = monte_carlo::solve_retirement_age(&req).map_err(to_js_error)?;
    to_js_value(&out)
}

/// Project pre-retirement Traditional / Taxable / Roth balances to `targetAge` (P25/P50/P75).
#[cfg(feature = "planning")]
#[wasm_bindgen(js_name = projectPreRetirementBuckets)]
pub fn project_pre_retirement_buckets(input: JsValue) -> Result<JsValue, JsValue> {
    let req: BucketProjectionInput = from_js_value(input)?;
    let (mc_input, target_age) = req.into_monte_carlo_input();
    let summary = monte_carlo::project_pre_retirement_buckets(&mc_input, Some(target_age));
    to_js_value(&BucketProjectionResult {
        target_age,
        p25: summary.p25,
        p50: summary.p50,
        p75: summary.p75,
    })
}

/// Return the canonical 98-year (1928–2025) annual real return & CPI series.
#[cfg(feature = "planning")]
#[wasm_bindgen(js_name = getHistoricalAnnualReturns)]
pub fn get_historical_annual_returns() -> Result<JsValue, JsValue> {
    to_js_value(monte_carlo::get_historical_annual_returns())
}

/// Blend a single historical calendar year's real return for a given sleeve allocation.
#[cfg(feature = "planning")]
#[wasm_bindgen(js_name = blendHistoricalYearReturn)]
pub fn blend_historical_year_return(input: JsValue) -> Result<f64, JsValue> {
    let req: HistoricalBlendRequest = from_js_value(input)?;
    Ok(monte_carlo::blend_historical_year_return(
        &req.row,
        &req.weights,
    ))
}

/// Infer a clean unlevered equity/bond/cash weight blend from a real return target (%).
#[cfg(feature = "planning")]
#[wasm_bindgen(js_name = inferHistoricalWeightsFromReturn)]
pub fn infer_historical_weights_from_return(
    expected_real_return_pct: f64,
) -> Result<JsValue, JsValue> {
    let out = monte_carlo::infer_historical_weights_from_return(expected_real_return_pct);
    to_js_value(&out)
}

/// Blend the 98-year 1928–2025 real return series for a given portfolio sleeve allocation.
#[cfg(feature = "planning")]
#[wasm_bindgen(js_name = computePortfolioHistoricalReturns)]
pub fn compute_portfolio_historical_returns(weights: JsValue) -> Result<Vec<f64>, JsValue> {
    let w: HistoricalPortfolioWeights = from_js_value(weights)?;
    Ok(monte_carlo::compute_portfolio_historical_returns(&w))
}

/// Summarize arithmetic/geometric real return, volatility, and worst 1yr/3yr drawdowns.
#[cfg(feature = "planning")]
#[wasm_bindgen(js_name = computeHistoricalStats)]
pub fn compute_historical_stats(returns: &[f64]) -> Result<JsValue, JsValue> {
    let stats = monte_carlo::compute_historical_stats(returns);
    to_js_value(&stats)
}

/// Evaluate a single retirement year under Guyton-Klinger dynamic withdrawal guardrails.
#[cfg(feature = "planning")]
#[wasm_bindgen(js_name = evaluateGuytonKlingerYear)]
pub fn evaluate_guyton_klinger_year(input: JsValue) -> Result<JsValue, JsValue> {
    let req: GuardrailYearInput = from_js_value(input)?;
    let out = monte_carlo::evaluate_guyton_klinger_year(&req);
    to_js_value(&out)
}

/// Optimize Social Security claiming ages, Roth conversion bracket cap, lifetime annuity
/// share, and optional 401(k) contribution mix jointly across paired CRN Monte Carlo paths.
#[cfg(feature = "planning")]
#[wasm_bindgen(js_name = optimizeJointStrategy)]
pub fn optimize_joint_strategy(input: JsValue) -> Result<JsValue, JsValue> {
    let req: JointOptimizerInput = from_js_value(input)?;
    let out = optimizer::optimize_joint_strategy(&req).map_err(to_js_error)?;
    to_js_value(&out)
}
