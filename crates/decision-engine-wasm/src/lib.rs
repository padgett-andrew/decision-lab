//! `wasm-bindgen` exports for `@apadgett/decision-engine`.
//!
//! Compiles cleanly to `wasm32-unknown-unknown` with `#![forbid(unsafe_code)]` and
//! zero filesystem, network, or wall-clock I/O dependencies.

#![forbid(unsafe_code)]

mod requests;

use decision_engine::monte_carlo::{
    self, GuardrailYearInput, HistoricalPortfolioWeights, MonteCarloInput, RetirementAgeSolverInput,
};
use decision_engine::mortality::{
    annual_qx_at_age, annual_qx_at_age_with_anchors, default_mortality_anchors,
    joint_annuity_pv_factor, joint_survival_curve, joint_survival_curve_with_anchors,
    survival_curve, survival_curve_with_anchors,
};
use decision_engine::optimizer::{self, JointOptimizerInput};
use decision_engine::social_security;
use decision_engine::spia;
use decision_engine::tax::{self, RothConversionLabInput};
use decision_engine::ENGINE_VERSION;
use serde::Serialize;
use wasm_bindgen::prelude::*;

use crate::requests::{
    AnnualQxRequest, BucketProjectionWasmResult, ComputeAnnualTaxRequest, CouplesSpiaWasmRequest,
    EvaluateSpiaRequest, EvaluateSsBridgeRequest, EvaluateSsLabRequest, JointAnnuityPvRequest,
    JointSurvivalRequest, ProjectBucketsWasmRequest, SpiaBatchRequest, SpiaParamsWithAnchors,
    SurvivalCurveRequest,
};

fn to_js_error(err: impl ToString) -> JsValue {
    JsValue::from_str(&err.to_string())
}

fn to_js_value<T: Serialize>(value: &T) -> Result<JsValue, JsValue> {
    let serializer =
        serde_wasm_bindgen::Serializer::json_compatible().serialize_maps_as_objects(true);
    value.serialize(&serializer).map_err(to_js_error)
}

fn from_js_value<T: serde::de::DeserializeOwned>(input: JsValue) -> Result<T, JsValue> {
    serde_wasm_bindgen::from_value(input).map_err(to_js_error)
}

// ---------------------------------------------------------------------------
// Runtime Lifecycle & Metadata
// ---------------------------------------------------------------------------

/// Install `console_error_panic_hook` for readable Rust panic traces in JS runtimes.
#[wasm_bindgen(start)]
pub fn init_panic_hook() {
    #[cfg(feature = "console_error_panic_hook")]
    console_error_panic_hook::set_once();
}

/// Return the semantic version of the embedded Rust `decision-engine`.
#[wasm_bindgen]
#[must_use]
pub fn engine_version() -> String {
    ENGINE_VERSION.to_string()
}

/// Return the default SSA 2023 + SOA 2012 IAM Basic 5-year mortality anchor table.
#[wasm_bindgen]
pub fn get_default_mortality_anchors() -> Result<JsValue, JsValue> {
    to_js_value(&default_mortality_anchors())
}

// ---------------------------------------------------------------------------
// Mortality Curves & Joint-and-Survivor Actuarial PV
// ---------------------------------------------------------------------------

/// Compute single-year mortality probability `q_x` for an integer age in `[40, 115]`.
#[wasm_bindgen]
pub fn compute_annual_qx(input: JsValue) -> Result<f64, JsValue> {
    let req: AnnualQxRequest = from_js_value(input)?;
    let res = match req.anchors.as_ref() {
        Some(anc) => {
            annual_qx_at_age_with_anchors(req.age, req.sex, req.basis, req.health_multiplier, anc)
        }
        None => annual_qx_at_age(req.age, req.sex, req.basis, req.health_multiplier),
    };
    res.map_err(to_js_error)
}

/// Compute a full single-life discrete survival curve from `purchaseAge` through age 115.
#[wasm_bindgen]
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

/// Compute a couples Joint-and-Survivor survival distribution under independent lifetimes.
#[wasm_bindgen]
pub fn compute_joint_survival_curve(input: JsValue) -> Result<JsValue, JsValue> {
    let req: JointSurvivalRequest = from_js_value(input)?;
    let curve = match req.anchors.as_ref() {
        Some(anc) => joint_survival_curve_with_anchors(
            req.primary_age,
            req.primary_sex,
            req.primary_health_multiplier,
            req.partner_age,
            req.partner_sex,
            req.partner_health_multiplier,
            req.basis,
            anc,
        ),
        None => joint_survival_curve(
            req.primary_age,
            req.primary_sex,
            req.primary_health_multiplier,
            req.partner_age,
            req.partner_sex,
            req.partner_health_multiplier,
            req.basis,
        ),
    }
    .map_err(to_js_error)?;
    to_js_value(&curve)
}

/// Compute the actuarial present value factor per $1 initial annual payout for a J&S SPIA.
#[wasm_bindgen]
pub fn compute_joint_annuity_pv_factor(input: JsValue) -> Result<f64, JsValue> {
    let req: JointAnnuityPvRequest = from_js_value(input)?;
    let curve = match req.anchors.as_ref() {
        Some(anc) => joint_survival_curve_with_anchors(
            req.primary_age,
            req.primary_sex,
            req.primary_health_multiplier,
            req.partner_age,
            req.partner_sex,
            req.partner_health_multiplier,
            req.basis,
            anc,
        ),
        None => joint_survival_curve(
            req.primary_age,
            req.primary_sex,
            req.primary_health_multiplier,
            req.partner_age,
            req.partner_sex,
            req.partner_health_multiplier,
            req.basis,
        ),
    }
    .map_err(to_js_error)?;
    joint_annuity_pv_factor(
        &curve,
        req.survivor_pct,
        req.reduction_rule,
        req.real_rate,
        req.inflation_rate,
        req.cola_mode,
        req.period_certain_years,
    )
    .map_err(to_js_error)
}

// ---------------------------------------------------------------------------
// SPIA Annuities (Single-Life & Couples Joint-and-Survivor)
// ---------------------------------------------------------------------------

/// Evaluate full single-life SPIA pricing, 3-bucket optimal allocation, optional 5 strategies,
/// and early-retirement bridge (includes the `$10k`/zero-wealth interactive guard).
#[wasm_bindgen]
pub fn evaluate_spia(input: JsValue) -> Result<JsValue, JsValue> {
    let req: EvaluateSpiaRequest = from_js_value(input)?;
    let out = spia::evaluate_spia(&req.params, req.anchors.as_ref(), req.include_strategies)
        .map_err(to_js_error)?;
    to_js_value(&out)
}

/// Evaluate Couples Joint-and-Survivor (50%/75%/100%) SPIA with single-life fallback.
#[wasm_bindgen]
pub fn evaluate_spia_couples(input: JsValue) -> Result<JsValue, JsValue> {
    let req: CouplesSpiaWasmRequest = from_js_value(input)?;
    let (core_input, anchors) = req.into_core();
    let out = spia::evaluate_spia_couples(&core_input, anchors.as_ref()).map_err(to_js_error)?;
    to_js_value(&out)
}

/// Fast single-point recommended annuity dollars for slider sensitivity sparklines.
#[wasm_bindgen]
pub fn evaluate_quick_annuity_dollars(input: JsValue) -> Result<f64, JsValue> {
    let req: SpiaParamsWithAnchors = from_js_value(input)?;
    spia::evaluate_quick_annuity_dollars(&req.params, req.anchors.as_ref()).map_err(to_js_error)
}

/// Batch sparkline evaluator returning a native JS `Float64Array` in one WASM crossing.
#[wasm_bindgen]
pub fn evaluate_quick_annuity_dollars_batch(input: JsValue) -> Result<Vec<f64>, JsValue> {
    let req: SpiaBatchRequest = from_js_value(input)?;
    spia::evaluate_quick_annuity_dollars_batch(&req.params_list, req.anchors.as_ref())
        .map_err(to_js_error)
}

/// Compute single-life SPIA actuarial pricing, MWR decomposition, and after-tax factors.
#[wasm_bindgen]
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
#[wasm_bindgen]
pub fn evaluate_early_retirement_bridge(input: JsValue) -> Result<JsValue, JsValue> {
    let req: SpiaParamsWithAnchors = from_js_value(input)?;
    let bridge = spia::evaluate_early_retirement_bridge(&req.params, req.anchors.as_ref())
        .map_err(to_js_error)?;
    to_js_value(&bridge)
}

// ---------------------------------------------------------------------------
// Social Security Claiming & Bridge Engine
// ---------------------------------------------------------------------------

/// Evaluate Single or Couples Social Security claiming ages (62–70), spousal/survivor rules,
/// break-even age, cumulative after-tax curves, age grid, and pre-SS bridge cost.
#[wasm_bindgen]
pub fn evaluate_social_security_lab(input: JsValue) -> Result<JsValue, JsValue> {
    let req = from_js_value::<EvaluateSsLabRequest>(input)?.normalized();
    let out = social_security::evaluate_social_security_lab(&req.input, req.anchors.as_ref())
        .map_err(to_js_error)?;
    to_js_value(&out)
}

/// Evaluate Study 03 Social Security 67->70 delay bridge vs. private SPIA comparison.
#[wasm_bindgen]
pub fn evaluate_social_security_bridge(input: JsValue) -> Result<JsValue, JsValue> {
    let req: EvaluateSsBridgeRequest = from_js_value(input)?;
    let out = social_security::evaluate_social_security_bridge(
        req.pia_annual_real,
        req.real_rate,
        req.inflation_rate,
        req.insurer_load,
        req.anchors.as_ref(),
    )
    .map_err(to_js_error)?;
    to_js_value(&out)
}

/// Statutory SSA worker benefit factor for claiming ages 62–70 (FRA = 67).
#[wasm_bindgen]
#[must_use]
pub fn ss_benefit_factor(claim_age: u32) -> f64 {
    social_security::ss_benefit_factor(claim_age)
}

/// Infer monthly FRA=67 Primary Insurance Amount (PIA) from an estimated benefit at `claimAge`.
#[wasm_bindgen]
#[must_use]
pub fn infer_pia_from_benefit(monthly_est: f64, claim_age: u32) -> f64 {
    social_security::infer_pia_from_benefit(monthly_est, claim_age)
}

// ---------------------------------------------------------------------------
// Full-Detail Federal + State Tax & Roth Conversion Lab
// ---------------------------------------------------------------------------

/// Compute annual federal ordinary, LTCG, NIIT, provisional-income SS, state tax,
/// Medicare IRMAA surcharge, marginal/effective rates, and per-bracket headroom.
#[wasm_bindgen]
pub fn compute_annual_tax(input: JsValue) -> Result<JsValue, JsValue> {
    let req: ComputeAnnualTaxRequest = from_js_value(input)?;
    let out = tax::compute_annual_tax(&req.input, &req.config);
    to_js_value(&out)
}

/// Return 2026 progressive/flat state income tax summaries for all 50 U.S. states and D.C.
#[wasm_bindgen]
pub fn list_state_tax_schedules() -> Result<JsValue, JsValue> {
    to_js_value(&tax::list_state_tax_summaries())
}

/// Evaluate multi-year Roth conversion ladder, bracket sweep (`0/12/22/24/32%`), RMD drop,
/// Medicare IRMAA cliff avoidance, and age-90 after-tax wealth delta.
#[wasm_bindgen]
pub fn evaluate_roth_conversion_lab(input: JsValue) -> Result<JsValue, JsValue> {
    let req: RothConversionLabInput = from_js_value(input)?;
    let out = tax::evaluate_roth_conversion_lab(&req);
    to_js_value(&out)
}

// ---------------------------------------------------------------------------
// Retirement Monte Carlo, Retirement-Age Solver, Historical Returns & Guardrails
// ---------------------------------------------------------------------------

/// Run multi-bucket retirement & FI Monte Carlo simulation (1928–2025 block bootstrap
/// or parametric, Guyton-Klinger guardrails, progressive/flat tax, adopted strategies).
#[wasm_bindgen]
pub fn run_monte_carlo_retirement(input: JsValue) -> Result<JsValue, JsValue> {
    let req: MonteCarloInput = from_js_value(input)?;
    let out = monte_carlo::run_monte_carlo_retirement(&req);
    to_js_value(&out)
}

/// Solve "When Could We Retire?" across candidate retirement ages using paired-CRN
/// full-lifecycle Monte Carlo simulations, pre-59.5 bridge coverage, and planning levers.
#[wasm_bindgen]
pub fn solve_retirement_age(input: JsValue) -> Result<JsValue, JsValue> {
    let req: RetirementAgeSolverInput = from_js_value(input)?;
    let out = monte_carlo::solve_retirement_age(&req).map_err(to_js_error)?;
    to_js_value(&out)
}

/// Project pre-retirement Traditional / Taxable / Roth balances to `targetAge` (P25/P50/P75).
#[wasm_bindgen]
pub fn project_pre_retirement_buckets(input: JsValue) -> Result<JsValue, JsValue> {
    let req: ProjectBucketsWasmRequest = from_js_value(input)?;
    let (mc_input, target_age) = req.into_mc_and_target();
    let summary = monte_carlo::project_pre_retirement_buckets(&mc_input, Some(target_age));
    to_js_value(&BucketProjectionWasmResult {
        target_age,
        p25: summary.p25,
        p50: summary.p50,
        p75: summary.p75,
    })
}

/// Blend the 98-year 1928–2025 real return series for a given portfolio sleeve allocation.
#[wasm_bindgen]
pub fn compute_portfolio_historical_returns(weights: JsValue) -> Result<Vec<f64>, JsValue> {
    let w: HistoricalPortfolioWeights = from_js_value(weights)?;
    Ok(monte_carlo::compute_portfolio_historical_returns(&w))
}

/// Summarize arithmetic/geometric real return, volatility, and worst 1yr/3yr drawdowns.
#[wasm_bindgen]
pub fn compute_historical_stats(returns: &[f64]) -> Result<JsValue, JsValue> {
    let stats = monte_carlo::compute_historical_stats(returns);
    to_js_value(&stats)
}

/// Evaluate a single retirement year under Guyton-Klinger dynamic withdrawal guardrails.
#[wasm_bindgen]
pub fn evaluate_guyton_klinger_year(input: JsValue) -> Result<JsValue, JsValue> {
    let req: GuardrailYearInput = from_js_value(input)?;
    let out = monte_carlo::evaluate_guyton_klinger_year(&req);
    to_js_value(&out)
}

// ---------------------------------------------------------------------------
// Joint Multi-Lever Stochastic Optimizer (SS x Roth x SPIA x 401(k) Mix)
// ---------------------------------------------------------------------------

/// Optimize Social Security claiming ages, Roth conversion bracket cap, lifetime annuity
/// share, and optional 401(k) contribution mix jointly across paired CRN Monte Carlo paths.
#[wasm_bindgen]
pub fn optimize_joint_strategy(input: JsValue) -> Result<JsValue, JsValue> {
    let req: JointOptimizerInput = from_js_value(input)?;
    let out = optimizer::optimize_joint_strategy(&req).map_err(to_js_error)?;
    to_js_value(&out)
}
