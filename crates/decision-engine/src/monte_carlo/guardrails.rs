//! Guyton-Klinger dynamic retirement withdrawal guardrails.
//!
//! Reference: Guyton & Klinger (2006), "Decision Rules and Maximum Initial
//! Withdrawal Rates", *Journal of Financial Planning*.
//!
//! Ported verbatim from `personal-finance/src/services/investments/withdrawal-guardrails.ts`.
//! All monetary figures are expressed in constant real (today's) dollars:
//! 1. **Inflation Freeze**: after a negative real return year when the current
//!    withdrawal rate exceeds the initial target rate, skip the annual inflation
//!    adjustment (reducing real spending by `1 / (1 + inflation_rate)`).
//! 2. **Capital Preservation**: when the current withdrawal rate exceeds the
//!    initial target rate by >20% and >15 years remain in the plan, cut real
//!    spending by 10%.
//! 3. **Prosperity**: when the current withdrawal rate falls >20% below the
//!    initial target rate, raise real spending by 10% (capped by `max_spend_multiplier`).

use serde::{Deserialize, Serialize};

use super::historical::round_fixed;

/// Configuration parameters for Guyton-Klinger dynamic withdrawal rules.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase", default)]
pub struct GuytonKlingerConfig {
    /// Upper guardrail threshold above initial withdrawal rate (default `0.20` = +20%).
    pub upper_guardrail_pct: f64,
    /// Lower guardrail threshold below initial withdrawal rate (default `0.20` = -20%).
    pub lower_guardrail_pct: f64,
    /// Spending cut when Capital Preservation triggers (default `0.10` = -10%).
    pub cut_adjustment_pct: f64,
    /// Spending raise when Prosperity triggers (default `0.10` = +10%).
    pub raise_adjustment_pct: f64,
    /// Capital Preservation applies only when strictly more than this many years remain (default `15`).
    pub capital_preservation_min_remaining_years: i32,
    /// Default annual inflation rate used for Inflation Freeze in parametric mode (default `0.025`).
    pub default_inflation_rate: f64,
    /// Ceiling multiplier relative to base annual spend to keep Prosperity raises realistic (default `2.5`).
    pub max_spend_multiplier: f64,
}

/// Canonical Guyton-Klinger defaults matching `DEFAULT_GUYTON_KLINGER_CONFIG`.
pub const DEFAULT_GUYTON_KLINGER_CONFIG: GuytonKlingerConfig = GuytonKlingerConfig {
    upper_guardrail_pct: 0.2,
    lower_guardrail_pct: 0.2,
    cut_adjustment_pct: 0.1,
    raise_adjustment_pct: 0.1,
    capital_preservation_min_remaining_years: 15,
    default_inflation_rate: 0.025,
    max_spend_multiplier: 2.5,
};

impl Default for GuytonKlingerConfig {
    fn default() -> Self {
        DEFAULT_GUYTON_KLINGER_CONFIG
    }
}

/// Primary guardrail rule triggered during a retirement year evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum GuardrailAction {
    #[default]
    None,
    InflationFreeze,
    CapitalPreservation,
    Prosperity,
}

/// Single-year inputs for evaluating Guyton-Klinger dynamic withdrawal rules.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct GuardrailYearInput {
    /// Current target real annual spending prior to this year's rule evaluation.
    pub current_real_spend: f64,
    /// Baseline planned real annual retirement spending (used only for optional max ceiling).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_annual_spend: Option<f64>,
    /// Guaranteed non-portfolio income this year (Social Security + pension + SPIA + net life events).
    pub guaranteed_income: f64,
    /// Portfolio balance before this year's withdrawal (after market growth).
    pub portfolio_balance: f64,
    /// Initial target withdrawal rate as a decimal (e.g. `0.04` for 4.0%).
    pub initial_withdrawal_rate: f64,
    /// Prior year's real portfolio return as a decimal (e.g. `-0.15` for -15%).
    pub previous_year_real_return: f64,
    /// Annual inflation rate as a decimal for Inflation Freeze (e.g. `0.025` or historical CPI).
    pub inflation_rate: f64,
    /// Remaining years in the retirement plan (`end_age - age`).
    pub years_remaining: i32,
    /// Optional partial/full override of [`DEFAULT_GUYTON_KLINGER_CONFIG`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config: Option<GuytonKlingerConfig>,
}

/// Output of evaluating a single retirement year under Guyton-Klinger guardrails.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct GuardrailYearResult {
    pub adjusted_real_spend: f64,
    pub net_portfolio_withdrawal: f64,
    pub effective_withdrawal_rate: f64,
    pub action: GuardrailAction,
    pub inflation_frozen: bool,
    pub capital_preservation_cut: bool,
    pub prosperity_raise: bool,
}

/// Evaluates a single retirement year under the Guyton-Klinger guardrail rules.
#[must_use]
pub fn evaluate_guyton_klinger_year(input: &GuardrailYearInput) -> GuardrailYearResult {
    let cfg = input.config.unwrap_or(DEFAULT_GUYTON_KLINGER_CONFIG);

    let mut spend = input.current_real_spend.max(0.0);
    let base_spend = spend.max(input.base_annual_spend.unwrap_or(spend));
    let guaranteed = input.guaranteed_income;
    let balance = input.portfolio_balance.max(0.0);
    let init_rate = input.initial_withdrawal_rate.max(0.005);

    let raw_net_draw = spend - guaranteed;
    if balance <= 0.0 || raw_net_draw <= 0.0 {
        return GuardrailYearResult {
            adjusted_real_spend: spend,
            net_portfolio_withdrawal: raw_net_draw,
            effective_withdrawal_rate: 0.0,
            action: GuardrailAction::None,
            inflation_frozen: false,
            capital_preservation_cut: false,
            prosperity_raise: false,
        };
    }

    let mut current_rate = raw_net_draw / balance;
    let mut inflation_frozen = false;
    let mut capital_preservation_cut = false;
    let mut prosperity_raise = false;
    let mut action = GuardrailAction::None;

    // 1. Inflation Freeze Rule: skip inflation adjustment after a negative real
    //    return year when current withdrawal rate exceeds initial rate.
    if input.previous_year_real_return < 0.0 && current_rate > init_rate {
        let pos_inflation = input.inflation_rate.max(0.0);
        if pos_inflation > 0.0 {
            spend /= 1.0 + pos_inflation;
            inflation_frozen = true;
            action = GuardrailAction::InflationFreeze;
            let updated_draw = (spend - guaranteed).max(0.0);
            current_rate = updated_draw / balance;
        }
    }

    let upper_trigger = init_rate * (1.0 + cfg.upper_guardrail_pct);
    let lower_trigger = init_rate * (1.0 - cfg.lower_guardrail_pct);

    // 2. Capital Preservation Rule: cut real withdrawal by 10% if current rate
    //    exceeds initial rate by >20% and >15 years remain.
    if input.years_remaining > cfg.capital_preservation_min_remaining_years
        && current_rate > upper_trigger
    {
        spend *= 1.0 - cfg.cut_adjustment_pct;
        capital_preservation_cut = true;
        action = GuardrailAction::CapitalPreservation;
    } else if current_rate < lower_trigger {
        // 3. Prosperity Rule: raise real withdrawal by 10% if current rate falls
        //    >20% below initial rate.
        let raised = spend * (1.0 + cfg.raise_adjustment_pct);
        let cap = if cfg.max_spend_multiplier > 0.0 {
            base_spend * cfg.max_spend_multiplier
        } else {
            raised
        };
        if raised > spend && spend < cap {
            spend = cap.min(raised);
            prosperity_raise = true;
            action = GuardrailAction::Prosperity;
        }
    }

    let final_net_draw = spend - guaranteed;
    let effective_withdrawal_rate = if balance > 0.0 && final_net_draw > 0.0 {
        final_net_draw / balance
    } else {
        0.0
    };

    GuardrailYearResult {
        adjusted_real_spend: spend,
        net_portfolio_withdrawal: final_net_draw,
        effective_withdrawal_rate,
        action,
        inflation_frozen,
        capital_preservation_cut,
        prosperity_raise,
    }
}

/// Aggregated cross-path summary of Guyton-Klinger guardrail spending behavior.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct GuardrailsSummary {
    pub guardrail_success_rate: f64,
    pub median_annual_spending_floor: f64,
    pub p10_annual_spending_floor: f64,
    pub median_average_annual_spending: f64,
    pub avg_cut_years: f64,
    pub avg_freeze_years: f64,
    pub avg_raise_years: f64,
    pub pct_paths_with_any_cut: f64,
}

/// Per-path mutable state tracked during retirement under Guyton-Klinger guardrails.
#[derive(Debug, Clone)]
pub struct GuardrailsPathTracker {
    pub sims: usize,
    pub base_annual_spend: f64,
    pub current_real_spend: Vec<f64>,
    pub min_annual_spend: Vec<f64>,
    pub total_spend_accum: Vec<f64>,
    pub ret_years_observed: Vec<u16>,
    pub cut_years: Vec<u16>,
    pub freeze_years: Vec<u16>,
    pub raise_years: Vec<u16>,
    pub prev_real_return: Vec<f64>,
}

impl GuardrailsPathTracker {
    /// Initializes a guardrails tracker for `sims` simulation paths.
    #[must_use]
    pub fn new(sims: usize, base_annual_spend: f64) -> Self {
        let base = base_annual_spend.max(0.0);
        Self {
            sims,
            base_annual_spend: base,
            current_real_spend: vec![base; sims],
            min_annual_spend: vec![f64::INFINITY; sims],
            total_spend_accum: vec![0.0; sims],
            ret_years_observed: vec![0; sims],
            cut_years: vec![0; sims],
            freeze_years: vec![0; sims],
            raise_years: vec![0; sims],
            prev_real_return: vec![0.0; sims],
        }
    }
}

/// Free-function constructor matching TypeScript `createGuardrailsTracker`.
#[must_use]
pub fn create_guardrails_tracker(sims: usize, base_annual_spend: f64) -> GuardrailsPathTracker {
    GuardrailsPathTracker::new(sims, base_annual_spend)
}

pub(crate) fn js_round(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let r = if x < 0.0 && (x - x.ceil()).abs() == 0.5 {
        x.ceil()
    } else {
        x.round()
    };
    if r == 0.0 {
        0.0
    } else {
        r
    }
}

pub(crate) fn sorted_percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64) * p;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        return sorted[lo];
    }
    let w = idx - lo as f64;
    sorted[lo] * (1.0 - w) + sorted[hi] * w
}

/// Summarizes cross-path guardrails outcomes from the final simulation row.
#[must_use]
pub fn summarize_guardrails_tracker(
    tracker: &GuardrailsPathTracker,
    end_row: &[f64],
) -> GuardrailsSummary {
    let sims = tracker.sims;
    let mut floors = vec![0.0; sims];
    let mut avgs = vec![0.0; sims];
    let mut survivors: usize = 0;
    let mut total_cut_years: usize = 0;
    let mut total_freeze_years: usize = 0;
    let mut total_raise_years: usize = 0;
    let mut paths_with_cut: usize = 0;

    for s in 0..sims {
        if end_row.get(s).copied().unwrap_or(0.0) > 0.0 {
            survivors += 1;
        }
        let obs = tracker.ret_years_observed[s];
        let floor = if obs > 0 && tracker.min_annual_spend[s].is_finite() {
            tracker.min_annual_spend[s]
        } else {
            tracker.base_annual_spend
        };
        floors[s] = floor;
        avgs[s] = if obs > 0 {
            tracker.total_spend_accum[s] / f64::from(obs)
        } else {
            tracker.base_annual_spend
        };

        let cuts = usize::from(tracker.cut_years[s]);
        total_cut_years += cuts;
        total_freeze_years += usize::from(tracker.freeze_years[s]);
        total_raise_years += usize::from(tracker.raise_years[s]);
        if cuts > 0 {
            paths_with_cut += 1;
        }
    }

    floors.sort_by(f64::total_cmp);
    avgs.sort_by(f64::total_cmp);

    let denom = sims.max(1) as f64;
    GuardrailsSummary {
        guardrail_success_rate: round_fixed((survivors as f64 / denom) * 100.0, 1),
        median_annual_spending_floor: js_round(sorted_percentile(&floors, 0.5)),
        p10_annual_spending_floor: js_round(sorted_percentile(&floors, 0.1)),
        median_average_annual_spending: js_round(sorted_percentile(&avgs, 0.5)),
        avg_cut_years: round_fixed(total_cut_years as f64 / denom, 2),
        avg_freeze_years: round_fixed(total_freeze_years as f64 / denom, 2),
        avg_raise_years: round_fixed(total_raise_years as f64 / denom, 2),
        pct_paths_with_any_cut: round_fixed((paths_with_cut as f64 / denom) * 100.0, 1),
    }
}
