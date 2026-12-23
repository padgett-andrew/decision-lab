//! Multi-bucket retirement Monte Carlo simulation engine with Mulberry32 PRNG,
//! Box-Muller antithetic variates, 1928–2025 circular block bootstrap, Dynamic Adjusted
//! FI Waterfall, Guyton-Klinger guardrails, pluggable tax solver, pre-retirement 3-bucket
//! projector, and native SPIA / Social Security / Roth conversion execution.

use crate::tax::brackets::adjusted_ltcg_rate;
use crate::tax::rmd_irmaa::{rmd_start_age, IrmaaLookbackBuffer};
use crate::tax::state_taxes::{compute_state_tax_detailed, StateTaxEvalInput};
use crate::types::{
    AccountBalances, AdoptedSpiaStrategy, AdoptedStrategies, FilingStatus, FundingOrder,
    ReturnModelMode, Sex, TaxConfig, TaxRegimeMode, WithdrawalStrategyMode, ZERO_BAL_EPS,
};

use super::guardrails::{
    create_guardrails_tracker, evaluate_guyton_klinger_year, js_round, sorted_percentile,
    summarize_guardrails_tracker, GuardrailYearInput, GuardrailsPathTracker,
    DEFAULT_GUYTON_KLINGER_CONFIG,
};
use super::historical::{
    create_circular_block_bootstrap_state, infer_historical_weights_from_return, round_fixed,
    CircularBlockBootstrapState, HistoricalDataSpan, DEFAULT_BLOCK_SIZE_YEARS, HISTORICAL_END_YEAR,
    HISTORICAL_START_YEAR, HISTORICAL_YEARS,
};
use super::strategies::{
    ltcg_rate_for_marginal, ActiveSpiaContract, DefaultSpiaPricer, FlatTaxSolver,
    ProgressiveTaxSolver, ResolvedSocialSecurity,
};

pub use super::strategies::{
    apply_after_tax_withdrawal, apply_after_tax_withdrawal_detailed, ss_claim_factor,
    ss_spousal_reduction_factor, DEFAULT_SPIA_INFLATION_RATE, DEFAULT_SPIA_REAL_RATE,
};
pub use super::types::{
    AnnualTaxSolver, AnnualTaxYearOutcome, AnnualTaxYearRequest, FiWaterfall, MonteCarloInput,
    MonteCarloResult, MonteCarloScenarioSnapshot, MonteCarloSensitivity, MonteCarloSpiaSummary,
    MonteCarloTaxSummary, MonteCarloYearPoint, PlanningLifeEvent, ProjectedBucketsSummary,
    SpiaPayoutPricer, SpiaQuote, SpiaQuoteRequest,
};

/// Default Mulberry32 PRNG seed matching `personal-finance/src/services/investments/wealth-planning.ts`.
pub const DEFAULT_MONTE_CARLO_SEED: u32 = 20_261_118;
/// Default calendar year used when `MonteCarloInput::current_year` is omitted (zero wall-clock I/O).
pub const DEFAULT_CURRENT_YEAR: i32 = 2026;
/// Default number of Monte Carlo simulation paths.
pub const DEFAULT_SIMULATIONS: usize = 500;

/// Deterministic Mulberry32 PRNG matching JavaScript `createMonteCarloRng(seed)` bit-for-bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mulberry32 {
    state: u32,
}

impl Mulberry32 {
    /// Create a new Mulberry32 generator from a 32-bit unsigned seed (`seed >>> 0`).
    #[must_use]
    pub const fn new(seed: u32) -> Self {
        Self { state: seed }
    }

    /// Generate the next uniform `f64` in `[0.0, 1.0)` matching JS bit-for-bit.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x6d2b_79f5);
        let mut t = (self.state ^ (self.state >> 15)).wrapping_mul(1 | self.state);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }
}

/// Box-Muller standard normal draw matching `monte-carlo-step.ts:sampleStandardNormal`.
#[inline]
pub fn sample_standard_normal(rng: &mut Mulberry32) -> f64 {
    let u1 = rng.next_f64().max(1e-12);
    let u2 = rng.next_f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Resolves initial Traditional, Taxable, and Roth bucket balances.
///
/// When `preserve_buckets` is `false` (bare legacy `Flat` mode with no adopted SPIA/Roth),
/// mirrors `monte-carlo-step.ts:resolveInitialTaxBuckets` exactly (collapsing buckets to
/// Taxable if `tax_rate <= 0.0`). When `preserve_buckets` is `true` (e.g., `Progressive`
/// tax mode, pre-retirement bucket projection, or active SPIA/Roth strategy), all 3 buckets
/// are strictly preserved even when `effective_retirement_tax_rate_pct == 0`.
#[must_use]
pub fn resolve_initial_tax_buckets(
    input: &MonteCarloInput,
    tax_rate: f64,
    preserve_buckets: bool,
) -> AccountBalances {
    let total = input.current_invested_assets.max(0.0);
    if total <= 0.0 {
        return AccountBalances {
            traditional: 0.0,
            taxable: 0.0,
            roth: 0.0,
        };
    }

    let raw_pre_tax = input.retirement_pre_tax_assets.unwrap_or(0.0).max(0.0);
    let has_buckets = input.taxable_invested_assets.is_some()
        || input.retirement_roth_assets.is_some()
        || raw_pre_tax > 0.0;
    if !has_buckets || (!preserve_buckets && tax_rate <= 0.0) {
        return AccountBalances {
            traditional: 0.0,
            taxable: total,
            roth: 0.0,
        };
    }

    let pre_tax = total.min(raw_pre_tax);
    let remaining = (total - pre_tax).max(0.0);

    if input.taxable_invested_assets.is_some() || input.retirement_roth_assets.is_some() {
        let raw_taxable = input.taxable_invested_assets.unwrap_or(0.0).max(0.0);
        let raw_roth = input.retirement_roth_assets.unwrap_or(0.0).max(0.0);
        let non_pre_tax_sum = raw_taxable + raw_roth;
        if non_pre_tax_sum > 0.0 {
            let taxable = remaining * (raw_taxable / non_pre_tax_sum);
            return AccountBalances {
                traditional: pre_tax,
                taxable,
                roth: remaining - taxable,
            };
        }
    }

    AccountBalances {
        traditional: pre_tax,
        taxable: remaining,
        roth: 0.0,
    }
}

fn active_life_events(input: &MonteCarloInput) -> Vec<&PlanningLifeEvent> {
    input
        .life_events
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .filter(|e| e.enabled && e.annual_amount.is_finite() && e.annual_amount != 0.0)
        .collect()
}

fn event_delta_at_age(events: &[&PlanningLifeEvent], age: i32) -> f64 {
    let mut sum = 0.0;
    for e in events {
        let lo = e.start_age.min(e.end_age);
        let hi = e.start_age.max(e.end_age);
        if age >= lo && age <= hi {
            sum += e.annual_amount;
        }
    }
    sum
}

struct WaterfallCalc {
    waterfall: FiWaterfall,
    raw_adjusted_fi: f64,
}

#[allow(clippy::too_many_arguments)]
fn compute_dynamic_fi_waterfall(
    annual_spend: f64,
    swr: f64,
    discount_rate: f64,
    ret_age: i32,
    end_age: i32,
    ss_plan: &ResolvedSocialSecurity,
    annual_pension: f64,
    events: &[&PlanningLifeEvent],
) -> WaterfallCalc {
    let raw_gross_fi = annual_spend / swr;
    let full_annual_guaranteed = annual_spend.min(ss_plan.full_annual_benefit() + annual_pension);
    let guaranteed_income_offset = full_annual_guaranteed / swr;

    let mut pre_ss_bridge_reserve = 0.0;
    let mut life_events_pv_impact = 0.0;
    let ret_years = (end_age - ret_age).max(0);

    for t in 1..=ret_years {
        let age = ret_age + t;
        let active_ss = ss_plan.annual_benefit_at_age(age) + annual_pension;
        let active_guar = annual_spend.min(active_ss);
        let ss_gap = (full_annual_guaranteed - active_guar).max(0.0);
        let df = (1.0 + discount_rate).powf(f64::from(t) - 0.5);
        pre_ss_bridge_reserve += ss_gap / df;

        let ev_delta = event_delta_at_age(events, age);
        life_events_pv_impact += -ev_delta / df;
    }

    pre_ss_bridge_reserve = guaranteed_income_offset.min(pre_ss_bridge_reserve);
    let raw_adjusted_fi =
        (raw_gross_fi - guaranteed_income_offset + pre_ss_bridge_reserve + life_events_pv_impact)
            .max(0.0);

    WaterfallCalc {
        raw_adjusted_fi,
        waterfall: FiWaterfall {
            gross_fi_number: js_round(raw_gross_fi),
            guaranteed_income_offset: js_round(guaranteed_income_offset),
            pre_ss_bridge_reserve: js_round(pre_ss_bridge_reserve),
            life_events_pv_impact: js_round(life_events_pv_impact),
            adjusted_fi_number: js_round(raw_adjusted_fi),
            annual_guaranteed_income: js_round(full_annual_guaranteed),
            net_annual_withdrawal_post_ss: js_round(
                (annual_spend - full_annual_guaranteed).max(0.0),
            ),
        },
    }
}

/// Pre-retirement contribution routing: either proportional to initial bucket shares (legacy)
/// or explicit annual dollar contributions per bucket (falling back to taxable for remainder).
#[derive(Debug, Clone, Copy)]
enum ContributionMode {
    Proportional {
        share_taxable: f64,
        share_pre_tax: f64,
        share_roth: f64,
    },
    Explicit {
        pre_tax: f64,
        roth: f64,
        taxable: f64,
    },
}

impl ContributionMode {
    fn resolve(input: &MonteCarloInput, init: AccountBalances, annual_contrib: f64) -> Self {
        let has_explicit = input.annual_pre_tax_contribution.is_some()
            || input.annual_roth_contribution.is_some()
            || input.annual_taxable_contribution.is_some();
        if has_explicit {
            let pre_tax = input.annual_pre_tax_contribution.unwrap_or(0.0).max(0.0);
            let roth = input.annual_roth_contribution.unwrap_or(0.0).max(0.0);
            let taxable = match input.annual_taxable_contribution {
                Some(v) => v.max(0.0),
                None => (annual_contrib - pre_tax - roth).max(0.0),
            };
            Self::Explicit {
                pre_tax,
                roth,
                taxable,
            }
        } else {
            let total = init.total();
            Self::Proportional {
                share_taxable: if total > 0.0 {
                    init.taxable / total
                } else {
                    1.0
                },
                share_pre_tax: if total > 0.0 {
                    init.traditional / total
                } else {
                    0.0
                },
                share_roth: if total > 0.0 { init.roth / total } else { 0.0 },
            }
        }
    }
}

struct TaxPathTracker {
    fed_tax: Vec<f64>,
    state_tax: Vec<f64>,
    irmaa: Vec<f64>,
    gross_income: Vec<f64>,
    peak_marginal: Vec<f64>,
    rmd_total: Vec<f64>,
    roth_converted: Vec<f64>,
    hit_irmaa: Vec<bool>,
}

impl TaxPathTracker {
    fn new(sims: usize) -> Self {
        Self {
            fed_tax: vec![0.0; sims],
            state_tax: vec![0.0; sims],
            irmaa: vec![0.0; sims],
            gross_income: vec![0.0; sims],
            peak_marginal: vec![0.0; sims],
            rmd_total: vec![0.0; sims],
            roth_converted: vec![0.0; sims],
            hit_irmaa: vec![false; sims],
        }
    }

    fn record(&mut self, s: usize, out: &AnnualTaxYearOutcome) {
        self.fed_tax[s] += out.federal_tax;
        self.state_tax[s] += out.state_tax;
        self.irmaa[s] += out.irmaa;
        self.gross_income[s] += out.gross_income;
        if out.marginal_rate > self.peak_marginal[s] {
            self.peak_marginal[s] = out.marginal_rate;
        }
        self.rmd_total[s] += out.rmd_taken;
        self.roth_converted[s] += out.roth_converted;
        if out.hit_irmaa {
            self.hit_irmaa[s] = true;
        }
    }

    fn summarize(&self) -> MonteCarloTaxSummary {
        let sims = self.fed_tax.len();
        let mut fed = self.fed_tax.clone();
        let mut state = self.state_tax.clone();
        let mut irmaa = self.irmaa.clone();
        let mut total: Vec<f64> = (0..sims)
            .map(|s| self.fed_tax[s] + self.state_tax[s] + self.irmaa[s])
            .collect();
        let mut eff_rates: Vec<f64> = (0..sims)
            .map(|s| {
                let g = self.gross_income[s];
                if g > 0.0 {
                    (total[s] / g) * 100.0
                } else {
                    0.0
                }
            })
            .collect();
        let mut peak_m = self.peak_marginal.clone();
        let mut rmd = self.rmd_total.clone();
        let mut roth_c = self.roth_converted.clone();

        fed.sort_by(f64::total_cmp);
        state.sort_by(f64::total_cmp);
        irmaa.sort_by(f64::total_cmp);
        total.sort_by(f64::total_cmp);
        eff_rates.sort_by(f64::total_cmp);
        peak_m.sort_by(f64::total_cmp);
        rmd.sort_by(f64::total_cmp);
        roth_c.sort_by(f64::total_cmp);

        let irmaa_paths = self.hit_irmaa.iter().filter(|&&h| h).count();
        let denom = sims.max(1) as f64;

        MonteCarloTaxSummary {
            median_lifetime_federal_tax: js_round(sorted_percentile(&fed, 0.5)),
            median_lifetime_state_tax: js_round(sorted_percentile(&state, 0.5)),
            median_lifetime_irmaa: js_round(sorted_percentile(&irmaa, 0.5)),
            median_total_lifetime_tax: js_round(sorted_percentile(&total, 0.5)),
            median_effective_tax_rate_pct: round_fixed(sorted_percentile(&eff_rates, 0.5), 1),
            median_peak_marginal_rate_pct: round_fixed(sorted_percentile(&peak_m, 0.5) * 100.0, 1),
            median_lifetime_rmd_total: js_round(sorted_percentile(&rmd, 0.5)),
            median_lifetime_roth_converted: js_round(sorted_percentile(&roth_c, 0.5)),
            pct_paths_hit_irmaa: round_fixed((irmaa_paths as f64 / denom) * 100.0, 1),
        }
    }
}

fn summarize_projected_buckets(
    taxable: &[f64],
    pre_tax: &[f64],
    roth: &[f64],
) -> ProjectedBucketsSummary {
    let mut t_sorted = taxable.to_vec();
    let mut pt_sorted = pre_tax.to_vec();
    let mut rt_sorted = roth.to_vec();
    t_sorted.sort_by(f64::total_cmp);
    pt_sorted.sort_by(f64::total_cmp);
    rt_sorted.sort_by(f64::total_cmp);

    let at = |p: f64| AccountBalances {
        traditional: js_round(sorted_percentile(&pt_sorted, p)),
        taxable: js_round(sorted_percentile(&t_sorted, p)),
        roth: js_round(sorted_percentile(&rt_sorted, p)),
    };

    ProjectedBucketsSummary {
        p25: at(0.25),
        p50: at(0.50),
        p75: at(0.75),
    }
}

fn summarize_spia_contracts(
    exec_age: u16,
    contracts: &[ActiveSpiaContract],
) -> MonteCarloSpiaSummary {
    let mut premiums: Vec<f64> = contracts.iter().map(|c| c.premium_paid).collect();
    let mut incomes: Vec<f64> = contracts
        .iter()
        .map(|c| c.trad_initial_income + c.taxable_initial_income + c.roth_initial_income)
        .collect();
    let mut trads: Vec<f64> = contracts.iter().map(|c| c.funded_traditional).collect();
    let mut taxables: Vec<f64> = contracts.iter().map(|c| c.funded_taxable).collect();
    let mut roths: Vec<f64> = contracts.iter().map(|c| c.funded_roth).collect();
    let mut taxes: Vec<f64> = contracts
        .iter()
        .map(|c| c.upfront_fed_tax + c.upfront_state_tax)
        .collect();

    for v in [
        &mut premiums,
        &mut incomes,
        &mut trads,
        &mut taxables,
        &mut roths,
        &mut taxes,
    ] {
        v.sort_by(f64::total_cmp);
    }

    MonteCarloSpiaSummary {
        executed_purchase_age: exec_age,
        premium_paid: js_round(sorted_percentile(&premiums, 0.5)),
        initial_annual_real_income: js_round(sorted_percentile(&incomes, 0.5)),
        funded_traditional: js_round(sorted_percentile(&trads, 0.5)),
        funded_taxable: js_round(sorted_percentile(&taxables, 0.5)),
        funded_roth: js_round(sorted_percentile(&roths, 0.5)),
        upfront_tax_paid: js_round(sorted_percentile(&taxes, 0.5)),
    }
}

fn resolve_tax_config(
    input: &MonteCarloInput,
    has_partner: bool,
    current_year: i32,
    start_age: i32,
    partner_age_start: i32,
) -> (TaxRegimeMode, f64, TaxConfig) {
    let tax_mode = input
        .tax_config
        .as_ref()
        .map_or(TaxRegimeMode::Flat, |c| c.regime_mode);
    let effective_tax_rate = match input.effective_retirement_tax_rate_pct {
        Some(pct) => pct.clamp(0.0, 60.0) / 100.0,
        None => match &input.tax_config {
            Some(cfg) => cfg.flat_effective_rate.clamp(0.0, 0.60),
            None => 0.15,
        },
    };
    let mut resolved_cfg = input.tax_config.clone().unwrap_or_else(|| TaxConfig {
        filing_status: if has_partner {
            FilingStatus::Mfj
        } else {
            FilingStatus::Single
        },
        regime_mode: TaxRegimeMode::Flat,
        flat_effective_rate: effective_tax_rate,
        state_tax_rate: 0.0,
        state_taxes_social_security: false,
        state_code: None,
        local_tax_rate: 0.0,
        include_niit: true,
        include_irmaa: true,
        include_rmd: true,
        embedded_gain_share: 0.40,
        future_tax_rate_shift: 0.0,
        tax_hike_multiplier: 1.0,
        primary_birth_year: (current_year - start_age).clamp(1920, 2010) as u16,
        partner_birth_year: if has_partner {
            Some((current_year - partner_age_start).clamp(1920, 2010) as u16)
        } else {
            None
        },
    });
    if input.effective_retirement_tax_rate_pct.is_some() {
        resolved_cfg.flat_effective_rate = effective_tax_rate;
    }
    (tax_mode, effective_tax_rate, resolved_cfg)
}

/// Adjusts retirement-anchored adopted SPIA and Roth conversion ages when shifting
/// `target_retirement_age` from `base_ret_age` to `new_ret_age`.
///
/// - An enabled SPIA whose `purchase_age` was anchored to `base_ret_age` or falls before
///   `new_ret_age` is clamped to `>= new_ret_age` so retiring later never triggers an annuity
///   purchase during working years (while deferrals like age 65 stay intact when retiring early).
/// - An enabled Roth conversion ladder whose `start_age` matched `base_ret_age` shifts with
///   retirement (opening early-retirement gap years when retiring earlier, and avoiding working-year
///   conversions when retiring later); any `start_age < new_ret_age` is clamped to `new_ret_age`,
///   and the ladder is disabled if `new_start > end_age`.
pub(crate) fn shift_adopted_strategies_for_retire_age(
    adopted: &mut AdoptedStrategies,
    base_ret_age: u16,
    new_ret_age: u16,
) {
    if let Some(sp) = adopted.spia.as_mut() {
        if sp.enabled && (sp.purchase_age == base_ret_age || sp.purchase_age < new_ret_age) {
            sp.purchase_age = sp.purchase_age.max(new_ret_age);
        }
    }
    if let Some(rc) = adopted.roth_conversion.as_mut() {
        if rc.enabled {
            let new_start = if rc.start_age == base_ret_age {
                new_ret_age
            } else {
                rc.start_age.max(new_ret_age)
            };
            if new_start > rc.end_age {
                rc.enabled = false;
            } else {
                rc.start_age = new_start;
            }
        }
    }
}

/// Computes the effective upfront state + local capital-gains tax rate on Taxable-funded SPIA
/// purchases. Uses 2026 state LTCG schedules via [`compute_state_tax_detailed`] when
/// `tax_cfg.state_code` is set, falling back to `state_tax_rate + local_tax_rate` when `None`.
fn resolve_spia_upfront_state_ltcg_rate(
    tax_cfg: &TaxConfig,
    bal: &AccountBalances,
    sp: &AdoptedSpiaStrategy,
    gain_share: f64,
    primary_age: u16,
    partner_age: Option<u16>,
) -> f64 {
    let local_rate = if tax_cfg.local_tax_rate.is_finite() {
        tax_cfg.local_tax_rate.clamp(0.0, 0.20)
    } else {
        0.0
    };
    let Some(code) = tax_cfg.state_code else {
        let flat_state = if tax_cfg.state_tax_rate.is_finite() {
            tax_cfg.state_tax_rate.clamp(0.0, 0.20)
        } else {
            0.0
        };
        return (flat_state + local_rate).clamp(0.0, 0.20);
    };
    if bal.taxable <= ZERO_BAL_EPS {
        return 0.0;
    }
    let target_gross = bal.total().max(0.0) * sp.annuity_share.clamp(0.0, 1.0);
    let funded_taxable = match sp.funding_order {
        FundingOrder::TaxableFirst => target_gross.min(bal.taxable),
        FundingOrder::Optimal | FundingOrder::TradFirst => {
            (target_gross - bal.traditional).max(0.0).min(bal.taxable)
        }
    };
    let realized_gain = funded_taxable * gain_share.clamp(0.0, 1.0);
    if realized_gain <= ZERO_BAL_EPS {
        return 0.0;
    }
    let res = compute_state_tax_detailed(&StateTaxEvalInput {
        state_code: code,
        filing_status: tax_cfg.filing_status,
        ordinary_income: 0.0,
        retirement_ordinary_income: 0.0,
        ltcg_income: realized_gain,
        ss_gross: 0.0,
        federal_taxable_ss: 0.0,
        federal_agi: realized_gain,
        primary_age,
        partner_age,
        local_tax_rate: local_rate,
        next_dollar_is_retirement: Some(false),
    });
    (res.total_state_and_local_tax / realized_gain).clamp(0.0, 0.20)
}

fn sample_year_returns(
    sims: usize,
    log_mu: f64,
    sigma: f64,
    rng: &mut Mulberry32,
    bootstrap: Option<&mut CircularBlockBootstrapState>,
    out_returns: &mut [f64],
    out_cpis: &mut [f64],
) {
    if let Some(bs) = bootstrap {
        let mut draw = || rng.next_f64();
        bs.sample_year(&mut draw, out_returns, out_cpis);
        return;
    }
    let default_infl = DEFAULT_GUYTON_KLINGER_CONFIG.default_inflation_rate;
    let mut s = 0;
    while s < sims {
        let z = sample_standard_normal(rng);
        out_returns[s] = (log_mu + sigma * z).exp() - 1.0;
        out_cpis[s] = default_infl;
        if s + 1 < sims {
            out_returns[s + 1] = (log_mu - sigma * z).exp() - 1.0;
            out_cpis[s + 1] = default_infl;
        }
        s += 2;
    }
}

/// Projects pre-retirement 3-bucket balances (`traditional`, `taxable`, `roth`) forward from
/// `current_age` to `target_age` (defaulting to `input.target_retirement_age`), returning
/// `{ p25, p50, p75 }` `AccountBalances`.
///
/// Uses explicit bucket contributions (`annual_pre_tax_contribution`, `annual_roth_contribution`,
/// `annual_taxable_contribution`) when provided, falling back cleanly to initial bucket shares.
/// Always preserves all 3 buckets even if `effective_retirement_tax_rate_pct == 0`.
#[must_use]
pub fn project_pre_retirement_buckets(
    input: &MonteCarloInput,
    target_age: Option<u16>,
) -> ProjectedBucketsSummary {
    let tax_mode = input
        .tax_config
        .as_ref()
        .map_or(TaxRegimeMode::Flat, |c| c.regime_mode);
    match tax_mode {
        TaxRegimeMode::Progressive => {
            project_pre_retirement_buckets_with_solver(input, target_age, &ProgressiveTaxSolver)
        }
        TaxRegimeMode::Flat => {
            project_pre_retirement_buckets_with_solver(input, target_age, &FlatTaxSolver)
        }
    }
}

/// Same as [`project_pre_retirement_buckets`] with a pluggable [`AnnualTaxSolver`] for any
/// pre-retirement outflows or pre-retirement Roth conversions.
#[must_use]
pub fn project_pre_retirement_buckets_with_solver(
    input: &MonteCarloInput,
    target_age: Option<u16>,
    solver: &dyn AnnualTaxSolver,
) -> ProjectedBucketsSummary {
    let sims = input
        .simulations
        .unwrap_or(DEFAULT_SIMULATIONS)
        .clamp(50, 2000);
    let start_age = js_round(input.current_age).clamp(18.0, 95.0) as i32;
    let ret_age = js_round(input.target_retirement_age).clamp(f64::from(start_age), 95.0) as i32;
    let end_age = js_round(input.life_expectancy_age).clamp(f64::from(ret_age + 1), 105.0) as i32;
    let tgt_age = target_age
        .map(i32::from)
        .unwrap_or(ret_age)
        .clamp(start_age, end_age);
    let horizon = (tgt_age - start_age).max(0) as usize;

    let has_partner = input.partner_age.is_some_and(f64::is_finite);
    let partner_age_start = match input.partner_age {
        Some(pa) if pa.is_finite() => js_round(pa).clamp(18.0, 95.0) as i32,
        _ => start_age,
    };
    let partner_age_diff = partner_age_start - start_age;
    let current_year = input.current_year.unwrap_or(DEFAULT_CURRENT_YEAR);
    let (tax_mode, tax_rate, tax_cfg) = resolve_tax_config(
        input,
        has_partner,
        current_year,
        start_age,
        partner_age_start,
    );

    let init = resolve_initial_tax_buckets(input, tax_rate, true);
    if horizon == 0 {
        let rounded = AccountBalances {
            traditional: js_round(init.traditional),
            taxable: js_round(init.taxable),
            roth: js_round(init.roth),
        };
        return ProjectedBucketsSummary {
            p25: rounded,
            p50: rounded,
            p75: rounded,
        };
    }

    let r_mean = input.expected_real_return_pct / 100.0;
    let sigma = (input.return_volatility_pct / 100.0).max(0.001);
    let log_mu = (1.0 + r_mean).max(0.1).ln() - 0.5 * sigma * sigma;
    let annual_contrib = input.monthly_savings_contribution.max(0.0) * 12.0;
    let events = active_life_events(input);
    let contrib_mode = ContributionMode::resolve(input, init, annual_contrib);

    let return_model = input.return_model.unwrap_or(ReturnModelMode::Parametric);
    let block_size = input
        .block_size_years
        .unwrap_or(DEFAULT_BLOCK_SIZE_YEARS)
        .clamp(1, 10);
    let mut bootstrap = if return_model == ReturnModelMode::BlockBootstrap {
        let weights = input.portfolio_weights.unwrap_or_else(|| {
            infer_historical_weights_from_return(input.expected_real_return_pct)
        });
        Some(create_circular_block_bootstrap_state(
            sims, &weights, block_size,
        ))
    } else {
        None
    };

    let mut rng = Mulberry32::new(input.seed.unwrap_or(DEFAULT_MONTE_CARLO_SEED));
    let mut taxable = vec![init.taxable; sims];
    let mut pre_tax = vec![init.traditional; sims];
    let mut roth = vec![init.roth; sims];
    let mut return_buf = vec![0.0; sims];
    let mut cpi_buf = vec![0.0; sims];
    let mut irmaa_buffers = vec![IrmaaLookbackBuffer::new(0.0); sims];
    let max_start_age = if has_partner {
        start_age.max(partner_age_start)
    } else {
        start_age
    };
    let rmd_trigger_age = i32::from(rmd_start_age(tax_cfg.primary_birth_year));

    let adopted_roth = input
        .adopted_strategies
        .as_ref()
        .and_then(|s| s.roth_conversion.as_ref())
        .filter(|r| r.enabled);

    for y in 1..=horizon {
        let age = start_age + y as i32;
        let ev_delta = event_delta_at_age(&events, age);
        let active_rc = adopted_roth.filter(|rc| {
            let lo = i32::from(rc.start_age.min(rc.end_age));
            let hi = i32::from(rc.start_age.max(rc.end_age));
            age >= lo && age <= hi
        });
        let p_age_opt = if has_partner && (age + partner_age_diff) <= end_age {
            Some((age + partner_age_diff).max(0) as u16)
        } else {
            None
        };
        let use_recorded_irmaa = y > 2 || max_start_age < 63;
        let rmd_due =
            tax_mode == TaxRegimeMode::Progressive && tax_cfg.include_rmd && age >= rmd_trigger_age;

        sample_year_returns(
            sims,
            log_mu,
            sigma,
            &mut rng,
            bootstrap.as_mut(),
            &mut return_buf,
            &mut cpi_buf,
        );

        for s in 0..sims {
            let prev_pt = pre_tax[s];
            let growth = (1.0 + return_buf[s]).max(0.05);
            let mut t = taxable[s] * growth;
            let mut pt = prev_pt * growth;
            let mut rt = roth[s] * growth;
            let mut outflow_need = 0.0;

            match contrib_mode {
                ContributionMode::Proportional {
                    share_taxable,
                    share_pre_tax,
                    share_roth,
                } => {
                    let net_add = annual_contrib + ev_delta;
                    if net_add >= 0.0 {
                        t += net_add * share_taxable;
                        pt += net_add * share_pre_tax;
                        rt += net_add * share_roth;
                    } else {
                        outflow_need = -net_add;
                    }
                }
                ContributionMode::Explicit {
                    pre_tax: c_pt,
                    roth: c_rt,
                    taxable: c_tx,
                } => {
                    pt += c_pt;
                    rt += c_rt;
                    t += c_tx;
                    if ev_delta >= 0.0 {
                        t += ev_delta;
                    } else {
                        outflow_need = -ev_delta;
                    }
                }
            }

            let needs_rmd = rmd_due && prev_pt > ZERO_BAL_EPS;
            if outflow_need > 0.0 || active_rc.is_some() || needs_rmd {
                let lookback = if use_recorded_irmaa {
                    Some(irmaa_buffers[s].lookback_magi())
                } else {
                    None
                };
                let req = AnnualTaxYearRequest {
                    primary_age: age.max(0) as u16,
                    partner_age: p_age_opt,
                    balances: AccountBalances {
                        traditional: pt,
                        taxable: t,
                        roth: rt,
                    },
                    prior_year_end_traditional: prev_pt,
                    target_after_tax_spend: outflow_need,
                    social_security_gross: 0.0,
                    ordinary_income_gross: 0.0,
                    tax_free_income: 0.0,
                    life_event_delta: 0.0,
                    is_retired: false,
                    roth_conversion: active_rc,
                    irmaa_lookback_magi: lookback,
                    tax_config: &tax_cfg,
                };
                let out = solver.solve_year(&req);
                t = out.balances.taxable;
                pt = out.balances.traditional;
                rt = out.balances.roth;
                irmaa_buffers[s].record_year(out.magi);
            } else {
                irmaa_buffers[s].record_year(0.0);
            }

            taxable[s] = t.max(0.0);
            pre_tax[s] = pt.max(0.0);
            roth[s] = rt.max(0.0);
        }
    }

    summarize_projected_buckets(&taxable, &pre_tax, &roth)
}

/// Runs the tax-aware retirement & FI Monte Carlo engine, automatically selecting
/// [`ProgressiveTaxSolver`] when `input.tax_config.regime_mode == TaxRegimeMode::Progressive`
/// and [`FlatTaxSolver`] when `Flat` (or when `tax_config` is omitted).
#[must_use]
pub fn run_monte_carlo_retirement(input: &MonteCarloInput) -> MonteCarloResult {
    let tax_mode = input
        .tax_config
        .as_ref()
        .map_or(TaxRegimeMode::Flat, |c| c.regime_mode);
    match tax_mode {
        TaxRegimeMode::Progressive => run_monte_carlo_retirement_with_hooks(
            input,
            &ProgressiveTaxSolver,
            &DefaultSpiaPricer::default(),
        ),
        TaxRegimeMode::Flat => run_monte_carlo_retirement_with_hooks(
            input,
            &FlatTaxSolver,
            &DefaultSpiaPricer::default(),
        ),
    }
}

/// Runs the Monte Carlo engine with a pluggable [`AnnualTaxSolver`] and [`DefaultSpiaPricer`].
#[must_use]
pub fn run_monte_carlo_retirement_with_solver(
    input: &MonteCarloInput,
    solver: &dyn AnnualTaxSolver,
) -> MonteCarloResult {
    run_monte_carlo_retirement_with_hooks(input, solver, &DefaultSpiaPricer::default())
}

/// Runs the Monte Carlo engine with both a pluggable [`AnnualTaxSolver`] and [`SpiaPayoutPricer`].
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn run_monte_carlo_retirement_with_hooks(
    input: &MonteCarloInput,
    solver: &dyn AnnualTaxSolver,
    spia_pricer: &dyn SpiaPayoutPricer,
) -> MonteCarloResult {
    let sims = input
        .simulations
        .unwrap_or(DEFAULT_SIMULATIONS)
        .clamp(50, 2000);
    let start_age = js_round(input.current_age).clamp(18.0, 95.0) as i32;
    let ret_age = js_round(input.target_retirement_age).clamp(f64::from(start_age), 95.0) as i32;
    let end_age = js_round(input.life_expectancy_age).clamp(f64::from(ret_age + 1), 105.0) as i32;
    let years = (end_age - start_age) as usize;
    let years_to_ret = (ret_age - start_age).max(0) as usize;

    let has_partner = input.partner_age.is_some_and(f64::is_finite);
    let partner_age_start = match input.partner_age {
        Some(pa) if pa.is_finite() => js_round(pa).clamp(18.0, 95.0) as i32,
        _ => start_age,
    };
    let partner_age_diff = partner_age_start - start_age;
    let current_year = input.current_year.unwrap_or(DEFAULT_CURRENT_YEAR);

    let r_mean = input.expected_real_return_pct / 100.0;
    let discount_rate = r_mean.max(0.005);
    let sigma = (input.return_volatility_pct / 100.0).max(0.001);
    let log_mu = (1.0 + r_mean).max(0.1).ln() - 0.5 * sigma * sigma;

    let swr = (input.safe_withdrawal_rate_pct / 100.0).max(0.01);
    let annual_contrib = input.monthly_savings_contribution.max(0.0) * 12.0;
    let annual_spend = input.annual_retirement_spend.max(0.0);
    let annual_pension = input.annual_pension_or_other_income.unwrap_or(0.0).max(0.0);

    let events = active_life_events(input);
    let adopted_ss = input
        .adopted_strategies
        .as_ref()
        .and_then(|s| s.social_security.as_ref());
    let ss_plan = ResolvedSocialSecurity::resolve(
        input.social_security_monthly_est,
        js_round(input.social_security_start_age) as i32,
        input.partner_social_security_monthly_est.unwrap_or(0.0),
        js_round(input.partner_social_security_start_age.unwrap_or(67.0)) as i32,
        partner_age_diff,
        end_age,
        adopted_ss,
    );

    let base_wf = compute_dynamic_fi_waterfall(
        annual_spend,
        swr,
        discount_rate,
        ret_age,
        end_age,
        &ss_plan,
        annual_pension,
        &events,
    );
    let gross_fi_number = base_wf.waterfall.gross_fi_number;
    let fi_number = base_wf.waterfall.adjusted_fi_number;
    let fi_progress_pct = if fi_number > 0.0 {
        ((input.current_invested_assets / fi_number) * 100.0).min(999.0)
    } else {
        100.0
    };
    let gross_fi_progress_pct = if gross_fi_number > 0.0 {
        ((input.current_invested_assets / gross_fi_number) * 100.0).min(999.0)
    } else {
        100.0
    };

    let lean_base_spend = match input.essential_annual_spend {
        Some(v) if v > 0.0 => annual_spend.min(v),
        _ => annual_spend * 0.75,
    };
    let lean_wf = compute_dynamic_fi_waterfall(
        lean_base_spend,
        swr,
        discount_rate,
        ret_age,
        end_age,
        &ss_plan,
        annual_pension,
        &events,
    );
    let fat_wf = compute_dynamic_fi_waterfall(
        annual_spend * 1.25,
        swr,
        discount_rate,
        ret_age,
        end_age,
        &ss_plan,
        annual_pension,
        &events,
    );

    let mut pre_ret_events_pv = 0.0;
    for y in 1..=years_to_ret {
        let ev_delta = event_delta_at_age(&events, start_age + y as i32);
        if ev_delta != 0.0 {
            pre_ret_events_pv += -ev_delta / (1.0 + discount_rate).powf(y as f64 - 0.5);
        }
    }
    let coast_fi_number = (base_wf.raw_adjusted_fi
        / (1.0 + r_mean).max(1.001).powi(years_to_ret as i32)
        + pre_ret_events_pv)
        .max(0.0);
    let is_coast_fi_reached = input.current_invested_assets >= coast_fi_number;

    let (tax_mode, tax_rate, tax_cfg) = resolve_tax_config(
        input,
        has_partner,
        current_year,
        start_age,
        partner_age_start,
    );
    let pre_tax_init = input.retirement_pre_tax_assets.unwrap_or(0.0).max(0.0);
    let raw_after_tax_assets = (input.current_invested_assets - pre_tax_init * tax_rate).max(0.0);
    let after_tax_fi_progress_pct = if fi_number > 0.0 {
        ((raw_after_tax_assets / fi_number) * 100.0).min(999.0)
    } else {
        100.0
    };

    let return_model = input.return_model.unwrap_or(ReturnModelMode::Parametric);
    let withdrawal_strategy = input
        .withdrawal_strategy
        .unwrap_or(WithdrawalStrategyMode::FixedReal);
    let block_size_years = input
        .block_size_years
        .unwrap_or(DEFAULT_BLOCK_SIZE_YEARS)
        .clamp(1, 10);
    let historical_data_span = if return_model == ReturnModelMode::BlockBootstrap {
        Some(HistoricalDataSpan {
            start_year: HISTORICAL_START_YEAR,
            end_year: HISTORICAL_END_YEAR,
            years: HISTORICAL_YEARS as u16,
            block_size_years,
        })
    } else {
        None
    };

    if input.skip_simulation {
        return MonteCarloResult {
            gross_fi_number,
            fi_number,
            fi_waterfall: base_wf.waterfall,
            lean_fi_number: lean_wf.waterfall.adjusted_fi_number,
            fat_fi_number: fat_wf.waterfall.adjusted_fi_number,
            fi_progress_pct: round_fixed(fi_progress_pct, 1),
            gross_fi_progress_pct: round_fixed(gross_fi_progress_pct, 1),
            after_tax_invested_assets: js_round(raw_after_tax_assets),
            after_tax_fi_progress_pct: round_fixed(after_tax_fi_progress_pct, 1),
            coast_fi_number: js_round(coast_fi_number),
            is_coast_fi_reached,
            projected_fi_age_p50: None,
            projected_fi_year_p50: None,
            projected_fi_age_p25: None,
            projected_fi_age_p75: None,
            years_to_fi_p50: None,
            success_rate_pct: 0.0,
            median_at_retirement: 0.0,
            median_at_end: 0.0,
            p10_at_end: 0.0,
            p90_at_end: 0.0,
            series: Vec::new(),
            return_model,
            historical_data_span,
            withdrawal_strategy,
            guardrails: None,
            sensitivity: None,
            tax_mode,
            tax_summary: None,
            projected_buckets_at_retirement: None,
            spia_summary: None,
        };
    }

    let adopted_spia: Option<&AdoptedSpiaStrategy> = input
        .adopted_strategies
        .as_ref()
        .and_then(|s| s.spia.as_ref())
        .filter(|sp| sp.enabled && sp.annuity_share > 0.0);
    let adopted_roth = input
        .adopted_strategies
        .as_ref()
        .and_then(|s| s.roth_conversion.as_ref())
        .filter(|rc| rc.enabled);

    let preserve_buckets =
        tax_mode == TaxRegimeMode::Progressive || adopted_spia.is_some() || adopted_roth.is_some();

    let mut rng = Mulberry32::new(input.seed.unwrap_or(DEFAULT_MONTE_CARLO_SEED));
    let initial_assets = input.current_invested_assets.max(0.0);
    let init_buckets = resolve_initial_tax_buckets(input, tax_rate, preserve_buckets);
    let contrib_mode = ContributionMode::resolve(input, init_buckets, annual_contrib);

    let mut taxable = vec![init_buckets.taxable; sims];
    let mut pre_tax = vec![init_buckets.traditional; sims];
    let mut roth = vec![init_buckets.roth; sims];
    let initial_gain_share = if tax_cfg.embedded_gain_share.is_finite() {
        tax_cfg.embedded_gain_share.clamp(0.0, 1.0)
    } else {
        0.40
    };
    let mut taxable_basis = vec![init_buckets.taxable * (1.0 - initial_gain_share); sims];
    let mut path_gain_share = vec![initial_gain_share; sims];

    let mut bootstrap = if return_model == ReturnModelMode::BlockBootstrap {
        let weights = input.portfolio_weights.unwrap_or_else(|| {
            infer_historical_weights_from_return(input.expected_real_return_pct)
        });
        Some(create_circular_block_bootstrap_state(
            sims,
            &weights,
            block_size_years,
        ))
    } else {
        None
    };
    let mut return_buf = vec![0.0; sims];
    let mut cpi_buf = vec![0.0; sims];
    let mut guardrails_tracker: Option<GuardrailsPathTracker> =
        if withdrawal_strategy == WithdrawalStrategyMode::Guardrails {
            Some(create_guardrails_tracker(sims, annual_spend))
        } else {
            None
        };
    let mut tax_tracker = TaxPathTracker::new(sims);
    let mut irmaa_buffers = vec![IrmaaLookbackBuffer::new(0.0); sims];
    let mut spia_ltcg_this_year = vec![0.0; sims];
    let max_start_age = if has_partner {
        start_age.max(partner_age_start)
    } else {
        start_age
    };
    let rmd_trigger_age = i32::from(rmd_start_age(tax_cfg.primary_birth_year));

    // Pre-compute SPIA actuarial quote if an adopted SPIA strategy is enabled and executable.
    let spia_exec_setup = adopted_spia.and_then(|sp| {
        let exec_age = sp.purchase_age.max(start_age as u16);
        if i32::from(exec_age) >= end_age {
            return None;
        }
        let partner_purchase_age = if has_partner {
            let s_age = i32::from(exec_age) + partner_age_diff;
            if s_age > 0 {
                Some(s_age as u16)
            } else {
                None
            }
        } else {
            None
        };
        let quote = spia_pricer.quote(&SpiaQuoteRequest {
            purchase_age: exec_age,
            partner_purchase_age,
            primary_sex: sp.primary_sex.unwrap_or(Sex::Unisex),
            partner_sex: sp.partner_sex.unwrap_or(Sex::Unisex),
            survivor_pct: sp.survivor_pct,
            cola_mode: sp.cola_mode,
            period_certain_years: sp.period_certain_years,
            insurer_load: sp.insurer_load,
        });
        let fed_ltcg = if tax_mode == TaxRegimeMode::Progressive {
            adjusted_ltcg_rate(ltcg_rate_for_marginal(0.22), &tax_cfg)
        } else {
            let marginal_for_ltcg = if input.effective_retirement_tax_rate_pct.is_some() {
                tax_rate
            } else {
                0.22
            };
            ltcg_rate_for_marginal(marginal_for_ltcg)
        };
        Some((exec_age, sp, quote, fed_ltcg))
    });
    let mut spia_contracts: Vec<ActiveSpiaContract> = if spia_exec_setup.is_some() {
        vec![ActiveSpiaContract::default(); sims]
    } else {
        Vec::new()
    };
    let mut spia_executed = false;

    let mut projected_buckets_at_retirement = if years_to_ret == 0 {
        Some(summarize_projected_buckets(&taxable, &pre_tax, &roth))
    } else {
        None
    };

    let mut cur_row = vec![initial_assets; sims];
    let mut ret_row_for_skip = if input.skip_series {
        Some(if years_to_ret == 0 {
            cur_row.clone()
        } else {
            vec![0.0; sims]
        })
    } else {
        None
    };
    let mut yearly_balances: Option<Vec<Vec<f64>>> = if input.skip_series {
        None
    } else {
        let mut grid = Vec::with_capacity(years + 1);
        grid.push(vec![initial_assets; sims]);
        for _ in 0..years {
            grid.push(vec![0.0; sims]);
        }
        Some(grid)
    };

    for y in 1..=years {
        let prev_age = start_age + y as i32 - 1;
        let age = prev_age + 1;
        let is_retired = age > ret_age;
        let years_remaining = end_age - age;
        let ev_delta = event_delta_at_age(&events, age);
        let ss_this_year = ss_plan.annual_benefit_at_age(age);
        let p_age_opt = if has_partner && (age + partner_age_diff) <= end_age {
            Some((age + partner_age_diff).max(0) as u16)
        } else {
            None
        };
        let active_rc = adopted_roth.filter(|rc| {
            let lo = i32::from(rc.start_age.min(rc.end_age));
            let hi = i32::from(rc.start_age.max(rc.end_age));
            age >= lo && age <= hi
        });
        let use_recorded_irmaa = y > 2 || max_start_age < 63;
        let rmd_due =
            tax_mode == TaxRegimeMode::Progressive && tax_cfg.include_rmd && age >= rmd_trigger_age;
        let mut spia_purchased_this_year = false;

        // Execute adopted SPIA purchase right at `purchase_age` (before year `y` market growth).
        if let Some((exec_age, sp, quote, fed_ltcg)) = spia_exec_setup {
            if prev_age == i32::from(exec_age) {
                spia_executed = true;
                spia_purchased_this_year = true;
                let partner_exec_age =
                    if has_partner && (i32::from(exec_age) + partner_age_diff) <= end_age {
                        Some((i32::from(exec_age) + partner_age_diff).max(0) as u16)
                    } else {
                        None
                    };
                for s in 0..sims {
                    let gain_share = path_gain_share[s];
                    let t_before = taxable[s];
                    let mut bal = AccountBalances {
                        traditional: pre_tax[s],
                        taxable: t_before,
                        roth: roth[s],
                    };
                    let eff_state_ltcg = resolve_spia_upfront_state_ltcg_rate(
                        &tax_cfg,
                        &bal,
                        sp,
                        gain_share,
                        exec_age,
                        partner_exec_age,
                    );
                    let contract = ActiveSpiaContract::execute_purchase(
                        &mut bal,
                        sp,
                        quote,
                        gain_share,
                        fed_ltcg,
                        eff_state_ltcg,
                    );
                    if t_before > ZERO_BAL_EPS && bal.taxable < t_before {
                        taxable_basis[s] *= (bal.taxable / t_before).clamp(0.0, 1.0);
                    }
                    taxable[s] = bal.taxable;
                    pre_tax[s] = bal.traditional;
                    roth[s] = bal.roth;
                    let realized_gain = contract.funded_taxable * gain_share;
                    tax_tracker.fed_tax[s] += contract.upfront_fed_tax;
                    tax_tracker.state_tax[s] += contract.upfront_state_tax;
                    tax_tracker.gross_income[s] += realized_gain;
                    spia_ltcg_this_year[s] = realized_gain;
                    spia_contracts[s] = contract;
                }
            }
        }

        sample_year_returns(
            sims,
            log_mu,
            sigma,
            &mut rng,
            bootstrap.as_mut(),
            &mut return_buf,
            &mut cpi_buf,
        );

        let spia_survivor_mult = if let Some((_, sp, _, _)) = spia_exec_setup {
            if has_partner && (age + partner_age_diff) > end_age {
                sp.survivor_pct.clamp(0.0, 1.0)
            } else {
                1.0
            }
        } else {
            1.0
        };

        let target_row: &mut [f64] = match yearly_balances.as_mut() {
            Some(grid) => &mut grid[y],
            None => &mut cur_row,
        };
        let mut path_tax_cfg = tax_cfg.clone();

        for s in 0..sims {
            let real_return = return_buf[s];
            let annual_inflation = cpi_buf[s];
            let mut t = taxable[s];
            let mut pt = pre_tax[s];
            let mut rt = roth[s];
            let prev_pt = pt;
            let prev_total = t + pt + rt;
            let extra_magi = if spia_purchased_this_year {
                spia_ltcg_this_year[s]
            } else {
                0.0
            };

            let (spia_ord, spia_free, has_active_spia) = if let Some((_, sp, quote, _)) =
                spia_exec_setup
            {
                let c = &mut spia_contracts[s];
                if c.purchased {
                    let (ord, free) =
                        c.step_income(sp.cola_mode, annual_inflation, quote, spia_survivor_mult);
                    (ord, free, true)
                } else {
                    (0.0, 0.0, false)
                }
            } else {
                (0.0, 0.0, false)
            };

            let total_guaranteed_income =
                ss_this_year + annual_pension + spia_ord + spia_free + ev_delta;

            let target_spend_for_check = match guardrails_tracker.as_ref() {
                Some(gr) => gr.current_real_spend[s],
                None => annual_spend,
            };

            // Depleted retirement path short-circuit (exact TS parity; if an active SPIA
            // covers 100% of spending despite 0 liquid balance, allow surplus to continue).
            if prev_total <= 0.0
                && is_retired
                && (!has_active_spia || total_guaranteed_income < target_spend_for_check)
            {
                taxable[s] = 0.0;
                pre_tax[s] = 0.0;
                roth[s] = 0.0;
                target_row[s] = 0.0;
                irmaa_buffers[s].record_year(annual_pension + spia_ord + extra_magi);
                if let Some(gr) = guardrails_tracker.as_mut() {
                    let floor_income = total_guaranteed_income.max(0.0);
                    gr.ret_years_observed[s] = gr.ret_years_observed[s].saturating_add(1);
                    gr.total_spend_accum[s] += floor_income;
                    if floor_income < gr.min_annual_spend[s] {
                        gr.min_annual_spend[s] = floor_income;
                    }
                    gr.prev_real_return[s] = real_return;
                }
                continue;
            }

            let growth = (1.0 + real_return).max(0.05);
            t *= growth;
            pt *= growth;
            rt *= growth;

            let lookback = if use_recorded_irmaa {
                Some(irmaa_buffers[s].lookback_magi())
            } else {
                None
            };

            if is_retired {
                let desired_spend = if let Some(gr) = guardrails_tracker.as_mut() {
                    let post_growth_balance = t + pt + rt;
                    let eval_res = evaluate_guyton_klinger_year(&GuardrailYearInput {
                        current_real_spend: gr.current_real_spend[s],
                        base_annual_spend: Some(gr.base_annual_spend),
                        guaranteed_income: total_guaranteed_income,
                        portfolio_balance: post_growth_balance,
                        initial_withdrawal_rate: swr,
                        previous_year_real_return: gr.prev_real_return[s],
                        inflation_rate: annual_inflation,
                        years_remaining,
                        config: None,
                    });
                    gr.current_real_spend[s] = eval_res.adjusted_real_spend;
                    gr.ret_years_observed[s] = gr.ret_years_observed[s].saturating_add(1);
                    gr.total_spend_accum[s] += eval_res.adjusted_real_spend;
                    if eval_res.adjusted_real_spend < gr.min_annual_spend[s] {
                        gr.min_annual_spend[s] = eval_res.adjusted_real_spend;
                    }
                    if eval_res.capital_preservation_cut {
                        gr.cut_years[s] = gr.cut_years[s].saturating_add(1);
                    }
                    if eval_res.inflation_frozen {
                        gr.freeze_years[s] = gr.freeze_years[s].saturating_add(1);
                    }
                    if eval_res.prosperity_raise {
                        gr.raise_years[s] = gr.raise_years[s].saturating_add(1);
                    }
                    eval_res.adjusted_real_spend
                } else {
                    annual_spend
                };

                path_tax_cfg.embedded_gain_share = path_gain_share[s];
                let req = AnnualTaxYearRequest {
                    primary_age: age.max(0) as u16,
                    partner_age: p_age_opt,
                    balances: AccountBalances {
                        traditional: pt,
                        taxable: t,
                        roth: rt,
                    },
                    prior_year_end_traditional: prev_pt,
                    target_after_tax_spend: desired_spend,
                    social_security_gross: ss_this_year,
                    ordinary_income_gross: annual_pension + spia_ord,
                    tax_free_income: spia_free,
                    life_event_delta: ev_delta,
                    is_retired: true,
                    roth_conversion: active_rc,
                    irmaa_lookback_magi: lookback,
                    tax_config: &path_tax_cfg,
                };
                let out = solver.solve_year(&req);
                t = out.balances.taxable;
                pt = out.balances.traditional;
                rt = out.balances.roth;
                tax_tracker.record(s, &out);
                irmaa_buffers[s].record_year(out.magi + extra_magi);
            } else {
                // Accumulation year (`age <= ret_age`): track taxable cost basis dynamically
                // so retirement starts with realistic embedded unrealized capital gains.
                let mut outflow_need = 0.0;
                let mut taxable_added = 0.0;
                match contrib_mode {
                    ContributionMode::Proportional {
                        share_taxable,
                        share_pre_tax,
                        share_roth,
                    } => {
                        let net_add = annual_contrib + ev_delta;
                        if net_add >= 0.0 {
                            let add_tx = net_add * share_taxable;
                            t += add_tx;
                            taxable_added += add_tx;
                            pt += net_add * share_pre_tax;
                            rt += net_add * share_roth;
                        } else {
                            outflow_need = -net_add;
                        }
                    }
                    ContributionMode::Explicit {
                        pre_tax: c_pt,
                        roth: c_rt,
                        taxable: c_tx,
                    } => {
                        pt += c_pt;
                        rt += c_rt;
                        t += c_tx;
                        taxable_added += c_tx;
                        if ev_delta >= 0.0 {
                            t += ev_delta;
                            taxable_added += ev_delta;
                        } else {
                            outflow_need = -ev_delta;
                        }
                    }
                }
                taxable_basis[s] += taxable_added;
                let needs_rmd = rmd_due && prev_pt > ZERO_BAL_EPS;
                if outflow_need > 0.0 || active_rc.is_some() || needs_rmd {
                    if spia_free > 0.0 {
                        t += spia_free;
                        taxable_basis[s] += spia_free;
                    }
                    let t_before = t;
                    path_tax_cfg.embedded_gain_share = if t_before > ZERO_BAL_EPS {
                        ((t_before - taxable_basis[s]) / t_before).clamp(0.0, 0.90)
                    } else {
                        initial_gain_share
                    };
                    let req = AnnualTaxYearRequest {
                        primary_age: age.max(0) as u16,
                        partner_age: p_age_opt,
                        balances: AccountBalances {
                            traditional: pt,
                            taxable: t,
                            roth: rt,
                        },
                        prior_year_end_traditional: prev_pt,
                        target_after_tax_spend: outflow_need,
                        social_security_gross: 0.0,
                        ordinary_income_gross: spia_ord,
                        tax_free_income: 0.0,
                        life_event_delta: 0.0,
                        is_retired: false,
                        roth_conversion: active_rc,
                        irmaa_lookback_magi: lookback,
                        tax_config: &path_tax_cfg,
                    };
                    let out = solver.solve_year(&req);
                    t = out.balances.taxable;
                    pt = out.balances.traditional;
                    rt = out.balances.roth;
                    if t_before > ZERO_BAL_EPS && t < t_before {
                        taxable_basis[s] *= (t / t_before).clamp(0.0, 1.0);
                    } else if t > t_before {
                        taxable_basis[s] += t - t_before;
                    }
                    tax_tracker.record(s, &out);
                    irmaa_buffers[s].record_year(out.magi + extra_magi);
                } else {
                    if spia_ord + spia_free > 0.0 {
                        let spia_add = spia_ord + spia_free;
                        t += spia_add;
                        taxable_basis[s] += spia_add;
                    }
                    irmaa_buffers[s].record_year(spia_ord + extra_magi);
                }
                taxable_basis[s] = taxable_basis[s].max(0.0);
                let t_pos = t.max(0.0);
                path_gain_share[s] = if t_pos > ZERO_BAL_EPS {
                    ((t_pos - taxable_basis[s]) / t_pos).clamp(0.0, 0.90)
                } else {
                    initial_gain_share
                };
            }

            t = t.max(0.0);
            pt = pt.max(0.0);
            rt = rt.max(0.0);
            taxable[s] = t;
            pre_tax[s] = pt;
            roth[s] = rt;
            target_row[s] = t + pt + rt;
            if let Some(gr) = guardrails_tracker.as_mut() {
                gr.prev_real_return[s] = real_return;
            }
        }

        if y == years_to_ret {
            if let Some(ret_row) = ret_row_for_skip.as_mut() {
                ret_row.copy_from_slice(&cur_row);
            }
            projected_buckets_at_retirement =
                Some(summarize_projected_buckets(&taxable, &pre_tax, &roth));
        }
    }

    let end_row_slice: &[f64] = match yearly_balances.as_ref() {
        Some(grid) => &grid[years],
        None => &cur_row,
    };
    let survivors = end_row_slice.iter().filter(|&&v| v > 0.0).count();
    let success_rate_pct = round_fixed((survivors as f64 / sims as f64) * 100.0, 1);
    let guardrails = guardrails_tracker
        .as_ref()
        .map(|gr| summarize_guardrails_tracker(gr, end_row_slice));
    let tax_summary = Some(tax_tracker.summarize());
    let spia_summary = if spia_executed {
        spia_exec_setup
            .map(|(exec_age, _, _, _)| summarize_spia_contracts(exec_age, &spia_contracts))
    } else {
        None
    };

    let mut series = Vec::new();
    let median_at_retirement: f64;
    let median_at_end: f64;
    let p10_at_end: f64;
    let p90_at_end: f64;
    let mut fi_pt_p50: Option<MonteCarloYearPoint> = None;
    let mut fi_pt_p25: Option<MonteCarloYearPoint> = None;
    let mut fi_pt_p75: Option<MonteCarloYearPoint> = None;

    if let Some(mut grid) = yearly_balances {
        series = Vec::with_capacity(years + 1);
        for (y, row) in grid.iter_mut().enumerate() {
            row.sort_by(f64::total_cmp);
            series.push(MonteCarloYearPoint {
                age: start_age + y as i32,
                year: current_year + y as i32,
                p10: js_round(sorted_percentile(row, 0.1)),
                p25: js_round(sorted_percentile(row, 0.25)),
                p50: js_round(sorted_percentile(row, 0.5)),
                p75: js_round(sorted_percentile(row, 0.75)),
                p90: js_round(sorted_percentile(row, 0.9)),
            });
        }
        let ret_point = series
            .get(years_to_ret)
            .copied()
            .unwrap_or_else(|| *series.last().expect("series non-empty"));
        let end_point = *series.last().expect("series non-empty");
        median_at_retirement = ret_point.p50;
        median_at_end = end_point.p50;
        p10_at_end = end_point.p10;
        p90_at_end = end_point.p90;
        fi_pt_p50 = series.iter().copied().find(|p| p.p50 >= fi_number);
        fi_pt_p25 = series.iter().copied().find(|p| p.p25 >= fi_number);
        fi_pt_p75 = series.iter().copied().find(|p| p.p75 >= fi_number);
    } else {
        cur_row.sort_by(f64::total_cmp);
        median_at_end = js_round(sorted_percentile(&cur_row, 0.5));
        p10_at_end = js_round(sorted_percentile(&cur_row, 0.1));
        p90_at_end = js_round(sorted_percentile(&cur_row, 0.9));
        median_at_retirement = match ret_row_for_skip.as_mut() {
            Some(ret_row) if years_to_ret <= years => {
                ret_row.sort_by(f64::total_cmp);
                js_round(sorted_percentile(ret_row, 0.5))
            }
            _ => median_at_end,
        };
    }

    let sensitivity = if !input.skip_sensitivity {
        let snap = |res: &MonteCarloResult| MonteCarloScenarioSnapshot {
            fi_number: res.fi_number,
            success_rate_pct: res.success_rate_pct,
            fi_age_p50: res.projected_fi_age_p50,
            median_at_retirement: res.median_at_retirement,
        };
        let run_variant = |patch: &dyn Fn(&mut MonteCarloInput)| {
            let mut variant = input.clone();
            patch(&mut variant);
            variant.simulations = Some(sims.min(200));
            variant.skip_sensitivity = true;
            run_monte_carlo_retirement_with_hooks(&variant, solver, spia_pricer)
        };

        let swr_35_wf = compute_dynamic_fi_waterfall(
            annual_spend,
            0.035,
            discount_rate,
            ret_age,
            end_age,
            &ss_plan,
            annual_pension,
            &events,
        );
        let swr_45_wf = compute_dynamic_fi_waterfall(
            annual_spend,
            0.045,
            discount_rate,
            ret_age,
            end_age,
            &ss_plan,
            annual_pension,
            &events,
        );

        Some(MonteCarloSensitivity {
            spend_minus_15: snap(&run_variant(&|v| {
                v.annual_retirement_spend = annual_spend * 0.85;
            })),
            baseline: MonteCarloScenarioSnapshot {
                fi_number,
                success_rate_pct,
                fi_age_p50: fi_pt_p50.map(|p| p.age),
                median_at_retirement,
            },
            spend_plus_15: snap(&run_variant(&|v| {
                v.annual_retirement_spend = annual_spend * 1.15;
            })),
            retire_3_yrs_earlier: snap(&run_variant(&|v| {
                let new_ret = (ret_age - 3).max(start_age);
                v.target_retirement_age = f64::from(new_ret);
                if let Some(adopted) = v.adopted_strategies.as_mut() {
                    shift_adopted_strategies_for_retire_age(
                        adopted,
                        ret_age.max(0) as u16,
                        new_ret.max(0) as u16,
                    );
                }
            })),
            retire_3_yrs_later: snap(&run_variant(&|v| {
                let new_ret = (ret_age + 3).min(end_age - 1);
                v.target_retirement_age = f64::from(new_ret);
                if let Some(adopted) = v.adopted_strategies.as_mut() {
                    shift_adopted_strategies_for_retire_age(
                        adopted,
                        ret_age.max(0) as u16,
                        new_ret.max(0) as u16,
                    );
                }
            })),
            swr_35_fi_number: swr_35_wf.waterfall.adjusted_fi_number,
            swr_45_fi_number: swr_45_wf.waterfall.adjusted_fi_number,
        })
    } else {
        None
    };

    MonteCarloResult {
        gross_fi_number,
        fi_number,
        fi_waterfall: base_wf.waterfall,
        lean_fi_number: lean_wf.waterfall.adjusted_fi_number,
        fat_fi_number: fat_wf.waterfall.adjusted_fi_number,
        fi_progress_pct: round_fixed(fi_progress_pct, 1),
        gross_fi_progress_pct: round_fixed(gross_fi_progress_pct, 1),
        after_tax_invested_assets: js_round(raw_after_tax_assets),
        after_tax_fi_progress_pct: round_fixed(after_tax_fi_progress_pct, 1),
        coast_fi_number: js_round(coast_fi_number),
        is_coast_fi_reached,
        projected_fi_age_p50: fi_pt_p50.map(|p| p.age),
        projected_fi_year_p50: fi_pt_p50.map(|p| p.year),
        projected_fi_age_p25: fi_pt_p25.map(|p| p.age),
        projected_fi_age_p75: fi_pt_p75.map(|p| p.age),
        years_to_fi_p50: fi_pt_p50.map(|p| (p.age - start_age).max(0)),
        success_rate_pct,
        median_at_retirement,
        median_at_end,
        p10_at_end,
        p90_at_end,
        series,
        return_model,
        historical_data_span,
        withdrawal_strategy,
        guardrails,
        sensitivity,
        tax_mode,
        tax_summary,
        projected_buckets_at_retirement,
        spia_summary,
    }
}
