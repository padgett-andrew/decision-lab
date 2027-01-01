//! Multi-bucket retirement Monte Carlo simulation engine with Mulberry32 PRNG,
//! Box-Muller antithetic variates, 1928–2025 circular block bootstrap, Dynamic Adjusted
//! FI Waterfall, Guyton-Klinger guardrails, pluggable tax solver, pre-retirement 3-bucket
//! projector, and native SPIA / Social Security / Roth conversion execution.

use crate::types::{AccountBalances, AdoptedStrategies, TaxRegimeMode};

use super::aggregation::finalize_monte_carlo_result;
use super::guardrails::DEFAULT_GUYTON_KLINGER_CONFIG;
use super::historical::CircularBlockBootstrapState;
use super::setup::SimulationSetup;
use super::step::SimPaths;
use super::strategies::{DefaultSpiaPricer, FlatTaxSolver, ProgressiveTaxSolver};

pub use super::aggregation::{
    project_pre_retirement_buckets, project_pre_retirement_buckets_with_solver,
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

/// Default Mulberry32 PRNG seed for deterministic Monte Carlo simulations.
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

/// Box-Muller standard normal draw matching JavaScript `sampleStandardNormal`.
#[inline]
pub fn sample_standard_normal(rng: &mut Mulberry32) -> f64 {
    let u1 = rng.next_f64().max(1e-12);
    let u2 = rng.next_f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Resolves initial Traditional, Taxable, and Roth bucket balances.
///
/// When `preserve_buckets` is `false` (bare legacy `Flat` mode with no adopted SPIA/Roth),
/// collapses buckets to Taxable if `tax_rate <= 0.0`. When `preserve_buckets` is `true`,
/// all 3 buckets are strictly preserved even when `effective_retirement_tax_rate_pct == 0`.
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

/// Adjusts retirement-anchored adopted SPIA and Roth conversion ages when shifting
/// `target_retirement_age` from `base_ret_age` to `new_ret_age`.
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

pub(super) fn sample_year_returns(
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

/// Runs the Monte Carlo engine and also returns the median present-value (start-age real)
/// lifetime tax across paths for time-value-consistent optimizer comparisons.
pub(crate) fn run_monte_carlo_retirement_with_pv_tax(
    input: &MonteCarloInput,
) -> (MonteCarloResult, f64) {
    let tax_mode = input
        .tax_config
        .as_ref()
        .map_or(TaxRegimeMode::Flat, |c| c.regime_mode);
    let solver: &dyn AnnualTaxSolver = match tax_mode {
        TaxRegimeMode::Progressive => &ProgressiveTaxSolver,
        TaxRegimeMode::Flat => &FlatTaxSolver,
    };
    let spia_pricer = DefaultSpiaPricer::default();
    let setup = SimulationSetup::build(input, &spia_pricer);
    if input.skip_simulation {
        return (setup.into_skip_simulation_result(), 0.0);
    }

    let mut paths = SimPaths::new(input, &setup);
    for y in 1..=setup.years {
        paths.step_year(y, &setup, solver);
    }
    let median_pv_tax = paths.tax_tracker.median_pv_total_tax();
    let res = finalize_monte_carlo_result(input, &setup, paths, solver, &spia_pricer);
    (res, median_pv_tax)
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
pub fn run_monte_carlo_retirement_with_hooks(
    input: &MonteCarloInput,
    solver: &dyn AnnualTaxSolver,
    spia_pricer: &dyn SpiaPayoutPricer,
) -> MonteCarloResult {
    let setup = SimulationSetup::build(input, spia_pricer);
    if input.skip_simulation {
        return setup.into_skip_simulation_result();
    }

    let mut paths = SimPaths::new(input, &setup);
    for y in 1..=setup.years {
        paths.step_year(y, &setup, solver);
    }

    finalize_monte_carlo_result(input, &setup, paths, solver, spia_pricer)
}
