//! Native strategy execution helpers for Monte Carlo:
//! - Social Security claiming factors, spousal top-up, and survivor step-up rules
//! - [`DefaultSpiaPricer`] (backed by `crate::mortality` SOA 2012 IAM Basic single & J&S curves)
//!   and multi-bucket SPIA funding waterfall (`Optimal`, `TradFirst`, `TaxableFirst`).

use crate::mortality::{
    joint_annuity_pv_factor, joint_survival_curve, single_annuity_pv_factor, survival_curve,
    MAX_PERIOD_CERTAIN, MAX_PURCHASE_AGE, MIN_TABLE_AGE,
};
use crate::types::{
    AccountBalances, AdoptedSocialSecurityStrategy, AdoptedSpiaStrategy, ColaMode, FundingOrder,
    MortalityBasis, SurvivorReductionRule, FIXED_COLA_3PCT,
};

use super::types::{SpiaPayoutPricer, SpiaQuote, SpiaQuoteRequest};

pub use super::tax_solvers::{
    apply_after_tax_withdrawal, apply_after_tax_withdrawal_detailed, FlatTaxSolver,
    ProgressiveTaxSolver,
};

/// Default risk-free TIPS real interest rate used by [`DefaultSpiaPricer`] (2.0%).
pub const DEFAULT_SPIA_REAL_RATE: f64 = 0.02;
/// Default expected inflation rate used by [`DefaultSpiaPricer`] (2.25%).
pub const DEFAULT_SPIA_INFLATION_RATE: f64 = 0.0225;

// ---------------------------------------------------------------------------
// Social Security Claiming, Spousal Top-Up, and Survivor Step-Up Rules
// ---------------------------------------------------------------------------

/// Statutory SSA own-benefit claiming multiplier relative to FRA 67 (`62..=70`).
///
/// - Early claiming before 67: `-5/9%` per month for the first 36 months (`-20%`),
///   `-5/12%` per month beyond 36 months (`0.70` at age 62).
/// - Delayed retirement credits after 67: `+2/3%` per month (`+8%/yr`, `1.24` at age 70).
#[must_use]
pub fn ss_claim_factor(claim_age: u16) -> f64 {
    let age = claim_age.clamp(62, 70);
    if age < 67 {
        let months_early = u32::from(67 - age) * 12;
        let first_36 = f64::from(months_early.min(36));
        let extra = f64::from(months_early.saturating_sub(36));
        1.0 - first_36 * (5.0 / 900.0) - extra * (5.0 / 1200.0)
    } else if age == 67 {
        1.0
    } else {
        let months_delayed = u32::from(age - 67) * 12;
        1.0 + f64::from(months_delayed) * (2.0 / 300.0)
    }
}

/// Statutory SSA spousal top-up early claiming reduction multiplier relative to FRA 67.
///
/// - Before 67: `-25/36%` per month for the first 36 months (`-25%`),
///   `-5/12%` per month beyond 36 months (`0.65` at age 62).
/// - No delayed retirement credits past FRA 67 (`1.0` at 67+).
#[must_use]
pub fn ss_spousal_reduction_factor(claim_age: u16) -> f64 {
    let age = claim_age.clamp(62, 70);
    if age >= 67 {
        return 1.0;
    }
    let months_early = u32::from(67 - age) * 12;
    let first_36 = f64::from(months_early.min(36));
    let extra = f64::from(months_early.saturating_sub(36));
    1.0 - first_36 * (25.0 / 3600.0) - extra * (5.0 / 1200.0)
}

/// Resolved annual Social Security benefit evaluator handling both legacy baseline
/// inputs and native `AdoptedSocialSecurityStrategy` overlays.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ResolvedSocialSecurity {
    Baseline {
        primary_annual: f64,
        primary_start_age: i32,
        partner_annual: f64,
        partner_start_age: i32,
        partner_age_diff: i32,
    },
    Adopted {
        primary_pia_annual: f64,
        primary_own_annual: f64,
        primary_claim_age: i32,
        partner: Option<AdoptedPartnerSs>,
        partner_age_diff: i32,
        end_age: i32,
    },
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct AdoptedPartnerSs {
    pub pia_annual: f64,
    pub own_annual: f64,
    pub claim_age: i32,
}

impl ResolvedSocialSecurity {
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn resolve(
        baseline_primary_monthly: f64,
        baseline_primary_start: i32,
        baseline_partner_monthly: f64,
        baseline_partner_start: i32,
        partner_age_diff: i32,
        end_age: i32,
        adopted: Option<&AdoptedSocialSecurityStrategy>,
    ) -> Self {
        if let Some(ss) = adopted.filter(|s| s.enabled) {
            let p_claim = ss.primary_claim_age.clamp(62, 70);
            let p_pia_annual = ss.primary_pia_monthly.max(0.0) * 12.0;
            let p_own_annual = p_pia_annual * ss_claim_factor(p_claim);
            let partner = ss.partner_claim_age.map(|s_claim_raw| {
                let s_claim = s_claim_raw.clamp(62, 70);
                let s_pia_annual = ss.partner_pia_monthly.max(0.0) * 12.0;
                AdoptedPartnerSs {
                    pia_annual: s_pia_annual,
                    own_annual: s_pia_annual * ss_claim_factor(s_claim),
                    claim_age: i32::from(s_claim),
                }
            });
            Self::Adopted {
                primary_pia_annual: p_pia_annual,
                primary_own_annual: p_own_annual,
                primary_claim_age: i32::from(p_claim),
                partner,
                partner_age_diff,
                end_age,
            }
        } else {
            Self::Baseline {
                primary_annual: baseline_primary_monthly.max(0.0) * 12.0,
                primary_start_age: baseline_primary_start,
                partner_annual: baseline_partner_monthly.max(0.0) * 12.0,
                partner_start_age: baseline_partner_start,
                partner_age_diff,
            }
        }
    }

    /// Full steady-state annual household Social Security benefit once all claiming ages are reached.
    #[must_use]
    pub fn full_annual_benefit(&self) -> f64 {
        match *self {
            Self::Baseline {
                primary_annual,
                partner_annual,
                ..
            } => primary_annual + partner_annual,
            Self::Adopted {
                primary_pia_annual,
                primary_own_annual,
                primary_claim_age,
                partner,
                ..
            } => {
                if let Some(p) = partner {
                    let p_top_up = (0.5 * p.pia_annual - primary_pia_annual).max(0.0)
                        * ss_spousal_reduction_factor(primary_claim_age as u16);
                    let s_top_up = (0.5 * primary_pia_annual - p.pia_annual).max(0.0)
                        * ss_spousal_reduction_factor(p.claim_age as u16);
                    primary_own_annual + p.own_annual + p_top_up + s_top_up
                } else {
                    primary_own_annual
                }
            }
        }
    }

    /// Gross annual Social Security benefit received at primary's `age`.
    #[must_use]
    pub fn annual_benefit_at_age(&self, age: i32) -> f64 {
        match *self {
            Self::Baseline {
                primary_annual,
                primary_start_age,
                partner_annual,
                partner_start_age,
                partner_age_diff,
            } => {
                let p_ben = if age >= primary_start_age {
                    primary_annual
                } else {
                    0.0
                };
                let s_ben = if age + partner_age_diff >= partner_start_age {
                    partner_annual
                } else {
                    0.0
                };
                p_ben + s_ben
            }
            Self::Adopted {
                primary_pia_annual,
                primary_own_annual,
                primary_claim_age,
                partner,
                partner_age_diff,
                end_age,
            } => {
                let Some(p) = partner else {
                    return if age >= primary_claim_age {
                        primary_own_annual
                    } else {
                        0.0
                    };
                };

                let s_age = age + partner_age_diff;
                // Survivor step-up rule: if older partner has exceeded the planning horizon
                // (`s_age > end_age`) while primary remains alive (`age <= end_age`),
                // surviving primary receives the higher of the two claimed benefits.
                if s_age > end_age && age <= end_age {
                    return if age >= primary_claim_age.min(60) {
                        primary_own_annual.max(p.own_annual)
                    } else {
                        0.0
                    };
                }

                let p_active = age >= primary_claim_age;
                let s_active = s_age >= p.claim_age;
                let mut total = 0.0;
                if p_active {
                    total += primary_own_annual;
                }
                if s_active {
                    total += p.own_annual;
                }
                if p_active && s_active {
                    let p_top_up = (0.5 * p.pia_annual - primary_pia_annual).max(0.0)
                        * ss_spousal_reduction_factor(primary_claim_age as u16);
                    let s_top_up = (0.5 * primary_pia_annual - p.pia_annual).max(0.0)
                        * ss_spousal_reduction_factor(p.claim_age as u16);
                    total += p_top_up + s_top_up;
                }
                total
            }
        }
    }
}

// ---------------------------------------------------------------------------
// SPIA Pricer & Multi-Bucket Funding Execution
// ---------------------------------------------------------------------------

/// Default actuarial SPIA pricer backed directly by `crate::mortality`
/// (SOA 2012 IAM Basic single-life and Joint-and-Survivor annuity PV factors).
#[derive(Debug, Clone, Copy)]
pub struct DefaultSpiaPricer {
    pub real_rate: f64,
    pub inflation_rate: f64,
}

impl Default for DefaultSpiaPricer {
    fn default() -> Self {
        Self {
            real_rate: DEFAULT_SPIA_REAL_RATE,
            inflation_rate: DEFAULT_SPIA_INFLATION_RATE,
        }
    }
}

impl SpiaPayoutPricer for DefaultSpiaPricer {
    fn quote(&self, req: &SpiaQuoteRequest) -> SpiaQuote {
        let p_age = req.purchase_age.clamp(MIN_TABLE_AGE, MAX_PURCHASE_AGE);
        let pc = req.period_certain_years.min(MAX_PERIOD_CERTAIN);
        let load = req.insurer_load.clamp(0.0, 0.25);

        let (pv_ann, life_exp_ann) = match req.partner_purchase_age {
            Some(s_age_raw) if req.survivor_pct > 0.0 => {
                let s_age = s_age_raw.clamp(MIN_TABLE_AGE, MAX_PURCHASE_AGE);
                let surv_pct = req.survivor_pct.clamp(0.0, 1.0);
                let joint = joint_survival_curve(
                    p_age,
                    req.primary_sex,
                    1.0,
                    s_age,
                    req.partner_sex,
                    1.0,
                    MortalityBasis::Annuitant,
                )
                .expect("clamped purchase ages and unit health always build valid joint curve");
                let pv = joint_annuity_pv_factor(
                    &joint,
                    surv_pct,
                    SurvivorReductionRule::EitherDeath,
                    self.real_rate,
                    self.inflation_rate,
                    req.cola_mode,
                    pc,
                )
                .expect("clamped SPIA pricing parameters always produce valid joint PV factor");
                (pv, joint.last_survivor_life_expectancy)
            }
            _ => {
                let curve = survival_curve(p_age, req.primary_sex, MortalityBasis::Annuitant, 1.0)
                    .expect("clamped purchase age and unit health always build valid curve");
                let pv = single_annuity_pv_factor(
                    &curve,
                    self.real_rate,
                    self.inflation_rate,
                    req.cola_mode,
                    pc,
                )
                .expect("clamped SPIA pricing parameters always produce valid single PV factor");
                (pv, curve.life_expectancy)
            }
        };

        let market_payout_rate = if pv_ann > 0.0 {
            (1.0 - load) / pv_ann
        } else {
            0.0
        };
        let expected_return_mult = (market_payout_rate * life_exp_ann).max(1.0);
        let exclusion_ratio = (1.0 / expected_return_mult).min(1.0);
        let basis_recovery_years = life_exp_ann.round().max(1.0) as u16;

        SpiaQuote {
            market_payout_rate,
            exclusion_ratio,
            basis_recovery_years,
        }
    }
}

/// Statutory federal LTCG rate mapped from marginal ordinary rate (matching `spia_annuities/tax.py`).
#[must_use]
pub fn ltcg_rate_for_marginal(marginal_rate: f64) -> f64 {
    if marginal_rate <= 0.12 {
        0.0
    } else if marginal_rate <= 0.32 {
        0.15
    } else {
        0.20
    }
}

/// Per-path state of an active SPIA contract after purchase executes in Monte Carlo.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ActiveSpiaContract {
    pub purchased: bool,
    pub trad_initial_income: f64,
    pub taxable_initial_income: f64,
    pub roth_initial_income: f64,
    pub real_factor: f64,
    pub years_paid: u16,
    pub premium_paid: f64,
    pub funded_traditional: f64,
    pub funded_taxable: f64,
    pub funded_roth: f64,
    pub upfront_fed_tax: f64,
    pub upfront_state_tax: f64,
}

impl ActiveSpiaContract {
    /// Executes a SPIA purchase on `balances` according to `spia.funding_order`,
    /// deducting gross funding from buckets and upfront LTCG tax on Taxable funding.
    pub fn execute_purchase(
        balances: &mut AccountBalances,
        spia: &AdoptedSpiaStrategy,
        quote: SpiaQuote,
        embedded_gain_share: f64,
        federal_ltcg_rate: f64,
        state_tax_rate: f64,
    ) -> Self {
        let total = balances.total().max(0.0);
        let share = spia.annuity_share.clamp(0.0, 1.0);
        let target_gross = total * share;
        if target_gross <= 0.0 || quote.market_payout_rate <= 0.0 {
            return Self::default();
        }

        let mut rem = target_gross;
        let (funded_traditional, funded_taxable, funded_roth) = match spia.funding_order {
            FundingOrder::Optimal | FundingOrder::TradFirst => {
                let a_tr = rem.min(balances.traditional);
                rem = (rem - a_tr).max(0.0);
                let a_tx = rem.min(balances.taxable);
                rem = (rem - a_tx).max(0.0);
                let a_ro = rem.min(balances.roth);
                (a_tr, a_tx, a_ro)
            }
            FundingOrder::TaxableFirst => {
                let a_tx = rem.min(balances.taxable);
                rem = (rem - a_tx).max(0.0);
                let a_tr = rem.min(balances.traditional);
                rem = (rem - a_tr).max(0.0);
                let a_ro = rem.min(balances.roth);
                (a_tr, a_tx, a_ro)
            }
        };

        balances.traditional = (balances.traditional - funded_traditional).max(0.0);
        balances.taxable = (balances.taxable - funded_taxable).max(0.0);
        balances.roth = (balances.roth - funded_roth).max(0.0);

        let gain_share = embedded_gain_share.clamp(0.0, 1.0);
        let realized_gain = funded_taxable * gain_share;
        let upfront_fed_tax = realized_gain * federal_ltcg_rate.clamp(0.0, 0.30);
        let upfront_state_tax = realized_gain * state_tax_rate.clamp(0.0, 0.20);
        let total_upfront_tax = (upfront_fed_tax + upfront_state_tax).min(funded_taxable);

        let net_taxable_premium = (funded_taxable - total_upfront_tax).max(0.0);
        let premium_paid = funded_traditional + net_taxable_premium + funded_roth;

        Self {
            purchased: true,
            trad_initial_income: funded_traditional * quote.market_payout_rate,
            taxable_initial_income: net_taxable_premium * quote.market_payout_rate,
            roth_initial_income: funded_roth * quote.market_payout_rate,
            real_factor: 1.0,
            years_paid: 0,
            premium_paid,
            funded_traditional,
            funded_taxable,
            funded_roth,
            upfront_fed_tax,
            upfront_state_tax,
        }
    }

    /// Advances real purchasing power for the current year and returns
    /// `(ordinary_taxable_income, tax_free_income)` in today's real dollars.
    pub fn step_income(
        &mut self,
        cola_mode: ColaMode,
        annual_inflation: f64,
        quote: SpiaQuote,
        survivor_multiplier: f64,
    ) -> (f64, f64) {
        if !self.purchased {
            return (0.0, 0.0);
        }
        if self.years_paid > 0 {
            let denom = (1.0 + annual_inflation).max(0.1);
            match cola_mode {
                ColaMode::RealCpi => {}
                ColaMode::Nominal => {
                    self.real_factor /= denom;
                }
                ColaMode::Fixed3Pct => {
                    self.real_factor *= (1.0 + FIXED_COLA_3PCT) / denom;
                }
            }
        }

        let mult = self.real_factor * survivor_multiplier.clamp(0.0, 1.0);
        let trad_inc = self.trad_initial_income * mult;
        let tx_inc = self.taxable_initial_income * mult;
        let roth_inc = self.roth_initial_income * mult;

        let (tx_ord, tx_free) = if self.years_paid < quote.basis_recovery_years {
            let free = tx_inc * quote.exclusion_ratio;
            (tx_inc - free, free)
        } else {
            (tx_inc, 0.0)
        };

        self.years_paid = self.years_paid.saturating_add(1);
        (trad_inc + tx_ord, roth_inc + tx_free)
    }
}
