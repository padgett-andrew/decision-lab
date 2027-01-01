//! Prepared context, candidate materialization, after-tax contribution mix parity,
//! goal-weighted scoring (with certainty-equivalent annuity hurdle), and delta metrics.

use crate::monte_carlo::{
    resolve_initial_tax_buckets, MonteCarloInput, MonteCarloResult, DEFAULT_MONTE_CARLO_SEED,
};
use crate::mortality::MAX_PURCHASE_AGE;
use crate::social_security::{infer_pia_from_benefit, ss_benefit_factor};
use crate::tax::rmd_start_age;
use crate::tax::solver::{compute_annual_tax_core, AnnualTaxInput};
use crate::types::{
    AdoptedContributionMixStrategy, AdoptedRothConversionStrategy, AdoptedSocialSecurityStrategy,
    AdoptedSpiaStrategy, AdoptedStrategies, FilingStatus, TaxConfig, TaxRegimeMode,
    WithdrawalStrategyMode,
};

pub(super) use super::objective::{
    compute_deltas, score_candidate, series_median_at_age, series_p10_at_age, spousal_top_up_mo,
    total_lifetime_tax,
};
use super::types::{
    JointOptimizerInput, DEFAULT_SCREEN_SIMULATIONS, DEFAULT_VERIFY_SIMULATIONS,
    HARD_MAX_ANNUITY_SHARE,
};

const DEFAULT_INFLATION_RATE: f64 = 0.0225;

/// Hashable, orderable canonical representation of a candidate strategy combination.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct CandidateKey {
    /// `None` => baseline SS claiming; `Some((p, s))` => adopted SS claiming ages.
    pub ss_ages: Option<(u16, Option<u16>)>,
    /// Target Roth ordinary bracket ceiling (`0` => disabled).
    pub roth_bracket_pct: u16,
    /// SPIA portfolio share in basis points (`0` => disabled; `1000` => `0.10`).
    pub spia_share_bps: u16,
    /// Purchase age for SPIA (`0` when `spia_share_bps == 0`).
    pub spia_purchase_age: u16,
    /// Workplace 401(k) Roth share % (`None` => keep baseline contribution mix).
    pub roth_401k_share_pct: Option<u16>,
}

impl CandidateKey {
    pub const BASELINE: Self = Self {
        ss_ages: None,
        roth_bracket_pct: 0,
        spia_share_bps: 0,
        spia_purchase_age: 0,
        roth_401k_share_pct: None,
    };

    #[must_use]
    pub fn spia_share(self) -> f64 {
        f64::from(self.spia_share_bps) / 10_000.0
    }
}

/// Resolved household parameters & baseline Monte Carlo template shared across all candidates.
pub(super) struct PreparedContext {
    pub base_mc: MonteCarloInput,
    pub seed: u32,
    pub screen_sims: usize,
    pub verify_sims: usize,
    pub is_couple: bool,
    pub current_age: u16,
    pub target_retirement_age: u16,
    pub end_age: u16,
    pub partner_age_diff: i32,
    pub primary_pia_monthly: f64,
    pub partner_pia_monthly: f64,
    pub base_primary_ss_age: u16,
    pub base_partner_ss_age: Option<u16>,
    pub spia_purchase_ages: Vec<u16>,
    pub default_spia_purchase_age: u16,
    pub max_annuity_share: f64,
    pub roth_start_age: u16,
    pub roth_end_age: u16,
    pub has_traditional_balance: bool,
    pub contribution_mix_eligible: bool,
    pub annual_workplace_401k_total: f64,
    pub annual_income_gross: f64,
    pub current_401k_roth_share_pct: f64,
    pub base_pre_tax_contrib: f64,
    pub base_roth_contrib: f64,
    pub base_taxable_contrib: f64,
}

fn resolve_spia_purchase_ages(
    explicit: Option<u16>,
    current_age: u16,
    target_retirement_age: u16,
    end_age: u16,
) -> (Vec<u16>, u16) {
    let max_valid = MAX_PURCHASE_AGE.min(end_age.saturating_sub(1)).max(50);
    if let Some(age) = explicit {
        let clamped = age.clamp(50, max_valid);
        return (vec![clamped], clamped);
    }
    let ret_floor = target_retirement_age.max(current_age);
    let default_age = ret_floor.max(65).clamp(50, max_valid);
    let mut ages = Vec::with_capacity(3);
    for candidate in [ret_floor.max(62), ret_floor.max(65), ret_floor.max(70)] {
        let clamped = candidate.clamp(50, max_valid);
        if !ages.contains(&clamped) {
            ages.push(clamped);
        }
    }
    (ages, default_age)
}

fn resolve_baseline_contributions(
    base_mc: &MonteCarloInput,
    workplace_401k: f64,
    current_roth_share_pct: f64,
) -> (f64, f64, f64) {
    let annual_total = base_mc.monthly_savings_contribution.max(0.0) * 12.0;
    let has_explicit = base_mc.annual_pre_tax_contribution.is_some()
        || base_mc.annual_roth_contribution.is_some()
        || base_mc.annual_taxable_contribution.is_some();
    if has_explicit {
        let pt = base_mc.annual_pre_tax_contribution.unwrap_or(0.0).max(0.0);
        let rt = base_mc.annual_roth_contribution.unwrap_or(0.0).max(0.0);
        let tx = match base_mc.annual_taxable_contribution {
            Some(v) => v.max(0.0),
            None => (annual_total - pt - rt).max(0.0),
        };
        return (pt, rt, tx);
    }
    let init = resolve_initial_tax_buckets(base_mc, 0.15, true);
    let init_total = init.total();
    let (mut pt, mut rt, mut tx) = if init_total > 0.0 {
        (
            annual_total * (init.traditional / init_total),
            annual_total * (init.roth / init_total),
            annual_total * (init.taxable / init_total),
        )
    } else {
        (0.0, 0.0, annual_total)
    };
    if workplace_401k > 0.0 && pt + rt < workplace_401k {
        let s = (current_roth_share_pct / 100.0).clamp(0.0, 1.0);
        let w = workplace_401k.min(annual_total);
        pt = w * (1.0 - s);
        rt = w * s;
        tx = (annual_total - w).max(0.0);
    }
    (pt, rt, tx)
}

impl PreparedContext {
    pub(super) fn from_input(input: &JointOptimizerInput) -> Self {
        let mut base_mc = input.monte_carlo_base.clone();
        let seed = base_mc.seed.unwrap_or(DEFAULT_MONTE_CARLO_SEED);
        let verify_sims = input
            .simulations
            .map(|s| s as usize)
            .unwrap_or(DEFAULT_VERIFY_SIMULATIONS);
        let screen_sims = verify_sims.min(DEFAULT_SCREEN_SIMULATIONS);

        let is_couple = base_mc.partner_age.is_some();
        let current_age = base_mc.current_age.round().clamp(18.0, 95.0) as u16;
        let target_retirement_age = base_mc.target_retirement_age.round().clamp(18.0, 95.0) as u16;
        let end_age = base_mc
            .life_expectancy_age
            .round()
            .clamp(f64::from(target_retirement_age + 1), 105.0) as u16;
        let partner_age_diff = base_mc
            .partner_age
            .map(|pa| pa.round() as i32 - i32::from(current_age))
            .unwrap_or(0);

        let base_primary_ss_age =
            base_mc.social_security_start_age.round().clamp(62.0, 70.0) as u16;
        let base_partner_ss_age = is_couple.then(|| {
            base_mc
                .partner_social_security_start_age
                .unwrap_or(67.0)
                .round()
                .clamp(62.0, 70.0) as u16
        });

        let primary_pia_monthly = if input.primary_pia_monthly > 0.0 {
            input.primary_pia_monthly
        } else {
            infer_pia_from_benefit(
                base_mc.social_security_monthly_est.max(0.0),
                u32::from(base_primary_ss_age),
            )
        };
        let partner_pia_monthly = if !is_couple {
            0.0
        } else if input.partner_pia_monthly > 0.0 {
            input.partner_pia_monthly
        } else {
            infer_pia_from_benefit(
                base_mc
                    .partner_social_security_monthly_est
                    .unwrap_or(0.0)
                    .max(0.0),
                u32::from(base_partner_ss_age.unwrap_or(67)),
            )
        };

        // Ensure tax_config reflects progressive default (unless caller explicitly chose Flat)
        // plus any optimizer-level tax-hike stress test.
        let mut tax_cfg = base_mc.tax_config.clone().unwrap_or_else(|| TaxConfig {
            filing_status: if is_couple {
                FilingStatus::Mfj
            } else {
                FilingStatus::Single
            },
            regime_mode: TaxRegimeMode::Progressive,
            flat_effective_rate: base_mc.effective_retirement_tax_rate_pct.unwrap_or(15.0) / 100.0,
            ..TaxConfig::default()
        });
        if let Some(mult) = input.future_tax_hike_multiplier {
            tax_cfg.tax_hike_multiplier = mult;
        }
        if let Some(shift) = input.future_tax_rate_shift {
            tax_cfg.future_tax_rate_shift = shift;
        }
        let rmd_age = rmd_start_age(tax_cfg.primary_birth_year);
        base_mc.tax_config = Some(tax_cfg);
        base_mc.withdrawal_strategy = Some(if input.use_guardrails {
            WithdrawalStrategyMode::Guardrails
        } else {
            WithdrawalStrategyMode::FixedReal
        });
        base_mc.seed = Some(seed);
        base_mc.skip_sensitivity = true;
        base_mc.skip_simulation = false;
        base_mc.adopted_strategies = None;

        let (spia_purchase_ages, default_spia_purchase_age) = resolve_spia_purchase_ages(
            input.spia_purchase_age,
            current_age,
            target_retirement_age,
            end_age,
        );
        let roth_start_age = input
            .roth_start_age
            .unwrap_or_else(|| target_retirement_age.max(current_age))
            .clamp(current_age, 85);
        let default_roth_end = rmd_age.saturating_sub(1).max(roth_start_age);
        let roth_end_age = input
            .roth_end_age
            .unwrap_or(default_roth_end)
            .clamp(roth_start_age, 85);

        let annual_workplace_401k_total = input.annual_workplace_401k_total.max(0.0);
        let annual_income_gross = if input.annual_income_gross > 0.0 {
            input.annual_income_gross
        } else {
            base_mc.annual_income_gross.unwrap_or(0.0).max(0.0)
        };
        let current_401k_roth_share_pct = input.current_401k_roth_share_pct.clamp(0.0, 100.0);
        let contribution_mix_eligible = input.include_contribution_mix
            && current_age < target_retirement_age
            && annual_workplace_401k_total > 100.0;
        let (base_pre_tax_contrib, base_roth_contrib, base_taxable_contrib) =
            resolve_baseline_contributions(
                &base_mc,
                annual_workplace_401k_total,
                current_401k_roth_share_pct,
            );

        let has_traditional_balance = base_mc.retirement_pre_tax_assets.unwrap_or(0.0) > 1_000.0
            || base_pre_tax_contrib > 0.0
            || annual_workplace_401k_total > 0.0;

        Self {
            base_mc,
            seed,
            screen_sims,
            verify_sims,
            is_couple,
            current_age,
            target_retirement_age,
            end_age,
            partner_age_diff,
            primary_pia_monthly,
            partner_pia_monthly,
            base_primary_ss_age,
            base_partner_ss_age,
            spia_purchase_ages,
            default_spia_purchase_age,
            max_annuity_share: input.max_annuity_share.clamp(0.0, HARD_MAX_ANNUITY_SHARE),
            roth_start_age,
            roth_end_age,
            has_traditional_balance,
            contribution_mix_eligible,
            annual_workplace_401k_total,
            annual_income_gross,
            current_401k_roth_share_pct,
            base_pre_tax_contrib,
            base_roth_contrib,
            base_taxable_contrib,
        }
    }

    /// Computes exact working-age incremental federal + state tax delta when shifting
    /// `delta_to_roth` dollars from Pre-Tax 401(k) to Roth 401(k) (negative = Roth -> Pre-Tax).
    pub(super) fn working_tax_delta_for_roth_shift(&self, delta_to_roth: f64) -> f64 {
        let tax_cfg = self.base_mc.tax_config.as_ref();
        if self.annual_income_gross > 0.0 {
            if let Some(cfg) = tax_cfg.filter(|c| c.regime_mode == TaxRegimeMode::Progressive) {
                let mut work_cfg = cfg.clone();
                work_cfg.include_irmaa = false;
                work_cfg.future_tax_rate_shift = 0.0;
                work_cfg.tax_hike_multiplier = 1.0;
                let partner_age = self.is_couple.then(|| {
                    (i32::from(self.current_age) + self.partner_age_diff).clamp(18, 95) as u16
                });
                let wages_base = (self.annual_income_gross - self.base_pre_tax_contrib).max(0.0);
                let wages_cand = (self.annual_income_gross
                    - (self.base_pre_tax_contrib - delta_to_roth).max(0.0))
                .max(0.0);
                let t_base = compute_annual_tax_core(
                    &AnnualTaxInput {
                        ordinary_income: wages_base,
                        ltcg_income: 0.0,
                        ss_gross: 0.0,
                        other_net_investment_income: 0.0,
                        primary_age: self.current_age,
                        partner_age,
                        irmaa_lookback_magi: None,
                        retirement_ordinary_income: Some(0.0),
                    },
                    &work_cfg,
                );
                let t_cand = compute_annual_tax_core(
                    &AnnualTaxInput {
                        ordinary_income: wages_cand,
                        ltcg_income: 0.0,
                        ss_gross: 0.0,
                        other_net_investment_income: 0.0,
                        primary_age: self.current_age,
                        partner_age,
                        irmaa_lookback_magi: None,
                        retirement_ordinary_income: Some(0.0),
                    },
                    &work_cfg,
                );
                return t_cand.total_tax - t_base.total_tax;
            }
        }
        let flat_m = tax_cfg.map_or(0.22, |c| {
            (c.flat_effective_rate + c.state_tax_rate + c.local_tax_rate).clamp(0.0, 0.60)
        });
        delta_to_roth * flat_m
    }

    fn delta_to_roth_for_share(&self, cand_roth_share_pct: u16) -> f64 {
        let w = self.annual_workplace_401k_total.max(0.0);
        let s_curr = self.current_401k_roth_share_pct / 100.0;
        let s_cand = (f64::from(cand_roth_share_pct) / 100.0).clamp(0.0, 1.0);
        let raw_delta = w * (s_cand - s_curr);
        if raw_delta.abs() <= 1e-6 {
            return 0.0;
        }
        if raw_delta > 0.0 {
            raw_delta.min(self.base_pre_tax_contrib)
        } else {
            -(-raw_delta).min(self.base_roth_contrib)
        }
    }

    /// Present-value (start-age real dollars) working-age incremental federal + state tax delta
    /// across all pre-retirement working years (`target_retirement_age - current_age`),
    /// discounted at the portfolio's expected real return so upfront working-year taxes and
    /// future retirement taxes are compared on an exact time-value-of-money basis.
    ///
    /// Positive when shifting Pre-Tax -> Roth (extra working-year taxes paid);
    /// negative when shifting Roth -> Pre-Tax (working-year taxes saved).
    pub(super) fn pv_working_tax_delta(&self, key: CandidateKey) -> f64 {
        let Some(cand_roth_share_pct) = key.roth_401k_share_pct else {
            return 0.0;
        };
        let working_years = self.target_retirement_age.saturating_sub(self.current_age);
        if working_years == 0 {
            return 0.0;
        }
        let delta_to_roth = self.delta_to_roth_for_share(cand_roth_share_pct);
        if delta_to_roth.abs() <= 1e-6 {
            return 0.0;
        }
        let r = (self.base_mc.expected_real_return_pct / 100.0).max(0.005);
        let pv_annuity = (1.0 - (1.0 + r).powi(-i32::from(working_years))) / r;
        self.working_tax_delta_for_roth_shift(delta_to_roth) * pv_annuity
    }

    /// Real compounding factor from `current_age` to `end_age` for converting present-value
    /// tax savings to the same end-of-horizon scale as `median_at_end`.
    pub(super) fn end_horizon_growth_factor(&self) -> f64 {
        let r = (self.base_mc.expected_real_return_pct / 100.0).max(0.005);
        let years = self.end_age.saturating_sub(self.current_age);
        (1.0 + r).powi(i32::from(years))
    }

    /// Computes economically honest after-tax-equivalent `(pre_tax, roth, taxable)` annual
    /// contributions for a candidate workplace 401(k) Roth share (%).
    ///
    /// - Shifting `$1` from Pre-Tax -> Roth costs `$1 * working_marginal_fed_plus_state_rate`
    ///   in additional working-age taxes, funded first from `taxable` savings; when `taxable`
    ///   reaches `$0`, the remaining tax cost scales down net Roth dollars so paycheck take-home
    ///   stays strictly identical.
    /// - Shifting `$1` from Roth -> Pre-Tax invests the working-age tax savings into `taxable`.
    pub(super) fn compute_contribution_mix_buckets(
        &self,
        cand_roth_share_pct: u16,
    ) -> (f64, f64, f64) {
        let delta_to_roth = self.delta_to_roth_for_share(cand_roth_share_pct);
        if delta_to_roth.abs() <= 1e-6 {
            return (
                self.base_pre_tax_contrib,
                self.base_roth_contrib,
                self.base_taxable_contrib,
            );
        }
        let tax_delta = self.working_tax_delta_for_roth_shift(delta_to_roth);

        if delta_to_roth > 0.0 {
            let tax_cost = tax_delta.max(0.0);
            let from_taxable = self.base_taxable_contrib.min(tax_cost);
            let rem_tax = (tax_cost - from_taxable).max(0.0);
            let new_pre_tax = (self.base_pre_tax_contrib - delta_to_roth).max(0.0);
            let new_roth = self.base_roth_contrib + (delta_to_roth - rem_tax).max(0.0);
            let new_taxable = (self.base_taxable_contrib - from_taxable).max(0.0);
            (new_pre_tax, new_roth, new_taxable)
        } else {
            let shift_to_pretax = -delta_to_roth;
            let tax_saved = (-tax_delta).max(0.0);
            let new_pre_tax = self.base_pre_tax_contrib + shift_to_pretax;
            let new_roth = (self.base_roth_contrib - shift_to_pretax).max(0.0);
            let new_taxable = self.base_taxable_contrib + tax_saved;
            (new_pre_tax, new_roth, new_taxable)
        }
    }

    pub(super) fn materialize_adopted(
        &self,
        key: CandidateKey,
        input: &JointOptimizerInput,
    ) -> AdoptedStrategies {
        let social_security = key.ss_ages.and_then(|(p_age, s_age)| {
            if self.primary_pia_monthly <= 0.0 && self.partner_pia_monthly <= 0.0 {
                return None;
            }
            Some(AdoptedSocialSecurityStrategy {
                enabled: true,
                primary_claim_age: p_age,
                partner_claim_age: if self.is_couple { s_age } else { None },
                primary_pia_monthly: self.primary_pia_monthly,
                partner_pia_monthly: self.partner_pia_monthly,
            })
        });

        let roth_conversion = (key.roth_bracket_pct > 0).then(|| AdoptedRothConversionStrategy {
            enabled: true,
            target_bracket_rate_pct: f64::from(key.roth_bracket_pct),
            start_age: self.roth_start_age,
            end_age: self.roth_end_age,
            pay_tax_from_taxable: input.roth_pay_tax_from_taxable,
            avoid_irmaa_cliff: input.avoid_irmaa_cliff,
        });

        let spia = (key.spia_share_bps > 0).then(|| AdoptedSpiaStrategy {
            enabled: true,
            purchase_age: if key.spia_purchase_age > 0 {
                key.spia_purchase_age
            } else {
                self.default_spia_purchase_age
            },
            annuity_share: key.spia_share(),
            survivor_pct: if self.is_couple {
                input.spia_survivor_pct
            } else {
                0.0
            },
            cola_mode: input.spia_cola_mode,
            period_certain_years: input.spia_period_certain_years,
            insurer_load: input.spia_insurer_load,
            funding_order: input.spia_funding_order,
            primary_sex: Some(input.primary_sex),
            partner_sex: self.is_couple.then_some(input.partner_sex),
            primary_health_multiplier: Some(input.primary_health_multiplier),
            partner_health_multiplier: self.is_couple.then_some(input.partner_health_multiplier),
        });

        let contribution_mix = key
            .roth_401k_share_pct
            .map(|pct| AdoptedContributionMixStrategy {
                enabled: true,
                roth_401k_share_pct: f64::from(pct),
                partner_roth_401k_share_pct: self.is_couple.then_some(f64::from(pct)),
            });

        AdoptedStrategies {
            spia,
            social_security,
            roth_conversion,
            contribution_mix,
        }
    }

    pub(super) fn build_mc_input(
        &self,
        key: CandidateKey,
        input: &JointOptimizerInput,
        simulations: usize,
        skip_series: bool,
    ) -> MonteCarloInput {
        let mut mc = self.base_mc.clone();
        mc.simulations = Some(simulations);
        mc.seed = Some(self.seed);
        mc.skip_series = skip_series;
        mc.skip_sensitivity = true;
        if let Some(pct) = key.roth_401k_share_pct {
            let (new_pt, new_rt, new_tx) = self.compute_contribution_mix_buckets(pct);
            mc.annual_pre_tax_contribution = Some(new_pt);
            mc.annual_roth_contribution = Some(new_rt);
            mc.annual_taxable_contribution = Some(new_tx);
            mc.monthly_savings_contribution = (new_pt + new_rt + new_tx) / 12.0;
        }
        let adopted = self.materialize_adopted(key, input);
        mc.adopted_strategies = if adopted.spia.is_some()
            || adopted.social_security.is_some()
            || adopted.roth_conversion.is_some()
            || adopted.contribution_mix.is_some()
        {
            Some(adopted)
        } else {
            None
        };
        mc
    }

    pub(super) fn guaranteed_monthly_floor_at_70(
        &self,
        key: CandidateKey,
        res: &MonteCarloResult,
        input: &JointOptimizerInput,
    ) -> f64 {
        let p_age_70 = 70u16;
        let s_age_at_70 = (70 + self.partner_age_diff).max(0) as u16;
        let ss_monthly = if let Some((c1, c2_opt)) = key.ss_ages {
            let p_own = self.primary_pia_monthly * ss_benefit_factor(u32::from(c1));
            if self.is_couple {
                let c2 = c2_opt.unwrap_or(67);
                let s_own = self.partner_pia_monthly * ss_benefit_factor(u32::from(c2));
                let s_active = s_age_at_70 >= c2;
                let p_top = spousal_top_up_mo(
                    self.primary_pia_monthly,
                    c1,
                    self.partner_pia_monthly,
                    c2,
                    -self.partner_age_diff,
                );
                let s_top = spousal_top_up_mo(
                    self.partner_pia_monthly,
                    c2,
                    self.primary_pia_monthly,
                    c1,
                    self.partner_age_diff,
                );
                let p_mo = p_own + if s_active { p_top } else { 0.0 };
                let s_mo = if s_active { s_own + s_top } else { 0.0 };
                p_mo + s_mo
            } else {
                p_own
            }
        } else {
            let p_base = if p_age_70 >= self.base_primary_ss_age {
                self.base_mc.social_security_monthly_est.max(0.0)
            } else {
                0.0
            };
            let s_base = if self.is_couple && s_age_at_70 >= self.base_partner_ss_age.unwrap_or(67)
            {
                self.base_mc
                    .partner_social_security_monthly_est
                    .unwrap_or(0.0)
                    .max(0.0)
            } else {
                0.0
            };
            p_base + s_base
        };

        let spia_monthly = res.spia_summary.map_or(0.0, |spia| {
            if spia.executed_purchase_age > p_age_70 {
                return 0.0;
            }
            let real_growth = (1.0
                + input
                    .spia_cola_mode
                    .effective_cola_rate(DEFAULT_INFLATION_RATE))
                / (1.0 + DEFAULT_INFLATION_RATE);
            let yrs = i32::from(p_age_70.saturating_sub(spia.executed_purchase_age));
            (spia.initial_annual_real_income * real_growth.powi(yrs)) / 12.0
        });
        let pension_monthly = self
            .base_mc
            .annual_pension_or_other_income
            .unwrap_or(0.0)
            .max(0.0)
            / 12.0;

        ss_monthly + spia_monthly + pension_monthly
    }

    pub(super) fn candidate_label(&self, key: CandidateKey) -> String {
        let mut parts: Vec<String> = Vec::with_capacity(4);
        if let Some((c1, c2_opt)) = key.ss_ages {
            if self.is_couple {
                parts.push(format!("Social Security {c1}/{}", c2_opt.unwrap_or(67)));
            } else {
                parts.push(format!("Social Security at {c1}"));
            }
        }
        if key.roth_bracket_pct > 0 {
            parts.push(format!("{}% Roth ladder", key.roth_bracket_pct));
        }
        if key.spia_share_bps > 0 {
            let pct = (key.spia_share() * 100.0).round() as u32;
            let age = if key.spia_purchase_age > 0 {
                key.spia_purchase_age
            } else {
                self.default_spia_purchase_age
            };
            parts.push(format!("{pct}% lifetime annuity at {age}"));
        }
        if let Some(pct) = key.roth_401k_share_pct {
            parts.push(format!("{pct}% Roth 401(k)"));
        }
        if parts.is_empty() {
            "Current baseline".to_string()
        } else {
            parts.join(" + ")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimizer::types::JointOptimizationGoal;
    use crate::tax::StateCode;
    use crate::types::{ColaMode, FundingOrder, Sex};

    fn mix_test_input(
        gross: f64,
        pre_tax: f64,
        roth: f64,
        taxable: f64,
        current_roth_pct: f64,
    ) -> JointOptimizerInput {
        let mc = MonteCarloInput {
            current_age: 35.0,
            partner_age: Some(34.0),
            target_retirement_age: 58.0,
            life_expectancy_age: 92.0,
            monthly_savings_contribution: (pre_tax + roth + taxable) / 12.0,
            annual_pre_tax_contribution: Some(pre_tax),
            annual_roth_contribution: Some(roth),
            annual_taxable_contribution: Some(taxable),
            annual_income_gross: Some(gross),
            tax_config: Some(TaxConfig {
                filing_status: FilingStatus::Mfj,
                regime_mode: TaxRegimeMode::Progressive,
                state_code: Some(StateCode::MN),
                ..TaxConfig::default()
            }),
            ..MonteCarloInput::default()
        };
        JointOptimizerInput {
            monte_carlo_base: mc,
            goal: JointOptimizationGoal::Balanced,
            include_social_security: false,
            include_roth_conversion: false,
            include_spia: false,
            include_contribution_mix: true,
            annual_workplace_401k_total: 40_000.0,
            annual_income_gross: gross,
            current_401k_roth_share_pct: current_roth_pct,
            max_annuity_share: 0.0,
            avoid_irmaa_cliff: true,
            use_guardrails: false,
            future_tax_hike_multiplier: None,
            future_tax_rate_shift: None,
            primary_pia_monthly: 0.0,
            partner_pia_monthly: 0.0,
            primary_sex: Sex::Male,
            partner_sex: Sex::Female,
            primary_health_multiplier: 1.0,
            partner_health_multiplier: 1.0,
            spia_cola_mode: ColaMode::RealCpi,
            spia_survivor_pct: 0.75,
            spia_insurer_load: 0.05,
            spia_period_certain_years: 0,
            spia_funding_order: FundingOrder::Optimal,
            spia_purchase_age: None,
            roth_pay_tax_from_taxable: true,
            roth_start_age: None,
            roth_end_age: None,
            simulations: Some(100),
        }
    }

    #[test]
    fn contribution_mix_enforces_exact_after_tax_paycheck_parity() {
        let gross = 260_000.0;
        let inp_with_tx = mix_test_input(gross, 40_000.0, 10_000.0, 25_000.0, 0.0);
        let ctx_tx = PreparedContext::from_input(&inp_with_tx);
        let base_tax = ctx_tx.working_tax_delta_for_roth_shift(0.0);
        assert_eq!(base_tax, 0.0);

        // Shift 100% of $40k 401(k) from Pre-Tax -> Roth when taxable buffer ($25k) covers tax cost.
        let (pt, rt, tx) = ctx_tx.compute_contribution_mix_buckets(100);
        let tax_cost = ctx_tx.working_tax_delta_for_roth_shift(40_000.0);
        assert!(tax_cost > 10_000.0 && tax_cost < 18_000.0);
        assert!((pt - 0.0).abs() < 1e-6);
        assert!((rt - 50_000.0).abs() < 1e-6);
        assert!((tx - (25_000.0 - tax_cost)).abs() < 1e-6);
        // Net paycheck cash outflow invariant: pre_tax + roth + taxable + tax_cost == original total.
        assert!(((pt + rt + tx + tax_cost) - 75_000.0).abs() < 1e-6);

        // Zero-taxable case: extra working tax scales down net Roth dollars for identical take-home.
        let inp_zero_tx = mix_test_input(gross, 40_000.0, 0.0, 0.0, 0.0);
        let ctx_zero = PreparedContext::from_input(&inp_zero_tx);
        let (pt0, rt0, tx0) = ctx_zero.compute_contribution_mix_buckets(100);
        assert!((pt0 - 0.0).abs() < 1e-6);
        assert!((tx0 - 0.0).abs() < 1e-6);
        assert!((rt0 - (40_000.0 - tax_cost)).abs() < 1e-6);
        assert!(((pt0 + rt0 + tx0 + tax_cost) - 40_000.0).abs() < 1e-6);

        // Reverse symmetry: starting at 100% Roth and shifting back to 0% Roth invests tax savings in taxable.
        let inp_rev = mix_test_input(gross, 0.0, 50_000.0, 25_000.0 - tax_cost, 100.0);
        let ctx_rev = PreparedContext::from_input(&inp_rev);
        let (pt_r, rt_r, tx_r) = ctx_rev.compute_contribution_mix_buckets(0);
        assert!((pt_r - 40_000.0).abs() < 1e-6);
        assert!((rt_r - 10_000.0).abs() < 1e-6);
        assert!((tx_r - 25_000.0).abs() < 1e-6);

        // Future tax-hike stress tests must apply ONLY to retirement years, never today's working wages.
        let mut inp_hiked = inp_with_tx;
        inp_hiked.future_tax_rate_shift = Some(0.08);
        inp_hiked.future_tax_hike_multiplier = Some(1.25);
        let ctx_hiked = PreparedContext::from_input(&inp_hiked);
        let tax_cost_hiked = ctx_hiked.working_tax_delta_for_roth_shift(40_000.0);
        assert!(
            (tax_cost_hiked - tax_cost).abs() < 1e-9,
            "future tax hike must not alter today's working-age tax cost ({tax_cost_hiked} vs {tax_cost})"
        );

        // Present-value working-age tax delta discounts across pre-retirement years (58 - 35 = 23).
        let key_100 = CandidateKey {
            roth_401k_share_pct: Some(100),
            ..CandidateKey::BASELINE
        };
        assert_eq!(ctx_tx.pv_working_tax_delta(CandidateKey::BASELINE), 0.0);
        let r = (ctx_tx.base_mc.expected_real_return_pct / 100.0).max(0.005);
        let pv_annuity = (1.0 - (1.0 + r).powi(-23)) / r;
        let pv_cost = ctx_tx.pv_working_tax_delta(key_100);
        assert!((pv_cost - tax_cost * pv_annuity).abs() < 1e-6);

        let key_0 = CandidateKey {
            roth_401k_share_pct: Some(0),
            ..CandidateKey::BASELINE
        };
        let pv_saved = ctx_rev.pv_working_tax_delta(key_0);
        assert!((pv_saved + tax_cost * pv_annuity).abs() < 1e-6);
    }
}
