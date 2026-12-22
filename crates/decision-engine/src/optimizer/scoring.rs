//! Prepared context, candidate materialization, goal-weighted scoring, and delta metrics.

use crate::monte_carlo::{MonteCarloInput, MonteCarloResult, DEFAULT_MONTE_CARLO_SEED};
use crate::mortality::MAX_PURCHASE_AGE;
use crate::social_security::{infer_pia_from_benefit, spousal_benefit_factor, ss_benefit_factor};
use crate::tax::rmd_start_age;
use crate::types::{
    AdoptedRothConversionStrategy, AdoptedSocialSecurityStrategy, AdoptedSpiaStrategy,
    AdoptedStrategies, FilingStatus, TaxConfig, TaxRegimeMode, WithdrawalStrategyMode,
};

use super::types::{
    JointOptimizationGoal, JointOptimizerDeltas, JointOptimizerInput, DEFAULT_SCREEN_SIMULATIONS,
    DEFAULT_VERIFY_SIMULATIONS, HARD_MAX_ANNUITY_SHARE,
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
}

impl CandidateKey {
    pub const BASELINE: Self = Self {
        ss_ages: None,
        roth_bracket_pct: 0,
        spia_share_bps: 0,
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
    pub partner_age_diff: i32,
    pub primary_pia_monthly: f64,
    pub partner_pia_monthly: f64,
    pub base_primary_ss_age: u16,
    pub base_partner_ss_age: Option<u16>,
    pub spia_purchase_age: u16,
    pub max_annuity_share: f64,
    pub roth_start_age: u16,
    pub roth_end_age: u16,
    pub has_traditional_balance: bool,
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

        let spia_purchase_age = input
            .spia_purchase_age
            .unwrap_or_else(|| target_retirement_age.max(current_age))
            .clamp(50, MAX_PURCHASE_AGE);
        let roth_start_age = input
            .roth_start_age
            .unwrap_or_else(|| target_retirement_age.max(current_age))
            .clamp(current_age, 85);
        let default_roth_end = rmd_age.saturating_sub(1).max(roth_start_age);
        let roth_end_age = input
            .roth_end_age
            .unwrap_or(default_roth_end)
            .clamp(roth_start_age, 85);

        let has_traditional_balance = base_mc.retirement_pre_tax_assets.unwrap_or(0.0) > 1_000.0
            || base_mc.annual_pre_tax_contribution.unwrap_or(0.0) > 0.0;

        Self {
            base_mc,
            seed,
            screen_sims,
            verify_sims,
            is_couple,
            current_age,
            target_retirement_age,
            partner_age_diff,
            primary_pia_monthly,
            partner_pia_monthly,
            base_primary_ss_age,
            base_partner_ss_age,
            spia_purchase_age,
            max_annuity_share: input.max_annuity_share.clamp(0.0, HARD_MAX_ANNUITY_SHARE),
            roth_start_age,
            roth_end_age,
            has_traditional_balance,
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
            purchase_age: self.spia_purchase_age,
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

        AdoptedStrategies {
            spia,
            social_security,
            roth_conversion,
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
        let adopted = self.materialize_adopted(key, input);
        mc.adopted_strategies = if adopted.spia.is_some()
            || adopted.social_security.is_some()
            || adopted.roth_conversion.is_some()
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
        let mut parts: Vec<String> = Vec::with_capacity(3);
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
            parts.push(format!("{pct}% lifetime annuity"));
        }
        if parts.is_empty() {
            "Current baseline".to_string()
        } else {
            parts.join(" + ")
        }
    }
}

fn spousal_top_up_mo(
    own_pia: f64,
    own_claim: u16,
    other_pia: f64,
    other_claim: u16,
    own_minus_other: i32,
) -> f64 {
    let half_other = 0.5 * other_pia;
    if own_claim <= 67 {
        let excess = (half_other - own_pia).max(0.0);
        if excess <= 0.0 {
            return 0.0;
        }
        let start = i32::from(own_claim)
            .max(i32::from(other_claim) + own_minus_other)
            .clamp(62, 70) as u32;
        excess * spousal_benefit_factor(start)
    } else {
        (half_other - own_pia * ss_benefit_factor(u32::from(own_claim))).max(0.0)
    }
}

pub(super) fn series_p10_at_age(res: &MonteCarloResult, target_age: i32) -> f64 {
    if res.series.is_empty() {
        return res.p10_at_end;
    }
    if let Some(pt) = res.series.iter().find(|p| p.age == target_age) {
        pt.p10
    } else if target_age < res.series[0].age {
        res.series[0].p10
    } else {
        res.series.last().map_or(res.p10_at_end, |p| p.p10)
    }
}

pub(super) fn series_median_at_age(res: &MonteCarloResult, target_age: i32) -> f64 {
    if res.series.is_empty() {
        return res.median_at_end;
    }
    if let Some(pt) = res.series.iter().find(|p| p.age == target_age) {
        pt.p50
    } else if target_age < res.series[0].age {
        res.series[0].p50
    } else {
        res.series.last().map_or(res.median_at_end, |p| p.p50)
    }
}

pub(super) fn total_lifetime_tax(res: &MonteCarloResult) -> f64 {
    res.tax_summary.map_or(0.0, |t| t.median_total_lifetime_tax)
}

pub(super) fn compute_deltas(
    ctx: &PreparedContext,
    key: CandidateKey,
    cand: &MonteCarloResult,
    baseline: &MonteCarloResult,
    input: &JointOptimizerInput,
) -> JointOptimizerDeltas {
    let p10_85_cand = series_p10_at_age(cand, 85);
    let p10_85_base = series_p10_at_age(baseline, 85);
    let p50_90_cand = series_median_at_age(cand, 90);
    let p50_90_base = series_median_at_age(baseline, 90);
    let tax_saved = total_lifetime_tax(baseline) - total_lifetime_tax(cand);
    let floor_mo = ctx.guaranteed_monthly_floor_at_70(key, cand, input);
    let spend = ctx.base_mc.annual_retirement_spend.max(1.0);
    let floor_pct = ((floor_mo * 12.0 / spend) * 1000.0).round() / 10.0;
    let fi_age_delta_years = match (cand.projected_fi_age_p50, baseline.projected_fi_age_p50) {
        (Some(c), Some(b)) => Some(c - b),
        _ => None,
    };

    JointOptimizerDeltas {
        success_rate_delta_pct: ((cand.success_rate_pct - baseline.success_rate_pct) * 10.0)
            .round()
            / 10.0,
        p10_at_85_delta: p10_85_cand - p10_85_base,
        p10_end_delta: cand.p10_at_end - baseline.p10_at_end,
        median_at_90_delta: p50_90_cand - p50_90_base,
        p50_end_delta: cand.median_at_end - baseline.median_at_end,
        lifetime_tax_saved: tax_saved,
        guaranteed_monthly_floor_at_70: floor_mo,
        guaranteed_floor_pct_of_spend: floor_pct,
        fi_age_delta_years,
    }
}

/// Dimensionless, goal-differentiated composite score for ranking strategies.
pub(super) fn score_candidate(
    goal: JointOptimizationGoal,
    cand: &MonteCarloResult,
    baseline: &MonteCarloResult,
    deltas: &JointOptimizerDeltas,
    annual_spend: f64,
    invested_assets: f64,
) -> f64 {
    let scale = baseline
        .median_at_end
        .max(baseline.median_at_retirement)
        .max(invested_assets)
        .max(annual_spend * 15.0)
        .max(100_000.0);

    let sr = cand.success_rate_pct;
    let p10_85 = (series_p10_at_age(cand, 85) / scale) * 100.0;
    let p10_end = (cand.p10_at_end / scale) * 100.0;
    let p50_90 = (series_median_at_age(cand, 90) / scale) * 100.0;
    let p50_end = (cand.median_at_end / scale) * 100.0;
    let tax_saved = (deltas.lifetime_tax_saved / scale) * 100.0;
    let floor_cap = deltas.guaranteed_floor_pct_of_spend.min(150.0);

    match goal {
        JointOptimizationGoal::HighestOdds => {
            4.0 * sr
                + 1.2 * p10_end
                + 0.8 * p10_85
                + 0.15 * floor_cap
                + 0.10 * tax_saved
                + 0.05 * p50_end
        }
        JointOptimizationGoal::Balanced => {
            2.0 * sr
                + 0.65 * p10_end
                + 0.35 * p10_85
                + 0.60 * tax_saved
                + 0.55 * p50_end
                + 0.04 * floor_cap
        }
        JointOptimizationGoal::MaxLegacy => {
            let sr_floor = baseline.success_rate_pct.min(85.0);
            let shortfall_penalty = (sr_floor - sr).max(0.0) * 3.5;
            1.6 * p50_end + 0.50 * p50_90 + 0.70 * tax_saved + 0.25 * sr + 0.10 * p10_end
                - shortfall_penalty
        }
    }
}
