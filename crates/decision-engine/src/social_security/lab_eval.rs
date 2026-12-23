//! Single and couples survival-weighted PV, spousal top-up, and survivor step-up evaluator.

use super::lab_types::SocialSecurityLabInput;
use super::{
    spousal_benefit_factor, ss_benefit_factor, taxable_social_security_amount, HALF_YEAR,
    MONTHS_PER_YEAR, SS_EARLY_AGE, SS_FRA_AGE,
};
use crate::tax::solver::{compute_annual_tax_core, AnnualTaxInput};
use crate::types::{FilingStatus, JointSurvivalCurve, SurvivalCurve, TaxRegimeMode};

pub(super) fn cut_multiplier(primary_age: u16, cut_rate: f64, cut_start_age: Option<u16>) -> f64 {
    if cut_rate <= 0.0 {
        return 1.0;
    }
    match cut_start_age {
        Some(start) if primary_age < start => 1.0,
        _ => 1.0 - cut_rate,
    }
}

pub(super) fn after_tax_ss(
    gross: f64,
    input: &SocialSecurityLabInput,
    filing: FilingStatus,
    primary_age: u16,
    partner_age: Option<u16>,
) -> f64 {
    if gross <= 0.0 {
        return 0.0;
    }
    if let Some(cfg) = input
        .tax_config
        .as_ref()
        .filter(|c| c.regime_mode == TaxRegimeMode::Progressive)
    {
        let mut year_cfg = cfg.clone();
        year_cfg.filing_status = filing;
        year_cfg.include_irmaa = false;
        let other = input.other_taxable_income.max(0.0);
        let base_tax = compute_annual_tax_core(
            &AnnualTaxInput {
                ordinary_income: other,
                ltcg_income: 0.0,
                ss_gross: 0.0,
                other_net_investment_income: 0.0,
                primary_age,
                partner_age,
                irmaa_lookback_magi: None,
                retirement_ordinary_income: None,
            },
            &year_cfg,
        );
        let with_ss = compute_annual_tax_core(
            &AnnualTaxInput {
                ordinary_income: other,
                ltcg_income: 0.0,
                ss_gross: gross,
                other_net_investment_income: 0.0,
                primary_age,
                partner_age,
                irmaa_lookback_magi: None,
                retirement_ordinary_income: None,
            },
            &year_cfg,
        );
        let incremental_tax = (with_ss.total_tax - base_tax.total_tax).max(0.0);
        return (gross - incremental_tax).max(0.0);
    }
    let taxable = taxable_social_security_amount(gross, input.other_taxable_income, filing);
    let fed = taxable * input.marginal_tax_rate;
    let state = if input.state_taxes_social_security {
        taxable * input.state_tax_rate
    } else {
        0.0
    };
    (gross - fed - state).max(0.0)
}

/// Statutory excess spousal monthly top-up once both spouses have claimed (before stress cut).
pub(super) fn spousal_top_up(
    own_pia: f64,
    own_claim: u16,
    other_pia: f64,
    other_claim: u16,
    own_minus_other: i32,
) -> f64 {
    let half_other = 0.5 * other_pia;
    if own_claim <= SS_FRA_AGE {
        let excess = (half_other - own_pia).max(0.0);
        if excess <= 0.0 {
            return 0.0;
        }
        let own_age_at_other_claim = i32::from(other_claim) + own_minus_other;
        let spousal_start = i32::from(own_claim)
            .max(own_age_at_other_claim)
            .clamp(62, 70) as u32;
        excess * spousal_benefit_factor(spousal_start)
    } else {
        let own_with_drc = own_pia * ss_benefit_factor(u32::from(own_claim));
        (half_other - own_with_drc).max(0.0)
    }
}

pub(super) fn interp_survival_at_age(start_age: u16, survival: &[f64], target_age: f64) -> f64 {
    let offset = target_age - f64::from(start_age);
    if offset <= 0.0 {
        return 1.0;
    }
    let lo = offset.floor() as usize;
    if lo >= survival.len().saturating_sub(1) {
        return 0.0;
    }
    let frac = offset - lo as f64;
    (1.0 - frac) * survival[lo] + frac * survival[lo + 1]
}

pub(super) struct StrategyEval {
    pub pv_net: f64,
    pub pv_gross: f64,
    pub primary_monthly: f64,
    pub partner_monthly: f64,
    pub spousal_top_up: f64,
    pub survivor_monthly: f64,
}

pub(super) enum MortalityCtx {
    Single(SurvivalCurve),
    Couple {
        joint: Box<JointSurvivalCurve>,
        partner_pia: f64,
        age_diff: i32,
    },
}

impl MortalityCtx {
    pub(super) fn eval_strategy(
        &self,
        c1: u16,
        c2: Option<u16>,
        input: &SocialSecurityLabInput,
        filing: FilingStatus,
    ) -> StrategyEval {
        let disc_base = 1.0 + input.real_rate;
        let steady_cut = 1.0 - input.benefit_cut_rate;
        let p_own = input.primary_pia_monthly * ss_benefit_factor(u32::from(c1));

        match self {
            Self::Single(curve) => {
                let (mut pv_net, mut pv_gross) = (0.0, 0.0);
                for (t, &s_mid) in curve.mid_year_survival.iter().enumerate() {
                    let p_age = curve.purchase_age + t as u16;
                    if p_age < c1 {
                        continue;
                    }
                    let cut =
                        cut_multiplier(p_age, input.benefit_cut_rate, input.benefit_cut_start_age);
                    let gross = MONTHS_PER_YEAR * p_own * cut;
                    let net = after_tax_ss(gross, input, filing, p_age, None);
                    let disc = disc_base.powf(-(t as f64 + HALF_YEAR));
                    pv_gross += s_mid * gross * disc;
                    pv_net += s_mid * net * disc;
                }
                let monthly = p_own * steady_cut;
                StrategyEval {
                    pv_net,
                    pv_gross,
                    primary_monthly: monthly,
                    partner_monthly: 0.0,
                    spousal_top_up: 0.0,
                    survivor_monthly: monthly,
                }
            }
            Self::Couple {
                joint,
                partner_pia,
                age_diff,
            } => {
                let c2 = c2.unwrap_or(SS_FRA_AGE);
                let s_own = partner_pia * ss_benefit_factor(u32::from(c2));
                let p_top =
                    spousal_top_up(input.primary_pia_monthly, c1, *partner_pia, c2, -age_diff);
                let s_top =
                    spousal_top_up(*partner_pia, c2, input.primary_pia_monthly, c1, *age_diff);
                let (mut pv_net, mut pv_gross) = (0.0, 0.0);

                for t in 0..joint.mid_year_joint_last.len() {
                    let p_age = joint.primary_ages[t];
                    let s_age = joint.partner_ages[t];
                    let cut =
                        cut_multiplier(p_age, input.benefit_cut_rate, input.benefit_cut_start_age);
                    let (p_clm, s_clm) = (p_age >= c1, s_age >= c2);

                    let p_both = if p_clm {
                        p_own + if s_clm { p_top } else { 0.0 }
                    } else {
                        0.0
                    };
                    let s_both = if s_clm {
                        s_own + if p_clm { s_top } else { 0.0 }
                    } else {
                        0.0
                    };
                    let g_both = MONTHS_PER_YEAR * (p_both + s_both) * cut;

                    let s_inh = if s_clm {
                        s_own
                    } else {
                        partner_pia
                            * ss_benefit_factor(u32::from(s_age).clamp(62, 70))
                                .min(ss_benefit_factor(u32::from(c2)))
                    };
                    let p_inh = if p_clm {
                        p_own
                    } else {
                        input.primary_pia_monthly
                            * ss_benefit_factor(u32::from(p_age).clamp(62, 70))
                                .min(ss_benefit_factor(u32::from(c1)))
                    };

                    let only_p_mo = if p_clm {
                        p_own.max(s_inh)
                    } else if s_clm && p_age >= SS_EARLY_AGE {
                        s_own
                    } else {
                        0.0
                    };
                    let only_s_mo = if s_clm {
                        s_own.max(p_inh)
                    } else if p_clm && s_age >= SS_EARLY_AGE {
                        p_own
                    } else {
                        0.0
                    };

                    let g_only_p = MONTHS_PER_YEAR * only_p_mo * cut;
                    let g_only_s = MONTHS_PER_YEAR * only_s_mo * cut;
                    let n_both = after_tax_ss(g_both, input, filing, p_age, Some(s_age));
                    let n_only_p = after_tax_ss(g_only_p, input, FilingStatus::Single, p_age, None);
                    let n_only_s = after_tax_ss(g_only_s, input, FilingStatus::Single, s_age, None);

                    let disc = disc_base.powf(-(t as f64 + HALF_YEAR));
                    pv_gross += (joint.mid_year_joint_first[t] * g_both
                        + joint.mid_year_only_primary[t] * g_only_p
                        + joint.mid_year_only_partner[t] * g_only_s)
                        * disc;
                    pv_net += (joint.mid_year_joint_first[t] * n_both
                        + joint.mid_year_only_primary[t] * n_only_p
                        + joint.mid_year_only_partner[t] * n_only_s)
                        * disc;
                }

                StrategyEval {
                    pv_net,
                    pv_gross,
                    primary_monthly: (p_own + p_top) * steady_cut,
                    partner_monthly: (s_own + s_top) * steady_cut,
                    spousal_top_up: (p_top + s_top) * steady_cut,
                    survivor_monthly: p_own.max(s_own) * steady_cut,
                }
            }
        }
    }

    pub(super) fn alive_annual_after_tax(
        &self,
        p_age: u16,
        c1: u16,
        c2: Option<u16>,
        input: &SocialSecurityLabInput,
        filing: FilingStatus,
    ) -> f64 {
        let cut = cut_multiplier(p_age, input.benefit_cut_rate, input.benefit_cut_start_age);
        let p_own = input.primary_pia_monthly * ss_benefit_factor(u32::from(c1));
        let (gross, partner_age) = match self {
            Self::Single(_) => {
                let g = if p_age >= c1 {
                    MONTHS_PER_YEAR * p_own * cut
                } else {
                    0.0
                };
                (g, None)
            }
            Self::Couple {
                partner_pia,
                age_diff,
                ..
            } => {
                let c2 = c2.unwrap_or(SS_FRA_AGE);
                let s_age = (i32::from(p_age) + age_diff).max(0) as u16;
                let (p_clm, s_clm) = (p_age >= c1, s_age >= c2);
                let s_own = partner_pia * ss_benefit_factor(u32::from(c2));
                let p_top =
                    spousal_top_up(input.primary_pia_monthly, c1, *partner_pia, c2, -age_diff);
                let s_top =
                    spousal_top_up(*partner_pia, c2, input.primary_pia_monthly, c1, *age_diff);
                let p_mo = if p_clm {
                    p_own + if s_clm { p_top } else { 0.0 }
                } else {
                    0.0
                };
                let s_mo = if s_clm {
                    s_own + if p_clm { s_top } else { 0.0 }
                } else {
                    0.0
                };
                (MONTHS_PER_YEAR * (p_mo + s_mo) * cut, Some(s_age))
            }
        };
        after_tax_ss(gross, input, filing, p_age, partner_age)
    }

    pub(super) fn survival_at_primary_age(&self, target_age: f64) -> f64 {
        match self {
            Self::Single(c) => interp_survival_at_age(c.purchase_age, &c.survival, target_age),
            Self::Couple { joint, .. } => {
                interp_survival_at_age(joint.primary_age, &joint.s_joint_last, target_age)
            }
        }
    }

    pub(super) fn eval_start_primary_age(&self) -> u16 {
        match self {
            Self::Single(c) => c.purchase_age,
            Self::Couple { joint, .. } => joint.primary_age,
        }
    }

    pub(super) fn terminal_primary_age(&self) -> u16 {
        match self {
            Self::Single(c) => *c.ages.last().unwrap_or(&115),
            Self::Couple { joint, .. } => *joint.primary_ages.last().unwrap_or(&115),
        }
    }
}
