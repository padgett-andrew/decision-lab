//! Exact Python `spia_annuities/social_security.py` parity module:
//! age-62 claiming table and 67->70 Social Security delay vs. private SPIA comparison.

use serde::{Deserialize, Serialize};

use super::{
    check_claim_age, check_f64_bound, resolve_anchors, ss_benefit_factor, tips_ladder_pv_factor,
    CUM_AGE_85, CUM_AGE_90, HALF_YEAR, HEALTHY_BRIDGE_MULT, SS_BRIDGE_YEARS, SS_EARLY_AGE,
    SS_FACTOR_67, SS_FACTOR_70, SS_FRA_AGE, SS_MAX_DELAY_AGE,
};
use crate::error::EngineError;
use crate::mortality::{single_annuity_pv_factor, survival_curve_with_anchors};
use crate::types::{ColaMode, MortalityAnchors, MortalityBasis, Sex, SurvivalCurve};

/// Actuarial lifetime value of claiming Social Security at a given age (Python parity wire format).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub struct SocialSecurityClaimOptionResult {
    pub claim_age: u16,
    pub benefit_factor: f64,
    pub annual_real_benefit: f64,
    pub pv_at_62_general_pop: f64,
    pub pv_at_62_healthy: f64,
    pub pv_at_62_female: f64,
    pub cumulative_real_at_85: f64,
    pub cumulative_real_at_90: f64,
}

/// Comparison of delaying Social Security (67->70) as a public SPIA vs. private market SPIAs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub struct SocialSecurityBridgeResult {
    pub pia_annual_real: f64,
    pub real_rate: f64,
    pub insurer_load: f64,
    pub claiming_options: Vec<SocialSecurityClaimOptionResult>,
    pub bridge_tips_cost_at_67: f64,
    pub extra_annual_real_benefit: f64,
    pub implied_real_payout_rate_on_bridge_67: f64,
    pub implied_immediate_real_payout_rate_at_70: f64,
    pub private_real_spia_payout_rate_at_70: f64,
    pub private_nominal_spia_payout_rate_at_70: f64,
    pub mwr_delay_general_pop: f64,
    pub mwr_delay_healthy: f64,
    pub mwr_delay_female: f64,
    pub mwr_private_real_spia_general_pop: f64,
    pub mwr_private_real_spia_healthy: f64,
    pub breakeven_age_real: f64,
    pub breakeven_age_pv: f64,
}

fn ss_pv_at_62(
    curve_62: &SurvivalCurve,
    claim_age: u16,
    annual_benefit: f64,
    real_rate: f64,
) -> f64 {
    let start_offset = usize::from(claim_age.saturating_sub(SS_EARLY_AGE));
    let disc_base = 1.0 + real_rate;
    curve_62.mid_year_survival[start_offset..]
        .iter()
        .enumerate()
        .map(|(k, &s_mid)| {
            let t = start_offset + k;
            s_mid * annual_benefit * disc_base.powf(-(t as f64 + HALF_YEAR))
        })
        .sum()
}

fn ss_delay_mwr_67_to_70(curve_67: &SurvivalCurve, real_rate: f64) -> f64 {
    let disc_base = 1.0 + real_rate;
    let bridge_n = usize::from(SS_BRIDGE_YEARS);
    let pv_foregone: f64 = curve_67.mid_year_survival[..bridge_n]
        .iter()
        .enumerate()
        .map(|(t, &s_mid)| s_mid * disc_base.powf(-(t as f64 + HALF_YEAR)))
        .sum();
    let extra_factor = SS_FACTOR_70 - SS_FACTOR_67;
    let pv_gain: f64 = curve_67.mid_year_survival[bridge_n..]
        .iter()
        .enumerate()
        .map(|(k, &s_mid)| {
            let t = bridge_n + k;
            s_mid * extra_factor * disc_base.powf(-(t as f64 + HALF_YEAR))
        })
        .sum();
    pv_gain / pv_foregone
}

/// Build the age-62 actuarial claiming table for any set of claiming ages in `62..=70`.
pub fn build_ss_claiming_table(
    pia_annual_real: f64,
    real_rate: f64,
    ages: &[u16],
    anchors: Option<&MortalityAnchors>,
) -> Result<Vec<SocialSecurityClaimOptionResult>, EngineError> {
    check_f64_bound("pia_annual_real", pia_annual_real, 0.0, 1_000_000.0)?;
    check_f64_bound("real_rate", real_rate, -0.05, 0.15)?;
    let anchors = resolve_anchors(anchors)?;

    let c62_pop = survival_curve_with_anchors(
        SS_EARLY_AGE,
        Sex::Unisex,
        MortalityBasis::GeneralPop,
        1.0,
        &anchors,
    )?;
    let c62_healthy = survival_curve_with_anchors(
        SS_EARLY_AGE,
        Sex::Unisex,
        MortalityBasis::GeneralPop,
        HEALTHY_BRIDGE_MULT,
        &anchors,
    )?;
    let c62_female = survival_curve_with_anchors(
        SS_EARLY_AGE,
        Sex::Female,
        MortalityBasis::GeneralPop,
        1.0,
        &anchors,
    )?;

    let mut out = Vec::with_capacity(ages.len());
    for &age in ages {
        check_claim_age("claim_age", age)?;
        let factor = ss_benefit_factor(u32::from(age));
        let annual = pia_annual_real * factor;
        out.push(SocialSecurityClaimOptionResult {
            claim_age: age,
            benefit_factor: factor,
            annual_real_benefit: annual,
            pv_at_62_general_pop: ss_pv_at_62(&c62_pop, age, annual, real_rate),
            pv_at_62_healthy: ss_pv_at_62(&c62_healthy, age, annual, real_rate),
            pv_at_62_female: ss_pv_at_62(&c62_female, age, annual, real_rate),
            cumulative_real_at_85: annual * f64::from(CUM_AGE_85.saturating_sub(age)),
            cumulative_real_at_90: annual * f64::from(CUM_AGE_90.saturating_sub(age)),
        });
    }
    Ok(out)
}

/// Evaluate Social Security claiming (62 / 67 / 70) and the 67->70 bridge vs. private age-70 SPIAs.
///
/// Exact parity match to Python `spia_annuities/social_security.py:evaluate_social_security_bridge`.
pub fn compare_ss_delay_to_spia(
    pia_annual_real: f64,
    real_rate: f64,
    inflation_rate: f64,
    insurer_load: f64,
    anchors: Option<&MortalityAnchors>,
) -> Result<SocialSecurityBridgeResult, EngineError> {
    if !pia_annual_real.is_finite() || pia_annual_real <= 0.0 || pia_annual_real > 1_000_000.0 {
        return Err(EngineError::out_of_range(
            "pia_annual_real",
            pia_annual_real,
            f64::MIN_POSITIVE,
            1_000_000.0,
        ));
    }
    check_f64_bound("real_rate", real_rate, -0.05, 0.15)?;
    check_f64_bound("inflation_rate", inflation_rate, 0.0, 0.15)?;
    check_f64_bound("insurer_load", insurer_load, 0.0, 0.50)?;
    let anchors = resolve_anchors(anchors)?;

    let claiming_options = build_ss_claiming_table(
        pia_annual_real,
        real_rate,
        &[SS_EARLY_AGE, SS_FRA_AGE, SS_MAX_DELAY_AGE],
        Some(&anchors),
    )?;

    let bridge_tips_cost_at_67 =
        pia_annual_real * tips_ladder_pv_factor(SS_BRIDGE_YEARS, real_rate)?;
    let extra_annual_real_benefit = (SS_FACTOR_70 - SS_FACTOR_67) * pia_annual_real;
    let implied_real_payout_rate_on_bridge_67 = extra_annual_real_benefit / bridge_tips_cost_at_67;
    let implied_immediate_real_payout_rate_at_70 = extra_annual_real_benefit
        / (bridge_tips_cost_at_67 * (1.0 + real_rate).powi(i32::from(SS_BRIDGE_YEARS)));

    let c70_pop = survival_curve_with_anchors(
        SS_MAX_DELAY_AGE,
        Sex::Unisex,
        MortalityBasis::GeneralPop,
        1.0,
        &anchors,
    )?;
    let c70_ann = survival_curve_with_anchors(
        SS_MAX_DELAY_AGE,
        Sex::Unisex,
        MortalityBasis::Annuitant,
        1.0,
        &anchors,
    )?;
    let c70_healthy = survival_curve_with_anchors(
        SS_MAX_DELAY_AGE,
        Sex::Unisex,
        MortalityBasis::GeneralPop,
        HEALTHY_BRIDGE_MULT,
        &anchors,
    )?;

    let pv_ann_real =
        single_annuity_pv_factor(&c70_ann, real_rate, inflation_rate, ColaMode::RealCpi, 0)?;
    let pv_pop_real =
        single_annuity_pv_factor(&c70_pop, real_rate, inflation_rate, ColaMode::RealCpi, 0)?;
    let pv_healthy_real = single_annuity_pv_factor(
        &c70_healthy,
        real_rate,
        inflation_rate,
        ColaMode::RealCpi,
        0,
    )?;
    let pv_ann_nom =
        single_annuity_pv_factor(&c70_ann, real_rate, inflation_rate, ColaMode::Nominal, 0)?;

    let private_real_spia_payout_rate_at_70 = (1.0 - insurer_load) / pv_ann_real;
    let private_nominal_spia_payout_rate_at_70 = (1.0 - insurer_load) / pv_ann_nom;
    let mwr_private_real_spia_general_pop = private_real_spia_payout_rate_at_70 * pv_pop_real;
    let mwr_private_real_spia_healthy = private_real_spia_payout_rate_at_70 * pv_healthy_real;

    let c67_pop = survival_curve_with_anchors(
        SS_FRA_AGE,
        Sex::Unisex,
        MortalityBasis::GeneralPop,
        1.0,
        &anchors,
    )?;
    let c67_healthy = survival_curve_with_anchors(
        SS_FRA_AGE,
        Sex::Unisex,
        MortalityBasis::GeneralPop,
        HEALTHY_BRIDGE_MULT,
        &anchors,
    )?;
    let c67_female = survival_curve_with_anchors(
        SS_FRA_AGE,
        Sex::Female,
        MortalityBasis::GeneralPop,
        1.0,
        &anchors,
    )?;

    let breakeven_age_real = f64::from(SS_MAX_DELAY_AGE)
        + (f64::from(SS_BRIDGE_YEARS) * SS_FACTOR_67) / (SS_FACTOR_70 - SS_FACTOR_67);
    let disc_base = 1.0 + real_rate;
    let mut cum_gain_pv = 0.0;
    let mut breakeven_age_pv = f64::from(SS_MAX_DELAY_AGE + 45);
    for t in usize::from(SS_BRIDGE_YEARS)..c67_pop.mid_year_survival.len() {
        let step_pv = extra_annual_real_benefit * disc_base.powf(-(t as f64 + HALF_YEAR));
        if cum_gain_pv + step_pv >= bridge_tips_cost_at_67 {
            breakeven_age_pv =
                f64::from(SS_FRA_AGE) + t as f64 + (bridge_tips_cost_at_67 - cum_gain_pv) / step_pv;
            break;
        }
        cum_gain_pv += step_pv;
    }

    Ok(SocialSecurityBridgeResult {
        pia_annual_real,
        real_rate,
        insurer_load,
        claiming_options,
        bridge_tips_cost_at_67,
        extra_annual_real_benefit,
        implied_real_payout_rate_on_bridge_67,
        implied_immediate_real_payout_rate_at_70,
        private_real_spia_payout_rate_at_70,
        private_nominal_spia_payout_rate_at_70,
        mwr_delay_general_pop: ss_delay_mwr_67_to_70(&c67_pop, real_rate),
        mwr_delay_healthy: ss_delay_mwr_67_to_70(&c67_healthy, real_rate),
        mwr_delay_female: ss_delay_mwr_67_to_70(&c67_female, real_rate),
        mwr_private_real_spia_general_pop,
        mwr_private_real_spia_healthy,
        breakeven_age_real,
        breakeven_age_pv,
    })
}

/// Alias matching Python `spia_annuities/social_security.py:evaluate_social_security_bridge`.
pub fn evaluate_social_security_bridge(
    pia_annual_real: f64,
    real_rate: f64,
    inflation_rate: f64,
    insurer_load: f64,
    anchors: Option<&MortalityAnchors>,
) -> Result<SocialSecurityBridgeResult, EngineError> {
    compare_ss_delay_to_spia(
        pia_annual_real,
        real_rate,
        inflation_rate,
        insurer_load,
        anchors,
    )
}
