//! Pure early-retirement Pre-SS bridge model (TIPS ladder vs. period-certain & temp-life SPIA)
//! plus Study 03's Social Security 67->70 public-SPIA bridge summary.

use serde::{Deserialize, Serialize};

use crate::error::EngineError;
use crate::mortality::{default_mortality_anchors, survival_curve_with_anchors};
use crate::spia::pricing::{price_spia_with_anchors, tips_ladder_pv_factor, SpiaParams};
use crate::spia::tax_location::HALF_YEAR;
use crate::types::{ColaMode, MortalityAnchors, MortalityBasis, Sex, SurvivalCurve};

pub const CORP_BRIDGE_SPREAD: f64 = 0.0075;
pub const BRIDGE_GROWTH_PREMIUM: f64 = 0.036;
pub const BRIDGE_GROWTH_VOL: f64 = 0.128;
pub const BPS_PER_UNIT: f64 = 10_000.0;

// Exact statutory SSA rules for cohorts born 1960+ (FRA = 67)
pub const SS_EARLY_AGE: u16 = 62;
pub const SS_FRA_AGE: u16 = 67;
pub const SS_MAX_DELAY_AGE: u16 = 70;
pub const SS_FACTOR_62: f64 = 0.70;
pub const SS_FACTOR_67: f64 = 1.00;
pub const SS_FACTOR_70: f64 = 1.24;
pub const SS_BRIDGE_YEARS: u16 = 3;
pub const HEALTHY_BRIDGE_MULT: f64 = 0.70;
pub const CUM_AGE_85: u16 = 85;
pub const CUM_AGE_90: u16 = 90;

/// Pre-Social-Security bridge comparison between TIPS ladder, period-certain SPIA, and temp-life SPIA.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct EarlyRetirementBridge {
    pub purchase_age: u16,
    pub ss_start_age: u16,
    pub bridge_years: u16,
    pub bridge_annual_real: f64,
    pub tips_bridge_cost: f64,
    pub tips_bridge_payout_rate: f64,
    pub period_certain_spia_cost: f64,
    pub period_certain_payout_rate: f64,
    pub period_certain_cost_diff: f64,
    pub period_certain_mortality_credit_bps: f64,
    pub temp_life_gross_payout_rate: f64,
    pub temp_life_net_payout_rate: f64,
    pub temp_life_mortality_credit_bps: f64,
    pub temp_life_cum_mortality_prob: f64,
    pub remaining_investable_wealth: f64,
    pub bridge_share_of_wealth: f64,
}

/// Actuarial lifetime value of claiming Social Security at 62, 67, or 70 (Study 03 bundle section).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StudySsClaimOption {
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
#[serde(rename_all = "camelCase")]
pub struct StudySsBridgeResult {
    pub pia_annual_real: f64,
    pub real_rate: f64,
    pub insurer_load: f64,
    pub claiming_options: Vec<StudySsClaimOption>,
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

/// Evaluate a pre-Social-Security income bridge when `purchase_age < ss_start_age`, `ss > 0`, and `wealth > 0`.
pub fn evaluate_early_retirement_bridge(
    params: &SpiaParams,
    anchors: Option<&MortalityAnchors>,
) -> Result<Option<EarlyRetirementBridge>, EngineError> {
    let wealth = params.total_wealth();
    if params.purchase_age >= params.ss_start_age || params.ss_annual_real <= 0.0 || wealth <= 0.0 {
        return Ok(None);
    }
    let default_anc = default_mortality_anchors();
    let anc = anchors.unwrap_or(&default_anc);

    let bridge_years = params.ss_start_age - params.purchase_age;
    let bridge_annual_real = params.target_annual_spending.min(params.ss_annual_real);

    let tips_pv = tips_ladder_pv_factor(bridge_years, params.real_rate)?;
    let tips_payout_rate = 1.0 / tips_pv;
    let tips_cost = bridge_annual_real * tips_pv;

    let corp_pv = tips_ladder_pv_factor(bridge_years, params.real_rate + CORP_BRIDGE_SPREAD)?;
    let period_certain_rate = (1.0 - params.insurer_load) / corp_pv;
    let period_certain_cost = bridge_annual_real / period_certain_rate;

    let curve_ann = survival_curve_with_anchors(
        params.purchase_age,
        params.sex,
        MortalityBasis::Annuitant,
        1.0,
        anc,
    )?;
    let disc_base = 1.0 + params.real_rate;
    let by_usize = usize::from(bridge_years);
    let temp_life_pv: f64 = (0..by_usize)
        .map(|t| curve_ann.mid_year_survival[t] * disc_base.powf(-(t as f64 + HALF_YEAR)))
        .sum();
    let temp_life_gross_rate = 1.0 / temp_life_pv;
    let temp_life_net_rate = (1.0 - params.insurer_load) * temp_life_gross_rate;
    let temp_life_mort_bps = (temp_life_gross_rate - tips_payout_rate) * BPS_PER_UNIT;
    let temp_life_cum_mort = 1.0 - curve_ann.survival[by_usize];

    let remaining_wealth = (wealth - tips_cost).max(0.0);
    let bridge_share = (tips_cost / wealth).min(1.0);

    Ok(Some(EarlyRetirementBridge {
        purchase_age: params.purchase_age,
        ss_start_age: params.ss_start_age,
        bridge_years,
        bridge_annual_real,
        tips_bridge_cost: tips_cost,
        tips_bridge_payout_rate: tips_payout_rate,
        period_certain_spia_cost: period_certain_cost,
        period_certain_payout_rate: period_certain_rate,
        period_certain_cost_diff: period_certain_cost - tips_cost,
        period_certain_mortality_credit_bps: 0.0,
        temp_life_gross_payout_rate: temp_life_gross_rate,
        temp_life_net_payout_rate: temp_life_net_rate,
        temp_life_mortality_credit_bps: temp_life_mort_bps,
        temp_life_cum_mortality_prob: temp_life_cum_mort,
        remaining_investable_wealth: remaining_wealth,
        bridge_share_of_wealth: bridge_share,
    }))
}

fn ss_pv_at_62(
    curve_62: &SurvivalCurve,
    claim_age: u16,
    annual_benefit: f64,
    real_rate: f64,
) -> f64 {
    let start_offset = usize::from(claim_age - SS_EARLY_AGE);
    let disc_base = 1.0 + real_rate;
    (start_offset..curve_62.mid_year_survival.len())
        .map(|t| {
            curve_62.mid_year_survival[t] * annual_benefit * disc_base.powf(-(t as f64 + HALF_YEAR))
        })
        .sum()
}

fn ss_delay_mwr_67_to_70(curve_67: &SurvivalCurve, real_rate: f64) -> f64 {
    let disc_base = 1.0 + real_rate;
    let by = usize::from(SS_BRIDGE_YEARS);
    let pv_foregone: f64 = (0..by)
        .map(|t| curve_67.mid_year_survival[t] * disc_base.powf(-(t as f64 + HALF_YEAR)))
        .sum();
    let extra_factor = SS_FACTOR_70 - SS_FACTOR_67;
    let pv_gain: f64 = (by..curve_67.mid_year_survival.len())
        .map(|t| {
            curve_67.mid_year_survival[t] * extra_factor * disc_base.powf(-(t as f64 + HALF_YEAR))
        })
        .sum();
    pv_gain / pv_foregone
}

/// Evaluate Study 03's Social Security claiming (62 / 67 / 70) & 67->70 bridge vs. private SPIAs.
pub fn evaluate_study_ss_bridge(
    pia_annual_real: f64,
    real_rate: f64,
    inflation_rate: f64,
    insurer_load: f64,
    anchors: Option<&MortalityAnchors>,
) -> Result<StudySsBridgeResult, EngineError> {
    let default_anc = default_mortality_anchors();
    let anc = anchors.unwrap_or(&default_anc);

    let c62_pop = survival_curve_with_anchors(
        SS_EARLY_AGE,
        Sex::Unisex,
        MortalityBasis::GeneralPop,
        1.0,
        anc,
    )?;
    let c62_healthy = survival_curve_with_anchors(
        SS_EARLY_AGE,
        Sex::Unisex,
        MortalityBasis::GeneralPop,
        HEALTHY_BRIDGE_MULT,
        anc,
    )?;
    let c62_female = survival_curve_with_anchors(
        SS_EARLY_AGE,
        Sex::Female,
        MortalityBasis::GeneralPop,
        1.0,
        anc,
    )?;

    let mut options = Vec::with_capacity(3);
    for (age, factor) in [
        (SS_EARLY_AGE, SS_FACTOR_62),
        (SS_FRA_AGE, SS_FACTOR_67),
        (SS_MAX_DELAY_AGE, SS_FACTOR_70),
    ] {
        let annual = pia_annual_real * factor;
        options.push(StudySsClaimOption {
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

    let bridge_tips_cost = pia_annual_real * tips_ladder_pv_factor(SS_BRIDGE_YEARS, real_rate)?;
    let extra_annual = (SS_FACTOR_70 - SS_FACTOR_67) * pia_annual_real;
    let rate_on_bridge_67 = extra_annual / bridge_tips_cost;
    let rate_immediate_70 =
        extra_annual / (bridge_tips_cost * (1.0 + real_rate).powi(i32::from(SS_BRIDGE_YEARS)));

    let base_70 = SpiaParams {
        purchase_age: SS_MAX_DELAY_AGE,
        sex: Sex::Unisex,
        real_rate,
        inflation_rate,
        insurer_load,
        cola_mode: ColaMode::RealCpi,
        health_multiplier: 1.0,
        ..SpiaParams::default()
    };
    let p70_real_pop = price_spia_with_anchors(&base_70, anc)?;
    let p70_real_healthy = price_spia_with_anchors(
        &SpiaParams {
            health_multiplier: HEALTHY_BRIDGE_MULT,
            ..base_70.clone()
        },
        anc,
    )?;
    let p70_nom = price_spia_with_anchors(
        &SpiaParams {
            cola_mode: ColaMode::Nominal,
            ..base_70
        },
        anc,
    )?;

    let c67_pop = survival_curve_with_anchors(
        SS_FRA_AGE,
        Sex::Unisex,
        MortalityBasis::GeneralPop,
        1.0,
        anc,
    )?;
    let c67_healthy = survival_curve_with_anchors(
        SS_FRA_AGE,
        Sex::Unisex,
        MortalityBasis::GeneralPop,
        HEALTHY_BRIDGE_MULT,
        anc,
    )?;
    let c67_female = survival_curve_with_anchors(
        SS_FRA_AGE,
        Sex::Female,
        MortalityBasis::GeneralPop,
        1.0,
        anc,
    )?;

    let be_real = f64::from(SS_MAX_DELAY_AGE)
        + (f64::from(SS_BRIDGE_YEARS) * SS_FACTOR_67) / (SS_FACTOR_70 - SS_FACTOR_67);
    let disc_base = 1.0 + real_rate;
    let mut cum_gain_pv = 0.0;
    let mut be_pv = f64::from(SS_MAX_DELAY_AGE + 45);
    for t in usize::from(SS_BRIDGE_YEARS)..c67_pop.mid_year_survival.len() {
        let step_pv = extra_annual * disc_base.powf(-(t as f64 + HALF_YEAR));
        if cum_gain_pv + step_pv >= bridge_tips_cost {
            be_pv = f64::from(SS_FRA_AGE) + t as f64 + (bridge_tips_cost - cum_gain_pv) / step_pv;
            break;
        }
        cum_gain_pv += step_pv;
    }

    Ok(StudySsBridgeResult {
        pia_annual_real,
        real_rate,
        insurer_load,
        claiming_options: options,
        bridge_tips_cost_at_67: bridge_tips_cost,
        extra_annual_real_benefit: extra_annual,
        implied_real_payout_rate_on_bridge_67: rate_on_bridge_67,
        implied_immediate_real_payout_rate_at_70: rate_immediate_70,
        private_real_spia_payout_rate_at_70: p70_real_pop.market_payout_rate,
        private_nominal_spia_payout_rate_at_70: p70_nom.market_payout_rate,
        mwr_delay_general_pop: ss_delay_mwr_67_to_70(&c67_pop, real_rate),
        mwr_delay_healthy: ss_delay_mwr_67_to_70(&c67_healthy, real_rate),
        mwr_delay_female: ss_delay_mwr_67_to_70(&c67_female, real_rate),
        mwr_private_real_spia_general_pop: p70_real_pop.mwr_buyer,
        mwr_private_real_spia_healthy: p70_real_healthy.mwr_buyer,
        breakeven_age_real: be_real,
        breakeven_age_pv: be_pv,
    })
}
