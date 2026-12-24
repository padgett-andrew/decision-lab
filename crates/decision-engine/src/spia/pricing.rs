//! Pure actuarial SPIA pricing, Money's Worth Ratio decomposition, and matched TIPS bond ladder.

use serde::{Deserialize, Serialize};

use crate::error::EngineError;
use crate::mortality::{
    default_mortality_anchors, single_annuity_pv_factor, survival_curve_with_anchors,
    survival_prob_at_age,
};
pub use crate::spia::params::{
    SpiaParams, MAX_BEQUEST_STRENGTH, MAX_INFLATION, MAX_INSURER_LOAD, MAX_LTC_SHOCK_COST,
    MAX_LTC_SHOCK_PROB, MAX_PLANNING_AGE, MAX_REAL_RATE, MAX_RISK_AVERSION, MAX_SS_ANNUAL_REAL,
    MAX_SS_START_AGE, MAX_TARGET_SPENDING, MAX_WEALTH, MIN_INFLATION, MIN_PLANNING_AGE,
    MIN_REAL_RATE, MIN_RISK_AVERSION, MIN_SS_START_AGE, MIN_TARGET_SPENDING, MIN_WEALTH,
};
use crate::spia::tax_location::{
    build_portfolio_tax_context, SpiaContractTaxInput, HALF_YEAR, UNIT_PREMIUM,
};
use crate::types::{
    AccountType, ColaMode, MortalityAnchors, MortalityBasis, SurvivalCurve, ZERO_BAL_EPS,
};

/// Complete 32-field SPIA pricing result (29 bundle fields + 3 WASM fields per `#5` section 1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct SpiaPricing {
    pub fair_payout_rate_general_pop: f64,
    pub fair_payout_rate_annuitant: f64,
    pub market_payout_rate: f64,
    pub annual_initial_income_per_100k: f64,
    pub tips_ladder_payout_rate: f64,
    pub mortality_credit_rate_boost: f64,
    pub mortality_credit_annual_dollars: f64,
    pub mwr_actuarially_fair: f64,
    pub mwr_annuitant: f64,
    pub mwr_general_pop: f64,
    pub mwr_buyer: f64,
    pub load_wedge: f64,
    pub adverse_selection_wedge: f64,
    pub health_selection_edge: f64,
    pub breakeven_real_age: f64,
    pub breakeven_pv_age: f64,
    pub prob_beat_breakeven_pv: f64,
    pub life_expectancy_buyer: f64,
    pub life_expectancy_general_pop: f64,
    pub life_expectancy_annuitant: f64,
    pub prob_survive_85: f64,
    pub prob_survive_90: f64,
    pub prob_survive_95: f64,
    pub after_tax_mwr_buyer: f64,
    pub after_tax_mwr_general_pop: f64,
    pub after_tax_breakeven_pv_age: Option<f64>,
    pub exclusion_ratio: f64,
    pub basis_recovery_years: u16,
    pub upfront_tax_rate: f64,
    pub taxable_upfront_rate: f64,
    pub ltcg_rate: f64,
    pub tax_summary_note: String,
}

/// Real Social Security benefit schedule: 0 before `ss_start_age`, then `ss_annual_real`.
#[must_use]
pub fn ss_flow_schedule(
    purchase_age: u16,
    ss_start_age: u16,
    ss_annual_real: f64,
    n_years: usize,
) -> Vec<f64> {
    (0..n_years)
        .map(|t| {
            if usize::from(purchase_age) + t >= usize::from(ss_start_age) {
                ss_annual_real
            } else {
                0.0
            }
        })
        .collect()
}

/// Real annual SPIA income per $1 of premium for year offsets `t = 0..n_years`.
#[must_use]
pub fn real_payout_path_per_dollar(
    n_years: usize,
    market_payout_rate: f64,
    cola_mode: ColaMode,
    inflation_rate: f64,
) -> Vec<f64> {
    let cola = cola_mode.effective_cola_rate(inflation_rate);
    let real_growth = (1.0 + cola) / (1.0 + inflation_rate);
    (0..n_years)
        .map(|t| market_payout_rate * real_growth.powi(t as i32))
        .collect()
}

/// Build 3-point symmetric inflation-regime SPIA payout paths for nominal/fixed-COLA contracts.
#[must_use]
pub fn build_infl_regime_spia_paths(
    cola_mode: ColaMode,
    inflation_rate: f64,
    market_rate: f64,
    n_years: usize,
) -> Vec<Vec<f64>> {
    if cola_mode == ColaMode::RealCpi || inflation_rate <= 0.0 {
        return Vec::new();
    }
    let cola = cola_mode.effective_cola_rate(inflation_rate);
    let sigma = 0.025 * (inflation_rate / 0.0225).min(1.5);
    let states = [
        (inflation_rate - sigma).max(0.0),
        inflation_rate,
        inflation_rate + sigma,
    ];
    states
        .iter()
        .map(|&pi_r| {
            let ratio = (1.0 + cola) / (1.0 + pi_r);
            (0..n_years)
                .map(|t| market_rate * ratio.powi(t as i32))
                .collect()
        })
        .collect()
}

/// Present value at year `t` of remaining period-certain SPIA payments passing to estate on death.
#[must_use]
pub fn remaining_guarantee_pvs(
    spia_flows: &[f64],
    period_certain_years: u16,
    real_rate: f64,
) -> Vec<f64> {
    let n = spia_flows.len();
    let mut out = vec![0.0; n];
    let pc = usize::from(period_certain_years);
    if pc == 0 {
        return out;
    }
    let disc = 1.0 + real_rate;
    let limit = pc.min(n);
    for (t, slot) in out.iter_mut().enumerate().take(limit) {
        let mut pv = 0.0;
        for (k, &flow) in spia_flows.iter().enumerate().take(limit).skip(t + 1) {
            pv += flow * disc.powf(-((k - t) as f64 + HALF_YEAR));
        }
        *slot = pv;
    }
    out
}

/// Exact mid-year present value of a constant $1/yr riskless real TIPS ladder over `years`.
pub fn tips_ladder_pv_factor(years: u16, real_rate: f64) -> Result<f64, EngineError> {
    if years == 0 {
        return Err(EngineError::int_out_of_range("years", 0, 1, 100));
    }
    let disc_base = 1.0 + real_rate;
    Ok((0..usize::from(years))
        .map(|t| disc_base.powf(-(t as f64 + HALF_YEAR)))
        .sum())
}

pub(crate) fn breakeven_age(
    purchase_age: u16,
    cola_mode: ColaMode,
    inflation_rate: f64,
    real_rate: f64,
    market_payout_rate: f64,
    discounted: bool,
    max_years: usize,
) -> f64 {
    let cola = cola_mode.effective_cola_rate(inflation_rate);
    let real_growth = (1.0 + cola) / (1.0 + inflation_rate);
    let disc_base = 1.0 + real_rate;
    let mut cumulative = 0.0;
    for t in 0..max_years {
        let mut flow = market_payout_rate * real_growth.powi(t as i32);
        if discounted {
            flow *= disc_base.powf(-(t as f64 + HALF_YEAR));
        }
        let next_cum = cumulative + flow;
        if next_cum >= 1.0 {
            let frac = if flow > 0.0 {
                (1.0 - cumulative) / flow
            } else {
                0.0
            };
            return f64::from(purchase_age) + t as f64 + frac;
        }
        cumulative = next_cum;
    }
    f64::from(purchase_age) + max_years as f64
}

pub(crate) fn after_tax_breakeven_pv_age(
    purchase_age: u16,
    marginal_tax_rate: f64,
    real_rate: f64,
    primary_account: AccountType,
    unit_spia: &[f64],
    net_factors: &[f64],
) -> Option<f64> {
    let net_outlay = if primary_account == AccountType::TraditionalIra {
        (1.0 - marginal_tax_rate).max(ZERO_BAL_EPS)
    } else {
        1.0
    };
    let disc_base = 1.0 + real_rate;
    let mut cumulative = 0.0;
    for (t, (&u_t, &f_t)) in unit_spia.iter().zip(net_factors).enumerate() {
        let flow = u_t * f_t * disc_base.powf(-(t as f64 + HALF_YEAR));
        let next_cum = cumulative + flow;
        if next_cum >= net_outlay {
            let frac = if flow > 0.0 {
                (net_outlay - cumulative) / flow
            } else {
                0.0
            };
            return Some(f64::from(purchase_age) + t as f64 + frac);
        }
        cumulative = next_cum;
    }
    None
}

/// Price a single-life SPIA using default mortality anchors.
pub fn price_spia(params: &SpiaParams) -> Result<SpiaPricing, EngineError> {
    let anchors = default_mortality_anchors();
    price_spia_with_anchors(params, &anchors)
}

/// Price a single-life SPIA and decompose MWR into load, adverse selection, health edge, and taxes.
pub fn price_spia_with_anchors(
    params: &SpiaParams,
    anchors: &MortalityAnchors,
) -> Result<SpiaPricing, EngineError> {
    params.validate_interactive()?;
    let curve_pop = survival_curve_with_anchors(
        params.purchase_age,
        params.sex,
        MortalityBasis::GeneralPop,
        1.0,
        anchors,
    )?;
    let curve_ann = survival_curve_with_anchors(
        params.purchase_age,
        params.sex,
        MortalityBasis::Annuitant,
        1.0,
        anchors,
    )?;
    let curve_buyer = survival_curve_with_anchors(
        params.purchase_age,
        params.sex,
        MortalityBasis::GeneralPop,
        params.health_multiplier,
        anchors,
    )?;

    let pv = |c: &SurvivalCurve| {
        single_annuity_pv_factor(
            c,
            params.real_rate,
            params.inflation_rate,
            params.cola_mode,
            params.period_certain_years,
        )
    };
    let (pv_pop, pv_ann, pv_buyer) = (pv(&curve_pop)?, pv(&curve_ann)?, pv(&curve_buyer)?);

    let fair_pop = 1.0 / pv_pop;
    let fair_ann = 1.0 / pv_ann;
    let market_rate = (1.0 - params.insurer_load) * fair_ann;
    let tips_years = params
        .planning_age
        .saturating_sub(params.purchase_age)
        .max(1);
    let tips_rate = 1.0 / tips_ladder_pv_factor(tips_years, params.real_rate)?;
    let credit_boost = market_rate - tips_rate;
    let mwr_fair = 1.0;
    let mwr_ann = 1.0 - params.insurer_load;
    let mwr_pop = market_rate * pv_pop;
    let mwr_buyer = market_rate * pv_buyer;

    let n_years = curve_buyer.mid_year_survival.len();
    let unit_spia = real_payout_path_per_dollar(
        n_years,
        market_rate,
        params.cola_mode,
        params.inflation_rate,
    );
    let contract = SpiaContractTaxInput::from_single_curve(
        params.real_rate,
        params.risk_aversion,
        market_rate,
        curve_ann.life_expectancy,
        params.period_certain_years,
        &curve_buyer,
        &unit_spia,
    );
    let eff_marginal = params.resolved_marginal_tax_rate(None, 0.0);
    let tax_ctx = build_portfolio_tax_context(
        params.balances(),
        eff_marginal,
        params.embedded_gain_share,
        &contract,
        true,
    );
    let primary = params.balances().primary_account_type();
    let is_tax_primary = primary == AccountType::Taxable;
    let (primary_factors, after_tax_mwr_buyer) = match primary {
        AccountType::TraditionalIra => (&tax_ctx.trad_spia_net_factors, tax_ctx.mwr_after_tax_trad),
        AccountType::Taxable => (
            &tax_ctx.taxable_spia_net_factors,
            tax_ctx.mwr_after_tax_taxable,
        ),
        AccountType::RothIra => (&tax_ctx.roth_spia_net_factors, tax_ctx.mwr_after_tax_roth),
    };

    let disc_real = 1.0 + params.real_rate;
    let pc = usize::from(params.period_certain_years);
    let pv_after_tax_pop: f64 = (0..n_years)
        .map(|t| {
            let pay_prob = if t < pc {
                1.0
            } else {
                curve_pop.mid_year_survival[t]
            };
            pay_prob * unit_spia[t] * primary_factors[t] * disc_real.powf(-(t as f64 + HALF_YEAR))
        })
        .sum();
    let after_tax_mwr_general_pop = if primary == AccountType::TraditionalIra {
        pv_after_tax_pop / (1.0 - eff_marginal).max(ZERO_BAL_EPS)
    } else {
        pv_after_tax_pop
    };

    let be_real = breakeven_age(
        params.purchase_age,
        params.cola_mode,
        params.inflation_rate,
        params.real_rate,
        market_rate,
        false,
        n_years,
    );
    let be_pv = breakeven_age(
        params.purchase_age,
        params.cola_mode,
        params.inflation_rate,
        params.real_rate,
        market_rate,
        true,
        n_years,
    );
    let be_floor = be_pv.floor() as u16;
    let be_frac = be_pv - f64::from(be_floor);
    let prob_beat = (1.0 - be_frac) * survival_prob_at_age(&curve_buyer, be_floor)
        + be_frac * survival_prob_at_age(&curve_buyer, be_floor + 1);

    Ok(SpiaPricing {
        fair_payout_rate_general_pop: fair_pop,
        fair_payout_rate_annuitant: fair_ann,
        market_payout_rate: market_rate,
        annual_initial_income_per_100k: market_rate * UNIT_PREMIUM,
        tips_ladder_payout_rate: tips_rate,
        mortality_credit_rate_boost: credit_boost,
        mortality_credit_annual_dollars: credit_boost * params.total_wealth(),
        mwr_actuarially_fair: mwr_fair,
        mwr_annuitant: mwr_ann,
        mwr_general_pop: mwr_pop,
        mwr_buyer,
        load_wedge: mwr_ann - mwr_fair,
        adverse_selection_wedge: mwr_pop - mwr_ann,
        health_selection_edge: mwr_buyer - mwr_pop,
        breakeven_real_age: be_real,
        breakeven_pv_age: be_pv,
        prob_beat_breakeven_pv: prob_beat,
        life_expectancy_buyer: curve_buyer.life_expectancy,
        life_expectancy_general_pop: curve_pop.life_expectancy,
        life_expectancy_annuitant: curve_ann.life_expectancy,
        prob_survive_85: curve_buyer.prob_survive_85,
        prob_survive_90: curve_buyer.prob_survive_90,
        prob_survive_95: curve_buyer.prob_survive_95,
        after_tax_mwr_buyer,
        after_tax_mwr_general_pop,
        after_tax_breakeven_pv_age: after_tax_breakeven_pv_age(
            params.purchase_age,
            eff_marginal,
            params.real_rate,
            primary,
            &unit_spia,
            primary_factors,
        ),
        exclusion_ratio: if is_tax_primary {
            tax_ctx.exclusion_ratio
        } else {
            0.0
        },
        basis_recovery_years: if is_tax_primary {
            tax_ctx.basis_recovery_years
        } else {
            0
        },
        upfront_tax_rate: if is_tax_primary {
            tax_ctx.taxable_upfront_rate
        } else {
            0.0
        },
        taxable_upfront_rate: tax_ctx.taxable_upfront_rate,
        ltcg_rate: tax_ctx.ltcg_rate,
        tax_summary_note: tax_ctx.tax_summary_note,
    })
}
