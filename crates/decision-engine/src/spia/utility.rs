//! Pure target-anchored CRRA & risk-neutral utility, multi-account lifecycle context, and path scoring.
//! Mirrors Python `spia_annuities/utility.py` to `< 1e-12`.

use crate::error::EngineError;
use crate::mortality::survival_curve_with_anchors;
use crate::spia::pricing::{
    build_infl_regime_spia_paths, price_spia_with_anchors, real_payout_path_per_dollar,
    ss_flow_schedule, SpiaParams, SpiaPricing,
};
use crate::spia::tax_location::{
    build_portfolio_tax_context, LiquidBucketProfile, PortfolioTaxContext, SpiaContractTaxInput,
    HALF_YEAR, RISK_NEUTRAL_EPS,
};
use crate::types::{MortalityAnchors, MortalityBasis, SurvivalCurve};

pub const CRRA_SCALE_DOLLARS: f64 = 50_000.0;
pub const LOG_GAMMA_EPS: f64 = 1e-6;
pub const SHORTFALL_GAMMA_MULT: f64 = 1.25;
pub const SURPLUS_GAMMA_MULT: f64 = 2.00;
pub const MIN_EULER_GAMMA: f64 = 0.5;
pub const RISK_NEUTRAL_BEQUEST_SCALE: f64 = 0.10;
pub const BEQUEST_ANNUITY_YEARS: f64 = 10.0;
pub const BEQUEST_FLOOR_MIN: f64 = 15_000.0;
pub const BEQUEST_FLOOR_SHARE: f64 = 0.35;
pub const SUBSISTENCE_MIN: f64 = 6_000.0;
pub const SUBSISTENCE_SS_SHARE: f64 = 0.25;
pub const LTC_SHOCK_MIN_AGE: u16 = 82;
pub const LTC_SHOCK_OFFSET: u16 = 17;
pub const LTC_SHOCK_MAX_AGE: u16 = 92;
pub const LTC_SHORTFALL_SPREAD_YEARS: usize = 3;
pub const EULER_ZERO_EPS: f64 = 1e-12;

/// After-tax consumption, gross liquid wealth, and expected utility for a single allocation.
#[derive(Debug, Clone, PartialEq)]
pub struct PathResult {
    pub utility: f64,
    pub consumption: Vec<f64>,
    pub liquid_wealth: Vec<f64>,
    pub expected_bequest: f64,
    pub depletion_age: Option<u16>,
}

/// Discount and survival-tilt vectors for a specific liquid certainty-equivalent real return.
#[derive(Debug, Clone)]
pub struct EulerVectors {
    pub disc_liq: f64,
    pub liq_disc_factors: Vec<f64>,
    pub s_tilt: Vec<f64>,
    pub tilts_up: Vec<f64>,
    pub tilts_down: Vec<f64>,
    pub df_sum: f64,
}

/// Precomputed time vectors for fast, exact multi-account after-tax lifecycle evaluation.
#[derive(Debug, Clone)]
pub struct LifecycleContext {
    pub params: SpiaParams,
    pub total_wealth: f64,
    pub pricing: SpiaPricing,
    pub curve: SurvivalCurve,
    pub mid_year_survival: Vec<f64>,
    pub death_probs: Vec<f64>,
    pub portfolio_tax: PortfolioTaxContext,
    pub ss_flows: Vec<f64>,
    pub disc_factors: Vec<f64>,
    pub beta_pows: Vec<f64>,
    pub s_eff: Vec<f64>,
    pub inv_g_up: f64,
    pub inv_g_down: f64,
    pub base_euler: EulerVectors,
    pub unit_spia: Vec<f64>,
    pub unit_spia_infl_regimes: Vec<Vec<f64>>,
    pub bequest_ref: f64,
    pub shock_idx: usize,
}

/// Bundled path arrays for clean, low-arity after-tax lifecycle scoring.
pub struct PathScoreInput<'a> {
    pub cons: &'a [f64],
    pub b_draw_gross: &'a [f64],
    pub reserve_wealth_gross: f64,
    pub guar_pvs: &'a [f64],
    pub liquid_profile: LiquidBucketProfile,
    pub spia_flows_net: Option<&'a [f64]>,
}

/// Continuous scale-normalized CRRA utility `((x^(1-g)-1)/(1-g))`, smoothly spanning `g=0` and `g=1`.
#[must_use]
pub fn crra_utility(amount: f64, gamma: f64, scale: f64) -> f64 {
    let scaled = amount.max(1.0) / scale.max(1.0);
    if (gamma - 1.0).abs() < LOG_GAMMA_EPS {
        scaled.ln()
    } else {
        let one_minus_g = 1.0 - gamma;
        (scaled.powf(one_minus_g) - 1.0) / one_minus_g
    }
}

/// C1 target-anchored utility with exact linear risk-neutral limit (`gamma < 0.05`).
#[must_use]
pub fn spending_utility(amount: f64, target_spending: f64, gamma: f64) -> f64 {
    let target = target_spending.max(1.0);
    let ratio = amount.max(1.0) / target;
    if gamma < RISK_NEUTRAL_EPS {
        return ratio - 1.0;
    }
    let g_eff = if ratio < 1.0 {
        gamma * SHORTFALL_GAMMA_MULT
    } else {
        gamma * SURPLUS_GAMMA_MULT
    };
    crra_utility(amount, g_eff, target)
}

/// Build exact Merton-Yaari Euler consumption tilt vectors for a liquid certainty-equivalent return.
#[must_use]
pub fn build_euler_vectors(
    s_eff: &[f64],
    real_rate: f64,
    liquid_ce_return: f64,
    target_spending: f64,
    inv_g_up: f64,
    inv_g_down: f64,
) -> EulerVectors {
    let n = s_eff.len();
    let beta = 1.0 / (1.0 + real_rate);
    let disc_liq = 1.0 + liquid_ce_return;
    let mut s_tilt = Vec::with_capacity(n);
    let mut liq_df = Vec::with_capacity(n);
    let mut tilts_up = Vec::with_capacity(n);
    let mut tilts_down = Vec::with_capacity(n);
    let mut df_sum = 0.0;
    for (t, &s) in s_eff.iter().enumerate() {
        let st = s * (beta * disc_liq).powi(t as i32);
        let df = disc_liq.powf(-(t as f64 + HALF_YEAR));
        s_tilt.push(st);
        liq_df.push(df);
        tilts_up.push(if st > EULER_ZERO_EPS {
            target_spending * st.powf(inv_g_up)
        } else {
            0.0
        });
        tilts_down.push(if st > EULER_ZERO_EPS {
            target_spending * st.powf(inv_g_down)
        } else {
            0.0
        });
        df_sum += df * s;
    }
    EulerVectors {
        disc_liq,
        liq_disc_factors: liq_df,
        s_tilt,
        tilts_up,
        tilts_down,
        df_sum,
    }
}

/// Precompute discount, survival, 3-bucket tax factors, Social Security, and unit-SPIA vectors.
pub fn build_lifecycle_context(
    params: &SpiaParams,
    pricing: Option<&SpiaPricing>,
    anchors: &MortalityAnchors,
    allow_liquid_equities: bool,
) -> Result<LifecycleContext, EngineError> {
    let pr = match pricing {
        Some(p) => p.clone(),
        None => price_spia_with_anchors(params, anchors)?,
    };
    let mut resolved_params = params.clone();
    if resolved_params.tax_config.is_some() {
        resolved_params.marginal_tax_rate = resolved_params.resolved_marginal_tax_rate(None, 0.0);
    }
    let curve = survival_curve_with_anchors(
        resolved_params.purchase_age,
        resolved_params.sex,
        MortalityBasis::GeneralPop,
        resolved_params.health_multiplier,
        anchors,
    )?;
    let n = curve.mid_year_survival.len();
    let ss_flows = ss_flow_schedule(
        resolved_params.purchase_age,
        resolved_params.ss_start_age,
        resolved_params.ss_annual_real,
        n,
    );
    Ok(build_lifecycle_context_custom(
        &resolved_params,
        pr,
        curve.clone(),
        curve.mid_year_survival,
        curve.death_probs,
        ss_flows,
        allow_liquid_equities,
    ))
}

/// Build a `LifecycleContext` with custom survival/death/SS schedules (shared by single-life & couples).
#[must_use]
pub fn build_lifecycle_context_custom(
    params: &SpiaParams,
    pricing: SpiaPricing,
    curve: SurvivalCurve,
    mid_year_survival: Vec<f64>,
    death_probs: Vec<f64>,
    ss_flows: Vec<f64>,
    allow_liquid_equities: bool,
) -> LifecycleContext {
    let n = mid_year_survival.len();
    let unit_spia = real_payout_path_per_dollar(
        n,
        pricing.market_payout_rate,
        params.cola_mode,
        params.inflation_rate,
    );
    let contract = SpiaContractTaxInput {
        real_rate: params.real_rate,
        risk_aversion: params.risk_aversion,
        market_payout_rate: pricing.market_payout_rate,
        life_expectancy_annuitant: pricing.life_expectancy_annuitant,
        period_certain_years: params.period_certain_years,
        mid_year_survival: &mid_year_survival,
        unit_spia: &unit_spia,
    };
    let portfolio_tax = build_portfolio_tax_context(
        params.balances(),
        params.marginal_tax_rate,
        params.embedded_gain_share,
        &contract,
        allow_liquid_equities,
    );
    let unit_spia_infl_regimes = build_infl_regime_spia_paths(
        params.cola_mode,
        params.inflation_rate,
        pricing.market_payout_rate,
        n,
    );
    let disc_real = 1.0 + params.real_rate;
    let beta = 1.0 / disc_real;
    let eff_g = params.risk_aversion.max(MIN_EULER_GAMMA);
    let inv_g_up = 1.0 / (eff_g * SURPLUS_GAMMA_MULT);
    let inv_g_down = 1.0 / (eff_g * SHORTFALL_GAMMA_MULT);
    let s_eff: Vec<f64> = mid_year_survival.iter().map(|&s| s.max(0.0)).collect();
    let base_euler = build_euler_vectors(
        &s_eff,
        params.real_rate,
        portfolio_tax.base_liquid.liquid_ce_real_return,
        params.target_annual_spending,
        inv_g_up,
        inv_g_down,
    );
    let shock_age =
        (params.purchase_age + LTC_SHOCK_OFFSET).clamp(LTC_SHOCK_MIN_AGE, LTC_SHOCK_MAX_AGE);
    let shock_idx =
        usize::from(shock_age.saturating_sub(params.purchase_age)).min(n.saturating_sub(1));
    let target = params.target_annual_spending;
    LifecycleContext {
        total_wealth: params.total_wealth(),
        params: params.clone(),
        pricing,
        curve,
        mid_year_survival,
        death_probs,
        portfolio_tax,
        ss_flows,
        disc_factors: (0..n)
            .map(|t| disc_real.powf(-(t as f64 + HALF_YEAR)))
            .collect(),
        beta_pows: (0..n).map(|t| beta.powi(t as i32)).collect(),
        s_eff,
        inv_g_up,
        inv_g_down,
        base_euler,
        unit_spia,
        unit_spia_infl_regimes,
        bequest_ref: BEQUEST_FLOOR_MIN.max(BEQUEST_FLOOR_SHARE * target),
        shock_idx,
    }
}

#[inline]
fn crra_scalar(scaled: f64, one_minus_g: f64) -> f64 {
    if one_minus_g.abs() < LOG_GAMMA_EPS {
        scaled.ln()
    } else {
        (scaled.powf(one_minus_g) - 1.0) / one_minus_g
    }
}

fn branch_expected_utility(
    ctx: &LifecycleContext,
    c_arr: &[f64],
    b_gross_arr: &[f64],
    guar_pvs: &[f64],
    beq_net: f64,
) -> (f64, f64) {
    let gamma = ctx.params.risk_aversion;
    let kappa = ctx.params.bequest_strength;
    let inv_t = 1.0 / ctx.params.target_annual_spending.max(1.0);
    let (mut u_tot, mut exp_beq) = (0.0, 0.0);

    if gamma < RISK_NEUTRAL_EPS {
        let est_w = 1.0 + RISK_NEUTRAL_BEQUEST_SCALE * kappa;
        for (t, &c_val) in c_arr.iter().enumerate() {
            let estate = b_gross_arr[t] * beq_net + guar_pvs[t];
            exp_beq += ctx.death_probs[t] * estate;
            u_tot += ctx.disc_factors[t] * ctx.mid_year_survival[t] * c_val * inv_t
                + ctx.beta_pows[t] * ctx.death_probs[t] * est_w * estate * inv_t;
        }
        return (u_tot, exp_beq);
    }

    let om_dn = 1.0 - gamma * SHORTFALL_GAMMA_MULT;
    let om_up = 1.0 - gamma * SURPLUS_GAMMA_MULT;
    let om_b = 1.0 - gamma;
    for (t, &c_val) in c_arr.iter().enumerate() {
        let ratio = c_val.max(1.0) * inv_t;
        u_tot += ctx.beta_pows[t]
            * ctx.mid_year_survival[t]
            * crra_scalar(ratio, if ratio < 1.0 { om_dn } else { om_up });
        let estate = b_gross_arr[t] * beq_net + guar_pvs[t];
        exp_beq += ctx.death_probs[t] * estate;
        if kappa > 0.0 {
            let b_val = estate / BEQUEST_ANNUITY_YEARS + ctx.bequest_ref;
            u_tot += ctx.beta_pows[t]
                * ctx.death_probs[t]
                * kappa
                * crra_scalar(b_val.max(1.0) * inv_t, om_b);
        }
    }
    (u_tot, exp_beq)
}

/// Compute expected lifetime utility (including after-tax LTC care bill) and after-tax `E[bequest]`.
#[must_use]
pub fn score_lifecycle_path(ctx: &LifecycleContext, inp: &PathScoreInput<'_>) -> (f64, f64) {
    let liq = inp.liquid_profile;
    let base_b: Vec<f64> = inp
        .b_draw_gross
        .iter()
        .map(|&v| inp.reserve_wealth_gross + v)
        .collect();
    let (u_base, beq_base) =
        branch_expected_utility(ctx, inp.cons, &base_b, inp.guar_pvs, liq.bequest_net_factor);
    let ltc_prob = ctx.params.ltc_shock_prob;
    let shock_cost = ctx.params.ltc_shock_cost;
    if ltc_prob <= 0.0 || shock_cost <= 0.0 {
        return (u_base, beq_base);
    }

    let n = inp.cons.len();
    let t_s = ctx.shock_idx;
    let w_net = liq.withdrawal_net_factor;
    let r_res = liq.reserve_real_return;
    let gross_shock = shock_cost / w_net;
    let mut c_shock = inp.cons.to_vec();
    let mut b_shock = base_b.clone();
    let avail_gross = base_b[t_s];
    let res_inc_net = r_res * inp.reserve_wealth_gross * w_net;

    if avail_gross >= gross_shock {
        let rem_res = (inp.reserve_wealth_gross - gross_shock).max(0.0);
        let res_used = inp.reserve_wealth_gross - rem_res;
        let draw_scale = if inp.b_draw_gross[t_s] > 1.0 {
            ((inp.b_draw_gross[t_s] - (gross_shock - res_used)) / inp.b_draw_gross[t_s]).max(0.0)
        } else {
            1.0
        };
        for t in t_s..n {
            let spia_t = inp.spia_flows_net.map_or(0.0, |s| s[t]);
            let guar_t = ctx.ss_flows[t] + spia_t;
            let c_min = SUBSISTENCE_MIN.max(SUBSISTENCE_SS_SHARE * ctx.ss_flows[t]);
            let draw_t = (inp.cons[t] - (guar_t + res_inc_net)).max(0.0);
            b_shock[t] = rem_res + inp.b_draw_gross[t] * draw_scale;
            c_shock[t] = c_min.max(guar_t + r_res * rem_res * w_net + draw_scale * draw_t);
        }
    } else {
        let annual_hit = (shock_cost - avail_gross * w_net) / LTC_SHORTFALL_SPREAD_YEARS as f64;
        for t in t_s..n {
            let spia_t = inp.spia_flows_net.map_or(0.0, |s| s[t]);
            let c_min = SUBSISTENCE_MIN.max(SUBSISTENCE_SS_SHARE * ctx.ss_flows[t]);
            b_shock[t] = 0.0;
            let extra = if t < t_s + LTC_SHORTFALL_SPREAD_YEARS {
                annual_hit
            } else {
                0.0
            };
            c_shock[t] = c_min.max(ctx.ss_flows[t] + spia_t - extra);
        }
    }

    let (u_shock, beq_shock) = branch_expected_utility(
        ctx,
        &c_shock,
        &b_shock,
        inp.guar_pvs,
        liq.bequest_net_factor,
    );
    (
        (1.0 - ltc_prob) * u_base + ltc_prob * u_shock,
        (1.0 - ltc_prob) * beq_base + ltc_prob * beq_shock,
    )
}
