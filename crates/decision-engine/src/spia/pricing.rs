//! Pure actuarial SPIA pricing, Money's Worth Ratio decomposition, and matched TIPS bond ladder.
//! Mirrors Python `spia_annuities/models.py` and `apadgett-com/src/scripts/spia-lab/pricing.ts`.

use serde::{Deserialize, Serialize};

use crate::error::EngineError;
use crate::mortality::{
    default_mortality_anchors, single_annuity_pv_factor, survival_curve_with_anchors,
    survival_prob_at_age, MAX_HEALTH_MULT, MAX_PERIOD_CERTAIN, MAX_PURCHASE_AGE, MIN_HEALTH_MULT,
    MIN_TABLE_AGE,
};
use crate::spia::tax_location::{
    build_portfolio_tax_context, SpiaContractTaxInput, HALF_YEAR, MAX_EMBEDDED_GAIN_SHARE,
    MAX_MARGINAL_TAX_RATE, MIN_EMBEDDED_GAIN_SHARE, MIN_MARGINAL_TAX_RATE, UNIT_PREMIUM,
};
use crate::tax::solver::{compute_annual_tax_core, AnnualTaxInput};
use crate::types::{
    AccountBalances, AccountType, ColaMode, MortalityAnchors, MortalityBasis, Sex, SurvivalCurve,
    TaxConfig, TaxRegimeMode, ZERO_BAL_EPS,
};

pub const MIN_WEALTH: f64 = 100_000.0;
pub const MAX_WEALTH: f64 = 10_000_000.0;
pub const MIN_TARGET_SPENDING: f64 = 25_000.0;
pub const MAX_TARGET_SPENDING: f64 = 300_000.0;
pub const MAX_SS_ANNUAL_REAL: f64 = 100_000.0;
pub const MIN_SS_START_AGE: u16 = 62;
pub const MAX_SS_START_AGE: u16 = 70;
pub const MIN_REAL_RATE: f64 = -0.01;
pub const MAX_REAL_RATE: f64 = 0.08;
pub const MIN_INFLATION: f64 = 0.0;
pub const MAX_INFLATION: f64 = 0.10;
pub const MAX_INSURER_LOAD: f64 = 0.20;
pub const MIN_RISK_AVERSION: f64 = 0.0;
pub const MAX_RISK_AVERSION: f64 = 8.0;
pub const MAX_BEQUEST_STRENGTH: f64 = 6.0;
pub const MAX_LTC_SHOCK_PROB: f64 = 0.80;
pub const MAX_LTC_SHOCK_COST: f64 = 500_000.0;
pub const MIN_PLANNING_AGE: u16 = 80;
pub const MAX_PLANNING_AGE: u16 = 110;

/// Complete parameter specification for a multi-account SPIA pricing & lifecycle decision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase", default)]
pub struct SpiaParams {
    pub purchase_age: u16,
    pub sex: Sex,
    pub traditional_balance: f64,
    pub taxable_balance: f64,
    pub roth_balance: f64,
    pub target_annual_spending: f64,
    pub ss_annual_real: f64,
    pub ss_start_age: u16,
    pub real_rate: f64,
    pub inflation_rate: f64,
    pub insurer_load: f64,
    pub cola_mode: ColaMode,
    pub period_certain_years: u16,
    pub health_multiplier: f64,
    pub risk_aversion: f64,
    pub bequest_strength: f64,
    pub ltc_shock_prob: f64,
    pub ltc_shock_cost: f64,
    pub planning_age: u16,
    pub marginal_tax_rate: f64,
    pub embedded_gain_share: f64,
    /// Optional full progressive federal + 2026 state tax configuration.
    /// When `Some` with `TaxRegimeMode::Progressive`, SPIA tax evaluation computes the
    /// effective federal + state marginal tax rate via `compute_annual_tax_core`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tax_config: Option<TaxConfig>,
}

impl Default for SpiaParams {
    fn default() -> Self {
        Self {
            purchase_age: 65,
            sex: Sex::Unisex,
            traditional_balance: 500_000.0,
            taxable_balance: 0.0,
            roth_balance: 0.0,
            target_annual_spending: 52_000.0,
            ss_annual_real: 28_000.0,
            ss_start_age: 65,
            real_rate: 0.02,
            inflation_rate: 0.0225,
            insurer_load: 0.05,
            cola_mode: ColaMode::RealCpi,
            period_certain_years: 0,
            health_multiplier: 1.0,
            risk_aversion: 3.0,
            bequest_strength: 0.0,
            ltc_shock_prob: 0.56,
            ltc_shock_cost: 125_000.0,
            planning_age: 95,
            marginal_tax_rate: 0.22,
            embedded_gain_share: 0.40,
            tax_config: None,
        }
    }
}

fn check_bound(name: &'static str, val: f64, lo: f64, hi: f64) -> Result<(), EngineError> {
    if !val.is_finite() || !(lo..=hi).contains(&val) {
        return Err(EngineError::out_of_range(name, val, lo, hi));
    }
    Ok(())
}

impl SpiaParams {
    #[must_use]
    pub fn total_wealth(&self) -> f64 {
        self.traditional_balance + self.taxable_balance + self.roth_balance
    }

    #[must_use]
    pub const fn balances(&self) -> AccountBalances {
        AccountBalances {
            traditional: self.traditional_balance,
            taxable: self.taxable_balance,
            roth: self.roth_balance,
        }
    }

    /// Return a copy concentrating all savings into a single tax location.
    #[must_use]
    pub fn with_single_account(&self, account_type: AccountType, wealth: Option<f64>) -> Self {
        let bal =
            AccountBalances::single(account_type, wealth.unwrap_or_else(|| self.total_wealth()));
        Self {
            traditional_balance: bal.traditional,
            taxable_balance: bal.taxable,
            roth_balance: bal.roth,
            ..self.clone()
        }
    }

    /// Resolves the effective marginal federal + state income tax rate on retirement ordinary
    /// withdrawals/annuity payouts.
    ///
    /// When `self.tax_config` is `Some` with `TaxRegimeMode::Progressive`, computes the true
    /// incremental federal + state (+ local) marginal rate via [`compute_annual_tax_core`] over a
    /// `$10,000` retirement-distribution slice. Otherwise returns `self.marginal_tax_rate` verbatim.
    #[must_use]
    pub fn resolved_marginal_tax_rate(
        &self,
        partner_age: Option<u16>,
        partner_ss_annual: f64,
    ) -> f64 {
        let Some(cfg) = self
            .tax_config
            .as_ref()
            .filter(|c| c.regime_mode == TaxRegimeMode::Progressive)
        else {
            return self.marginal_tax_rate;
        };
        const MARGINAL_PROBE: f64 = 10_000.0;
        let ss_gross = self.ss_annual_real.max(0.0) + partner_ss_annual.max(0.0);
        let wealth = self.total_wealth().max(0.0);
        let trad_share = if wealth > ZERO_BAL_EPS {
            (self.traditional_balance / wealth).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let base_ordinary = (self.target_annual_spending.max(0.0) - ss_gross)
            .max(wealth * 0.04 * trad_share)
            .max(0.0);
        let mut probe_cfg = cfg.clone();
        probe_cfg.include_irmaa = false;
        let t0 = compute_annual_tax_core(
            &AnnualTaxInput {
                ordinary_income: base_ordinary,
                ltcg_income: 0.0,
                ss_gross,
                other_net_investment_income: 0.0,
                primary_age: self.purchase_age,
                partner_age,
                irmaa_lookback_magi: None,
                retirement_ordinary_income: None,
            },
            &probe_cfg,
        );
        let t1 = compute_annual_tax_core(
            &AnnualTaxInput {
                ordinary_income: base_ordinary + MARGINAL_PROBE,
                ltcg_income: 0.0,
                ss_gross,
                other_net_investment_income: 0.0,
                primary_age: self.purchase_age,
                partner_age,
                irmaa_lookback_magi: None,
                retirement_ordinary_income: None,
            },
            &probe_cfg,
        );
        let eff = (t1.total_tax - t0.total_tax) / MARGINAL_PROBE;
        if eff.is_finite() {
            eff.clamp(0.0, 0.55)
        } else {
            self.marginal_tax_rate
        }
    }

    /// Validate parameters for interactive WASM use (allows `wealth >= 0` for zero-wealth guard).
    pub fn validate_interactive(&self) -> Result<(), EngineError> {
        if !(MIN_TABLE_AGE..=MAX_PURCHASE_AGE).contains(&self.purchase_age) {
            return Err(EngineError::int_out_of_range(
                "purchase_age",
                i64::from(self.purchase_age),
                i64::from(MIN_TABLE_AGE),
                i64::from(MAX_PURCHASE_AGE),
            ));
        }
        if !(MIN_SS_START_AGE..=MAX_SS_START_AGE).contains(&self.ss_start_age) {
            return Err(EngineError::int_out_of_range(
                "ss_start_age",
                i64::from(self.ss_start_age),
                i64::from(MIN_SS_START_AGE),
                i64::from(MAX_SS_START_AGE),
            ));
        }
        if self.period_certain_years > MAX_PERIOD_CERTAIN {
            return Err(EngineError::int_out_of_range(
                "period_certain_years",
                i64::from(self.period_certain_years),
                0,
                i64::from(MAX_PERIOD_CERTAIN),
            ));
        }
        check_bound(
            "traditional_balance",
            self.traditional_balance,
            0.0,
            MAX_WEALTH,
        )?;
        check_bound("taxable_balance", self.taxable_balance, 0.0, MAX_WEALTH)?;
        check_bound("roth_balance", self.roth_balance, 0.0, MAX_WEALTH)?;
        check_bound(
            "health_multiplier",
            self.health_multiplier,
            MIN_HEALTH_MULT,
            MAX_HEALTH_MULT,
        )?;
        check_bound("real_rate", self.real_rate, MIN_REAL_RATE, MAX_REAL_RATE)?;
        check_bound(
            "inflation_rate",
            self.inflation_rate,
            MIN_INFLATION,
            MAX_INFLATION,
        )?;
        check_bound("insurer_load", self.insurer_load, 0.0, MAX_INSURER_LOAD)?;
        check_bound(
            "risk_aversion",
            self.risk_aversion,
            MIN_RISK_AVERSION,
            MAX_RISK_AVERSION,
        )?;
        check_bound(
            "bequest_strength",
            self.bequest_strength,
            0.0,
            MAX_BEQUEST_STRENGTH,
        )?;
        check_bound(
            "ltc_shock_prob",
            self.ltc_shock_prob,
            0.0,
            MAX_LTC_SHOCK_PROB,
        )?;
        check_bound(
            "ltc_shock_cost",
            self.ltc_shock_cost,
            0.0,
            MAX_LTC_SHOCK_COST,
        )?;
        let (mtr_min, mtr_max) = if self.tax_config.is_some() {
            (0.0, 0.55)
        } else {
            (MIN_MARGINAL_TAX_RATE, MAX_MARGINAL_TAX_RATE)
        };
        check_bound(
            "marginal_tax_rate",
            self.marginal_tax_rate,
            mtr_min,
            mtr_max,
        )?;
        check_bound(
            "embedded_gain_share",
            self.embedded_gain_share,
            MIN_EMBEDDED_GAIN_SHARE,
            MAX_EMBEDDED_GAIN_SHARE,
        )?;
        Ok(())
    }

    /// Strict validation matching Python `SpiaParams.__post_init__` (requires `wealth >= $100k`).
    pub fn validate_strict(&self) -> Result<(), EngineError> {
        self.validate_interactive()?;
        if !(MIN_PLANNING_AGE..=MAX_PLANNING_AGE).contains(&self.planning_age)
            || self.planning_age <= self.purchase_age
        {
            return Err(EngineError::InvalidInput(format!(
                "planning_age ({}) must exceed purchase_age ({}) and lie in [{MIN_PLANNING_AGE}, {MAX_PLANNING_AGE}]",
                self.planning_age, self.purchase_age
            )));
        }
        check_bound("wealth", self.total_wealth(), MIN_WEALTH, MAX_WEALTH)?;
        check_bound(
            "target_annual_spending",
            self.target_annual_spending,
            MIN_TARGET_SPENDING,
            MAX_TARGET_SPENDING,
        )?;
        check_bound(
            "ss_annual_real",
            self.ss_annual_real,
            0.0,
            MAX_SS_ANNUAL_REAL,
        )?;
        Ok(())
    }
}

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
