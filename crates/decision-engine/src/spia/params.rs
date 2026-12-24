//! Multi-account SPIA parameter contract, validation bounds, and optional progressive-tax resolver.

use serde::{Deserialize, Serialize};

use crate::error::EngineError;
use crate::mortality::{
    MAX_HEALTH_MULT, MAX_PERIOD_CERTAIN, MAX_PURCHASE_AGE, MIN_HEALTH_MULT, MIN_TABLE_AGE,
};
use crate::spia::tax_location::{
    MAX_EMBEDDED_GAIN_SHARE, MAX_MARGINAL_TAX_RATE, MIN_EMBEDDED_GAIN_SHARE, MIN_MARGINAL_TAX_RATE,
};
#[cfg(feature = "planning")]
use crate::tax::solver::{compute_annual_tax_core, AnnualTaxInput};
use crate::types::{AccountBalances, AccountType, ColaMode, Sex};
#[cfg(feature = "planning")]
use crate::types::{TaxConfig, TaxRegimeMode, ZERO_BAL_EPS};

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
#[serde(rename_all = "camelCase")]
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
    /// Optional full progressive federal + 2026 state tax configuration (available under `planning`).
    #[cfg(feature = "planning")]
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
            #[cfg(feature = "planning")]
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

    /// Whether a progressive/flat `TaxConfig` override is attached (always `false` in lean `studies` builds).
    #[must_use]
    pub fn has_tax_config(&self) -> bool {
        #[cfg(feature = "planning")]
        {
            self.tax_config.is_some()
        }
        #[cfg(not(feature = "planning"))]
        {
            false
        }
    }

    /// Resolves the effective marginal federal + state income tax rate on retirement ordinary
    /// withdrawals/annuity payouts.
    #[cfg(feature = "planning")]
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

    /// Lean `studies`-only marginal rate resolver (returns `self.marginal_tax_rate` verbatim).
    #[cfg(not(feature = "planning"))]
    #[must_use]
    pub fn resolved_marginal_tax_rate(
        &self,
        _partner_age: Option<u16>,
        _partner_ss_annual: f64,
    ) -> f64 {
        self.marginal_tax_rate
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
        let (mtr_min, mtr_max) = if self.has_tax_config() {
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

    /// Strict validation matching Study 03 benchmark preconditions (requires `wealth >= $100k`).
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
