//! Shared domain types for `decision-engine`.
//!
//! # Serialization Contract Discipline
//! - **String enums** serialize in `snake_case` matching both Draft 2020-12 JSON Schemas in
//!   `schemas/` and TypeScript union literals. `FilingStatus` and `TaxRegimeMode` also accept
//!   uppercase PostgreSQL aliases (`SINGLE`/`MFJ`, `PROGRESSIVE`/`FLAT`).
//! - **Static bundle wire types** (`MortalityAnchors`, and study bundles emitted by
//!   `decision-engine-cli`) use `snake_case` field names matching `schemas/*.v1.schema.json`.
//! - **Interactive runtime types** (`SurvivalCurve`, `JointSurvivalCurve`, `AccountBalances`,
//!   `TaxConfig`, `AdoptedStrategies`) use `camelCase` for zero-remapping WASM/TS interop.

use serde::{Deserialize, Serialize};

use crate::error::EngineError;

/// Fixed annual COLA rate for `ColaMode::Fixed3Pct`.
pub const FIXED_COLA_3PCT: f64 = 0.03;

/// Small epsilon used to treat floating-point dust as zero balance.
pub const ZERO_BAL_EPS: f64 = 1e-9;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Sex {
    Male,
    Female,
    #[default]
    Unisex,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum MortalityBasis {
    /// U.S. general population (SSA 2023 Period Life Table, 2026 Trustees Report).
    #[default]
    GeneralPop,
    /// Voluntary retail annuitant population (SOA 2012 IAM Basic, IDs 2581/2582).
    Annuitant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum SurvivorReductionRule {
    /// Standard U.S. retail SPIA J&S: 100% while both live, `survivor_pct` on either death.
    #[default]
    EitherDeath,
    /// Traditional pension J&S: 100% while primary lives, `survivor_pct` if only partner lives.
    PrimaryDeathOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ColaMode {
    #[default]
    RealCpi,
    Nominal,
    #[serde(rename = "fixed_3pct")]
    Fixed3Pct,
}

impl ColaMode {
    /// Contractual annual nominal growth rate of SPIA payments.
    #[must_use]
    pub const fn effective_cola_rate(self, inflation_rate: f64) -> f64 {
        match self {
            Self::RealCpi => inflation_rate,
            Self::Fixed3Pct => FIXED_COLA_3PCT,
            Self::Nominal => 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum AccountType {
    #[default]
    TraditionalIra,
    Taxable,
    RothIra,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum StrategyId {
    #[serde(rename = "equities_100")]
    Equities100,
    #[serde(rename = "self_insure_60_40")]
    SelfInsure6040,
    #[serde(rename = "pre_ss_bridge")]
    PreSsBridge,
    #[serde(rename = "tips_ladder")]
    TipsLadder,
    #[serde(rename = "optimal_partial_spia")]
    OptimalPartialSpia,
    #[serde(rename = "full_spia")]
    FullSpia,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum FilingStatus {
    #[default]
    #[serde(alias = "SINGLE")]
    Single,
    #[serde(alias = "MFJ", alias = "married_filing_jointly")]
    Mfj,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum TaxRegimeMode {
    #[default]
    #[serde(alias = "PROGRESSIVE")]
    Progressive,
    #[serde(alias = "FLAT")]
    Flat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum FundingOrder {
    #[default]
    Optimal,
    TradFirst,
    TaxableFirst,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ReturnModelMode {
    #[default]
    BlockBootstrap,
    Parametric,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum WithdrawalStrategyMode {
    #[default]
    FixedReal,
    Guardrails,
}

/// Gross investable balances across Traditional pre-tax, Taxable brokerage, and Roth buckets.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct AccountBalances {
    pub traditional: f64,
    pub taxable: f64,
    pub roth: f64,
}

impl Default for AccountBalances {
    fn default() -> Self {
        Self {
            traditional: 500_000.0,
            taxable: 0.0,
            roth: 0.0,
        }
    }
}

impl AccountBalances {
    #[must_use]
    pub const fn single(account_type: AccountType, wealth: f64) -> Self {
        match account_type {
            AccountType::TraditionalIra => Self {
                traditional: wealth,
                taxable: 0.0,
                roth: 0.0,
            },
            AccountType::Taxable => Self {
                traditional: 0.0,
                taxable: wealth,
                roth: 0.0,
            },
            AccountType::RothIra => Self {
                traditional: 0.0,
                taxable: 0.0,
                roth: wealth,
            },
        }
    }

    #[must_use]
    pub fn total(&self) -> f64 {
        self.traditional + self.taxable + self.roth
    }

    /// First non-empty funding bucket in tax-optimal order (`Traditional -> Taxable -> Roth`).
    #[must_use]
    pub fn primary_account_type(&self) -> AccountType {
        if self.traditional > ZERO_BAL_EPS {
            AccountType::TraditionalIra
        } else if self.taxable > ZERO_BAL_EPS {
            AccountType::Taxable
        } else {
            AccountType::RothIra
        }
    }

    pub fn validate(&self) -> Result<(), EngineError> {
        for (name, val) in [
            ("traditional", self.traditional),
            ("taxable", self.taxable),
            ("roth", self.roth),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(EngineError::OutOfRange {
                    name,
                    value: val,
                    min: 0.0,
                    max: f64::MAX,
                });
            }
        }
        Ok(())
    }
}

/// Compact 5-year mortality anchor table (`snake_case` matching `spia-annuities.v1.schema.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub struct MortalityAnchors {
    pub source_label: String,
    pub terminal_age: u16,
    pub anchor_ages: Vec<u16>,
    pub male_qx: Vec<f64>,
    pub female_qx: Vec<f64>,
    pub annuitant_male_qx: Vec<f64>,
    pub annuitant_female_qx: Vec<f64>,
}

impl MortalityAnchors {
    /// Validate anchor lengths, strictly increasing ages, terminal alignment, and `(0, 1]` bounds.
    pub fn validate(&self) -> Result<(), EngineError> {
        let len = self.anchor_ages.len();
        if len < 2 {
            return Err(EngineError::InvalidAnchors(
                "anchor_ages must contain at least 2 anchor points".into(),
            ));
        }
        if self.male_qx.len() != len
            || self.female_qx.len() != len
            || self.annuitant_male_qx.len() != len
            || self.annuitant_female_qx.len() != len
        {
            return Err(EngineError::InvalidAnchors(
                "all mortality qx columns must match anchor_ages length".into(),
            ));
        }
        if self.anchor_ages.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(EngineError::InvalidAnchors(
                "anchor_ages must be strictly increasing".into(),
            ));
        }
        if self.anchor_ages[len - 1] != self.terminal_age {
            return Err(EngineError::InvalidAnchors(
                "anchor_ages must end at terminal_age".into(),
            ));
        }
        for (col_name, col) in [
            ("male_qx", &self.male_qx),
            ("female_qx", &self.female_qx),
            ("annuitant_male_qx", &self.annuitant_male_qx),
            ("annuitant_female_qx", &self.annuitant_female_qx),
        ] {
            for &q in col {
                if !q.is_finite() || q <= 0.0 || q > 1.0 {
                    return Err(EngineError::InvalidAnchors(format!(
                        "{col_name} contains invalid q_x value {q} (must be in (0, 1])"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Complete single-life discrete survival distribution from `purchase_age` through `terminal_age`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct SurvivalCurve {
    pub purchase_age: u16,
    pub sex: Sex,
    pub basis: MortalityBasis,
    pub health_multiplier: f64,
    pub ages: Vec<u16>,
    pub qx: Vec<f64>,
    pub survival: Vec<f64>,
    pub mid_year_survival: Vec<f64>,
    pub death_probs: Vec<f64>,
    pub life_expectancy: f64,
    pub prob_survive_85: f64,
    pub prob_survive_90: f64,
    pub prob_survive_95: f64,
    pub median_remaining_years: f64,
}

/// Couples Joint-and-Survivor survival distribution under independent lifetimes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct JointSurvivalCurve {
    pub primary_age: u16,
    pub partner_age: u16,
    pub primary_sex: Sex,
    pub partner_sex: Sex,
    pub basis: MortalityBasis,
    pub primary_health_multiplier: f64,
    pub partner_health_multiplier: f64,
    pub year_offsets: Vec<u16>,
    pub primary_ages: Vec<u16>,
    pub partner_ages: Vec<u16>,
    pub survival_primary: Vec<f64>,
    pub survival_partner: Vec<f64>,
    pub s_joint_first: Vec<f64>,
    pub s_joint_last: Vec<f64>,
    pub s_only_primary: Vec<f64>,
    pub s_only_partner: Vec<f64>,
    pub mid_year_joint_first: Vec<f64>,
    pub mid_year_joint_last: Vec<f64>,
    pub mid_year_only_primary: Vec<f64>,
    pub mid_year_only_partner: Vec<f64>,
    pub last_survivor_death_probs: Vec<f64>,
    pub first_to_die_life_expectancy: f64,
    pub last_survivor_life_expectancy: f64,
    pub median_last_survivor_years: f64,
    pub prob_last_survivor_primary_85: f64,
    pub prob_last_survivor_primary_90: f64,
    pub prob_last_survivor_primary_95: f64,
}

/// Shared federal & state tax configuration for progressive/flat retirement tax calculations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase", default)]
pub struct TaxConfig {
    pub filing_status: FilingStatus,
    #[serde(alias = "mode")]
    pub regime_mode: TaxRegimeMode,
    /// Effective flat retirement tax rate (decimal, e.g. `0.15`) used in `Flat` regime.
    pub flat_effective_rate: f64,
    /// Optional flat state income tax rate (decimal, e.g. `0.05` for 5%).
    pub state_tax_rate: f64,
    pub state_taxes_social_security: bool,
    /// Optional 2-letter U.S. state/DC code for 2026 progressive/flat state income tax modeling.
    /// When `None`, falls back to legacy flat `state_tax_rate` + `state_taxes_social_security`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_code: Option<crate::tax::StateCode>,
    /// Optional additive local/municipal income tax rate (decimal, e.g. `0.03876` for NYC).
    #[serde(default)]
    pub local_tax_rate: f64,
    #[serde(alias = "enableNiit")]
    pub include_niit: bool,
    #[serde(alias = "enableIrmaa")]
    pub include_irmaa: bool,
    #[serde(alias = "enableRmd")]
    pub include_rmd: bool,
    /// Unrealized capital-gain fraction of taxable brokerage holdings (`0.0..=1.0`).
    pub embedded_gain_share: f64,
    /// Additive federal ordinary rate shift for sunset/tax-hike stress tests (e.g. `+0.03`).
    pub future_tax_rate_shift: f64,
    /// Multiplicative rate stress factor (default `1.0`).
    pub tax_hike_multiplier: f64,
    /// Primary birth year for SECURE 2.0 RMD age (`<=1959` => 73; `>=1960` => 75).
    pub primary_birth_year: u16,
    pub partner_birth_year: Option<u16>,
}

impl Default for TaxConfig {
    fn default() -> Self {
        Self {
            filing_status: FilingStatus::Single,
            regime_mode: TaxRegimeMode::Progressive,
            flat_effective_rate: 0.15,
            state_tax_rate: 0.0,
            state_taxes_social_security: false,
            state_code: None,
            local_tax_rate: 0.0,
            include_niit: true,
            include_irmaa: true,
            include_rmd: true,
            embedded_gain_share: 0.40,
            future_tax_rate_shift: 0.0,
            tax_hike_multiplier: 1.0,
            primary_birth_year: 1961,
            partner_birth_year: None,
        }
    }
}

/// Adopted SPIA longevity-floor overlay stored in `planning_profiles.adopted_strategies`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct AdoptedSpiaStrategy {
    pub enabled: bool,
    pub purchase_age: u16,
    pub annuity_share: f64,
    pub survivor_pct: f64,
    pub cola_mode: ColaMode,
    pub period_certain_years: u16,
    pub insurer_load: f64,
    pub funding_order: FundingOrder,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_sex: Option<Sex>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partner_sex: Option<Sex>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_health_multiplier: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partner_health_multiplier: Option<f64>,
}

/// Adopted Social Security claiming overlay stored in `planning_profiles.adopted_strategies`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct AdoptedSocialSecurityStrategy {
    pub enabled: bool,
    pub primary_claim_age: u16,
    pub partner_claim_age: Option<u16>,
    pub primary_pia_monthly: f64,
    pub partner_pia_monthly: f64,
}

/// Adopted Roth conversion ladder overlay stored in `planning_profiles.adopted_strategies`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct AdoptedRothConversionStrategy {
    pub enabled: bool,
    pub target_bracket_rate_pct: f64,
    pub start_age: u16,
    pub end_age: u16,
    pub pay_tax_from_taxable: bool,
    pub avoid_irmaa_cliff: bool,
}

/// Adopted workplace 401(k)/403(b) Pre-Tax vs. Roth contribution mix overlay stored in
/// `planning_profiles.adopted_strategies`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct AdoptedContributionMixStrategy {
    pub enabled: bool,
    pub roth_401k_share_pct: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partner_roth_401k_share_pct: Option<f64>,
}

/// Composable household strategy overlay executed natively inside Monte Carlo and Decision Labs.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase", default)]
pub struct AdoptedStrategies {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spia: Option<AdoptedSpiaStrategy>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub social_security: Option<AdoptedSocialSecurityStrategy>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub roth_conversion: Option<AdoptedRothConversionStrategy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contribution_mix: Option<AdoptedContributionMixStrategy>,
}
