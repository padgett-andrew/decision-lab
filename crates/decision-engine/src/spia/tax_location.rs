//! Pure U.S. federal tax, multi-account asset-location waterfall, and Merton liquid sleeve math.
//! Mirrors Python `decision_lab.studies.spia_annuities.tax` to `< 1e-12`.

use serde::{Deserialize, Serialize};

use crate::types::{AccountBalances, AccountType, FundingOrder, SurvivalCurve, ZERO_BAL_EPS};

pub const MIN_MARGINAL_TAX_RATE: f64 = 0.10;
pub const MAX_MARGINAL_TAX_RATE: f64 = 0.37;
pub const MIN_EMBEDDED_GAIN_SHARE: f64 = 0.0;
pub const MAX_EMBEDDED_GAIN_SHARE: f64 = 0.80;

pub const LTCG_ZERO_MAX_ORD_RATE: f64 = 0.12;
pub const LTCG_MID_MAX_ORD_RATE: f64 = 0.32;
pub const LTCG_RATE_ZERO: f64 = 0.0;
pub const LTCG_RATE_MID: f64 = 0.15;
pub const LTCG_RATE_HIGH: f64 = 0.20;

pub const EQUITY_100_PREMIUM: f64 = 0.045;
pub const EQUITY_100_VOL: f64 = 0.16;
pub const PORTFOLIO_60_40_EQUITY_PREMIUM: f64 = 0.027;
pub const PORTFOLIO_60_40_VOL: f64 = 0.10;
pub const TAXABLE_EQUITY_DIVIDEND_YIELD: f64 = 0.015;
pub const RISK_NEUTRAL_EPS: f64 = 0.05;
pub const HALF_YEAR: f64 = 0.5;
pub const UNIT_PREMIUM: f64 = 100_000.0;

// Verified IRS statutory limits (IRS Notice 2025-67 / Notice 2026-66 / SECURE 2.0)
pub const QLAC_LIMIT_2026: f64 = 210_000.0;
pub const QLAC_LIMIT_2027: f64 = 220_000.0;
pub const RMD_START_AGE: u16 = 73;

/// Single-account federal tax-rate inputs for reference tax comparisons.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TaxAccountSpec {
    pub account_type: AccountType,
    pub marginal_tax_rate: f64,
    pub embedded_gain_share: f64,
}

/// Pricing vectors needed to compute exact non-qualified exclusion ratio and after-tax MWR.
#[derive(Debug, Clone)]
pub struct SpiaContractTaxInput<'a> {
    pub real_rate: f64,
    pub risk_aversion: f64,
    pub market_payout_rate: f64,
    pub life_expectancy_annuitant: f64,
    pub period_certain_years: u16,
    pub mid_year_survival: &'a [f64],
    pub unit_spia: &'a [f64],
}

impl<'a> SpiaContractTaxInput<'a> {
    /// Construct from a single-life buyer survival curve and unit SPIA path.
    #[must_use]
    pub fn from_single_curve(
        real_rate: f64,
        risk_aversion: f64,
        market_payout_rate: f64,
        life_expectancy_annuitant: f64,
        period_certain_years: u16,
        curve_buyer: &'a SurvivalCurve,
        unit_spia: &'a [f64],
    ) -> Self {
        Self {
            real_rate,
            risk_aversion,
            market_payout_rate,
            life_expectancy_annuitant,
            period_certain_years,
            mid_year_survival: &curve_buyer.mid_year_survival,
            unit_spia,
        }
    }
}

/// Effective after-tax withdrawal, bequest, and return properties of remaining liquid balances.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LiquidBucketProfile {
    pub withdrawal_net_factor: f64,
    pub bequest_net_factor: f64,
    pub liquid_ce_real_return: f64,
    pub reserve_real_return: f64,
    pub taxable_after_tax_weight: f64,
}

/// Exact dollar funding split across accounts in configured waterfall order.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AnnuityFundingSplit {
    pub traditional: f64,
    pub taxable: f64,
    pub roth: f64,
    pub liquid_traditional: f64,
    pub liquid_taxable: f64,
    pub liquid_roth: f64,
    pub upfront_tax_dollars: f64,
    pub effective_after_tax_mwr: f64,
}

impl AnnuityFundingSplit {
    #[must_use]
    pub fn total_annuity(&self) -> f64 {
        self.traditional + self.taxable + self.roth
    }
}

/// Account-level after-tax multipliers, exclusion ratio, and liquid sleeve return.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TaxProfile {
    pub account_type: AccountType,
    pub marginal_tax_rate: f64,
    pub ltcg_rate: f64,
    pub embedded_gain_share: f64,
    pub liquid_equity_weight: f64,
    pub liquid_ce_real_return: f64,
    pub reserve_real_return: f64,
    pub withdrawal_net_factor: f64,
    pub bequest_net_factor: f64,
    pub upfront_tax_rate: f64,
    pub exclusion_ratio: f64,
    pub basis_recovery_years: u16,
    pub spia_payout_net_factors: Vec<f64>,
    pub after_tax_mwr_buyer: f64,
    pub tax_summary_note: String,
}

/// Precomputed 3-bucket tax factors, per-bucket MWRs, and baseline liquid profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PortfolioTaxContext {
    pub balances: AccountBalances,
    pub marginal_tax_rate: f64,
    pub ltcg_rate: f64,
    pub embedded_gain_share: f64,
    pub real_rate: f64,
    pub risk_aversion: f64,
    pub taxable_upfront_rate: f64,
    pub exclusion_ratio: f64,
    pub basis_recovery_years: u16,
    pub liquid_equity_weight: f64,
    pub trad_spia_net_factors: Vec<f64>,
    pub taxable_spia_net_factors: Vec<f64>,
    pub roth_spia_net_factors: Vec<f64>,
    pub mwr_after_tax_trad: f64,
    pub mwr_after_tax_taxable: f64,
    pub mwr_after_tax_roth: f64,
    pub base_liquid: LiquidBucketProfile,
    pub tax_summary_note: String,
}

/// Map federal ordinary marginal bracket to statutory 0% / 15% / 20% LTCG rate.
#[must_use]
pub fn ltcg_tax_rate(marginal_tax_rate: f64) -> f64 {
    if marginal_tax_rate <= LTCG_ZERO_MAX_ORD_RATE {
        LTCG_RATE_ZERO
    } else if marginal_tax_rate <= LTCG_MID_MAX_ORD_RATE {
        LTCG_RATE_MID
    } else {
        LTCG_RATE_HIGH
    }
}

/// Merton (1969) optimal stock weight `w_eq = min(1, mu_e / (gamma * sigma_e^2))`.
#[must_use]
pub fn optimal_liquid_equity_weight(risk_aversion: f64) -> f64 {
    if risk_aversion < RISK_NEUTRAL_EPS {
        1.0
    } else {
        (EQUITY_100_PREMIUM / (risk_aversion * EQUITY_100_VOL * EQUITY_100_VOL)).min(1.0)
    }
}

/// Ongoing annual real return drag from taxable dividends and bond interest (0% in IRA/Roth).
#[must_use]
pub fn portfolio_tax_drag(
    account_type: AccountType,
    equity_weight: f64,
    real_rate: f64,
    marginal_tax_rate: f64,
) -> f64 {
    if account_type != AccountType::Taxable {
        return 0.0;
    }
    let t_cg = ltcg_tax_rate(marginal_tax_rate);
    equity_weight * TAXABLE_EQUITY_DIVIDEND_YIELD * t_cg
        + (1.0 - equity_weight) * real_rate.max(0.0) * marginal_tax_rate
}

/// Certainty-equivalent real return for a risky portfolio net of ongoing annual tax drag.
#[must_use]
pub fn merton_after_tax_ce_return(
    real_rate: f64,
    risk_aversion: f64,
    equity_premium: f64,
    volatility: f64,
    tax_drag: f64,
) -> f64 {
    real_rate + equity_premium - 0.5 * risk_aversion * volatility * volatility - tax_drag
}

/// IRC §72(b) non-qualified SPIA return-of-basis exclusion ratio and recovery years.
#[must_use]
pub fn compute_exclusion_ratio(
    market_payout_rate: f64,
    life_expectancy_annuitant: f64,
) -> (f64, u16) {
    let expected_return_mult = (market_payout_rate * life_expectancy_annuitant).max(1.0);
    let exclusion_ratio = (1.0 / expected_return_mult).min(1.0);
    let recovery_years = (life_expectancy_annuitant.round_ties_even() as i64).max(1) as u16;
    (exclusion_ratio, recovery_years)
}

/// Fund `annuity_dollars` strictly in tax-optimal order (`Traditional -> Taxable -> Roth`).
#[must_use]
pub fn allocate_funding_waterfall(
    balances: AccountBalances,
    annuity_dollars: f64,
) -> (f64, f64, f64) {
    allocate_funding_with_order(balances, annuity_dollars, FundingOrder::Optimal)
}

/// Fund `annuity_dollars` according to an explicit `FundingOrder`.
#[must_use]
pub fn allocate_funding_with_order(
    balances: AccountBalances,
    annuity_dollars: f64,
    order: FundingOrder,
) -> (f64, f64, f64) {
    let mut rem = annuity_dollars.clamp(0.0, balances.total());
    match order {
        FundingOrder::Optimal | FundingOrder::TradFirst => {
            let a_tr = rem.min(balances.traditional);
            rem = (rem - a_tr).max(0.0);
            let a_tx = rem.min(balances.taxable);
            rem = (rem - a_tx).max(0.0);
            let a_ro = rem.min(balances.roth);
            (a_tr, a_tx, a_ro)
        }
        FundingOrder::TaxableFirst => {
            let a_tx = rem.min(balances.taxable);
            rem = (rem - a_tx).max(0.0);
            let a_tr = rem.min(balances.traditional);
            rem = (rem - a_tr).max(0.0);
            let a_ro = rem.min(balances.roth);
            (a_tr, a_tx, a_ro)
        }
    }
}

fn pv_after_tax_factors(contract: &SpiaContractTaxInput<'_>, payout_factors: &[f64]) -> f64 {
    let disc_real = 1.0 + contract.real_rate;
    let pc = usize::from(contract.period_certain_years);
    contract
        .unit_spia
        .iter()
        .enumerate()
        .map(|(t, &u_t)| {
            let pay_prob = if t < pc {
                1.0
            } else {
                contract.mid_year_survival.get(t).copied().unwrap_or(0.0)
            };
            pay_prob * u_t * payout_factors[t] * disc_real.powf(-(t as f64 + HALF_YEAR))
        })
        .sum()
}

/// Compute exact after-tax withdrawal, bequest (§1014 step-up), and return for remaining liquid cash.
#[must_use]
pub fn liquid_profile_for_balances(
    ctx: &PortfolioTaxContext,
    remaining: AccountBalances,
) -> LiquidBucketProfile {
    let total = remaining.total();
    if total <= ZERO_BAL_EPS {
        return ctx.base_liquid;
    }
    let w_tr = 1.0 - ctx.marginal_tax_rate;
    let w_tx = 1.0 - ctx.taxable_upfront_rate;
    let after_tax_spend = remaining.traditional * w_tr + remaining.taxable * w_tx + remaining.roth;
    let w_net = after_tax_spend / total;
    let beq_net = (remaining.traditional * w_tr + remaining.taxable + remaining.roth) / total;
    let tax_share = (remaining.taxable * w_tx) / after_tax_spend.max(ZERO_BAL_EPS);
    let liq_drag = tax_share
        * portfolio_tax_drag(
            AccountType::Taxable,
            ctx.liquid_equity_weight,
            ctx.real_rate,
            ctx.marginal_tax_rate,
        );
    let res_drag = tax_share
        * portfolio_tax_drag(
            AccountType::Taxable,
            0.0,
            ctx.real_rate,
            ctx.marginal_tax_rate,
        );
    let r_liq = merton_after_tax_ce_return(
        ctx.real_rate,
        ctx.risk_aversion,
        ctx.liquid_equity_weight * EQUITY_100_PREMIUM,
        ctx.liquid_equity_weight * EQUITY_100_VOL,
        liq_drag,
    );
    LiquidBucketProfile {
        withdrawal_net_factor: w_net,
        bequest_net_factor: beq_net,
        liquid_ce_real_return: r_liq,
        reserve_real_return: ctx.real_rate - res_drag,
        taxable_after_tax_weight: tax_share,
    }
}

/// Compute per-account annuity funding, remaining liquid balances, upfront tax, and after-tax MWR.
#[must_use]
pub fn build_funding_split(ctx: &PortfolioTaxContext, annuity_dollars: f64) -> AnnuityFundingSplit {
    build_funding_split_with_order(ctx, annuity_dollars, FundingOrder::Optimal)
}

/// Compute per-account annuity funding using an explicit `FundingOrder`.
#[must_use]
pub fn build_funding_split_with_order(
    ctx: &PortfolioTaxContext,
    annuity_dollars: f64,
    order: FundingOrder,
) -> AnnuityFundingSplit {
    let (a_tr, a_tx, a_ro) = allocate_funding_with_order(ctx.balances, annuity_dollars, order);
    let total_ann = a_tr + a_tx + a_ro;
    let w_tr = (1.0 - ctx.marginal_tax_rate).max(ZERO_BAL_EPS);
    let eff_mwr = if total_ann > ZERO_BAL_EPS {
        let denom = a_tr * w_tr + a_tx + a_ro;
        (a_tr * w_tr * ctx.mwr_after_tax_trad
            + a_tx * ctx.mwr_after_tax_taxable
            + a_ro * ctx.mwr_after_tax_roth)
            / denom.max(ZERO_BAL_EPS)
    } else {
        match ctx.balances.primary_account_type() {
            AccountType::TraditionalIra => ctx.mwr_after_tax_trad,
            AccountType::Taxable => ctx.mwr_after_tax_taxable,
            AccountType::RothIra => ctx.mwr_after_tax_roth,
        }
    };
    AnnuityFundingSplit {
        traditional: a_tr,
        taxable: a_tx,
        roth: a_ro,
        liquid_traditional: (ctx.balances.traditional - a_tr).max(0.0),
        liquid_taxable: (ctx.balances.taxable - a_tx).max(0.0),
        liquid_roth: (ctx.balances.roth - a_ro).max(0.0),
        upfront_tax_dollars: a_tx * ctx.taxable_upfront_rate,
        effective_after_tax_mwr: eff_mwr,
    }
}

/// Concise plain-English explanation of one account's tax rules for a SPIA.
#[must_use]
pub fn format_tax_summary_note(
    account: TaxAccountSpec,
    ltcg_rate: f64,
    exclusion_ratio: f64,
    basis_recovery_years: u16,
) -> String {
    let ord_pct = (account.marginal_tax_rate * 100.0).round_ties_even() as i64;
    match account.account_type {
        AccountType::TraditionalIra => format!(
            "Pre-tax IRA/401(k): $0 upfront tax; payouts & withdrawals taxed at {ord_pct}%; satisfies age-{RMD_START_AGE} RMDs."
        ),
        AccountType::RothIra => {
            "Roth IRA: 0% tax on payouts, withdrawals & heirs with no RMDs; usually better saved for equities."
                .to_string()
        }
        AccountType::Taxable => {
            let cg_pct = (ltcg_rate * 100.0).round_ties_even() as i64;
            let gain_pct = (account.embedded_gain_share * 100.0).round_ties_even() as i64;
            let excl_pct = (exclusion_ratio * 100.0).round_ties_even() as i64;
            let upfront_pct = account.embedded_gain_share * ltcg_rate * 100.0;
            format!(
                "Taxable ({gain_pct}% gain, {cg_pct}% LTCG): {upfront_pct:.1}% upfront tax, {excl_pct}% excluded for {basis_recovery_years}y (§72(b)), {ord_pct}% tax on gains, no §1014 step-up."
            )
        }
    }
}

/// Build exact 3-bucket tax factors, per-bucket after-tax MWRs, and initial liquid return profile.
#[must_use]
pub fn build_portfolio_tax_context(
    balances: AccountBalances,
    marginal_tax_rate: f64,
    embedded_gain_share: f64,
    contract: &SpiaContractTaxInput<'_>,
    allow_liquid_equities: bool,
) -> PortfolioTaxContext {
    let t_cg = ltcg_tax_rate(marginal_tax_rate);
    let w_eq = if allow_liquid_equities {
        optimal_liquid_equity_weight(contract.risk_aversion)
    } else {
        0.0
    };
    let upfront_tx = embedded_gain_share * t_cg;
    let (excl, rec_yrs) = compute_exclusion_ratio(
        contract.market_payout_rate,
        contract.life_expectancy_annuitant,
    );
    let n = contract.unit_spia.len();
    let w_tr = 1.0 - marginal_tax_rate;
    let w_tx = 1.0 - upfront_tx;
    let trad_factors = vec![w_tr; n];
    let rec_usize = usize::from(rec_yrs);
    let tax_factors: Vec<f64> = (0..n)
        .map(|t| {
            let ex = if t < rec_usize { excl } else { 0.0 };
            w_tx * (1.0 - marginal_tax_rate * (1.0 - ex))
        })
        .collect();
    let roth_factors = vec![1.0; n];

    let mwr_trad = pv_after_tax_factors(contract, &trad_factors) / w_tr.max(ZERO_BAL_EPS);
    let mwr_tax = pv_after_tax_factors(contract, &tax_factors);
    let mwr_roth = pv_after_tax_factors(contract, &roth_factors);
    let primary = balances.primary_account_type();
    let note = format_tax_summary_note(
        TaxAccountSpec {
            account_type: primary,
            marginal_tax_rate,
            embedded_gain_share,
        },
        t_cg,
        excl,
        rec_yrs,
    );
    let mut ctx = PortfolioTaxContext {
        balances,
        marginal_tax_rate,
        ltcg_rate: t_cg,
        embedded_gain_share,
        real_rate: contract.real_rate,
        risk_aversion: contract.risk_aversion,
        taxable_upfront_rate: upfront_tx,
        exclusion_ratio: excl,
        basis_recovery_years: rec_yrs,
        liquid_equity_weight: w_eq,
        trad_spia_net_factors: trad_factors,
        taxable_spia_net_factors: tax_factors,
        roth_spia_net_factors: roth_factors,
        mwr_after_tax_trad: mwr_trad,
        mwr_after_tax_taxable: mwr_tax,
        mwr_after_tax_roth: mwr_roth,
        base_liquid: LiquidBucketProfile {
            withdrawal_net_factor: 1.0,
            bequest_net_factor: 1.0,
            liquid_ce_real_return: contract.real_rate,
            reserve_real_return: contract.real_rate,
            taxable_after_tax_weight: 0.0,
        },
        tax_summary_note: note,
    };
    ctx.base_liquid = liquid_profile_for_balances(&ctx, balances);
    ctx
}

/// Single-account facade over `build_portfolio_tax_context` for clean unit-level tax inspection.
#[must_use]
pub fn evaluate_spia_tax_profile(
    account: TaxAccountSpec,
    contract: &SpiaContractTaxInput<'_>,
    allow_liquid_equities: bool,
) -> TaxProfile {
    let ctx = build_portfolio_tax_context(
        AccountBalances::single(account.account_type, UNIT_PREMIUM),
        account.marginal_tax_rate,
        account.embedded_gain_share,
        contract,
        allow_liquid_equities,
    );
    let is_tax = account.account_type == AccountType::Taxable;
    let (factors, mwr) = match account.account_type {
        AccountType::TraditionalIra => (ctx.trad_spia_net_factors, ctx.mwr_after_tax_trad),
        AccountType::Taxable => (ctx.taxable_spia_net_factors, ctx.mwr_after_tax_taxable),
        AccountType::RothIra => (ctx.roth_spia_net_factors, ctx.mwr_after_tax_roth),
    };
    TaxProfile {
        account_type: account.account_type,
        marginal_tax_rate: account.marginal_tax_rate,
        ltcg_rate: ctx.ltcg_rate,
        embedded_gain_share: account.embedded_gain_share,
        liquid_equity_weight: ctx.liquid_equity_weight,
        liquid_ce_real_return: ctx.base_liquid.liquid_ce_real_return,
        reserve_real_return: ctx.base_liquid.reserve_real_return,
        withdrawal_net_factor: ctx.base_liquid.withdrawal_net_factor,
        bequest_net_factor: ctx.base_liquid.bequest_net_factor,
        upfront_tax_rate: if is_tax {
            ctx.taxable_upfront_rate
        } else {
            0.0
        },
        exclusion_ratio: if is_tax { ctx.exclusion_ratio } else { 0.0 },
        basis_recovery_years: if is_tax { ctx.basis_recovery_years } else { 0 },
        spia_payout_net_factors: factors,
        after_tax_mwr_buyer: mwr,
        tax_summary_note: ctx.tax_summary_note,
    }
}
