//! Pure Annuity Puzzle waterfall, wide [0.25, 3.50] health sweep, and 3-account asset-location comparison.
//! Mirrors Python `spia_annuities/sweeps.py` to `< 1e-12`.

use crate::error::EngineError;
use crate::mortality::default_mortality_anchors;
use crate::spia::citations::ASSET_LOCATION_CITATIONS;
use crate::spia::lifecycle::optimize_annuitization;
use crate::spia::pricing::{price_spia_with_anchors, SpiaParams};
use crate::spia::tax_location::{
    ltcg_tax_rate, QLAC_LIMIT_2026, QLAC_LIMIT_2027, RMD_START_AGE, UNIT_PREMIUM,
};
use crate::types::{AccountType, ColaMode, MortalityAnchors, Sex};

pub const OBSERVED_US_SPIA_SHARE: f64 = 0.035;

#[rustfmt::skip]
pub const HEALTH_SWEEP_GRID: [f64; 16] = [
    0.25, 0.30, 0.36, 0.43, 0.52, 0.62, 0.74, 0.87,
    1.00, 1.18, 1.40, 1.67, 2.00, 2.45, 3.00, 3.50,
];

#[derive(Debug, Clone, PartialEq)]
pub struct WaterfallStep {
    pub step_id: &'static str,
    pub label: &'static str,
    pub friction_added: &'static str,
    pub optimal_annuity_share: f64,
    pub delta_share: f64,
    pub aew: f64,
    pub mwr_buyer: f64,
    pub is_empirical_benchmark: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HealthSweep {
    pub health_multiplier_grid: Vec<f64>,
    pub mwr_buyer: Vec<f64>,
    pub optimal_annuity_share: Vec<f64>,
    pub aew_optimal: Vec<f64>,
    pub life_expectancy: Vec<f64>,
    pub breakeven_pv_age: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AssetLocationAccount {
    pub account_type: AccountType,
    pub label: &'static str,
    pub priority_rank: u8,
    pub priority_verdict: &'static str,
    pub upfront_tax_rate: f64,
    pub upfront_tax_per_100k: f64,
    pub upfront_tax_cost_dollars: f64,
    pub exclusion_ratio: f64,
    pub basis_recovery_years: u16,
    pub after_tax_mwr_buyer: f64,
    pub optimal_annuity_share: f64,
    pub optimal_reserve_share: f64,
    pub optimal_drawdown_share: f64,
    pub aew_optimal: f64,
    pub aew_full_spia: f64,
    pub initial_after_tax_guaranteed_income: f64,
    pub expected_after_tax_bequest: f64,
    pub tax_treatment_summary: String,
    pub asset_location_note: &'static str,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AssetLocationComparison {
    pub preset_id: String,
    pub marginal_tax_rate: f64,
    pub ltcg_rate: f64,
    pub embedded_gain_share: f64,
    pub qlac_limit_2026: f64,
    pub qlac_limit_2027: f64,
    pub rmd_start_age: u16,
    pub accounts: Vec<AssetLocationAccount>,
    pub citation_ids: Vec<String>,
}

/// Decompose the Annuity Puzzle sequentially from Yaari (1965) 100% down to observed U.S. uptake.
pub fn build_puzzle_waterfall(
    anchors: Option<&MortalityAnchors>,
) -> Result<Vec<WaterfallStep>, EngineError> {
    let default_anc = default_mortality_anchors();
    let anc = anchors.unwrap_or(&default_anc);
    let mut yaari_anc = anc.clone();
    yaari_anc.annuitant_male_qx = anc.male_qx.clone();
    yaari_anc.annuitant_female_qx = anc.female_qx.clone();

    let base_yaari = SpiaParams {
        purchase_age: 65,
        sex: Sex::Unisex,
        traditional_balance: 500_000.0,
        taxable_balance: 0.0,
        roth_balance: 0.0,
        target_annual_spending: 52_000.0,
        ss_annual_real: 0.0,
        ss_start_age: 65,
        real_rate: 0.02,
        inflation_rate: 0.03,
        insurer_load: 0.0,
        cola_mode: ColaMode::RealCpi,
        period_certain_years: 0,
        health_multiplier: 1.0,
        risk_aversion: 3.0,
        bequest_strength: 0.0,
        ltc_shock_prob: 0.0,
        ltc_shock_cost: 0.0,
        planning_age: 95,
        marginal_tax_rate: 0.22,
        embedded_gain_share: 0.40,
        ..SpiaParams::default()
    };

    let specs: [(&str, &str, &str, SpiaParams, &MortalityAnchors, bool); 6] = [
        (
            "yaari_benchmark",
            "Yaari (1965) Fair-Annuity World",
            "Actuarially fair real SPIA vs. riskless bonds only; no Social Security, bequest, or care shock",
            base_yaari.clone(),
            &yaari_anc,
            false,
        ),
        (
            "plus_social_security",
            "+ Existing Social Security Floor",
            "Adds $28,000/yr real Social Security, slashing the uninsured longevity welfare stake",
            SpiaParams { ss_annual_real: 28_000.0, ..base_yaari.clone() },
            &yaari_anc,
            false,
        ),
        (
            "plus_adverse_selection_load",
            "+ Adverse Selection & 5% Load",
            "SOA 2012 IAM annuitant pricing + 5% insurer load cuts average-buyer MWR to 0.84",
            SpiaParams { ss_annual_real: 28_000.0, insurer_load: 0.05, ..base_yaari.clone() },
            anc,
            false,
        ),
        (
            "plus_equity_access",
            "+ Liquid Stock-Bond Portfolio Access",
            "Inkmann et al. (2011): investing liquid savings in a 59/41 stock-bond mix slashes annuity demand",
            SpiaParams { ss_annual_real: 28_000.0, insurer_load: 0.05, ..base_yaari.clone() },
            anc,
            true,
        ),
        (
            "plus_liquidity_ltc_buffer",
            "+ Uninsured Health / LTC Care Buffer",
            "Adds 56% late-life care risk ($200k bill per HHS ASPE) that irreversible SPIAs cannot liquidate",
            SpiaParams {
                ss_annual_real: 28_000.0,
                insurer_load: 0.05,
                ltc_shock_prob: 0.56,
                ltc_shock_cost: 200_000.0,
                ..base_yaari.clone()
            },
            anc,
            true,
        ),
        (
            "plus_nominal_and_bequest",
            "+ Fixed Nominal Inflation & Bequest Motive",
            "Standard U.S. fixed nominal SPIA under 3% inflation plus warm-glow estate preference",
            SpiaParams {
                ss_annual_real: 28_000.0,
                insurer_load: 0.05,
                cola_mode: ColaMode::Nominal,
                bequest_strength: 1.2,
                ltc_shock_prob: 0.56,
                ltc_shock_cost: 200_000.0,
                ..base_yaari
            },
            anc,
            true,
        ),
    ];

    let mut steps = Vec::with_capacity(7);
    let mut prev_share = 1.0;
    for (idx, (sid, label, friction, p_step, step_anc, allow_eq)) in specs.into_iter().enumerate() {
        let pr = price_spia_with_anchors(&p_step, step_anc)?;
        let bundle = optimize_annuitization(&p_step, Some(&pr), Some(step_anc), true, allow_eq)?;
        let share = bundle.optimal.optimal_annuity_share;
        steps.push(WaterfallStep {
            step_id: sid,
            label,
            friction_added: friction,
            optimal_annuity_share: share,
            delta_share: if idx == 0 { 0.0 } else { share - prev_share },
            aew: bundle.optimal.aew_optimal,
            mwr_buyer: pr.mwr_buyer,
            is_empirical_benchmark: false,
        });
        prev_share = share;
    }
    let last_mwr = steps.last().map_or(1.0, |s| s.mwr_buyer);
    steps.push(WaterfallStep {
        step_id: "observed_market_uptake",
        label: "Observed U.S. Market Uptake (2022 SCF)",
        friction_added: "Behavioral residual: framing as gamble vs. insurance and loss aversion (3.5% ownership)",
        optimal_annuity_share: OBSERVED_US_SPIA_SHARE,
        delta_share: OBSERVED_US_SPIA_SHARE - prev_share,
        aew: 1.0,
        mwr_buyer: last_mwr,
        is_empirical_benchmark: true,
    });
    Ok(steps)
}

/// Sweep private health multiplier across `grid` to trace MWR, optimal share, and AEW.
pub fn build_health_sweep(
    params: &SpiaParams,
    grid: &[f64],
    anchors: Option<&MortalityAnchors>,
) -> Result<HealthSweep, EngineError> {
    let default_anc = default_mortality_anchors();
    let anc = anchors.unwrap_or(&default_anc);
    let n = grid.len();
    let (mut mwr, mut share, mut aew, mut le, mut be) = (
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    );
    for &mult in grid {
        let p_h = SpiaParams {
            health_multiplier: mult,
            ..params.clone()
        };
        let pr = price_spia_with_anchors(&p_h, anc)?;
        let bundle = optimize_annuitization(&p_h, Some(&pr), Some(anc), false, true)?;
        mwr.push(pr.mwr_buyer);
        share.push(bundle.optimal.optimal_annuity_share);
        aew.push(bundle.optimal.aew_optimal);
        le.push(pr.life_expectancy_buyer);
        be.push(pr.breakeven_pv_age);
    }
    Ok(HealthSweep {
        health_multiplier_grid: grid.to_vec(),
        mwr_buyer: mwr,
        optimal_annuity_share: share,
        aew_optimal: aew,
        life_expectancy: le,
        breakeven_pv_age: be,
    })
}

/// Compare Traditional IRA, Taxable brokerage, and Roth IRA for the exact same retiree.
pub fn build_asset_location_comparison(
    base_params: &SpiaParams,
    preset_id: &str,
    anchors: Option<&MortalityAnchors>,
) -> Result<AssetLocationComparison, EngineError> {
    let default_anc = default_mortality_anchors();
    let anc = anchors.unwrap_or(&default_anc);
    let specs: [(AccountType, &str, u8, &str, &str); 3] = [
        (
            AccountType::TraditionalIra,
            "Traditional IRA / 401(k)",
            1,
            "Best home for a fixed annuity",
            "$0 upfront tax to swap pre-tax bonds into a SPIA; satisfies age-73 RMDs (§1.401(a)(9)-6), avoids 3.8% NIIT, and allows $210k (2026) / $220k (2027) QLAC deferral to age 85.",
        ),
        (
            AccountType::Taxable,
            "Taxable Brokerage (40% Gain)",
            2,
            "Avoid selling appreciated stock",
            "Selling appreciated shares triggers 6% upfront LTCG tax, forfeits §1014 basis step-up at death, and taxes earnings as ordinary income once the §72(b) exclusion ratio ends.",
        ),
        (
            AccountType::RothIra,
            "Roth IRA",
            3,
            "Usually better kept in equities",
            "Zero lifetime RMDs (§408A(c)(4)), QLAC-ineligible, and tax-free compounding for life plus 10 years for heirs; fund fixed annuities from Traditional pre-tax funds first.",
        ),
    ];
    let mut rows = Vec::with_capacity(3);
    for (acct, label, rank, verdict, note) in specs {
        let p_acct = base_params.with_single_account(acct, None);
        let pr = price_spia_with_anchors(&p_acct, anc)?;
        let bundle = optimize_annuitization(&p_acct, Some(&pr), Some(anc), true, true)?;
        rows.push(AssetLocationAccount {
            account_type: acct,
            label,
            priority_rank: rank,
            priority_verdict: verdict,
            upfront_tax_rate: pr.upfront_tax_rate,
            upfront_tax_per_100k: pr.upfront_tax_rate * UNIT_PREMIUM,
            upfront_tax_cost_dollars: bundle.optimal.upfront_tax_cost_dollars,
            exclusion_ratio: pr.exclusion_ratio,
            basis_recovery_years: pr.basis_recovery_years,
            after_tax_mwr_buyer: pr.after_tax_mwr_buyer,
            optimal_annuity_share: bundle.optimal.optimal_annuity_share,
            optimal_reserve_share: bundle.optimal.optimal_reserve_share,
            optimal_drawdown_share: bundle.optimal.optimal_drawdown_share,
            aew_optimal: bundle.optimal.aew_optimal,
            aew_full_spia: bundle.optimal.aew_full_spia,
            initial_after_tax_guaranteed_income: bundle.optimal.initial_after_tax_guaranteed_income,
            expected_after_tax_bequest: bundle.opt_path.expected_bequest,
            tax_treatment_summary: pr.tax_summary_note,
            asset_location_note: note,
        });
    }
    Ok(AssetLocationComparison {
        preset_id: preset_id.to_string(),
        marginal_tax_rate: base_params.marginal_tax_rate,
        ltcg_rate: ltcg_tax_rate(base_params.marginal_tax_rate),
        embedded_gain_share: base_params.embedded_gain_share,
        qlac_limit_2026: QLAC_LIMIT_2026,
        qlac_limit_2027: QLAC_LIMIT_2027,
        rmd_start_age: RMD_START_AGE,
        accounts: rows,
        citation_ids: ASSET_LOCATION_CITATIONS
            .iter()
            .map(|c| c.id.to_string())
            .collect(),
    })
}
