//! Human-readable terminal summary tables for `decision-engine-cli demo` and `spia-export --summary`.

use clap::ValueEnum;
use decision_engine::monte_carlo::{run_monte_carlo_retirement, MonteCarloInput};
use decision_engine::nfl::{
    compute_air_density, decompose_wind_vectors, STANDARD_DOME_AIR_DENSITY,
};
use decision_engine::screening::{evaluate_screening, ScreeningParams};
use decision_engine::social_security::{evaluate_social_security_lab, SocialSecurityLabInput};
use decision_engine::spia::{get_preset, SpiaWebBundle};
use decision_engine::tax::{compute_annual_tax, AnnualTaxInput, StateCode};
use decision_engine::types::{FilingStatus, ReturnModelMode, Sex, TaxConfig, TaxRegimeMode};

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum DemoScope {
    All,
    Nfl,
    Screening,
    Spia,
    Planning,
}

/// Print a concise tabular summary of an exported Study 03 (`decision-lab-spia.json`) bundle.
pub fn print_spia_bundle_summary(bundle: &SpiaWebBundle, bytes: usize) {
    println!(
        "Study 03 SPIA Bundle ({} bytes, schema v1.0.0, {} presets, {} citations)",
        bytes,
        bundle.presets.len(),
        bundle.meta.citations.len()
    );
    println!(
        "{:<22} {:>7} {:>8} {:>9} {:>9}",
        "Preset", "MWR", "Opt %", "AEW", "Welfare $"
    );
    println!("{}", "-".repeat(60));
    for p in &bundle.presets {
        println!(
            "{:<22} {:>7.3} {:>7.1}% {:>9.4} {:>9}",
            p.short_name,
            p.pricing.after_tax_mwr_buyer,
            p.optimal.optimal_annuity_share * 100.0,
            p.optimal.aew_optimal,
            p.optimal.welfare_gain_dollars
        );
    }
}

fn demo_nfl() -> Result<(), String> {
    let rho_lambeau = compute_air_density(12.0, 640.0, true).map_err(|e| e.to_string())?;
    let rho_denver = compute_air_density(65.0, 5_280.0, true).map_err(|e| e.to_string())?;
    let (cw, aw) = decompose_wind_vectors(18.0, Some(60.0));
    println!("== Study 01: NFL 4th-Down Atmospheric Physics ==");
    println!(
        "  Dome baseline: {:.4} kg/m^3 | Lambeau 12F: {:.4} (+{:.1}%) | Denver 65F: {:.4} ({:.1}%)",
        STANDARD_DOME_AIR_DENSITY,
        rho_lambeau,
        (rho_lambeau / STANDARD_DOME_AIR_DENSITY - 1.0) * 100.0,
        rho_denver,
        (rho_denver / STANDARD_DOME_AIR_DENSITY - 1.0) * 100.0,
    );
    println!(
        "  18 mph wind at 60 deg -> crosswind {:.2} mph, axial {:.2} mph",
        cw, aw
    );
    Ok(())
}

fn demo_screening() -> Result<(), String> {
    let base = ScreeningParams {
        prevalence: 0.02,
        sensitivity: 0.88,
        specificity: 0.92,
        fp_cost: 200.0,
        harm_ratio: 15.0,
        test_cost: 15.0,
        confirm_sensitivity: 0.94,
        confirm_specificity: 0.985,
        confirm_test_cost: 80.0,
        correlation: 0.0,
        two_stage_enabled: true,
    };
    let ev0 = evaluate_screening(&base).map_err(|e| e.to_string())?;
    let ev35 = evaluate_screening(&ScreeningParams {
        correlation: 0.35,
        ..base
    })
    .map_err(|e| e.to_string())?;
    println!("== Study 02: Bayesian Screening & Plackett Copula (p = 2.0%) ==");
    println!(
        "  Single-stage PPV: {:5.1}% | Two-stage PPV (rho=0.00): {:5.1}% | (rho=0.35): {:5.1}%",
        ev0.single.ppv * 100.0,
        ev0.two_stage.ppv * 100.0,
        ev35.two_stage.ppv * 100.0,
    );
    println!(
        "  Pauker-Kassirer bounds: p_test={:.2}%, p*={:.2}%, p_treat={:.1}% -> optimal={:?}",
        ev35.single_test_thresholds.p_test * 100.0,
        ev35.single_test_thresholds.p_star * 100.0,
        ev35.single_test_thresholds.p_treat * 100.0,
        ev35.optimal_regime,
    );
    Ok(())
}

fn demo_spia() -> Result<(), String> {
    let preset = get_preset("healthy_retiree_65").map_err(|e| e.to_string())?;
    let ev = decision_engine::spia::evaluate_spia(&preset.parameters, None, false)
        .map_err(|e| e.to_string())?;
    println!("== Study 03: SPIA Annuities ({}) ==", preset.name);
    println!(
        "  Market payout: {:.2}% | Buyer MWR: {:.3} (after-tax {:.3}) | Optimal share: {:.1}% | AEW: {:.4}",
        ev.pricing.market_payout_rate * 100.0,
        ev.pricing.mwr_buyer,
        ev.pricing.after_tax_mwr_buyer,
        ev.optimal.optimal_annuity_share * 100.0,
        ev.optimal.aew_optimal,
    );
    Ok(())
}

fn demo_planning() -> Result<(), String> {
    println!("== Planning Engine: 2026 State Tax, Social Security, & Monte Carlo ==");
    for code in [StateCode::TX, StateCode::MN, StateCode::CA] {
        let bd = compute_annual_tax(
            &AnnualTaxInput {
                ordinary_income: 120_000.0,
                ltcg_income: 20_000.0,
                ss_gross: 36_000.0,
                primary_age: 67,
                partner_age: Some(66),
                ..AnnualTaxInput::default()
            },
            &TaxConfig {
                filing_status: FilingStatus::Mfj,
                regime_mode: TaxRegimeMode::Progressive,
                state_code: Some(code),
                ..TaxConfig::default()
            },
        );
        println!(
            "  State {:<2} (MFJ $176k gross): Fed ${:>8.0} | State ${:>7.0} | Eff {:>4.1}%",
            code.as_str(),
            bd.federal_total_tax,
            bd.state_tax,
            bd.effective_tax_rate * 100.0,
        );
    }

    let ss = evaluate_social_security_lab(
        &SocialSecurityLabInput {
            current_age: 62,
            target_retirement_age: 65,
            primary_claim_age: 70,
            primary_pia_monthly: 3_200.0,
            primary_sex: Sex::Unisex,
            primary_health_multiplier: 0.80,
            partner: None,
            real_rate: 0.02,
            portfolio_real_return: 0.05,
            bridge_funding_mode: decision_engine::social_security::BridgeFundingMode::Portfolio,
            marginal_tax_rate: 0.22,
            state_tax_rate: 0.0,
            state_taxes_social_security: false,
            filing_status: Some(FilingStatus::Single),
            other_taxable_income: 40_000.0,
            benefit_cut_rate: 0.0,
            benefit_cut_start_age: None,
            tax_config: None,
        },
        None,
    )
    .map_err(|e| e.to_string())?;
    println!(
        "  Social Security ($3,200 PIA): optimal age {} (+${:.0} PV vs. 62, breakeven {:.1})",
        ss.optimal_primary_age,
        ss.optimal_pv_gain_vs_62,
        ss.breakeven_age_vs_62.unwrap_or(0.0),
    );

    let mc = run_monte_carlo_retirement(&MonteCarloInput {
        current_invested_assets: 1_500_000.0,
        current_age: 58.0,
        target_retirement_age: 65.0,
        life_expectancy_age: 92.0,
        monthly_savings_contribution: 2_500.0,
        annual_retirement_spend: 85_000.0,
        social_security_monthly_est: 3_000.0,
        social_security_start_age: 67.0,
        expected_real_return_pct: 5.5,
        return_volatility_pct: 12.0,
        safe_withdrawal_rate_pct: 4.0,
        return_model: Some(ReturnModelMode::BlockBootstrap),
        skip_sensitivity: true,
        skip_series: true,
        simulations: Some(300),
        ..MonteCarloInput::default()
    });
    println!(
        "  Monte Carlo (1928-2025 block bootstrap, 300 paths): {:.1}% success | FI ${:.0} | P50 end ${:.0}",
        mc.success_rate_pct, mc.fi_number, mc.median_at_end,
    );
    Ok(())
}

/// Run the interactive terminal showcase across selected engine modules.
pub fn run_demo(scope: DemoScope) -> Result<(), String> {
    match scope {
        DemoScope::All => {
            demo_nfl()?;
            demo_screening()?;
            demo_spia()?;
            demo_planning()?;
        }
        DemoScope::Nfl => demo_nfl()?,
        DemoScope::Screening => demo_screening()?,
        DemoScope::Spia => demo_spia()?,
        DemoScope::Planning => demo_planning()?,
    }
    Ok(())
}
