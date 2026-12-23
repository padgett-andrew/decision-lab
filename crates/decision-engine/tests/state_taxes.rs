//! Comprehensive 2026 U.S. 51-jurisdiction state income tax tests:
//! - Dataset completeness (50 states + DC), regime counts, serde/Display/FromStr round-trips
//! - Monotonicity, finiteness, and NaN/negative sanitization across all 51 jurisdictions
//! - Exact 2026 Tax Foundation & retirement-rule spot checks (MN, CA, NY+NYC, MA, TX/FL,
//!   IL/PA/MS/IA55+, WA LTCG surtax, MO LTCG exemption, OH, NC, WV SS exempt, all 8 SS states)
//! - Exact analytical vs. empirical marginal-rate parity and withdrawal-solver consistency
//! - 100% backward compatibility when `TaxConfig.state_code` is `None`.

use std::str::FromStr;

use decision_engine::tax::state_taxes::{
    compute_state_tax_detailed, get_state_tax_schedule, list_state_tax_summaries, StateCode,
    StateTaxEvalInput, StateTaxRegime, ALL_STATE_CODES,
};
use decision_engine::tax::{
    compute_annual_tax, compute_annual_tax_core, solve_after_tax_withdrawal, AnnualTaxInput,
};
use decision_engine::types::{
    AccountBalances, AdoptedContributionMixStrategy, AdoptedStrategies, FilingStatus, TaxConfig,
    TaxRegimeMode,
};

const DOLLAR_TOL: f64 = 0.05;
const RATE_TOL: f64 = 1e-4;

fn assert_close(label: &str, actual: f64, expected: f64, tol: f64) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.6}, expected={expected:.6}, diff={diff:.6} > tol={tol:.6}"
    );
}

fn wage_input(
    state_code: StateCode,
    filing_status: FilingStatus,
    wages: f64,
    ltcg: f64,
    primary_age: u16,
) -> StateTaxEvalInput {
    StateTaxEvalInput {
        state_code,
        filing_status,
        ordinary_income: wages,
        retirement_ordinary_income: 0.0,
        ltcg_income: ltcg,
        ss_gross: 0.0,
        federal_taxable_ss: 0.0,
        federal_agi: wages + ltcg,
        primary_age,
        partner_age: (filing_status == FilingStatus::Mfj).then_some(primary_age),
        local_tax_rate: 0.0,
        next_dollar_is_retirement: Some(false),
    }
}

fn retire_input(
    state_code: StateCode,
    filing_status: FilingStatus,
    ira_ord: f64,
    ltcg: f64,
    ss_gross: f64,
    fed_taxable_ss: f64,
    primary_age: u16,
) -> StateTaxEvalInput {
    StateTaxEvalInput {
        state_code,
        filing_status,
        ordinary_income: ira_ord,
        retirement_ordinary_income: ira_ord,
        ltcg_income: ltcg,
        ss_gross,
        federal_taxable_ss: fed_taxable_ss,
        federal_agi: ira_ord + ltcg + fed_taxable_ss,
        primary_age,
        partner_age: (filing_status == FilingStatus::Mfj).then_some(primary_age),
        local_tax_rate: 0.0,
        next_dollar_is_retirement: Some(true),
    }
}

#[test]
fn all_51_jurisdictions_load_and_round_trip_serde_and_from_str() {
    let summaries = list_state_tax_summaries();
    assert_eq!(summaries.len(), 51);
    assert_eq!(ALL_STATE_CODES.len(), 51);

    let none_cnt = summaries
        .iter()
        .filter(|s| s.regime == StateTaxRegime::None)
        .count();
    let flat_cnt = summaries
        .iter()
        .filter(|s| s.regime == StateTaxRegime::Flat)
        .count();
    let prog_cnt = summaries
        .iter()
        .filter(|s| s.regime == StateTaxRegime::Progressive)
        .count();
    assert_eq!(none_cnt, 9, "expected 9 no-wage-tax states");
    assert_eq!(flat_cnt, 15, "expected 15 flat-tax states");
    assert_eq!(prog_cnt, 27, "expected 26 progressive states + DC");

    for code in ALL_STATE_CODES {
        let sched = get_state_tax_schedule(code);
        assert_eq!(sched.code, code);
        assert!(!sched.name.is_empty());
        assert!(!sched.taxes_social_security_note.is_empty());
        assert!(!sched.retirement_income_note.is_empty());

        let s = code.to_string();
        assert_eq!(s.len(), 2);
        assert_eq!(StateCode::from_str(&s).unwrap(), code);
        assert_eq!(
            StateCode::from_str(&format!(" {} ", s.to_ascii_lowercase())).unwrap(),
            code
        );

        let json = serde_json::to_string(&code).unwrap();
        assert_eq!(json, format!("\"{s}\""));
        let back: StateCode = serde_json::from_str(&json).unwrap();
        assert_eq!(back, code);
    }

    assert!(StateCode::from_str("XX").is_err());
    assert!(StateCode::from_str("").is_err());

    // TaxConfig & AdoptedStrategies wire contracts
    let legacy_cfg: TaxConfig = serde_json::from_str(r#"{"filingStatus":"mfj"}"#).unwrap();
    assert_eq!(legacy_cfg.state_code, None);
    assert_eq!(legacy_cfg.local_tax_rate, 0.0);

    let state_cfg: TaxConfig =
        serde_json::from_str(r#"{"filingStatus":"mfj","stateCode":"MN","localTaxRate":0.01}"#)
            .unwrap();
    assert_eq!(state_cfg.state_code, Some(StateCode::MN));
    assert_close("local_tax_rate", state_cfg.local_tax_rate, 0.01, 1e-12);

    let adopted = AdoptedStrategies {
        contribution_mix: Some(AdoptedContributionMixStrategy {
            enabled: true,
            roth_401k_share_pct: 50.0,
            partner_roth_401k_share_pct: Some(25.0),
        }),
        ..AdoptedStrategies::default()
    };
    let val = serde_json::to_value(&adopted).unwrap();
    assert_eq!(val["contributionMix"]["roth401kSharePct"], 50.0);
    assert_eq!(val["contributionMix"]["partnerRoth401kSharePct"], 25.0);
    let back_adopted: AdoptedStrategies = serde_json::from_value(val).unwrap();
    assert_eq!(back_adopted, adopted);
}

#[test]
fn all_51_jurisdictions_are_monotonic_finite_and_nan_safe() {
    let wage_levels = [
        0.0,
        10_000.0,
        25_000.0,
        50_000.0,
        100_000.0,
        250_000.0,
        500_000.0,
        1_500_000.0,
    ];
    let ltcg_levels = [0.0, 50_000.0, 250_000.0, 500_000.0, 1_500_000.0];

    for code in ALL_STATE_CODES {
        for status in [FilingStatus::Single, FilingStatus::Mfj] {
            let mut prev_tax = -1.0_f64;
            for &w in &wage_levels {
                let res = compute_state_tax_detailed(&wage_input(code, status, w, 0.0, 45));
                assert!(
                    res.total_state_and_local_tax.is_finite()
                        && res.total_state_and_local_tax >= 0.0
                        && res.marginal_ordinary_rate.is_finite()
                        && (0.0..=0.99).contains(&res.marginal_ordinary_rate),
                    "non-finite or out-of-range result for {code:?} {status:?} wage={w}: {res:?}"
                );
                assert!(
                    res.total_state_and_local_tax + 1e-6 >= prev_tax,
                    "non-monotonic wage tax in {code:?} {status:?} at {w}: {} < {prev_tax}",
                    res.total_state_and_local_tax
                );
                prev_tax = res.total_state_and_local_tax;
            }

            let mut prev_cg_tax = -1.0_f64;
            for &cg in &ltcg_levels {
                let res = compute_state_tax_detailed(&wage_input(code, status, 0.0, cg, 65));
                assert!(
                    res.total_state_and_local_tax.is_finite()
                        && res.total_state_and_local_tax >= 0.0
                );
                assert!(
                    res.total_state_and_local_tax + 1e-6 >= prev_cg_tax,
                    "non-monotonic LTCG tax in {code:?} {status:?} at {cg}"
                );
                prev_cg_tax = res.total_state_and_local_tax;
            }
        }

        // NaN / Inf / negative input sanitization
        let bad = compute_state_tax_detailed(&StateTaxEvalInput {
            state_code: code,
            filing_status: FilingStatus::Single,
            ordinary_income: f64::NAN,
            retirement_ordinary_income: -100.0,
            ltcg_income: f64::INFINITY,
            ss_gross: -50.0,
            federal_taxable_ss: f64::NAN,
            federal_agi: f64::NEG_INFINITY,
            primary_age: 65,
            partner_age: None,
            local_tax_rate: f64::NAN,
            next_dollar_is_retirement: None,
        });
        assert_eq!(bad.total_state_and_local_tax, 0.0);
        assert!(bad.marginal_ordinary_rate.is_finite());
        assert!(bad.marginal_ltcg_rate.is_finite());
    }
}

#[test]
fn minnesota_2026_mfj_brackets_ss_phaseout_and_nii_surtax() {
    // MN 2026 MFJ: std ded $30,600; brackets 5.35% > 0, 6.80% > 48,700, 7.85% > 193,480, 9.85% > 337,930
    // Test 1: $150,000 MFJ wages -> taxable = $119,400 -> 48,700*5.35% + 70,700*6.80%
    let r150 = compute_state_tax_detailed(&wage_input(
        StateCode::MN,
        FilingStatus::Mfj,
        150_000.0,
        0.0,
        45,
    ));
    let expected_150 = 48_700.0 * 0.0535 + (119_400.0 - 48_700.0) * 0.068;
    assert_close(
        "MN MFJ $150k tax",
        r150.state_income_tax,
        expected_150,
        DOLLAR_TOL,
    );
    assert_close(
        "MN MFJ $150k marg",
        r150.marginal_ordinary_rate,
        0.068,
        1e-9,
    );

    // Test 2: $400,000 MFJ wages -> taxable = $369,400 -> top 9.85% bracket
    let r400 = compute_state_tax_detailed(&wage_input(
        StateCode::MN,
        FilingStatus::Mfj,
        400_000.0,
        0.0,
        45,
    ));
    let expected_400 = 48_700.0 * 0.0535
        + (193_480.0 - 48_700.0) * 0.068
        + (337_930.0 - 193_480.0) * 0.0785
        + (369_400.0 - 337_930.0) * 0.0985;
    assert_close(
        "MN MFJ $400k tax",
        r400.state_income_tax,
        expected_400,
        DOLLAR_TOL,
    );
    assert_close(
        "MN MFJ $400k marg",
        r400.marginal_ordinary_rate,
        0.0985,
        1e-9,
    );

    // Test 3: MN MFJ SS exemption below $110,780 AGI
    let ss_low = compute_state_tax_detailed(&retire_input(
        StateCode::MN,
        FilingStatus::Mfj,
        70_000.0,
        0.0,
        40_000.0,
        34_000.0, // AGI = 104,000 <= 110,780
        68,
    ));
    assert_close("MN MFJ below SS thresh", ss_low.state_taxable_ss, 0.0, 1e-9);

    // Test 4: MN MFJ inside SS phaseout ($110,780..$150,780): AGI = $130,780 => exact 50% of fed SS taxed
    let ss_mid = compute_state_tax_detailed(&retire_input(
        StateCode::MN,
        FilingStatus::Mfj,
        96_780.0,
        0.0,
        40_000.0,
        34_000.0, // AGI = 130,780 = 110,780 + 20,000 (50% of $40k window)
        68,
    ));
    assert_close(
        "MN MFJ mid SS phaseout",
        ss_mid.state_taxable_ss,
        17_000.0,
        DOLLAR_TOL,
    );
    // Empirical marginal rate inside MN SS phaseout: 6.80% * (1 + 34,000 / 40,000) = 12.58%
    let expected_mn_torpedo = 0.068 * (1.0 + 34_000.0 / 40_000.0);
    assert_close(
        "MN SS torpedo marginal",
        ss_mid.marginal_ordinary_rate,
        expected_mn_torpedo,
        RATE_TOL,
    );

    // Test 5: MN MFJ above $150,780 AGI => 100% of federally taxable SS taxed
    let ss_high = compute_state_tax_detailed(&retire_input(
        StateCode::MN,
        FilingStatus::Mfj,
        150_000.0,
        0.0,
        40_000.0,
        34_000.0,
        68,
    ));
    assert_close(
        "MN MFJ full SS taxed",
        ss_high.state_taxable_ss,
        34_000.0,
        DOLLAR_TOL,
    );

    // Test 6: MN +1% NII surtax on LTCG > $1,000,000
    let mn_cg = compute_state_tax_detailed(&wage_input(
        StateCode::MN,
        FilingStatus::Single,
        0.0,
        1_200_000.0,
        60,
    ));
    assert_close("MN LTCG >$1M marg", mn_cg.marginal_ltcg_rate, 0.1085, 1e-9);
}

#[test]
fn no_income_tax_states_and_washington_ltcg_surtax() {
    for code in [
        StateCode::AK,
        StateCode::FL,
        StateCode::NV,
        StateCode::NH,
        StateCode::SD,
        StateCode::TN,
        StateCode::TX,
        StateCode::WY,
    ] {
        let r = compute_state_tax_detailed(&retire_input(
            code,
            FilingStatus::Mfj,
            300_000.0,
            2_000_000.0,
            50_000.0,
            42_500.0,
            68,
        ));
        assert_eq!(r.total_state_and_local_tax, 0.0, "{code:?} must be $0");
        assert_eq!(r.marginal_ordinary_rate, 0.0);
        assert_eq!(r.marginal_ltcg_rate, 0.0);
    }

    // WA: $0 on wages and retirement distributions
    let wa_ret = compute_state_tax_detailed(&retire_input(
        StateCode::WA,
        FilingStatus::Mfj,
        500_000.0,
        250_000.0, // below $278k standard deduction
        50_000.0,
        42_500.0,
        68,
    ));
    assert_eq!(wa_ret.total_state_and_local_tax, 0.0);
    assert_eq!(wa_ret.marginal_ordinary_rate, 0.0);
    assert_eq!(wa_ret.marginal_ltcg_rate, 0.0);

    // WA: 7% on LTCG between $278k and $1,278k
    let wa_mid = compute_state_tax_detailed(&wage_input(
        StateCode::WA,
        FilingStatus::Single,
        200_000.0,
        500_000.0,
        50,
    ));
    assert_close(
        "WA $500k LTCG tax",
        wa_mid.state_income_tax,
        (500_000.0 - 278_000.0) * 0.07,
        DOLLAR_TOL,
    );
    assert_close("WA $500k LTCG marg", wa_mid.marginal_ltcg_rate, 0.07, 1e-9);
    assert_eq!(wa_mid.marginal_ordinary_rate, 0.0);

    // WA: 9% above $1M taxable capital gain (LTCG > $1,278,000)
    let wa_hi = compute_state_tax_detailed(&wage_input(
        StateCode::WA,
        FilingStatus::Mfj,
        0.0,
        1_500_000.0,
        60,
    ));
    let expected_wa_hi = 1_000_000.0 * 0.07 + (1_500_000.0 - 278_000.0 - 1_000_000.0) * 0.09;
    assert_close(
        "WA $1.5M LTCG tax",
        wa_hi.state_income_tax,
        expected_wa_hi,
        DOLLAR_TOL,
    );
    assert_close("WA $1.5M LTCG marg", wa_hi.marginal_ltcg_rate, 0.09, 1e-9);
}

#[test]
fn retirement_exclusions_il_pa_ms_ia55_and_capped_states() {
    // IL, PA, MS: 100% exempt on retirement distributions, taxed on wages
    for (code, expected_wage_rate) in [
        (StateCode::IL, 0.0495),
        (StateCode::PA, 0.0307),
        (StateCode::MS, 0.04),
    ] {
        let ret = compute_state_tax_detailed(&retire_input(
            code,
            FilingStatus::Single,
            150_000.0,
            0.0,
            30_000.0,
            25_500.0,
            66,
        ));
        assert_eq!(
            ret.total_state_and_local_tax, 0.0,
            "{code:?} retirement exempt"
        );
        assert_eq!(ret.marginal_ordinary_rate, 0.0);

        let work =
            compute_state_tax_detailed(&wage_input(code, FilingStatus::Single, 150_000.0, 0.0, 40));
        assert!(work.state_income_tax > 3_000.0, "{code:?} must tax wages");
        assert_close(
            "wage rate",
            work.marginal_ordinary_rate,
            expected_wage_rate,
            1e-9,
        );
    }

    // IA: age 54 taxed (3.8%), age 55+ fully exempt on retirement distributions
    let ia_54 = compute_state_tax_detailed(&retire_input(
        StateCode::IA,
        FilingStatus::Single,
        100_000.0,
        0.0,
        0.0,
        0.0,
        54,
    ));
    let expected_ia_54 = (100_000.0 - 16_100.0) * 0.038 - 40.0;
    assert_close(
        "IA age 54 IRA tax",
        ia_54.state_income_tax,
        expected_ia_54,
        DOLLAR_TOL,
    );

    let ia_55 = compute_state_tax_detailed(&retire_input(
        StateCode::IA,
        FilingStatus::Single,
        100_000.0,
        0.0,
        0.0,
        0.0,
        55,
    ));
    assert_eq!(ia_55.state_income_tax, 0.0);
    assert_eq!(ia_55.marginal_ordinary_rate, 0.0);

    // GA age 65+: $65k Single / $130k MFJ retirement exclusion
    let ga_65 = compute_state_tax_detailed(&retire_input(
        StateCode::GA,
        FilingStatus::Mfj,
        120_000.0,
        0.0,
        40_000.0,
        34_000.0,
        66,
    ));
    assert_eq!(
        ga_65.state_income_tax, 0.0,
        "GA MFJ 65+ excludes up to $130k"
    );

    // NY age 65: $20k Single exclusion + $8k std ded => $28k sheltered; $100k IRA taxes $72k
    let ny_65 = compute_state_tax_detailed(&retire_input(
        StateCode::NY,
        FilingStatus::Single,
        100_000.0,
        0.0,
        0.0,
        0.0,
        65,
    ));
    assert_close(
        "NY retirement excl",
        ny_65.retirement_exclusion_used,
        20_000.0,
        DOLLAR_TOL,
    );
    assert_close(
        "NY taxable ord",
        ny_65.state_taxable_ordinary,
        72_000.0,
        DOLLAR_TOL,
    );

    // NJ age 65: up to $100k MFJ excluded when AGI <= $150k, $0 excluded when AGI > $150k
    let nj_under = compute_state_tax_detailed(&retire_input(
        StateCode::NJ,
        FilingStatus::Mfj,
        95_000.0,
        0.0,
        30_000.0,
        25_500.0, // AGI = 120,500 <= 150k
        66,
    ));
    assert_eq!(nj_under.state_income_tax, 0.0);
    let nj_over = compute_state_tax_detailed(&retire_input(
        StateCode::NJ,
        FilingStatus::Mfj,
        160_000.0,
        0.0,
        0.0,
        0.0, // AGI = 160,000 > 150k
        66,
    ));
    assert!(nj_over.state_income_tax > 5_000.0);
}

#[test]
fn social_security_8_taxing_states_and_west_virginia_2026_exemption() {
    // WV: 100% exempt on Social Security starting 2026 even at high AGI!
    let wv = compute_state_tax_detailed(&retire_input(
        StateCode::WV,
        FilingStatus::Single,
        150_000.0,
        0.0,
        40_000.0,
        34_000.0,
        68,
    ));
    assert_eq!(
        wv.state_taxable_ss, 0.0,
        "WV must exempt 100% of SS in 2026"
    );

    // CO: 65+ fully exempt on SS; age 62 with high AGI taxes SS above $20k shared cap
    let co_65 = compute_state_tax_detailed(&retire_input(
        StateCode::CO,
        FilingStatus::Single,
        150_000.0,
        0.0,
        40_000.0,
        34_000.0,
        65,
    ));
    assert_eq!(co_65.state_taxable_ss, 0.0);
    let co_62 = compute_state_tax_detailed(&retire_input(
        StateCode::CO,
        FilingStatus::Single,
        100_000.0,
        0.0,
        40_000.0,
        34_000.0,
        62,
    ));
    assert_close(
        "CO age 62 high-AGI SS",
        co_62.state_taxable_ss,
        34_000.0,
        DOLLAR_TOL,
    );

    // CT: exempt below $75k Single; capped at 25% of gross SS above
    let ct_hi = compute_state_tax_detailed(&retire_input(
        StateCode::CT,
        FilingStatus::Single,
        100_000.0,
        0.0,
        40_000.0,
        34_000.0,
        68,
    ));
    assert_close(
        "CT 25% SS cap",
        ct_hi.state_taxable_ss,
        10_000.0,
        DOLLAR_TOL,
    );

    // MT: taxes federally taxable SS + $5,660 senior deduction per 65+
    let mt = compute_state_tax_detailed(&retire_input(
        StateCode::MT,
        FilingStatus::Single,
        60_000.0,
        0.0,
        40_000.0,
        34_000.0,
        68,
    ));
    assert_close("MT SS taxed", mt.state_taxable_ss, 34_000.0, DOLLAR_TOL);

    // NM: exempt <= $100k Single, fully taxed above
    let nm_lo = compute_state_tax_detailed(&retire_input(
        StateCode::NM,
        FilingStatus::Single,
        60_000.0,
        0.0,
        40_000.0,
        34_000.0, // AGI 94k <= 100k
        68,
    ));
    assert_eq!(nm_lo.state_taxable_ss, 0.0);
    let nm_hi = compute_state_tax_detailed(&retire_input(
        StateCode::NM,
        FilingStatus::Single,
        80_000.0,
        0.0,
        40_000.0,
        34_000.0, // AGI 114k > 100k
        68,
    ));
    assert_close("NM >$100k SS", nm_hi.state_taxable_ss, 34_000.0, DOLLAR_TOL);

    // RI: exempt at age 67+ when AGI <= $110,500; taxed below FRA (65)
    let ri_67 = compute_state_tax_detailed(&retire_input(
        StateCode::RI,
        FilingStatus::Single,
        60_000.0,
        0.0,
        40_000.0,
        34_000.0,
        67,
    ));
    assert_eq!(ri_67.state_taxable_ss, 0.0);
    let ri_65 = compute_state_tax_detailed(&retire_input(
        StateCode::RI,
        FilingStatus::Single,
        60_000.0,
        0.0,
        40_000.0,
        34_000.0,
        65,
    ));
    assert_close(
        "RI under FRA SS",
        ri_65.state_taxable_ss,
        34_000.0,
        DOLLAR_TOL,
    );

    // VT: exempt <= $55k Single, 50% at $60k, 100% at >= $65k
    let vt_mid = compute_state_tax_detailed(&retire_input(
        StateCode::VT,
        FilingStatus::Single,
        40_000.0,
        0.0,
        30_000.0,
        20_000.0, // AGI = 60,000 -> 50% of $10k phaseout
        68,
    ));
    assert_close(
        "VT 50% SS phaseout",
        vt_mid.state_taxable_ss,
        10_000.0,
        DOLLAR_TOL,
    );

    // UT: SS credit eliminates tax on SS below $54k Single, phases out at 2.5% above
    let ut_lo = compute_state_tax_detailed(&retire_input(
        StateCode::UT,
        FilingStatus::Single,
        30_000.0,
        0.0,
        25_000.0,
        15_000.0, // AGI = 45,000 <= 54,000
        68,
    ));
    let ut_no_ss = compute_state_tax_detailed(&retire_input(
        StateCode::UT,
        FilingStatus::Single,
        30_000.0,
        0.0,
        0.0,
        0.0,
        68,
    ));
    // Note: std ded credit shrinks slightly as AGI rises from 30k->45k, while SS credit offsets 4.5% of SS
    assert!(ut_lo.credits_used > ut_no_ss.credits_used);
}

#[test]
fn ltcg_special_states_and_top_bracket_spot_checks() {
    // MO: 100% LTCG exempt
    let mo_cg = compute_state_tax_detailed(&wage_input(
        StateCode::MO,
        FilingStatus::Single,
        0.0,
        250_000.0,
        60,
    ));
    assert_eq!(mo_cg.state_income_tax, 0.0);
    assert_eq!(mo_cg.marginal_ltcg_rate, 0.0);

    // Partial LTCG exclusions / preferential schedules pay strictly less on LTCG than wages
    for code in [
        StateCode::AR,
        StateCode::AZ,
        StateCode::HI,
        StateCode::MT,
        StateCode::ND,
        StateCode::NM,
        StateCode::SC,
        StateCode::WI,
    ] {
        let on_wages =
            compute_state_tax_detailed(&wage_input(code, FilingStatus::Single, 150_000.0, 0.0, 50));
        let on_ltcg =
            compute_state_tax_detailed(&wage_input(code, FilingStatus::Single, 0.0, 150_000.0, 50));
        assert!(
            on_ltcg.state_income_tax < on_wages.state_income_tax,
            "{code:?} LTCG tax ({}) should be < wage tax ({})",
            on_ltcg.state_income_tax,
            on_wages.state_income_tax
        );
    }

    // CA top bracket 13.3% > $1M Single
    let ca_hi = compute_state_tax_detailed(&wage_input(
        StateCode::CA,
        FilingStatus::Single,
        1_200_000.0,
        0.0,
        45,
    ));
    assert_close("CA top rate", ca_hi.marginal_ordinary_rate, 0.133, 1e-9);

    // MA 5% below $1,083,150, 9% above
    let ma_mid = compute_state_tax_detailed(&wage_input(
        StateCode::MA,
        FilingStatus::Single,
        200_000.0,
        0.0,
        45,
    ));
    let ma_hi = compute_state_tax_detailed(&wage_input(
        StateCode::MA,
        FilingStatus::Single,
        1_200_000.0,
        0.0,
        45,
    ));
    assert_close("MA 5% base", ma_mid.marginal_ordinary_rate, 0.05, 1e-9);
    assert_close("MA 9% surtax", ma_hi.marginal_ordinary_rate, 0.09, 1e-9);

    // OH: 0% up to $26,050 taxable, 2.75% above
    let oh_lo = compute_state_tax_detailed(&wage_input(
        StateCode::OH,
        FilingStatus::Single,
        25_000.0,
        0.0,
        45,
    ));
    let oh_hi = compute_state_tax_detailed(&wage_input(
        StateCode::OH,
        FilingStatus::Single,
        100_000.0,
        0.0,
        45,
    ));
    assert_eq!(oh_lo.state_income_tax, 0.0);
    assert_close(
        "OH $100k tax",
        oh_hi.state_income_tax,
        (100_000.0 - 2_400.0 - 26_050.0) * 0.0275,
        DOLLAR_TOL,
    );
    assert_close("OH $100k marg", oh_hi.marginal_ordinary_rate, 0.0275, 1e-9);

    // NC: 3.99% flat above $12,750 Single
    let nc = compute_state_tax_detailed(&wage_input(
        StateCode::NC,
        FilingStatus::Single,
        100_000.0,
        0.0,
        45,
    ));
    assert_close(
        "NC $100k tax",
        nc.state_income_tax,
        (100_000.0 - 12_750.0) * 0.0399,
        DOLLAR_TOL,
    );

    // MD: +2% LTCG surtax above $350k AGI
    let md_hi = compute_state_tax_detailed(&wage_input(
        StateCode::MD,
        FilingStatus::Single,
        300_000.0,
        100_000.0, // AGI = 400k > 350k
        50,
    ));
    assert_close(
        "MD LTCG surtax marg",
        md_hi.marginal_ltcg_rate,
        0.0575 + 0.02,
        1e-9,
    );

    // NY + NYC local tax (3.876%)
    let mut nyc_in = wage_input(StateCode::NY, FilingStatus::Single, 150_000.0, 0.0, 40);
    nyc_in.local_tax_rate = 0.03876;
    let nyc = compute_state_tax_detailed(&nyc_in);
    assert_close(
        "NYC local tax",
        nyc.local_income_tax,
        (150_000.0 - 8_000.0) * 0.03876,
        DOLLAR_TOL,
    );
    assert_close(
        "NY + NYC marginal",
        nyc.marginal_ordinary_rate,
        0.059 + 0.03876,
        1e-9,
    );
}

#[test]
fn annual_tax_core_effective_marginal_matches_empirical_finite_difference() {
    let cases = [
        (
            "MN MFJ working wages",
            TaxConfig {
                filing_status: FilingStatus::Mfj,
                state_code: Some(StateCode::MN),
                include_irmaa: false,
                ..TaxConfig::default()
            },
            AnnualTaxInput {
                ordinary_income: 180_000.0,
                retirement_ordinary_income: Some(0.0),
                primary_age: 42,
                partner_age: Some(40),
                ..AnnualTaxInput::default()
            },
        ),
        (
            "MN MFJ retiree inside SS phaseout",
            TaxConfig {
                filing_status: FilingStatus::Mfj,
                state_code: Some(StateCode::MN),
                include_irmaa: false,
                ..TaxConfig::default()
            },
            AnnualTaxInput {
                ordinary_income: 95_000.0,
                ss_gross: 40_000.0,
                primary_age: 68,
                partner_age: Some(67),
                ..AnnualTaxInput::default()
            },
        ),
        (
            "IL worker vs retiree wages",
            TaxConfig {
                filing_status: FilingStatus::Single,
                state_code: Some(StateCode::IL),
                include_irmaa: false,
                ..TaxConfig::default()
            },
            AnnualTaxInput {
                ordinary_income: 120_000.0,
                retirement_ordinary_income: Some(0.0),
                primary_age: 45,
                ..AnnualTaxInput::default()
            },
        ),
        (
            "IL retiree IRA (0% state)",
            TaxConfig {
                filing_status: FilingStatus::Single,
                state_code: Some(StateCode::IL),
                include_irmaa: false,
                ..TaxConfig::default()
            },
            AnnualTaxInput {
                ordinary_income: 120_000.0,
                primary_age: 66,
                ..AnnualTaxInput::default()
            },
        ),
        (
            "NY + NYC local wages",
            TaxConfig {
                filing_status: FilingStatus::Single,
                state_code: Some(StateCode::NY),
                local_tax_rate: 0.03876,
                include_irmaa: false,
                ..TaxConfig::default()
            },
            AnnualTaxInput {
                ordinary_income: 160_000.0,
                retirement_ordinary_income: Some(0.0),
                primary_age: 38,
                ..AnnualTaxInput::default()
            },
        ),
        (
            "UT retiree inside SS credit phaseout",
            TaxConfig {
                filing_status: FilingStatus::Single,
                state_code: Some(StateCode::UT),
                include_irmaa: false,
                ..TaxConfig::default()
            },
            AnnualTaxInput {
                ordinary_income: 45_000.0,
                ss_gross: 25_000.0,
                primary_age: 67,
                ..AnnualTaxInput::default()
            },
        ),
    ];

    for (label, cfg, base_in) in cases {
        let bump_in = AnnualTaxInput {
            ordinary_income: base_in.ordinary_income + 100.0,
            ..base_in
        };
        let t0 = compute_annual_tax_core(&base_in, &cfg);
        let t1 = compute_annual_tax_core(&bump_in, &cfg);
        let empirical = (t1.total_tax - t0.total_tax) / 100.0;
        assert_close(label, t0.effective_marginal_rate, empirical, 5e-4);
    }
}

#[test]
fn withdrawal_solver_and_legacy_fallback_parity() {
    // 1. Legacy fallback when state_code is None matches flat state_tax_rate identically
    let legacy_cfg = TaxConfig {
        filing_status: FilingStatus::Mfj,
        regime_mode: TaxRegimeMode::Progressive,
        state_tax_rate: 0.05,
        state_taxes_social_security: false,
        state_code: None,
        local_tax_rate: 0.0,
        ..TaxConfig::default()
    };
    let legacy_in = AnnualTaxInput {
        ordinary_income: 110_000.0,
        ltcg_income: 20_000.0,
        ss_gross: 36_000.0,
        primary_age: 67,
        partner_age: Some(66),
        ..AnnualTaxInput::default()
    };
    let bd = compute_annual_tax(&legacy_in, &legacy_cfg);
    // std_ded MFJ both 65+ = 32,200 + 3,300 = 35,500; state_gross = 130,000 => state_taxable = 94,500
    assert_close(
        "legacy state taxable",
        bd.state_taxable_income,
        94_500.0,
        DOLLAR_TOL,
    );
    assert_close(
        "legacy state tax",
        bd.state_tax,
        94_500.0 * 0.05,
        DOLLAR_TOL,
    );

    // 2. Withdrawal solver converges accurately under progressive state schedules (MN, IL, CA, WA)
    for code in [StateCode::MN, StateCode::IL, StateCode::CA, StateCode::WA] {
        let cfg = TaxConfig {
            filing_status: FilingStatus::Mfj,
            regime_mode: TaxRegimeMode::Progressive,
            state_code: Some(code),
            include_irmaa: false,
            ..TaxConfig::default()
        };
        let buckets = AccountBalances {
            traditional: 1_200_000.0,
            taxable: 400_000.0,
            roth: 200_000.0,
        };
        let target = 120_000.0;
        let solved = solve_after_tax_withdrawal(
            target,
            buckets,
            0.40,
            0.0,
            40_000.0,
            0.0,
            68,
            Some(67),
            &cfg,
        );
        assert_close(
            &format!("{code:?} net cash delivered"),
            solved.net_cash_delivered,
            target,
            0.10,
        );
        // Verify exact agreement between withdrawal solver's FastTaxCtx and compute_annual_tax_core
        let direct = compute_annual_tax_core(
            &AnnualTaxInput {
                ordinary_income: solved.withdrawn_traditional,
                ltcg_income: solved.realized_ltcg,
                ss_gross: 40_000.0,
                primary_age: 68,
                partner_age: Some(67),
                ..AnnualTaxInput::default()
            },
            &cfg,
        );
        assert_close(
            &format!("{code:?} state tax parity"),
            solved.tax.state_tax,
            direct.state_tax,
            0.02,
        );
        assert_close(
            &format!("{code:?} total tax parity"),
            solved.tax.total_tax,
            direct.total_tax,
            0.02,
        );
    }
}
