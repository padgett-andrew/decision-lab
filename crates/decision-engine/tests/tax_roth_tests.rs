//! Deterministic unit, IRS-table, solver-convergence, and Roth conversion lab tests
//! for `decision_engine::tax`.

use decision_engine::tax::{
    annual_irmaa_surcharge, bracket_cap_for_target_rate, compute_annual_tax,
    compute_annual_tax_core, compute_household_rmd, compute_ltcg_tax, compute_niit,
    compute_ordinary_income_tax, compute_rmd, compute_taxable_social_security,
    evaluate_roth_conversion_lab, first_irmaa_cliff, headroom_before_next_irmaa_cliff,
    irmaa_tier_for_magi, max_other_magi_for_zero_ss_tax, medicare_covered_persons, rmd_start_age,
    solve_after_tax_withdrawal, solve_after_tax_withdrawal_request, standard_deduction,
    uniform_lifetime_divisor, AnnualTaxInput, IrmaaLookbackBuffer, RothConversionLabInput,
    WithdrawalSolveRequest, ROTH_SWEEP_BRACKETS_PCT, UNIFORM_LIFETIME_TABLE,
};
use decision_engine::types::{AccountBalances, FilingStatus, TaxConfig, TaxRegimeMode};

const DOLLAR_TOL: f64 = 1e-6;

fn assert_close(label: &str, actual: f64, expected: f64, tol: f64) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.6}, expected={expected:.6}, diff={diff:.6} > {tol:.6}"
    );
}

#[test]
fn standard_deduction_2026_base_and_age_65_add_ons() {
    assert_close(
        "single under 65",
        standard_deduction(FilingStatus::Single, 64, None),
        16_100.0,
        DOLLAR_TOL,
    );
    assert_close(
        "single 65+",
        standard_deduction(FilingStatus::Single, 65, None),
        18_150.0,
        DOLLAR_TOL,
    );
    assert_close(
        "mfj both under 65",
        standard_deduction(FilingStatus::Mfj, 62, Some(60)),
        32_200.0,
        DOLLAR_TOL,
    );
    assert_close(
        "mfj one 65+",
        standard_deduction(FilingStatus::Mfj, 65, Some(62)),
        33_850.0,
        DOLLAR_TOL,
    );
    assert_close(
        "mfj both 65+",
        standard_deduction(FilingStatus::Mfj, 68, Some(66)),
        35_500.0,
        DOLLAR_TOL,
    );
}

#[test]
fn federal_ordinary_brackets_2026_single_and_mfj_exact() {
    let single = TaxConfig {
        filing_status: FilingStatus::Single,
        ..TaxConfig::default()
    };
    let (t0, m0) = compute_ordinary_income_tax(0.0, &single);
    assert_close("zero tax", t0, 0.0, DOLLAR_TOL);
    assert_close("zero marginal", m0, 0.0, DOLLAR_TOL);

    // Top of 10% bracket: $12,400 * 10% = $1,240
    let (t10, m10) = compute_ordinary_income_tax(12_400.0, &single);
    assert_close("single 10% top", t10, 1_240.0, DOLLAR_TOL);
    assert_close("single 10% rate", m10, 0.10, DOLLAR_TOL);

    // Top of 12% bracket: $1,240 + ($50,400 - $12,400) * 12% = $1,240 + $4,560 = $5,800
    let (t12, m12) = compute_ordinary_income_tax(50_400.0, &single);
    assert_close("single 12% top", t12, 5_800.0, DOLLAR_TOL);
    assert_close("single 12% rate", m12, 0.12, DOLLAR_TOL);

    // Top of 22% bracket: $5,800 + ($105,700 - $50,400) * 22% = $5,800 + $12,166 = $17,966
    let (t22, m22) = compute_ordinary_income_tax(105_700.0, &single);
    assert_close("single 22% top", t22, 17_966.0, DOLLAR_TOL);
    assert_close("single 22% rate", m22, 0.22, DOLLAR_TOL);

    // Into 37% bracket ($700,600 single):
    // 10%: 1,240
    // 12%: 4,560
    // 22%: 12,166
    // 24%: (201,775 - 105,700) * 0.24 = 23,058
    // 32%: (256,225 - 201,775) * 0.32 = 17,424
    // 35%: (640,600 - 256,225) * 0.35 = 134,531.25
    // 37%: (700,600 - 640,600) * 0.37 = 22,200
    let expected_high = 1_240.0 + 4_560.0 + 12_166.0 + 23_058.0 + 17_424.0 + 134_531.25 + 22_200.0;
    let (t37, m37) = compute_ordinary_income_tax(700_600.0, &single);
    assert_close("single 37%", t37, expected_high, DOLLAR_TOL);
    assert_close("single 37% rate", m37, 0.37, DOLLAR_TOL);

    // MFJ exact check at top of 22% ($211,400 = exactly 2x single)
    let mfj = TaxConfig {
        filing_status: FilingStatus::Mfj,
        ..TaxConfig::default()
    };
    let (tm22, mm22) = compute_ordinary_income_tax(211_400.0, &mfj);
    assert_close("mfj 22% top == 2x single", tm22, 2.0 * t22, DOLLAR_TOL);
    assert_close("mfj 22% rate", mm22, 0.22, DOLLAR_TOL);

    // Bracket cap helper checks
    assert_close(
        "single 22% cap",
        bracket_cap_for_target_rate(0.22, FilingStatus::Single),
        105_700.0,
        DOLLAR_TOL,
    );
    assert_close(
        "mfj 24% cap",
        bracket_cap_for_target_rate(0.24, FilingStatus::Mfj),
        403_550.0,
        DOLLAR_TOL,
    );
}

#[test]
fn ltcg_stacking_across_0_15_20_brackets_and_unused_std_deduction() {
    let single = TaxConfig {
        filing_status: FilingStatus::Single,
        include_niit: false,
        include_irmaa: false,
        ..TaxConfig::default()
    };
    // Ordinary taxable $40,000 + LTCG $20,000:
    // $9,450 fits in 0% (up to $49,450), remaining $10,550 taxed at 15% = $1,582.50.
    let (tax_split, rate_split) = compute_ltcg_tax(40_000.0, 20_000.0, &single);
    assert_close("single LTCG 0/15 split", tax_split, 1_582.50, DOLLAR_TOL);
    assert_close("single LTCG marginal 15%", rate_split, 0.15, DOLLAR_TOL);

    // High income straddling 15%/20% ($545,500):
    // Ordinary taxable $500,000 + LTCG $100,000 => $45,500 @ 15% + $54,500 @ 20%.
    let (tax_top, rate_top) = compute_ltcg_tax(500_000.0, 100_000.0, &single);
    assert_close(
        "single LTCG 15/20 split",
        tax_top,
        45_500.0 * 0.15 + 54_500.0 * 0.20,
        DOLLAR_TOL,
    );
    assert_close("single LTCG marginal 20%", rate_top, 0.20, DOLLAR_TOL);

    // MFJ: $0 ordinary income + $110,000 LTCG at age 60 ($32,200 std deduction):
    // Unused deduction reduces LTCG to $77,800 <= $98,900 -> $0 federal LTCG tax!
    let mfj = TaxConfig {
        filing_status: FilingStatus::Mfj,
        include_niit: false,
        include_irmaa: false,
        ..TaxConfig::default()
    };
    let bd = compute_annual_tax(
        &AnnualTaxInput {
            ordinary_income: 0.0,
            ltcg_income: 110_000.0,
            ss_gross: 0.0,
            primary_age: 60,
            partner_age: Some(60),
            ..AnnualTaxInput::default()
        },
        &mfj,
    );
    assert_close(
        "mfj taxable LTCG after std ded",
        bd.taxable_ltcg_income,
        77_800.0,
        DOLLAR_TOL,
    );
    assert_close("mfj 0% LTCG tax", bd.federal_ltcg_tax, 0.0, DOLLAR_TOL);
    assert_close("mfj 0% total tax", bd.total_tax, 0.0, DOLLAR_TOL);
}

#[test]
fn niit_thresholds_and_ordinary_income_stacking_interaction() {
    let single = TaxConfig {
        filing_status: FilingStatus::Single,
        include_niit: true,
        include_irmaa: false,
        ..TaxConfig::default()
    };
    // Below $200k MAGI -> $0 NIIT
    assert_close(
        "niit below single threshold",
        compute_niit(199_000.0, 50_000.0, &single),
        0.0,
        DOLLAR_TOL,
    );
    // $220k MAGI with $50k NII -> 3.8% * min(50k, 20k) = $760
    assert_close(
        "niit capped by magi excess",
        compute_niit(220_000.0, 50_000.0, &single),
        760.0,
        DOLLAR_TOL,
    );
    // IRA distribution alone ($300k ordinary, $0 LTCG/NII) -> $0 NIIT
    let bd_ira_only = compute_annual_tax(
        &AnnualTaxInput {
            ordinary_income: 300_000.0,
            ltcg_income: 0.0,
            primary_age: 62,
            ..AnnualTaxInput::default()
        },
        &single,
    );
    assert_close(
        "ira only pays zero niit",
        bd_ira_only.niit_tax,
        0.0,
        DOLLAR_TOL,
    );

    // MFJ $220k IRA ordinary + $60k LTCG => MAGI $280k ($30k above $250k MFJ threshold)
    // NIIT = 3.8% * min($60k, $30k) = $1,140
    let mfj = TaxConfig {
        filing_status: FilingStatus::Mfj,
        include_niit: true,
        include_irmaa: false,
        ..TaxConfig::default()
    };
    let bd_mfj = compute_annual_tax(
        &AnnualTaxInput {
            ordinary_income: 220_000.0,
            ltcg_income: 60_000.0,
            primary_age: 62,
            partner_age: Some(62),
            ..AnnualTaxInput::default()
        },
        &mfj,
    );
    assert_close(
        "mfj niit triggered by ira + ltcg",
        bd_mfj.niit_tax,
        1_140.0,
        DOLLAR_TOL,
    );
}

#[test]
fn tax_hike_shift_multiplier_and_state_tax_controls() {
    let base_cfg = TaxConfig {
        filing_status: FilingStatus::Single,
        include_irmaa: false,
        include_niit: false,
        ..TaxConfig::default()
    };
    let shift_cfg = TaxConfig {
        future_tax_rate_shift: 0.03,
        ..base_cfg.clone()
    };
    let mult_cfg = TaxConfig {
        tax_hike_multiplier: 1.10,
        ..base_cfg.clone()
    };
    let state_cfg = TaxConfig {
        state_tax_rate: 0.05,
        ..base_cfg.clone()
    };

    let input = AnnualTaxInput {
        ordinary_income: 100_000.0,
        ltcg_income: 0.0,
        primary_age: 60,
        ..AnnualTaxInput::default()
    };
    let b_base = compute_annual_tax(&input, &base_cfg);
    let b_shift = compute_annual_tax(&input, &shift_cfg);
    let b_mult = compute_annual_tax(&input, &mult_cfg);
    let b_state = compute_annual_tax(&input, &state_cfg);

    // Taxable ordinary = 100,000 - 16,100 = 83,900
    assert_close(
        "+3% shift raises ordinary tax by exactly 3% of taxable income",
        b_shift.federal_ordinary_tax - b_base.federal_ordinary_tax,
        83_900.0 * 0.03,
        DOLLAR_TOL,
    );
    assert_close(
        "1.10x multiplier scales ordinary tax by 10%",
        b_mult.federal_ordinary_tax,
        b_base.federal_ordinary_tax * 1.10,
        DOLLAR_TOL,
    );
    assert_close(
        "5% flat state tax on state taxable income",
        b_state.state_tax,
        83_900.0 * 0.05,
        DOLLAR_TOL,
    );
    assert_eq!(b_base.bracket_headroom.len(), 6);
    assert_close(
        "remaining room in 22% bracket",
        b_base.bracket_headroom[2].remaining_room,
        105_700.0 - 83_900.0,
        DOLLAR_TOL,
    );
}

#[test]
fn social_security_provisional_income_0_50_85_and_torpedo_derivative() {
    // Single: base1 = $25k, base2 = $34k
    let r0 = compute_taxable_social_security(30_000.0, 5_000.0, FilingStatus::Single, false);
    assert_close("ss 0% tier", r0.taxable_ss, 0.0, DOLLAR_TOL);
    assert_close(
        "ss 0% torpedo",
        r0.torpedo_marginal_inclusion,
        0.0,
        DOLLAR_TOL,
    );
    assert_close(
        "max other magi for 0% ss tax",
        max_other_magi_for_zero_ss_tax(30_000.0, FilingStatus::Single),
        10_000.0,
        DOLLAR_TOL,
    );

    // 50% tier: other=$15k, ss=$30k -> prov=$30k -> 50% * ($30k - $25k) = $2,500
    let r50 = compute_taxable_social_security(30_000.0, 15_000.0, FilingStatus::Single, false);
    assert_close("ss 50% tier", r50.taxable_ss, 2_500.0, DOLLAR_TOL);
    assert_close(
        "ss 50% torpedo",
        r50.torpedo_marginal_inclusion,
        0.50,
        DOLLAR_TOL,
    );

    // 85% tier: other=$25k, ss=$30k -> prov=$40k -> $4,500 + 85% * $6,000 = $9,600
    let r85 = compute_taxable_social_security(30_000.0, 25_000.0, FilingStatus::Single, true);
    assert_close("ss 85% tier", r85.taxable_ss, 9_600.0, DOLLAR_TOL);
    assert_close(
        "ss 85% state taxable",
        r85.state_taxable_ss,
        9_600.0,
        DOLLAR_TOL,
    );
    assert_close(
        "ss 85% torpedo",
        r85.torpedo_marginal_inclusion,
        0.85,
        DOLLAR_TOL,
    );

    // 85% ceiling: other=$100k, ss=$30k -> capped at 85% * $30k = $25,500, torpedo returns to 0
    let rcap = compute_taxable_social_security(30_000.0, 100_000.0, FilingStatus::Single, false);
    assert_close("ss 85% cap", rcap.taxable_ss, 25_500.0, DOLLAR_TOL);
    assert_close("ss cap fraction", rcap.taxable_fraction, 0.85, DOLLAR_TOL);
    assert_close(
        "ss cap torpedo",
        rcap.torpedo_marginal_inclusion,
        0.0,
        DOLLAR_TOL,
    );

    // Small-SS edge case (IRS Form 1040 Line 14 cap: min(0.5 * ss, 0.5 * gap)):
    // Single, ss=$4,000, other=$33,000 -> prov=$35,000 -> min($2,000, $4,500) + 0.85*$1,000 = $2,850
    let rsmall = compute_taxable_social_security(4_000.0, 33_000.0, FilingStatus::Single, false);
    assert_close(
        "small ss line 14 cap",
        rsmall.taxable_ss,
        2_850.0,
        DOLLAR_TOL,
    );

    // MFJ check: base1=$32k, base2=$44k -> other=$35k, ss=$40k -> prov=$55k
    // tier1 = $6,000, tier2 = 0.85 * ($55k - $44k) = $9,350 -> total = $15,350
    let rmfj = compute_taxable_social_security(40_000.0, 35_000.0, FilingStatus::Mfj, false);
    assert_close("mfj 85% tier", rmfj.taxable_ss, 15_350.0, DOLLAR_TOL);

    // Verify SS tax torpedo numerically inside `compute_annual_tax`:
    // Single age 66 (std ded $18,150), ss=$40,000, other=$52,000:
    // prov=$72,000 -> taxable_ss = 4,500 + 0.85*(72,000-34,000) = 36,800 -> capped at 34,000 (wait: pick lower other so still inside 85% ramp!)
    // Pick other=$40,000, ss=$40,000 -> prov=$60,000 -> taxable_ss = 4,500 + 0.85*26,000 = $26,600 (< $34,000 cap!)
    // gross_ord = 40,000 + 26,600 = 66,600; taxable_ord = 66,600 - 18,150 = 48,450 (inside 12% bracket up to $50,400!)
    // Adding +$100 ordinary adds $185 taxable -> 12% * 1.85 = 22.2% effective marginal rate!
    let cfg_no_state_ss = TaxConfig {
        filing_status: FilingStatus::Single,
        include_irmaa: false,
        include_niit: false,
        state_tax_rate: 0.05,
        state_taxes_social_security: false,
        ..TaxConfig::default()
    };
    let cfg_with_state_ss = TaxConfig {
        state_taxes_social_security: true,
        ..cfg_no_state_ss.clone()
    };
    let base_in = AnnualTaxInput {
        ordinary_income: 40_000.0,
        ss_gross: 40_000.0,
        primary_age: 66,
        ..AnnualTaxInput::default()
    };
    let bump_in = AnnualTaxInput {
        ordinary_income: 40_100.0,
        ..base_in
    };
    let t0 = compute_annual_tax(&base_in, &cfg_no_state_ss);
    let t1 = compute_annual_tax(&bump_in, &cfg_no_state_ss);
    let empirical_marg = (t1.total_tax - t0.total_tax) / 100.0;
    // 12% * 1.85 federal (22.2%) + 5% state on non-SS = 27.2%
    assert_close(
        "torpedo + state-exempt-ss empirical",
        empirical_marg,
        0.272,
        1e-6,
    );
    assert_close(
        "torpedo + state-exempt-ss reported",
        t0.effective_marginal_rate,
        0.272,
        1e-6,
    );

    let ts0 = compute_annual_tax(&base_in, &cfg_with_state_ss);
    let ts1 = compute_annual_tax(&bump_in, &cfg_with_state_ss);
    let empirical_marg_state_ss = (ts1.total_tax - ts0.total_tax) / 100.0;
    // (12% + 5%) * 1.85 = 31.45%
    assert_close(
        "torpedo + state-taxes-ss empirical",
        empirical_marg_state_ss,
        0.3145,
        1e-6,
    );
    assert_close(
        "state tax increases by 5% * taxable_ss",
        ts0.state_tax - t0.state_tax,
        t0.taxable_ss * 0.05,
        DOLLAR_TOL,
    );
}

#[test]
fn secure_2_0_rmd_ages_73_vs_75_and_uniform_lifetime_table() {
    assert_eq!(rmd_start_age(1955), 73);
    assert_eq!(rmd_start_age(1959), 73);
    assert_eq!(rmd_start_age(1960), 75);
    assert_eq!(rmd_start_age(1985), 75);

    // Table invariants: 49 ages (72..=120), strictly decreasing from 27.4 to 2.0
    assert_eq!(UNIFORM_LIFETIME_TABLE.len(), 49);
    for pair in UNIFORM_LIFETIME_TABLE.windows(2) {
        assert!(pair[0] > pair[1], "Uniform Lifetime divisors must decrease");
    }
    assert_eq!(uniform_lifetime_divisor(71), None);
    assert_eq!(uniform_lifetime_divisor(72), Some(27.4));
    assert_eq!(uniform_lifetime_divisor(73), Some(26.5));
    assert_eq!(uniform_lifetime_divisor(75), Some(24.6));
    assert_eq!(uniform_lifetime_divisor(80), Some(20.2));
    assert_eq!(uniform_lifetime_divisor(85), Some(16.0));
    assert_eq!(uniform_lifetime_divisor(90), Some(12.2));
    assert_eq!(uniform_lifetime_divisor(100), Some(6.4));
    assert_eq!(uniform_lifetime_divisor(115), Some(2.9));
    assert_eq!(uniform_lifetime_divisor(120), Some(2.0));
    assert_eq!(uniform_lifetime_divisor(125), Some(2.0));

    // Born 1959: RMD starts at 73
    assert_close(
        "1959 at 72 -> 0",
        compute_rmd(1_000_000.0, 72, 1959),
        0.0,
        DOLLAR_TOL,
    );
    assert_close(
        "1959 at 73 -> 1M/26.5",
        compute_rmd(1_000_000.0, 73, 1959),
        1_000_000.0 / 26.5,
        DOLLAR_TOL,
    );

    // Born 1960: RMD starts at 75
    assert_close(
        "1960 at 73 -> 0",
        compute_rmd(1_000_000.0, 73, 1960),
        0.0,
        DOLLAR_TOL,
    );
    assert_close(
        "1960 at 74 -> 0",
        compute_rmd(1_000_000.0, 74, 1960),
        0.0,
        DOLLAR_TOL,
    );
    assert_close(
        "1960 at 75 -> 1M/24.6",
        compute_rmd(1_000_000.0, 75, 1960),
        1_000_000.0 / 24.6,
        DOLLAR_TOL,
    );

    let hh_rmd = compute_household_rmd(500_000.0, 75, 1960, 300_000.0, Some(73), Some(1959));
    assert_close(
        "household rmd sums both spouses",
        hh_rmd,
        500_000.0 / 24.6 + 300_000.0 / 26.5,
        DOLLAR_TOL,
    );
}

#[test]
fn medicare_irmaa_2026_tiers_cliffs_and_2_year_lookback() {
    assert_close(
        "single first cliff",
        first_irmaa_cliff(FilingStatus::Single),
        109_000.0,
        DOLLAR_TOL,
    );
    assert_close(
        "mfj first cliff",
        first_irmaa_cliff(FilingStatus::Mfj),
        218_000.0,
        DOLLAR_TOL,
    );

    // Exact $1 cliff transition for Single
    assert_eq!(
        irmaa_tier_for_magi(109_000.0, FilingStatus::Single).tier_index,
        0
    );
    assert_close(
        "single at $109k -> $0",
        annual_irmaa_surcharge(109_000.0, FilingStatus::Single, 1),
        0.0,
        DOLLAR_TOL,
    );
    assert_eq!(
        irmaa_tier_for_magi(109_001.0, FilingStatus::Single).tier_index,
        1
    );
    assert_close(
        "single at $109,001 -> $1,148.40",
        annual_irmaa_surcharge(109_001.0, FilingStatus::Single, 1),
        1_148.40,
        DOLLAR_TOL,
    );

    // MFJ couple both 65+: $218,001 triggers 2x Tier 1 surcharge = $2,296.80
    assert_eq!(medicare_covered_persons(65, Some(65)), 2);
    assert_eq!(medicare_covered_persons(65, Some(64)), 1);
    assert_eq!(medicare_covered_persons(64, Some(64)), 0);
    assert_close(
        "mfj couple at $218,001 -> 2x tier 1",
        annual_irmaa_surcharge(218_001.0, FilingStatus::Mfj, 2),
        2_296.80,
        DOLLAR_TOL,
    );

    // CMS strict `< $500k` / `< $750k` top tier boundary
    assert_eq!(
        irmaa_tier_for_magi(499_999.0, FilingStatus::Single).tier_index,
        4
    );
    assert_eq!(
        irmaa_tier_for_magi(500_000.0, FilingStatus::Single).tier_index,
        5
    );
    assert_eq!(
        irmaa_tier_for_magi(749_999.0, FilingStatus::Mfj).tier_index,
        4
    );
    assert_eq!(
        irmaa_tier_for_magi(750_000.0, FilingStatus::Mfj).tier_index,
        5
    );
    assert_close(
        "mfj tier 5 couple",
        annual_irmaa_surcharge(750_000.0, FilingStatus::Mfj, 2),
        2.0 * 6_936.0,
        DOLLAR_TOL,
    );

    // Headroom helper
    assert_eq!(
        headroom_before_next_irmaa_cliff(90_000.0, FilingStatus::Single),
        Some(19_000.0)
    );
    assert_eq!(
        headroom_before_next_irmaa_cliff(250_000.0, FilingStatus::Mfj),
        Some(24_000.0)
    );
    assert_eq!(
        headroom_before_next_irmaa_cliff(800_000.0, FilingStatus::Mfj),
        None
    );

    // 2-year lookback shift register
    let mut buf = IrmaaLookbackBuffer::new(80_000.0);
    assert_close("yr0 lookback", buf.lookback_magi(), 80_000.0, DOLLAR_TOL);
    buf.record_year(150_000.0); // age 63 spike
    assert_close(
        "yr1 lookback still pre-spike",
        buf.lookback_magi(),
        80_000.0,
        DOLLAR_TOL,
    );
    buf.record_year(70_000.0); // age 64 low
    assert_close(
        "yr2 lookback sees age-63 spike!",
        buf.lookback_magi(),
        150_000.0,
        DOLLAR_TOL,
    );
    buf.record_year(70_000.0); // age 65
    assert_close(
        "yr3 lookback returns to age-64",
        buf.lookback_magi(),
        70_000.0,
        DOLLAR_TOL,
    );
}

#[test]
fn withdrawal_solver_waterfall_convergence_conservation_and_monotonicity() {
    let cfg = TaxConfig {
        filing_status: FilingStatus::Mfj,
        state_tax_rate: 0.04,
        state_taxes_social_security: false,
        include_niit: true,
        include_irmaa: true,
        include_rmd: true,
        embedded_gain_share: 0.40,
        ..TaxConfig::default()
    };

    // Case 1: Excess RMD covers entire spending target -> zero extra draw, surplus reinvested to taxable
    let rmd_surplus = solve_after_tax_withdrawal(
        50_000.0,
        AccountBalances {
            traditional: 1_500_000.0,
            taxable: 100_000.0,
            roth: 200_000.0,
        },
        0.40,
        10_000.0,
        35_000.0,
        60_000.0,
        75,
        Some(73),
        &cfg,
    );
    assert_close("rmd taken", rmd_surplus.rmd_taken, 60_000.0, DOLLAR_TOL);
    assert_close(
        "no extra trad drawn",
        rmd_surplus.withdrawn_traditional,
        60_000.0,
        DOLLAR_TOL,
    );
    assert_close(
        "no taxable drawn",
        rmd_surplus.withdrawn_taxable,
        0.0,
        DOLLAR_TOL,
    );
    assert_close("no roth drawn", rmd_surplus.withdrawn_roth, 0.0, DOLLAR_TOL);
    assert!(rmd_surplus.surplus_cash > 40_000.0);
    assert_close("no shortfall", rmd_surplus.shortfall, 0.0, DOLLAR_TOL);
    // Wealth conservation identity: end_total == start_total + fixed + ss - tax - spend
    let expected_end = 1_800_000.0 + 10_000.0 + 35_000.0 - rmd_surplus.tax.total_tax - 50_000.0;
    assert_close(
        "surplus wealth conservation",
        rmd_surplus.ending_buckets.total(),
        expected_end,
        0.05,
    );

    // Case 2: Multi-bucket sweep from Taxable -> Traditional -> Roth -> Shortfall
    let buckets = AccountBalances {
        traditional: 120_000.0,
        taxable: 60_000.0,
        roth: 50_000.0,
    };
    let mut prev_gross = -1.0_f64;
    for target in [
        20_000.0, 50_000.0, 90_000.0, 150_000.0, 200_000.0, 250_000.0,
    ] {
        let res = solve_after_tax_withdrawal_request(
            &WithdrawalSolveRequest {
                target_net_spend: target,
                buckets,
                embedded_gain_share: 0.40,
                fixed_ordinary_income: 5_000.0,
                non_cash_ordinary_income: 0.0,
                ss_gross: 25_000.0,
                rmd_min: 10_000.0,
                age: 75,
                partner_age: Some(74),
                irmaa_lookback_magi: Some(80_000.0),
            },
            &cfg,
        );
        assert!(
            res.total_gross_withdrawal >= prev_gross - 1e-6,
            "gross withdrawal must be monotonic in target spend"
        );
        prev_gross = res.total_gross_withdrawal;

        // Check waterfall order invariants:
        // - Traditional extra drawn only after Taxable is exhausted
        if res.withdrawn_traditional > res.rmd_taken + 1e-3 {
            assert_close(
                "taxable exhausted before extra trad",
                res.withdrawn_taxable,
                60_000.0,
                0.05,
            );
        }
        // - Roth drawn only after Traditional is exhausted
        if res.withdrawn_roth > 1e-3 {
            assert_close(
                "trad exhausted before roth",
                res.withdrawn_traditional,
                120_000.0,
                0.05,
            );
            assert_close(
                "taxable exhausted before roth",
                res.withdrawn_taxable,
                60_000.0,
                0.05,
            );
        }

        if res.shortfall <= 1e-6 {
            assert_close("target net spend met", res.net_cash_delivered, target, 0.05);
        } else {
            assert_close(
                "all buckets exhausted on shortfall",
                res.ending_buckets.total(),
                0.0,
                0.05,
            );
        }
        // Wealth conservation at every sweep point
        let delivered = target - res.shortfall;
        let expected_wealth = buckets.total() + 5_000.0 + 25_000.0 - res.tax.total_tax - delivered;
        assert_close(
            "sweep wealth conservation",
            res.ending_buckets.total(),
            expected_wealth,
            0.05,
        );
    }

    // Case 3: Flat tax mode parity
    let flat_cfg = TaxConfig {
        regime_mode: TaxRegimeMode::Flat,
        flat_effective_rate: 0.20,
        ..TaxConfig::default()
    };
    let flat_res = solve_after_tax_withdrawal(
        80_000.0,
        AccountBalances {
            traditional: 500_000.0,
            taxable: 0.0,
            roth: 0.0,
        },
        0.40,
        0.0,
        0.0,
        0.0,
        65,
        None,
        &flat_cfg,
    );
    // $80k net / (1 - 0.20) = $100k gross withdrawal, $20k tax
    assert_close(
        "flat gross-up withdrawal",
        flat_res.withdrawn_traditional,
        100_000.0,
        0.05,
    );
    assert_close("flat tax paid", flat_res.tax.total_tax, 20_000.0, 0.05);
}

#[test]
fn roth_conversion_lab_gap_year_savings_and_bracket_sweep() {
    // Classic high-IRA early retiree: age 60 MFJ, $2.2M Traditional + $400k Taxable + $100k Roth,
    // delayed Social Security to 70, spending $100k/yr. Gap years 60..=72 fill the 22% bracket!
    let input = RothConversionLabInput {
        current_age: 60,
        partner_age: Some(60),
        retirement_age: 60,
        planning_age: 95,
        balances: AccountBalances {
            traditional: 2_200_000.0,
            taxable: 400_000.0,
            roth: 100_000.0,
        },
        annual_retirement_spend: 100_000.0,
        expected_real_return: 0.05,
        expected_real_return_pct: None,
        pre_retirement_income: 0.0,
        annual_pension_income: 0.0,
        primary_ss_annual: 40_000.0,
        primary_ss_start_age: 70,
        partner_ss_annual: 25_000.0,
        partner_ss_start_age: 70,
        spia_annual_taxable_income: 0.0,
        spia_annual_tax_free_income: 0.0,
        spia_start_age: None,
        target_bracket_rate_pct: 22.0,
        start_age: 60,
        end_age: 72,
        pay_tax_from_taxable: true,
        avoid_irmaa_cliff: false,
        tax_config: TaxConfig {
            filing_status: FilingStatus::Mfj,
            state_tax_rate: 0.05,
            state_taxes_social_security: false,
            include_niit: true,
            include_irmaa: true,
            include_rmd: true,
            embedded_gain_share: 0.40,
            primary_birth_year: 1966,
            partner_birth_year: Some(1966),
            ..TaxConfig::default()
        },
        future_tax_hike_start_age: None,
        real_discount_rate: 0.0,
        initial_lookback_magi: 0.0,
        survivor_single_filer_age: Some(82),
    };

    let res = evaluate_roth_conversion_lab(&input);

    assert_eq!(res.rmd_start_age, 75);
    assert_eq!(res.schedule.len(), 36); // ages 60..=95
    assert_eq!(res.baseline_schedule.len(), 36);
    assert_eq!(res.bracket_sweep.len(), ROTH_SWEEP_BRACKETS_PCT.len());
    assert!(
        res.total_converted > 1_000_000.0,
        "should convert substantial IRA balance"
    );
    assert!(res.avg_annual_conversion_room > 80_000.0);

    // 22% Roth conversion ladder should meaningfully slash lifetime tax, cut age-75 RMDs,
    // lower peak marginal bracket (especially under survivor single-filer compression),
    // and boost after-tax wealth at age 90!
    assert!(
        res.lifetime_tax_saved > 50_000.0,
        "expected > $50k lifetime tax savings, got {:.0}",
        res.lifetime_tax_saved
    );
    assert!(
        res.rmd_reduction_pct_at_start > 40.0,
        "expected > 40% age-75 RMD drop, got {:.1}%",
        res.rmd_reduction_pct_at_start
    );
    assert!(
        res.after_tax_wealth_at_90_converted > res.after_tax_wealth_at_90_baseline,
        "converted age-90 after-tax wealth ({:.0}) should exceed baseline ({:.0})",
        res.after_tax_wealth_at_90_converted,
        res.after_tax_wealth_at_90_baseline
    );
    assert!(
        res.peak_marginal_rate_converted < res.peak_marginal_rate_baseline,
        "peak marginal rate should drop ({:.2} vs {:.2})",
        res.peak_marginal_rate_converted,
        res.peak_marginal_rate_baseline
    );
    assert!(
        res.recommended_bracket_rate_pct > 0.0,
        "sweep should recommend converting rather than 0%"
    );

    // Baseline sweep entry (0%) must match baseline KPIs identically
    let sweep0 = &res.bracket_sweep[0];
    assert_close(
        "sweep0 rate",
        sweep0.target_bracket_rate_pct,
        0.0,
        DOLLAR_TOL,
    );
    assert_close(
        "sweep0 lifetime tax",
        sweep0.lifetime_tax,
        res.lifetime_tax_baseline,
        DOLLAR_TOL,
    );
    assert_close(
        "sweep0 tax saved",
        sweep0.lifetime_tax_saved,
        0.0,
        DOLLAR_TOL,
    );

    // Verify JSON serialization produces valid JSON with zero NaN/Infinity
    let json = serde_json::to_string(&res).expect("RothConversionLabResult must serialize");
    assert!(!json.contains("NaN"));
    assert!(!json.contains("Infinity"));
}

#[test]
fn roth_conversion_irmaa_cliff_avoidance_and_2_year_lookback() {
    // Single retiree age 63..=70 converting up to 24% bracket ($201,775 taxable -> ~$217k MAGI),
    // well above Single Tier 1 IRMAA cliff ($109,000).
    let mut base_input = RothConversionLabInput {
        current_age: 63,
        partner_age: None,
        retirement_age: 63,
        planning_age: 92,
        balances: AccountBalances {
            traditional: 1_200_000.0,
            taxable: 300_000.0,
            roth: 50_000.0,
        },
        annual_retirement_spend: 55_000.0,
        expected_real_return: 0.04,
        expected_real_return_pct: None,
        pre_retirement_income: 0.0,
        annual_pension_income: 0.0,
        primary_ss_annual: 36_000.0,
        primary_ss_start_age: 70,
        partner_ss_annual: 0.0,
        partner_ss_start_age: 70,
        spia_annual_taxable_income: 0.0,
        spia_annual_tax_free_income: 0.0,
        spia_start_age: None,
        target_bracket_rate_pct: 24.0,
        start_age: 63,
        end_age: 69,
        pay_tax_from_taxable: true,
        avoid_irmaa_cliff: false,
        tax_config: TaxConfig {
            filing_status: FilingStatus::Single,
            include_irmaa: true,
            include_rmd: true,
            embedded_gain_share: 0.40,
            primary_birth_year: 1963,
            ..TaxConfig::default()
        },
        future_tax_hike_start_age: None,
        real_discount_rate: 0.0,
        initial_lookback_magi: 0.0,
        survivor_single_filer_age: None,
    };

    let uncapped = evaluate_roth_conversion_lab(&base_input);
    base_input.avoid_irmaa_cliff = true;
    let capped = evaluate_roth_conversion_lab(&base_input);

    // Uncapped 24% conversion at age 63 triggers IRMAA surcharge 2 years later at age 65!
    let age_65_uncapped = uncapped.schedule.iter().find(|r| r.age == 65).unwrap();
    let age_65_capped = capped.schedule.iter().find(|r| r.age == 65).unwrap();
    assert!(
        age_65_uncapped.irmaa_surcharge > 2_500.0,
        "uncapped age-63 conversion should trigger age-65 IRMAA, got {:.2}",
        age_65_uncapped.irmaa_surcharge
    );
    assert_close(
        "capped age-63 conversion avoids age-65 IRMAA completely",
        age_65_capped.irmaa_surcharge,
        0.0,
        DOLLAR_TOL,
    );

    // Every conversion year 63..=69 under `avoid_irmaa_cliff = true` must stay <= $109,000 MAGI!
    for row in capped
        .schedule
        .iter()
        .filter(|r| (63..=69).contains(&r.age))
    {
        let magi = row.other_taxable_income + row.roth_conversion;
        assert!(
            magi <= 109_000.0 + 1.0,
            "age {} MAGI {:.2} exceeded Single IRMAA cliff $109,000",
            row.age,
            magi
        );
    }
    assert!(capped.irmaa_years_converted < uncapped.irmaa_years_converted);
}

#[test]
fn roth_pay_tax_from_taxable_beats_withholding_from_ira_and_spia_conditioning() {
    let mut input = RothConversionLabInput {
        current_age: 62,
        partner_age: Some(62),
        retirement_age: 62,
        planning_age: 92,
        balances: AccountBalances {
            traditional: 1_500_000.0,
            taxable: 900_000.0,
            roth: 50_000.0,
        },
        annual_retirement_spend: 65_000.0,
        expected_real_return: 0.05,
        expected_real_return_pct: None,
        pre_retirement_income: 0.0,
        annual_pension_income: 0.0,
        primary_ss_annual: 36_000.0,
        primary_ss_start_age: 70,
        partner_ss_annual: 24_000.0,
        partner_ss_start_age: 70,
        spia_annual_taxable_income: 0.0,
        spia_annual_tax_free_income: 0.0,
        spia_start_age: None,
        target_bracket_rate_pct: 22.0,
        start_age: 62,
        end_age: 70,
        pay_tax_from_taxable: true,
        avoid_irmaa_cliff: false,
        tax_config: TaxConfig {
            filing_status: FilingStatus::Mfj,
            include_irmaa: false,
            embedded_gain_share: 0.15,
            primary_birth_year: 1964,
            ..TaxConfig::default()
        },
        future_tax_hike_start_age: None,
        real_discount_rate: 0.0,
        initial_lookback_magi: 0.0,
        survivor_single_filer_age: None,
    };

    let from_taxable = evaluate_roth_conversion_lab(&input);
    input.pay_tax_from_taxable = false;
    let withheld = evaluate_roth_conversion_lab(&input);

    // Paying tax from Taxable puts 100% of gross converted dollars into Roth in year 1
    let yr0_tax = &from_taxable.schedule[0];
    let yr0_wh = &withheld.schedule[0];
    assert_close(
        "pay_tax_from_taxable puts 100% of conversion into Roth",
        yr0_tax.net_to_roth,
        yr0_tax.roth_conversion,
        0.05,
    );
    assert!(
        yr0_wh.net_to_roth < yr0_wh.roth_conversion - 1_000.0,
        "withholding from IRA reduces net dollars entering Roth"
    );
    assert!(
        from_taxable.after_tax_wealth_at_90_converted > withheld.after_tax_wealth_at_90_converted,
        "paying conversion tax from taxable should grow more after-tax wealth ({:.0} vs {:.0})",
        from_taxable.after_tax_wealth_at_90_converted,
        withheld.after_tax_wealth_at_90_converted
    );

    // Conditioning on an adopted taxable SPIA stream ($40k/yr) uses bracket room and reduces conversions
    input.pay_tax_from_taxable = true;
    input.end_age = 66; // 5-year window so bracket room is strictly binding
    let no_spia_5yr = evaluate_roth_conversion_lab(&input);
    input.spia_annual_taxable_income = 40_000.0;
    let with_spia_5yr = evaluate_roth_conversion_lab(&input);
    assert!(
        with_spia_5yr.schedule[0].roth_conversion
            < no_spia_5yr.schedule[0].roth_conversion - 35_000.0,
        "year-1 Roth conversion should drop by ~$40k when $40k taxable SPIA is active"
    );
    assert!(
        with_spia_5yr.total_converted < no_spia_5yr.total_converted - 150_000.0,
        "taxable SPIA income should absorb bracket room and reduce 5-year conversion volume"
    );
}

#[test]
fn roth_future_tax_hike_increases_conversion_benefit() {
    let mut input = RothConversionLabInput {
        current_age: 60,
        partner_age: Some(60),
        retirement_age: 60,
        planning_age: 92,
        balances: AccountBalances {
            traditional: 1_800_000.0,
            taxable: 350_000.0,
            roth: 50_000.0,
        },
        annual_retirement_spend: 90_000.0,
        expected_real_return: 0.05,
        expected_real_return_pct: None,
        pre_retirement_income: 0.0,
        annual_pension_income: 0.0,
        primary_ss_annual: 38_000.0,
        primary_ss_start_age: 70,
        partner_ss_annual: 22_000.0,
        partner_ss_start_age: 70,
        spia_annual_taxable_income: 0.0,
        spia_annual_tax_free_income: 0.0,
        spia_start_age: None,
        target_bracket_rate_pct: 22.0,
        start_age: 60,
        end_age: 72,
        pay_tax_from_taxable: true,
        avoid_irmaa_cliff: false,
        tax_config: TaxConfig {
            filing_status: FilingStatus::Mfj,
            primary_birth_year: 1966,
            ..TaxConfig::default()
        },
        future_tax_hike_start_age: Some(74),
        real_discount_rate: 0.0,
        initial_lookback_magi: 0.0,
        survivor_single_filer_age: None,
    };

    let current_law = evaluate_roth_conversion_lab(&input);
    input.tax_config.future_tax_rate_shift = 0.05; // +5% hike starting at age 74
    let future_hike = evaluate_roth_conversion_lab(&input);

    assert!(
        future_hike.lifetime_tax_saved > current_law.lifetime_tax_saved + 50_000.0,
        "+5% future tax hike should substantially amplify Roth conversion savings ({:.0} vs {:.0})",
        future_hike.lifetime_tax_saved,
        current_law.lifetime_tax_saved
    );
}

#[test]
fn withdrawal_solver_batch_smoke_100k_path_years_zero_nan() {
    let cfg = TaxConfig {
        filing_status: FilingStatus::Mfj,
        state_tax_rate: 0.04,
        include_niit: true,
        include_irmaa: true,
        include_rmd: true,
        embedded_gain_share: 0.40,
        ..TaxConfig::default()
    };
    let req = WithdrawalSolveRequest {
        target_net_spend: 95_000.0,
        buckets: AccountBalances {
            traditional: 900_000.0,
            taxable: 40_000.0,
            roth: 200_000.0,
        },
        embedded_gain_share: 0.40,
        fixed_ordinary_income: 12_000.0,
        non_cash_ordinary_income: 0.0,
        ss_gross: 42_000.0,
        rmd_min: 30_000.0,
        age: 75,
        partner_age: Some(73),
        irmaa_lookback_magi: Some(110_000.0),
    };
    // Verify 2,000 paths x 50 years = 100,000 path-years produce finite deterministic outputs.
    let started = std::time::Instant::now();
    let mut checksum = 0.0;
    for i in 0..100_000_u32 {
        let mut r = req;
        r.target_net_spend = 85_000.0 + f64::from(i % 25) * 1_500.0;
        let out = solve_after_tax_withdrawal_request(&r, &cfg);
        checksum += out.total_gross_withdrawal;
    }
    let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
    eprintln!("100,000 path-year withdrawal solves completed in {elapsed_ms:.2} ms");
    assert!(checksum.is_finite() && checksum > 0.0);

    // Ensure `compute_annual_tax_core` handles pathological non-finite / negative values gracefully.
    let clean = compute_annual_tax_core(
        &AnnualTaxInput {
            ordinary_income: f64::NAN,
            ltcg_income: -5_000.0,
            ss_gross: f64::INFINITY,
            other_net_investment_income: -1.0,
            primary_age: 70,
            partner_age: None,
            irmaa_lookback_magi: Some(f64::NAN),
            ..AnnualTaxInput::default()
        },
        &cfg,
    );
    assert_close(
        "nan sanitized to zero tax",
        clean.total_tax,
        0.0,
        DOLLAR_TOL,
    );
}

#[test]
fn wasm_typescript_v2_canonical_camel_case_deserialization() {
    let tax_json = r#"{
        "ordinaryIncome": 90000,
        "ltcgIncome": 25000,
        "ssGross": 30000,
        "primaryAge": 67,
        "partnerAge": null,
        "irmaaLookbackMagi": 100000
    }"#;
    let tax_in: AnnualTaxInput =
        serde_json::from_str(tax_json).expect("TS AnnualTaxInput must deserialize");
    let bd = compute_annual_tax(&tax_in, &TaxConfig::default());
    assert_close("ltcg parsed", tax_in.ltcg_income, 25_000.0, DOLLAR_TOL);
    assert_close("ss parsed", tax_in.ss_gross, 30_000.0, DOLLAR_TOL);
    assert_close("irmaa lookback", bd.irmaa_surcharge, 0.0, DOLLAR_TOL);
    assert!(bd.headroom_to_next_bracket > 0.0);

    let roth_json = r#"{
        "currentAge": 62,
        "partnerAge": 62,
        "retirementAge": 62,
        "planningAge": 92,
        "balances": { "traditional": 1200000, "taxable": 250000, "roth": 100000 },
        "annualRetirementSpend": 85000,
        "expectedRealReturnPct": 5.0,
        "targetBracketRatePct": 22,
        "startAge": 62,
        "endAge": 70,
        "payTaxFromTaxable": true,
        "avoidIrmaaCliff": true,
        "primarySsAnnual": 36000,
        "primarySsStartAge": 70,
        "partnerSsAnnual": 20000,
        "partnerSsStartAge": 70,
        "spiaAnnualTaxableIncome": 10000,
        "spiaStartAge": 65,
        "taxConfig": { "filingStatus": "mfj", "primaryBirthYear": 1964 }
    }"#;
    let roth_in: RothConversionLabInput =
        serde_json::from_str(roth_json).expect("TS RothConversionLabInput must deserialize");
    let res = evaluate_roth_conversion_lab(&roth_in);
    assert_eq!(res.rmd_start_age, 75);
    assert!(res.total_converted > 0.0);
    assert_eq!(res.bracket_sweep.len(), 5);

    // Legacy v1 aliases are cleanly rejected in v2.0.
    assert!(serde_json::from_str::<RothConversionLabInput>(
        r#"{"currentAge":62,"retirementAge":62,"balances":{"traditional":1,"taxable":0,"roth":0},"annualSpending":85000,"targetBracketRatePct":22,"startAge":62,"endAge":70}"#
    )
    .is_err());
}

#[test]
fn roth_over_conversion_guard_avoids_32_pct_when_future_bracket_is_low() {
    // Small Traditional IRA ($150k) with modest spending: future RMDs stay in the 10%/12% bracket,
    // so converting up to 32% destroys wealth vs. baseline / 12%.
    let input = RothConversionLabInput {
        current_age: 62,
        partner_age: Some(62),
        retirement_age: 62,
        planning_age: 92,
        balances: AccountBalances {
            traditional: 150_000.0,
            taxable: 100_000.0,
            roth: 50_000.0,
        },
        annual_retirement_spend: 55_000.0,
        expected_real_return: 0.04,
        expected_real_return_pct: None,
        pre_retirement_income: 0.0,
        annual_pension_income: 15_000.0,
        primary_ss_annual: 24_000.0,
        primary_ss_start_age: 67,
        partner_ss_annual: 14_000.0,
        partner_ss_start_age: 67,
        spia_annual_taxable_income: 0.0,
        spia_annual_tax_free_income: 0.0,
        spia_start_age: None,
        target_bracket_rate_pct: 32.0,
        start_age: 62,
        end_age: 66,
        pay_tax_from_taxable: true,
        avoid_irmaa_cliff: true,
        tax_config: TaxConfig {
            filing_status: FilingStatus::Mfj,
            primary_birth_year: 1964,
            ..TaxConfig::default()
        },
        future_tax_hike_start_age: None,
        real_discount_rate: 0.0,
        initial_lookback_magi: 0.0,
        survivor_single_filer_age: None,
    };

    let res = evaluate_roth_conversion_lab(&input);
    assert!(
        res.recommended_bracket_rate_pct <= 12.0,
        "low-IRA retiree should not be recommended >12% bracket, got {:.0}%",
        res.recommended_bracket_rate_pct
    );
}
