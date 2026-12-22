//! Multi-year Roth conversion ladder, bracket-filling optimizer, and Medicare IRMAA
//! cliff-avoidance lab conditioned on household balances, Social Security, and SPIA streams.

use crate::tax::brackets::{bracket_cap_for_target_rate, standard_deduction};
use crate::tax::rmd_irmaa::{
    compute_rmd, first_irmaa_cliff, next_irmaa_cliff_threshold, rmd_start_age, IrmaaLookbackBuffer,
};
use crate::tax::roth_step::{
    clean_non_neg, estimate_after_tax_terminal_wealth, execute_year_conversion,
    ConversionYearContext,
};
use crate::tax::roth_types::DEFAULT_REAL_RETURN;
use crate::tax::solver::{solve_after_tax_withdrawal_request, WithdrawalSolveRequest};
use crate::types::{AccountBalances, FilingStatus, TaxConfig, TaxRegimeMode, ZERO_BAL_EPS};

pub use crate::tax::roth_types::{
    RothBracketSweepEntry, RothConversionLabInput, RothConversionLabResult, RothConversionYearRow,
};

/// Standard target federal brackets swept in `bracket_sweep`.
pub const ROTH_SWEEP_BRACKETS_PCT: [f64; 5] = [0.0, 12.0, 22.0, 24.0, 32.0];

const AGE_90_BENCHMARK: u16 = 90;

struct SimSummary {
    schedule: Vec<RothConversionYearRow>,
    total_converted: f64,
    avg_conversion_in_window: f64,
    lifetime_tax: f64,
    rmd_at_start: f64,
    peak_marginal_rate: f64,
    after_tax_wealth_at_90: f64,
    irmaa_years: u16,
}

/// Evaluate Baseline (0% conversions) vs. Target Bracket Conversion Ladder plus a full
/// `0% / 12% / 22% / 24% / 32%` bracket sweep.
#[must_use]
pub fn evaluate_roth_conversion_lab(input: &RothConversionLabInput) -> RothConversionLabResult {
    let rmd_age = rmd_start_age(input.tax_config.primary_birth_year);
    let baseline = simulate_roth_path(input, 0.0, rmd_age);

    let selected_rate = if input.target_bracket_rate_pct.is_finite() {
        input.target_bracket_rate_pct.clamp(0.0, 37.0)
    } else {
        0.0
    };

    let mut bracket_sweep = Vec::with_capacity(ROTH_SWEEP_BRACKETS_PCT.len());
    let mut selected_sim: Option<SimSummary> = None;

    for &rate_pct in &ROTH_SWEEP_BRACKETS_PCT {
        let sim = if rate_pct == 0.0 {
            None
        } else {
            Some(simulate_roth_path(input, rate_pct, rmd_age))
        };
        let s = sim.as_ref().unwrap_or(&baseline);
        let rmd_drop = compute_rmd_reduction_pct(baseline.rmd_at_start, s.rmd_at_start);
        bracket_sweep.push(RothBracketSweepEntry {
            target_bracket_rate_pct: rate_pct,
            total_converted: s.total_converted,
            lifetime_tax: s.lifetime_tax,
            lifetime_tax_saved: baseline.lifetime_tax - s.lifetime_tax,
            rmd_reduction_pct_at_start: rmd_drop,
            peak_marginal_rate: s.peak_marginal_rate,
            after_tax_wealth_at_90: s.after_tax_wealth_at_90,
            after_tax_wealth_delta: s.after_tax_wealth_at_90 - baseline.after_tax_wealth_at_90,
            irmaa_years: s.irmaa_years,
            irmaa_years_avoided: i32::from(baseline.irmaa_years) - i32::from(s.irmaa_years),
        });

        if (rate_pct - selected_rate).abs() < 1e-6 {
            selected_sim = sim;
        }
    }

    let converted = if selected_rate <= 0.0 {
        None
    } else if let Some(s) = selected_sim {
        Some(s)
    } else {
        Some(simulate_roth_path(input, selected_rate, rmd_age))
    };
    let conv_ref = converted.as_ref().unwrap_or(&baseline);

    let recommended_bracket_rate_pct = bracket_sweep
        .iter()
        .max_by(|a, b| {
            a.after_tax_wealth_at_90
                .total_cmp(&b.after_tax_wealth_at_90)
                .then_with(|| b.lifetime_tax.total_cmp(&a.lifetime_tax))
        })
        .map_or(0.0, |e| e.target_bracket_rate_pct);

    let rmd_reduction_pct_at_start =
        compute_rmd_reduction_pct(baseline.rmd_at_start, conv_ref.rmd_at_start);
    let irmaa_years_avoided = i32::from(baseline.irmaa_years) - i32::from(conv_ref.irmaa_years);
    let conv_schedule = converted
        .as_ref()
        .map_or_else(|| baseline.schedule.clone(), |s| s.schedule.clone());

    RothConversionLabResult {
        rmd_start_age: rmd_age,
        total_converted: conv_ref.total_converted,
        avg_annual_conversion_room: conv_ref.avg_conversion_in_window,
        lifetime_tax_baseline: baseline.lifetime_tax,
        lifetime_tax_converted: conv_ref.lifetime_tax,
        lifetime_tax_saved: baseline.lifetime_tax - conv_ref.lifetime_tax,
        rmd_at_start_baseline: baseline.rmd_at_start,
        rmd_at_start_converted: conv_ref.rmd_at_start,
        rmd_reduction_pct_at_start,
        peak_marginal_rate_baseline: baseline.peak_marginal_rate,
        peak_marginal_rate_converted: conv_ref.peak_marginal_rate,
        after_tax_wealth_at_90_baseline: baseline.after_tax_wealth_at_90,
        after_tax_wealth_at_90_converted: conv_ref.after_tax_wealth_at_90,
        irmaa_years_baseline: baseline.irmaa_years,
        irmaa_years_converted: conv_ref.irmaa_years,
        irmaa_years_avoided,
        recommended_bracket_rate_pct,
        schedule: conv_schedule,
        baseline_schedule: baseline.schedule,
        bracket_sweep,
    }
}

fn compute_rmd_reduction_pct(base_rmd: f64, conv_rmd: f64) -> f64 {
    if base_rmd <= ZERO_BAL_EPS {
        0.0
    } else {
        ((base_rmd - conv_rmd) / base_rmd * 100.0).clamp(-100.0, 100.0)
    }
}

fn resolve_real_return(input: &RothConversionLabInput) -> f64 {
    let raw = input
        .expected_real_return_pct
        .map_or(input.expected_real_return, |pct| pct / 100.0);
    if raw.is_finite() {
        raw.clamp(-0.50, 0.50)
    } else {
        DEFAULT_REAL_RETURN
    }
}

fn simulate_roth_path(
    input: &RothConversionLabInput,
    target_bracket_rate_pct: f64,
    rmd_age: u16,
) -> SimSummary {
    let start_sim_age = input.current_age;
    let end_sim_age = input.planning_age.max(start_sim_age);
    let n_years = usize::from(end_sim_age - start_sim_age) + 1;

    let growth = 1.0 + resolve_real_return(input);
    let disc_rate = if input.real_discount_rate.is_finite() {
        input.real_discount_rate.clamp(0.0, 0.25)
    } else {
        0.0
    };
    let initial_gain_share = if input.tax_config.embedded_gain_share.is_finite() {
        input.tax_config.embedded_gain_share.clamp(0.0, 1.0)
    } else {
        0.40
    };
    let spia_age = input.spia_start_age.unwrap_or(input.retirement_age);

    let mut buckets = AccountBalances {
        traditional: clean_non_neg(input.balances.traditional),
        taxable: clean_non_neg(input.balances.taxable),
        roth: clean_non_neg(input.balances.roth),
    };
    let mut taxable_basis = buckets.taxable * (1.0 - initial_gain_share);
    let mut irmaa_buf = IrmaaLookbackBuffer::new(input.initial_lookback_magi);
    let mut schedule = Vec::with_capacity(n_years);

    let mut total_converted = 0.0;
    let mut window_years: u32 = 0;
    let mut lifetime_tax = 0.0;
    let mut rmd_at_start = 0.0;
    let mut peak_marginal_rate = 0.0_f64;
    let mut irmaa_years: u16 = 0;
    let mut wealth_at_90_snapshot: Option<(AccountBalances, f64, TaxConfig, u16, Option<u16>)> =
        None;

    for offset in 0..n_years {
        let age = start_sim_age + offset as u16;
        let (year_cfg, year_partner_age, is_survivor) = year_tax_config(input, age, offset as u16);

        let ss_gross = year_ss_income(input, age, year_partner_age, is_survivor);
        let (spia_taxable, spia_tax_free) = if age >= spia_age {
            (
                clean_non_neg(input.spia_annual_taxable_income),
                clean_non_neg(input.spia_annual_tax_free_income),
            )
        } else {
            (0.0, 0.0)
        };
        let fixed_ord = if age < input.retirement_age {
            clean_non_neg(input.pre_retirement_income) + spia_taxable
        } else {
            clean_non_neg(input.annual_pension_income) + spia_taxable
        };
        let target_spend = if age < input.retirement_age {
            0.0
        } else {
            (clean_non_neg(input.annual_retirement_spend) - spia_tax_free).max(0.0)
        };

        let rmd_min = if year_cfg.include_rmd {
            compute_rmd(buckets.traditional, age, year_cfg.primary_birth_year)
        } else {
            0.0
        };
        let lookback_magi = irmaa_buf.lookback_magi();
        let current_gain_share = if buckets.taxable > ZERO_BAL_EPS {
            ((buckets.taxable - taxable_basis) / buckets.taxable).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let base_w = solve_after_tax_withdrawal_request(
            &WithdrawalSolveRequest {
                target_net_spend: target_spend,
                buckets,
                embedded_gain_share: current_gain_share,
                fixed_ordinary_income: fixed_ord,
                non_cash_ordinary_income: 0.0,
                ss_gross,
                rmd_min,
                age,
                partner_age: year_partner_age,
                irmaa_lookback_magi: Some(lookback_magi),
            },
            &year_cfg,
        );
        taxable_basis = (taxable_basis - base_w.withdrawn_taxable * (1.0 - current_gain_share))
            .max(0.0)
            + base_w.surplus_cash;
        let post_w_gain_share = if base_w.ending_buckets.taxable > ZERO_BAL_EPS {
            ((base_w.ending_buckets.taxable - taxable_basis) / base_w.ending_buckets.taxable)
                .clamp(0.0, 1.0)
        } else {
            0.0
        };

        let std_ded = standard_deduction(year_cfg.filing_status, age, year_partner_age);
        let bracket_cap_taxable =
            bracket_cap_for_target_rate(target_bracket_rate_pct / 100.0, year_cfg.filing_status);
        let bracket_cap_income = if target_bracket_rate_pct > 0.0 && bracket_cap_taxable.is_finite()
        {
            std_ded + bracket_cap_taxable
        } else {
            0.0
        };
        let irmaa_threshold = next_irmaa_cliff_threshold(base_w.tax.magi, year_cfg.filing_status)
            .unwrap_or_else(|| first_irmaa_cliff(year_cfg.filing_status));

        let in_window =
            target_bracket_rate_pct > 0.0 && (input.start_age..=input.end_age).contains(&age);
        window_years += u32::from(in_window);

        let (roth_conversion, net_to_roth, conversion_tax, final_tax, post_buckets) = if in_window
            && base_w.ending_buckets.traditional > ZERO_BAL_EPS
            && year_cfg.regime_mode == TaxRegimeMode::Progressive
        {
            let step = execute_year_conversion(
                &ConversionYearContext {
                    age,
                    partner_age: year_partner_age,
                    base_ordinary: fixed_ord + base_w.withdrawn_traditional,
                    base_ltcg: base_w.realized_ltcg,
                    ss_gross,
                    lookback_magi,
                    base_tax: base_w.tax,
                    rem_buckets: base_w.ending_buckets,
                    gain_share: post_w_gain_share,
                    bracket_cap_taxable,
                    pay_tax_from_taxable: input.pay_tax_from_taxable,
                    avoid_irmaa_cliff: input.avoid_irmaa_cliff,
                },
                &year_cfg,
            );
            taxable_basis =
                (taxable_basis - step.sold_taxable * (1.0 - post_w_gain_share)).max(0.0);
            (
                step.roth_conversion,
                step.net_to_roth,
                step.conversion_tax,
                step.final_tax,
                step.post_buckets,
            )
        } else {
            (0.0, 0.0, 0.0, base_w.tax, base_w.ending_buckets)
        };

        buckets = AccountBalances {
            traditional: post_buckets.traditional * growth,
            taxable: post_buckets.taxable * growth,
            roth: post_buckets.roth * growth,
        };
        taxable_basis = taxable_basis.min(buckets.taxable);
        irmaa_buf.record_year(final_tax.magi);

        let discount_factor = (1.0 + disc_rate).powi(-(offset as i32));
        lifetime_tax += final_tax.total_tax * discount_factor;
        total_converted += roth_conversion;
        if age == rmd_age {
            rmd_at_start = base_w.rmd_taken;
        }
        peak_marginal_rate = peak_marginal_rate.max(final_tax.marginal_ordinary_rate);
        if final_tax.irmaa_surcharge > ZERO_BAL_EPS {
            irmaa_years += 1;
        }
        if age == AGE_90_BENCHMARK || (age == end_sim_age && wealth_at_90_snapshot.is_none()) {
            wealth_at_90_snapshot = Some((
                buckets,
                taxable_basis,
                year_cfg.clone(),
                age,
                year_partner_age,
            ));
        }

        schedule.push(RothConversionYearRow {
            age,
            other_taxable_income: (final_tax.magi - roth_conversion).max(0.0),
            roth_conversion,
            net_to_roth,
            conversion_tax,
            rmd_amount: base_w.rmd_taken,
            total_tax: final_tax.total_tax,
            marginal_rate: final_tax.marginal_ordinary_rate,
            irmaa_surcharge: final_tax.irmaa_surcharge,
            bracket_cap_income,
            irmaa_threshold,
            ending_traditional: buckets.traditional,
            ending_taxable: buckets.taxable,
            ending_roth: buckets.roth,
        });
    }

    let after_tax_wealth_at_90 =
        wealth_at_90_snapshot.map_or(0.0, |(bal, basis, cfg, age, p_age)| {
            estimate_after_tax_terminal_wealth(bal, basis, age, p_age, &cfg)
        });
    let avg_conversion_in_window = if window_years > 0 {
        total_converted / f64::from(window_years)
    } else {
        0.0
    };

    SimSummary {
        schedule,
        total_converted,
        avg_conversion_in_window,
        lifetime_tax,
        rmd_at_start,
        peak_marginal_rate,
        after_tax_wealth_at_90,
        irmaa_years,
    }
}

fn year_tax_config(
    input: &RothConversionLabInput,
    age: u16,
    offset: u16,
) -> (TaxConfig, Option<u16>, bool) {
    let mut cfg = input.tax_config.clone();
    let mut p_age = input.partner_age.map(|p| p + offset);
    let mut is_survivor = false;

    if let Some(surv_age) = input.survivor_single_filer_age {
        if age >= surv_age {
            cfg.filing_status = FilingStatus::Single;
            p_age = None;
            is_survivor = true;
        }
    }
    if let Some(hike_age) = input.future_tax_hike_start_age {
        if age < hike_age {
            cfg.future_tax_rate_shift = 0.0;
            cfg.tax_hike_multiplier = 1.0;
        }
    }
    (cfg, p_age, is_survivor)
}

fn year_ss_income(
    input: &RothConversionLabInput,
    age: u16,
    partner_age: Option<u16>,
    is_survivor: bool,
) -> f64 {
    let primary = if age >= input.primary_ss_start_age {
        clean_non_neg(input.primary_ss_annual)
    } else {
        0.0
    };
    if is_survivor {
        return primary.max(clean_non_neg(input.partner_ss_annual));
    }
    let partner = if partner_age.is_some_and(|pa| pa >= input.partner_ss_start_age) {
        clean_non_neg(input.partner_ss_annual)
    } else {
        0.0
    };
    primary + partner
}
