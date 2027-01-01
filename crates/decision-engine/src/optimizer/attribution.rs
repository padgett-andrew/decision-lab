//! Leave-one-out 3- or 4-lever incremental attribution and baseline-vs-combined comparison series.

use crate::monte_carlo::{run_monte_carlo_retirement_with_pv_tax, MonteCarloResult};

use super::scoring::{series_median_at_age, series_p10_at_age, CandidateKey, PreparedContext};
use super::types::{
    JointComparisonPoint, JointLeverAttribution, JointLeverId, JointOptimizerInput,
};

const COMPARISON_MAX_AGE: i32 = 95;

fn fmt_compact_dollars(val: f64) -> String {
    let abs = val.abs();
    if abs >= 1_000_000.0 {
        format!("${:.2}M", abs / 1_000_000.0)
    } else if abs >= 1_000.0 {
        format!("${:.0}k", abs / 1_000.0)
    } else {
        format!("${:.0}", abs)
    }
}

fn format_primary_impact(
    lever: JointLeverId,
    odds_delta: f64,
    tax_saved: f64,
    p10_delta: f64,
    p50_delta: f64,
    floor_mo_delta: f64,
) -> String {
    let signed_pct = |v: f64| {
        if v >= 0.0 {
            format!("+{v:.1}% odds")
        } else {
            format!("{v:.1}% odds")
        }
    };
    match lever {
        JointLeverId::RothConversion | JointLeverId::ContributionMix => {
            if tax_saved.abs() >= 1_000.0 {
                if tax_saved > 0.0 {
                    format!("-{} tax", fmt_compact_dollars(tax_saved))
                } else {
                    format!("+{} tax", fmt_compact_dollars(tax_saved))
                }
            } else if p50_delta.abs() >= 1_000.0 {
                let sign = if p50_delta >= 0.0 { "+" } else { "-" };
                format!("{sign}{} age-90 wealth", fmt_compact_dollars(p50_delta))
            } else if odds_delta.abs() >= 0.2 {
                signed_pct(odds_delta)
            } else {
                "Minimal shift".to_string()
            }
        }
        JointLeverId::SocialSecurity | JointLeverId::Spia => {
            if odds_delta.abs() >= 0.5 {
                signed_pct(odds_delta)
            } else if floor_mo_delta.abs() >= 25.0 {
                let sign = if floor_mo_delta >= 0.0 { "+" } else { "-" };
                format!("{sign}{}/mo floor", fmt_compact_dollars(floor_mo_delta))
            } else if p10_delta.abs() >= 1_000.0 {
                let sign = if p10_delta >= 0.0 { "+" } else { "-" };
                format!("{sign}{} tough-market", fmt_compact_dollars(p10_delta))
            } else if p50_delta.abs() >= 1_000.0 {
                let sign = if p50_delta >= 0.0 { "+" } else { "-" };
                format!("{sign}{} age-90 wealth", fmt_compact_dollars(p50_delta))
            } else {
                "No change".to_string()
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_lever_breakdown(
    ctx: &PreparedContext,
    input: &JointOptimizerInput,
    opt_key: CandidateKey,
    opt_res: &MonteCarloResult,
    opt_pv_tax: f64,
    base_res: &MonteCarloResult,
    base_pv_tax: f64,
) -> Vec<JointLeverAttribution> {
    let opt_p10_85 = series_p10_at_age(opt_res, 85);
    let opt_p50_90 = series_median_at_age(opt_res, 90);
    let opt_tax = opt_pv_tax + ctx.pv_working_tax_delta(opt_key);
    let opt_floor = ctx.guaranteed_monthly_floor_at_70(opt_key, opt_res, input);

    let run_without = |wo_key: CandidateKey| -> (MonteCarloResult, f64) {
        if wo_key == CandidateKey::BASELINE {
            (base_res.clone(), base_pv_tax)
        } else {
            let mc_in = ctx.build_mc_input(wo_key, input, ctx.verify_sims, false);
            run_monte_carlo_retirement_with_pv_tax(&mc_in)
        }
    };

    let make_row = |lever: JointLeverId,
                    label: &str,
                    included: bool,
                    active: bool,
                    setting: String,
                    wo_key: CandidateKey,
                    inactive_msg: &str| {
        if !included || !active {
            return JointLeverAttribution {
                lever,
                label: label.to_string(),
                included,
                active,
                recommended_setting: setting,
                success_rate_delta_pct: 0.0,
                lifetime_tax_saved: 0.0,
                p10_at_85_delta: 0.0,
                median_at_90_delta: 0.0,
                guaranteed_floor_monthly_delta: 0.0,
                primary_impact_summary: inactive_msg.to_string(),
            };
        }
        let (wo, wo_pv_tax) = run_without(wo_key);
        let odds_d = ((opt_res.success_rate_pct - wo.success_rate_pct) * 10.0).round() / 10.0;
        let wo_tax = wo_pv_tax + ctx.pv_working_tax_delta(wo_key);
        let tax_saved = wo_tax - opt_tax;
        let p10_d = opt_p10_85 - series_p10_at_age(&wo, 85);
        let p50_d = opt_p50_90 - series_median_at_age(&wo, 90);
        let floor_d = opt_floor - ctx.guaranteed_monthly_floor_at_70(wo_key, &wo, input);
        JointLeverAttribution {
            lever,
            label: label.to_string(),
            included,
            active,
            recommended_setting: setting,
            success_rate_delta_pct: odds_d,
            lifetime_tax_saved: tax_saved,
            p10_at_85_delta: p10_d,
            median_at_90_delta: p50_d,
            guaranteed_floor_monthly_delta: floor_d,
            primary_impact_summary: format_primary_impact(
                lever, odds_d, tax_saved, p10_d, p50_d, floor_d,
            ),
        }
    };

    // 1. Social Security lever
    let ss_included = input.include_social_security
        && (ctx.primary_pia_monthly > 0.0 || ctx.partner_pia_monthly > 0.0);
    let base_ss_pair = (ctx.base_primary_ss_age, ctx.base_partner_ss_age);
    let ss_active = ss_included && opt_key.ss_ages.is_some_and(|pair| pair != base_ss_pair);
    let ss_setting = match opt_key.ss_ages {
        Some((p, Some(s))) if ctx.is_couple => format!("Claim at {p} / {s}"),
        Some((p, _)) => format!("Claim at {p}"),
        None => "Keep current timing".to_string(),
    };
    let wo_ss = CandidateKey {
        ss_ages: None,
        ..opt_key
    };
    let ss_row = make_row(
        JointLeverId::SocialSecurity,
        "Social Security",
        ss_included,
        ss_active,
        ss_setting,
        wo_ss,
        if ss_included {
            "Keep current timing"
        } else {
            "Not included"
        },
    );

    // 2. Roth Conversion Ladder lever
    let roth_included = input.include_roth_conversion && ctx.has_traditional_balance;
    let roth_active = roth_included && opt_key.roth_bracket_pct > 0;
    let roth_setting = if roth_active {
        format!(
            "{}% bracket (ages {}–{})",
            opt_key.roth_bracket_pct, ctx.roth_start_age, ctx.roth_end_age
        )
    } else if roth_included {
        "Skip conversions".to_string()
    } else {
        "Skipped".to_string()
    };
    let wo_roth = CandidateKey {
        roth_bracket_pct: 0,
        ..opt_key
    };
    let roth_row = make_row(
        JointLeverId::RothConversion,
        "Roth Ladder",
        roth_included,
        roth_active,
        roth_setting,
        wo_roth,
        if roth_included {
            "No tax lift"
        } else {
            "Not included"
        },
    );

    // 3. Lifetime Annuity lever
    let spia_included = input.include_spia && ctx.max_annuity_share > 1e-6;
    let spia_active = spia_included && opt_key.spia_share_bps > 0;
    let spia_purchase_age = if opt_key.spia_purchase_age > 0 {
        opt_key.spia_purchase_age
    } else {
        ctx.default_spia_purchase_age
    };
    let spia_setting = if spia_active {
        let pct = (opt_key.spia_share() * 100.0).round() as u32;
        format!("{pct}% at age {spia_purchase_age}")
    } else if spia_included {
        "Skip annuity".to_string()
    } else {
        "Skipped".to_string()
    };
    let wo_spia = CandidateKey {
        spia_share_bps: 0,
        spia_purchase_age: 0,
        ..opt_key
    };
    let spia_row = make_row(
        JointLeverId::Spia,
        "Lifetime Annuity",
        spia_included,
        spia_active,
        spia_setting,
        wo_spia,
        if spia_included {
            "Stay invested"
        } else {
            "Not included"
        },
    );

    let mut rows = vec![ss_row, roth_row, spia_row];

    // 4. Optional Workplace 401(k) Contribution Mix lever (appended when enabled by caller)
    if input.include_contribution_mix {
        let mix_included = ctx.contribution_mix_eligible;
        let mix_active = mix_included && opt_key.roth_401k_share_pct.is_some();
        let mix_setting = match opt_key.roth_401k_share_pct {
            Some(pct) if mix_included => {
                format!("{pct}% Roth / {}% Pre-Tax", 100u16.saturating_sub(pct))
            }
            _ if mix_included => "Keep current mix".to_string(),
            _ => "Not eligible".to_string(),
        };
        let wo_mix = CandidateKey {
            roth_401k_share_pct: None,
            ..opt_key
        };
        rows.push(make_row(
            JointLeverId::ContributionMix,
            "401(k) Contribution Mix",
            mix_included,
            mix_active,
            mix_setting,
            wo_mix,
            if mix_included {
                "Keep current mix"
            } else {
                "Not included"
            },
        ));
    }

    rows
}

pub(super) fn build_comparison_series(
    baseline: &MonteCarloResult,
    optimal: &MonteCarloResult,
    target_retirement_age: u16,
) -> Vec<JointComparisonPoint> {
    let min_age = i32::from(target_retirement_age);
    let mut pts: Vec<JointComparisonPoint> = baseline
        .series
        .iter()
        .zip(&optimal.series)
        .filter(|(b, _)| b.age >= min_age && b.age <= COMPARISON_MAX_AGE)
        .map(|(b, o)| JointComparisonPoint {
            age: b.age.max(0) as u16,
            baseline_median: b.p50,
            baseline_tough: b.p10,
            combined_median: o.p50,
            combined_tough: o.p10,
        })
        .collect();
    if pts.is_empty() {
        pts = baseline
            .series
            .iter()
            .zip(&optimal.series)
            .map(|(b, o)| JointComparisonPoint {
                age: b.age.max(0) as u16,
                baseline_median: b.p50,
                baseline_tough: b.p10,
                combined_median: o.p50,
                combined_tough: o.p10,
            })
            .collect();
    }
    pts
}
