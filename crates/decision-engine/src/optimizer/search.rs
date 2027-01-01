//! Two-stage paired-CRN coordinate + cross-grid search, EarlyRetirement finalist
//! retirement-age evaluation, close-call detection, and finalist verification.

use std::collections::BTreeMap;

use crate::error::EngineError;
use crate::monte_carlo::retire_age::{find_earliest_threshold_age, resolve_age_bounds};
use crate::monte_carlo::{run_monte_carlo_retirement_with_pv_tax, MonteCarloResult};
use crate::social_security::{
    evaluate_social_security_lab, BridgeFundingMode, PartnerSsInput, SocialSecurityLabInput,
};
use crate::types::FilingStatus;

use super::attribution::{build_comparison_series, build_lever_breakdown};
use super::scoring::{
    compute_deltas, score_candidate, series_median_at_age, series_p10_at_age, total_lifetime_tax,
    CandidateKey, PreparedContext,
};
use super::types::{
    validate_optimizer_input, JointOptimizationGoal, JointOptimizerCandidate, JointOptimizerInput,
    JointOptimizerResult, CONTRIBUTION_MIX_ROTH_CANDIDATES, ROTH_BRACKET_CANDIDATES,
};

const MAX_RANKED_CANDIDATES: usize = 5;
const CLOSE_CALL_GAP_THRESHOLD_PCT: f64 = 1.5;
const EARLY_RETIREMENT_TARGET_ODDS_PCT: f64 = 90.0;

fn push_unique<T: PartialEq>(vec: &mut Vec<T>, item: T) {
    if !vec.contains(&item) {
        vec.push(item);
    }
}

fn build_ss_candidates(
    ctx: &PreparedContext,
    input: &JointOptimizerInput,
) -> Vec<Option<(u16, Option<u16>)>> {
    let mut out: Vec<Option<(u16, Option<u16>)>> = vec![None];
    if !input.include_social_security
        || (ctx.primary_pia_monthly <= 0.0 && ctx.partner_pia_monthly <= 0.0)
    {
        return out;
    }

    let partner_opt = ctx.is_couple.then(|| PartnerSsInput {
        current_age: (i32::from(ctx.current_age) + ctx.partner_age_diff).clamp(18, 95) as u16,
        claim_age: ctx.base_partner_ss_age.unwrap_or(67),
        pia_monthly: ctx.partner_pia_monthly,
        sex: input.partner_sex,
        health_multiplier: input.partner_health_multiplier,
    });
    let tax_cfg = ctx.base_mc.tax_config.as_ref();
    let lab_in = SocialSecurityLabInput {
        current_age: ctx.current_age,
        target_retirement_age: ctx.target_retirement_age,
        primary_claim_age: ctx.base_primary_ss_age,
        primary_pia_monthly: ctx.primary_pia_monthly,
        primary_sex: input.primary_sex,
        primary_health_multiplier: input.primary_health_multiplier,
        partner: partner_opt,
        real_rate: 0.02,
        portfolio_real_return: (ctx.base_mc.expected_real_return_pct / 100.0).clamp(0.0, 0.12),
        bridge_funding_mode: BridgeFundingMode::Portfolio,
        marginal_tax_rate: tax_cfg
            .map_or(0.22, |t| t.flat_effective_rate)
            .clamp(0.0, 0.50),
        state_tax_rate: tax_cfg.map_or(0.0, |t| t.state_tax_rate).clamp(0.0, 0.20),
        state_taxes_social_security: tax_cfg.is_some_and(|t| t.state_taxes_social_security),
        filing_status: Some(if ctx.is_couple {
            FilingStatus::Mfj
        } else {
            FilingStatus::Single
        }),
        other_taxable_income: (ctx.base_mc.annual_retirement_spend * 0.5).max(0.0),
        benefit_cut_rate: 0.0,
        benefit_cut_start_age: None,
        tax_config: tax_cfg.cloned(),
    };
    let analytic_opt = evaluate_social_security_lab(&lab_in, None)
        .ok()
        .map(|r| (r.optimal_primary_age, r.optimal_partner_age));

    if ctx.is_couple {
        let base_pair = (ctx.base_primary_ss_age, ctx.base_partner_ss_age);
        for pair in [
            base_pair,
            (62, Some(62)),
            (67, Some(67)),
            (70, Some(70)),
            (70, Some(62)),
            (62, Some(70)),
            (70, Some(67)),
            (67, Some(70)),
        ] {
            push_unique(&mut out, Some(pair));
        }
        if let Some(opt) = analytic_opt {
            push_unique(&mut out, Some(opt));
        }
    } else {
        for age in [ctx.base_primary_ss_age, 62, 65, 67, 70] {
            push_unique(&mut out, Some((age, None)));
        }
        if let Some((opt_p, _)) = analytic_opt {
            push_unique(&mut out, Some((opt_p, None)));
        }
    }
    out
}

fn build_roth_candidates(ctx: &PreparedContext, input: &JointOptimizerInput) -> Vec<u16> {
    if !input.include_roth_conversion || !ctx.has_traditional_balance {
        return vec![0];
    }
    ROTH_BRACKET_CANDIDATES.to_vec()
}

fn build_spia_candidates(ctx: &PreparedContext, input: &JointOptimizerInput) -> Vec<(u16, u16)> {
    let mut out = vec![(0u16, 0u16)];
    if !input.include_spia || ctx.max_annuity_share <= 1e-6 {
        return out;
    }
    let max_bps = (ctx.max_annuity_share * 10_000.0).round() as u16;
    let mut shares = Vec::with_capacity(7);
    for step_bps in [1000u16, 2000, 3000, 4000, 5000, 6000] {
        if step_bps <= max_bps {
            push_unique(&mut shares, step_bps);
        }
    }
    push_unique(&mut shares, max_bps);
    for &age in &ctx.spia_purchase_ages {
        for &share_bps in &shares {
            if share_bps > 0 {
                push_unique(&mut out, (share_bps, age));
            }
        }
    }
    out
}

fn build_contrib_mix_candidates(ctx: &PreparedContext) -> Vec<Option<u16>> {
    let mut out: Vec<Option<u16>> = vec![None];
    if !ctx.contribution_mix_eligible {
        return out;
    }
    for pct in CONTRIBUTION_MIX_ROTH_CANDIDATES {
        if (f64::from(pct) - ctx.current_401k_roth_share_pct).abs() >= 1e-6 {
            push_unique(&mut out, Some(pct));
        }
    }
    out
}

fn eval_screen_cached(
    key: CandidateKey,
    cache: &mut BTreeMap<CandidateKey, f64>,
    ctx: &PreparedContext,
    input: &JointOptimizerInput,
    screen_base: &MonteCarloResult,
    screen_base_pv_tax: f64,
) -> f64 {
    if let Some(&cached) = cache.get(&key) {
        return cached;
    }
    let mc_in = ctx.build_mc_input(key, input, ctx.screen_sims, true);
    let (res, cand_pv_tax) = run_monte_carlo_retirement_with_pv_tax(&mc_in);
    let deltas = compute_deltas(
        ctx,
        key,
        &res,
        cand_pv_tax,
        screen_base,
        screen_base_pv_tax,
        input,
    );
    let score = score_candidate(
        input.goal,
        key,
        &res,
        screen_base,
        screen_base_pv_tax,
        ctx.end_horizon_growth_factor(),
        &deltas,
        ctx.base_mc.annual_retirement_spend,
        ctx.base_mc.current_invested_assets,
    );
    cache.insert(key, score);
    score
}

fn select_top_n<T: Copy + PartialEq>(
    scored: &[(T, f64)],
    base: T,
    extras: &[T],
    limit: usize,
) -> Vec<T> {
    let mut sorted = scored.to_vec();
    sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut out = vec![base];
    for &(item, _) in &sorted {
        if out.len() >= limit {
            break;
        }
        push_unique(&mut out, item);
    }
    for &extra in extras {
        if out.len() > limit {
            break;
        }
        push_unique(&mut out, extra);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn summarize_candidate(
    ctx: &PreparedContext,
    key: CandidateKey,
    res: &MonteCarloResult,
    cand_pv_tax: f64,
    baseline: &MonteCarloResult,
    base_pv_tax: f64,
    input: &JointOptimizerInput,
) -> JointOptimizerCandidate {
    let deltas = compute_deltas(ctx, key, res, cand_pv_tax, baseline, base_pv_tax, input);
    let score = score_candidate(
        input.goal,
        key,
        res,
        baseline,
        base_pv_tax,
        ctx.end_horizon_growth_factor(),
        &deltas,
        ctx.base_mc.annual_retirement_spend,
        ctx.base_mc.current_invested_assets,
    );
    JointOptimizerCandidate {
        label: ctx.candidate_label(key),
        score,
        adopted_strategies: ctx.materialize_adopted(key, input),
        success_rate_pct: res.success_rate_pct,
        p10_at_85: series_p10_at_age(res, 85),
        p10_at_end: res.p10_at_end,
        median_at_90: series_median_at_age(res, 90),
        median_at_end: res.median_at_end,
        lifetime_total_tax: total_lifetime_tax(res),
        deltas,
    }
}

/// Optimize Social Security claiming, Roth conversion bracket target, SPIA longevity floor
/// (with decoupled purchase ages), and optional workplace 401(k) contribution mix jointly
/// using paired Common Random Numbers (CRN) across two-stage Monte Carlo screening.
#[allow(clippy::too_many_lines)]
pub fn optimize_joint_strategy(
    input: &JointOptimizerInput,
) -> Result<JointOptimizerResult, EngineError> {
    validate_optimizer_input(input)?;
    let ctx = PreparedContext::from_input(input);

    // Stage 1: Fast paired-CRN screening (`skip_series: true`)
    let screen_base_in = ctx.build_mc_input(CandidateKey::BASELINE, input, ctx.screen_sims, true);
    let (screen_base, screen_base_pv_tax) =
        run_monte_carlo_retirement_with_pv_tax(&screen_base_in);
    let mut screen_cache: BTreeMap<CandidateKey, f64> = BTreeMap::new();
    let base_deltas = compute_deltas(
        &ctx,
        CandidateKey::BASELINE,
        &screen_base,
        screen_base_pv_tax,
        &screen_base,
        screen_base_pv_tax,
        input,
    );
    screen_cache.insert(
        CandidateKey::BASELINE,
        score_candidate(
            input.goal,
            CandidateKey::BASELINE,
            &screen_base,
            &screen_base,
            screen_base_pv_tax,
            ctx.end_horizon_growth_factor(),
            &base_deltas,
            ctx.base_mc.annual_retirement_spend,
            ctx.base_mc.current_invested_assets,
        ),
    );

    let ss_grid = build_ss_candidates(&ctx, input);
    let roth_grid = build_roth_candidates(&ctx, input);
    let spia_grid = build_spia_candidates(&ctx, input);
    let mix_grid = build_contrib_mix_candidates(&ctx);

    // Stage 1A: Marginal single-lever sweeps
    let ss_scored: Vec<_> = ss_grid
        .iter()
        .map(|&ss| {
            let key = CandidateKey {
                ss_ages: ss,
                ..CandidateKey::BASELINE
            };
            (
                ss,
                eval_screen_cached(
                    key,
                    &mut screen_cache,
                    &ctx,
                    input,
                    &screen_base,
                    screen_base_pv_tax,
                ),
            )
        })
        .collect();
    let roth_scored: Vec<_> = roth_grid
        .iter()
        .map(|&r| {
            let key = CandidateKey {
                roth_bracket_pct: r,
                ..CandidateKey::BASELINE
            };
            (
                r,
                eval_screen_cached(
                    key,
                    &mut screen_cache,
                    &ctx,
                    input,
                    &screen_base,
                    screen_base_pv_tax,
                ),
            )
        })
        .collect();
    let spia_scored: Vec<_> = spia_grid
        .iter()
        .map(|&(bps, age)| {
            let key = CandidateKey {
                spia_share_bps: bps,
                spia_purchase_age: age,
                ..CandidateKey::BASELINE
            };
            (
                (bps, age),
                eval_screen_cached(
                    key,
                    &mut screen_cache,
                    &ctx,
                    input,
                    &screen_base,
                    screen_base_pv_tax,
                ),
            )
        })
        .collect();
    let mix_scored: Vec<_> = mix_grid
        .iter()
        .map(|&mix| {
            let key = CandidateKey {
                roth_401k_share_pct: mix,
                ..CandidateKey::BASELINE
            };
            (
                mix,
                eval_screen_cached(
                    key,
                    &mut screen_cache,
                    &ctx,
                    input,
                    &screen_base,
                    screen_base_pv_tax,
                ),
            )
        })
        .collect();

    // Stage 1B: Cross-interaction grid on top settings per lever
    let ss_extra = ss_grid.iter().copied().find(|s| matches!(s, Some((70, _))));
    let top_ss = select_top_n(&ss_scored, None, ss_extra.as_slice(), 3);
    let roth_extra: Vec<u16> = roth_grid.iter().copied().filter(|&r| r == 22).collect();
    let top_roth = select_top_n(&roth_scored, 0, &roth_extra, 3);
    let spia_extra: Vec<(u16, u16)> = spia_grid
        .iter()
        .copied()
        .rev()
        .find(|&(bps, age)| bps > 0 && age == ctx.default_spia_purchase_age)
        .into_iter()
        .collect();
    let top_spia = select_top_n(&spia_scored, (0, 0), &spia_extra, 3);
    let top_mix = if ctx.contribution_mix_eligible {
        select_top_n(&mix_scored, None, &[], 2)
    } else {
        vec![None]
    };

    for &ss in &top_ss {
        for &r in &top_roth {
            for &(bps, age) in &top_spia {
                for &mix in &top_mix {
                    let key = CandidateKey {
                        ss_ages: ss,
                        roth_bracket_pct: r,
                        spia_share_bps: bps,
                        spia_purchase_age: age,
                        roth_401k_share_pct: mix,
                    };
                    eval_screen_cached(
                        key,
                        &mut screen_cache,
                        &ctx,
                        input,
                        &screen_base,
                        screen_base_pv_tax,
                    );
                }
            }
        }
    }

    // Stage 1C: Coordinate refinement around Stage 1B winner
    if let Some((&best_key, _)) = screen_cache.iter().max_by(|a, b| a.1.total_cmp(b.1)) {
        for &ss in &ss_grid {
            let k = CandidateKey {
                ss_ages: ss,
                ..best_key
            };
            eval_screen_cached(
                k,
                &mut screen_cache,
                &ctx,
                input,
                &screen_base,
                screen_base_pv_tax,
            );
        }
        for &r in &roth_grid {
            let k = CandidateKey {
                roth_bracket_pct: r,
                ..best_key
            };
            eval_screen_cached(
                k,
                &mut screen_cache,
                &ctx,
                input,
                &screen_base,
                screen_base_pv_tax,
            );
        }
        for &(bps, age) in &spia_grid {
            let k = CandidateKey {
                spia_share_bps: bps,
                spia_purchase_age: age,
                ..best_key
            };
            eval_screen_cached(
                k,
                &mut screen_cache,
                &ctx,
                input,
                &screen_base,
                screen_base_pv_tax,
            );
        }
        for &mix in &mix_grid {
            let k = CandidateKey {
                roth_401k_share_pct: mix,
                ..best_key
            };
            eval_screen_cached(
                k,
                &mut screen_cache,
                &ctx,
                input,
                &screen_base,
                screen_base_pv_tax,
            );
        }
    }

    let mut ranked_keys: Vec<(CandidateKey, f64)> = screen_cache.into_iter().collect();
    ranked_keys.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut finalist_keys: Vec<CandidateKey> = ranked_keys
        .into_iter()
        .take(MAX_RANKED_CANDIDATES)
        .map(|(k, _)| k)
        .collect();
    if !finalist_keys.contains(&CandidateKey::BASELINE)
        && finalist_keys.len() < MAX_RANKED_CANDIDATES
    {
        finalist_keys.push(CandidateKey::BASELINE);
    }

    // Stage 2: Full-precision paired-CRN finalist verification (`skip_series: false`)
    let baseline_in = ctx.build_mc_input(CandidateKey::BASELINE, input, ctx.verify_sims, false);
    let (baseline, base_pv_tax) = run_monte_carlo_retirement_with_pv_tax(&baseline_in);

    let mut verified: Vec<(CandidateKey, MonteCarloResult, f64, JointOptimizerCandidate)> =
        Vec::with_capacity(finalist_keys.len() + 1);
    for key in finalist_keys {
        let (res, cand_pv_tax) = if key == CandidateKey::BASELINE {
            (baseline.clone(), base_pv_tax)
        } else {
            let mc_in = ctx.build_mc_input(key, input, ctx.verify_sims, false);
            run_monte_carlo_retirement_with_pv_tax(&mc_in)
        };
        let cand = summarize_candidate(&ctx, key, &res, cand_pv_tax, &baseline, base_pv_tax, input);
        verified.push((key, res, cand_pv_tax, cand));
    }
    if !verified
        .iter()
        .any(|(k, _, _, _)| *k == CandidateKey::BASELINE)
    {
        let base_cand = summarize_candidate(
            &ctx,
            CandidateKey::BASELINE,
            &baseline,
            base_pv_tax,
            &baseline,
            base_pv_tax,
            input,
        );
        verified.push((
            CandidateKey::BASELINE,
            baseline.clone(),
            base_pv_tax,
            base_cand,
        ));
    }

    let (_, _, min_ret_age, max_ret_age) = resolve_age_bounds(&ctx.base_mc, None, None);
    let early_sims = ctx.verify_sims.min(250);
    let mut earliest_90_cache: BTreeMap<CandidateKey, (Option<u16>, Option<f64>)> = BTreeMap::new();

    if input.goal == JointOptimizationGoal::EarlyRetirement {
        for (key, _, _, cand) in &mut verified {
            let mc_in = ctx.build_mc_input(*key, input, early_sims, true);
            let (int_age, frac_age) = find_earliest_threshold_age(
                &mc_in,
                EARLY_RETIREMENT_TARGET_ODDS_PCT,
                min_ret_age,
                max_ret_age,
                early_sims,
            );
            earliest_90_cache.insert(*key, (int_age, frac_age));
            if let Some(f_age) = frac_age {
                cand.score = 100.0 * (120.0 - f_age) + 0.01 * cand.score;
            }
        }
    }

    verified.sort_by(|a, b| b.3.score.total_cmp(&a.3.score).then_with(|| a.0.cmp(&b.0)));
    verified.truncate(MAX_RANKED_CANDIDATES);

    let (is_close_call, runner_up_gap_pct) = if verified.len() >= 2 {
        let top_score = verified[0].3.score;
        let second_score = verified[1].3.score;
        let denom = top_score.abs().max(1.0);
        let gap_pct = (((top_score - second_score).max(0.0) / denom) * 10_000.0).round() / 100.0;
        (gap_pct < CLOSE_CALL_GAP_THRESHOLD_PCT, gap_pct)
    } else {
        (false, 0.0)
    };

    let (opt_key, optimal, opt_pv_tax, opt_summary) = verified[0].clone();

    let earliest_retirement_age_baseline = match earliest_90_cache.get(&CandidateKey::BASELINE) {
        Some(&(age, _)) => age,
        None => {
            let (age, _) = find_earliest_threshold_age(
                &baseline_in,
                EARLY_RETIREMENT_TARGET_ODDS_PCT,
                min_ret_age,
                max_ret_age,
                early_sims,
            );
            age
        }
    };
    let earliest_retirement_age_optimal = if opt_key == CandidateKey::BASELINE {
        earliest_retirement_age_baseline
    } else if let Some(&(age, _)) = earliest_90_cache.get(&opt_key) {
        age
    } else {
        let opt_mc = ctx.build_mc_input(opt_key, input, early_sims, true);
        let (age, _) = find_earliest_threshold_age(
            &opt_mc,
            EARLY_RETIREMENT_TARGET_ODDS_PCT,
            min_ret_age,
            max_ret_age,
            early_sims,
        );
        age
    };

    let ranked_candidates = verified.into_iter().map(|(_, _, _, c)| c).collect();
    let lever_breakdown = build_lever_breakdown(
        &ctx,
        input,
        opt_key,
        &optimal,
        opt_pv_tax,
        &baseline,
        base_pv_tax,
    );
    let comparison_series = build_comparison_series(&baseline, &optimal, ctx.target_retirement_age);

    Ok(JointOptimizerResult {
        goal: input.goal,
        baseline,
        optimal,
        adopted_strategies: opt_summary.adopted_strategies,
        ranked_candidates,
        lever_breakdown,
        deltas: opt_summary.deltas,
        comparison_series,
        is_close_call,
        runner_up_gap_pct,
        earliest_retirement_age_baseline,
        earliest_retirement_age_optimal,
    })
}
