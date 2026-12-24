//! 2,000-draw paired longevity + equity/bond + AR(1) inflation Monte Carlo strategy comparison.

use crate::error::EngineError;
use crate::spia::lifecycle::optimize_annuitization;
use crate::spia::pricing::{price_spia_with_anchors, tips_ladder_pv_factor, SpiaParams};
use crate::spia::tax_location::{
    build_funding_split, liquid_profile_for_balances, portfolio_tax_drag, HALF_YEAR,
};
use crate::spia::utility::{
    crra_utility, spending_utility, BEQUEST_ANNUITY_YEARS, LTC_SHORTFALL_SPREAD_YEARS,
    SUBSISTENCE_MIN, SUBSISTENCE_SS_SHARE,
};
use crate::spia::validation::{
    invert_spending_utility, round_dp, summarize_draws, DetRng, MonteCarloStrategyRow,
    SpiaDecisionSummaryEntry, ValidationConfigSummary, AGE_90, BOND_WEIGHT_60_40,
    EQUITY_WEIGHT_60_40, MIN_ANNUAL_RETURN, SHORTFALL_INCOME_RATIO,
};
use crate::types::{AccountBalances, AccountType, ColaMode, MortalityAnchors, StrategyId};

struct McShared<'a> {
    death_offsets: &'a [usize],
    shock_hits: &'a [bool],
    spia_unit_net: &'a [Vec<f64>],
    ss_flows: &'a [f64],
    w_net: f64,
    beq_net: f64,
    shock_idx: usize,
    shock_cost: f64,
    essential_floor: f64,
}

pub(super) fn run_mc_strategies(
    params: &SpiaParams,
    cfg: &ValidationConfigSummary,
    anchors: &MortalityAnchors,
) -> Result<Vec<MonteCarloStrategyRow>, EngineError> {
    let pr = price_spia_with_anchors(params, anchors)?;
    let bundle = optimize_annuitization(params, Some(&pr), Some(anchors), true, true)?;
    let (opt, opt_path, ctx) = (&bundle.optimal, &bundle.opt_path, &bundle.ctx);
    let n_draws = cfg.n_draws;
    let n_years = ctx.mid_year_survival.len();
    let mut rng = DetRng::new(cfg.seed);

    let corr_comp = (1.0 - cfg.equity_bond_corr * cfg.equity_bond_corr).sqrt();
    let mut eq_ret = vec![vec![0.0; n_years]; n_draws];
    let mut bd_ret = vec![vec![0.0; n_years]; n_draws];
    let mut port_ret = vec![vec![0.0; n_years]; n_draws];
    let mut infl_paths = vec![vec![0.0; n_years]; n_draws];
    let mean_rev = cfg.inflation_mean * (1.0 - cfg.inflation_ar1);

    for i in 0..n_draws {
        for t in 0..n_years {
            let z1 = rng.normal();
            let z2 = rng.normal();
            let zb = cfg.equity_bond_corr * z1 + corr_comp * z2;
            let e = (cfg.equity_real_mean + cfg.equity_real_sd * z1).clamp(MIN_ANNUAL_RETURN, 2.0);
            let b = (cfg.bond_real_mean + cfg.bond_real_sd * zb).clamp(-0.50, 0.80);
            eq_ret[i][t] = e;
            bd_ret[i][t] = b;
            port_ret[i][t] = EQUITY_WEIGHT_60_40 * e + BOND_WEIGHT_60_40 * b;
            let eps = cfg.inflation_sd * rng.normal();
            let prev = if t == 0 {
                cfg.inflation_mean
            } else {
                infl_paths[i][t - 1]
            };
            let inf = if t == 0 {
                (cfg.inflation_mean + eps).clamp(-0.02, 0.15)
            } else {
                (mean_rev + cfg.inflation_ar1 * prev + eps).clamp(-0.02, 0.15)
            };
            infl_paths[i][t] = inf;
        }
    }

    let mut cdf = Vec::with_capacity(n_years);
    let mut acc = 0.0;
    let dp_sum: f64 = ctx.death_probs.iter().sum();
    for &p in &ctx.death_probs {
        acc += p / dp_sum;
        cdf.push(acc);
    }
    let death_offsets: Vec<usize> = (0..n_draws)
        .map(|_| {
            let u = rng.uniform();
            cdf.iter().position(|&c| u <= c).unwrap_or(n_years - 1)
        })
        .collect();
    let has_ltc = params.ltc_shock_prob > 0.0 && params.ltc_shock_cost > 0.0;
    let shock_hits: Vec<bool> = (0..n_draws)
        .map(|_| has_ltc && rng.uniform() < params.ltc_shock_prob)
        .collect();

    let spia_gross: Vec<Vec<f64>> = (0..n_draws)
        .map(|i| {
            let mut row = vec![pr.market_payout_rate; n_years];
            if params.cola_mode != ColaMode::RealCpi {
                let cola = params.cola_mode.effective_cola_rate(cfg.inflation_mean);
                let mut defl = 1.0;
                for t in 1..n_years {
                    defl *= (1.0 + cola) / (1.0 + infl_paths[i][t - 1]);
                    row[t] = pr.market_payout_rate * defl;
                }
            }
            row
        })
        .collect();

    let ptax = &ctx.portfolio_tax;
    let base_liq = ptax.base_liquid;
    let w_tot = params.total_wealth();
    let opt_split = build_funding_split(ptax, opt.optimal_annuity_share * w_tot);
    let opt_liq = liquid_profile_for_balances(
        ptax,
        AccountBalances {
            traditional: opt_split.liquid_traditional,
            taxable: opt_split.liquid_taxable,
            roth: opt_split.liquid_roth,
        },
    );
    let opt_ann_w = (opt.optimal_annuity_share * w_tot).max(1e-9);
    let opt_unit_f: Vec<f64> = (0..n_years)
        .map(|t| {
            (opt_split.traditional * ptax.trad_spia_net_factors[t]
                + opt_split.taxable * ptax.taxable_spia_net_factors[t]
                + opt_split.roth * ptax.roth_spia_net_factors[t])
                / opt_ann_w
        })
        .collect();
    let full_unit_f: Vec<f64> = (0..n_years)
        .map(|t| {
            (params.traditional_balance * ptax.trad_spia_net_factors[t]
                + params.taxable_balance * ptax.taxable_spia_net_factors[t]
                + params.roth_balance * ptax.roth_spia_net_factors[t])
                / w_tot
        })
        .collect();
    let spia_net_base: Vec<Vec<f64>> = spia_gross
        .iter()
        .map(|r| r.iter().zip(&full_unit_f).map(|(&g, &f)| g * f).collect())
        .collect();
    let spia_net_opt: Vec<Vec<f64>> = spia_gross
        .iter()
        .map(|r| r.iter().zip(&opt_unit_f).map(|(&g, &f)| g * f).collect())
        .collect();

    let shared_base = McShared {
        death_offsets: &death_offsets,
        shock_hits: &shock_hits,
        spia_unit_net: &spia_net_base,
        ss_flows: &ctx.ss_flows,
        w_net: base_liq.withdrawal_net_factor,
        beq_net: base_liq.bequest_net_factor,
        shock_idx: ctx.shock_idx,
        shock_cost: if has_ltc { params.ltc_shock_cost } else { 0.0 },
        essential_floor: SHORTFALL_INCOME_RATIO * params.target_annual_spending,
    };
    let shared_opt = McShared {
        spia_unit_net: &spia_net_opt,
        w_net: opt_liq.withdrawal_net_factor,
        beq_net: opt_liq.bequest_net_factor,
        ..shared_base
    };

    let apply_drag = |raw: &[Vec<f64>], eq_w: f64, tw: f64| -> Vec<Vec<f64>> {
        let drag = tw
            * portfolio_tax_drag(
                AccountType::Taxable,
                eq_w,
                params.real_rate,
                params.marginal_tax_rate,
            );
        raw.iter()
            .map(|r| {
                r.iter()
                    .map(|&v| (v - drag).clamp(MIN_ANNUAL_RETURN, 2.0))
                    .collect()
            })
            .collect()
    };

    let non_ann = (1.0 - opt.optimal_annuity_share).max(1e-9);
    let opt_eq_w = (opt.optimal_drawdown_share / non_ann) * opt.liquid_equity_weight;
    let opt_raw: Vec<Vec<f64>> = (0..n_draws)
        .map(|i| {
            (0..n_years)
                .map(|t| opt_eq_w * eq_ret[i][t] + (1.0 - opt_eq_w) * bd_ret[i][t])
                .collect()
        })
        .collect();
    let opt_ret = apply_drag(&opt_raw, opt_eq_w, opt_liq.taxable_after_tax_weight);
    let eq_net = apply_drag(&eq_ret, 1.0, base_liq.taxable_after_tax_weight);
    let port_net = apply_drag(
        &port_ret,
        EQUITY_WEIGHT_60_40,
        base_liq.taxable_after_tax_weight,
    );

    let tips_years = params
        .planning_age
        .saturating_sub(params.purchase_age)
        .max(1);
    let r_res = base_liq.reserve_real_return;
    let tips_draw =
        (w_tot * base_liq.withdrawal_net_factor) / tips_ladder_pv_factor(tips_years, r_res)?;
    let w_gap: Vec<f64> = ctx
        .ss_flows
        .iter()
        .map(|&ss| (params.target_annual_spending - ss).max(0.0))
        .collect();
    let w_opt: Vec<f64> = (0..n_years)
        .map(|t| {
            let det = opt.optimal_annuity_share * w_tot * ctx.unit_spia[t] * opt_unit_f[t];
            (opt_path.consumption[t] - ctx.ss_flows[t] - det).max(0.0)
        })
        .collect();
    let w_tips = vec![tips_draw; n_years];
    let w_zero = vec![0.0; n_years];
    let res_mat = vec![vec![r_res; n_years]; n_draws];

    let sim = |sh: &McShared<'_>,
               alpha: f64,
               ret: &[Vec<f64>],
               w_targ: &[f64],
               max_w: Option<usize>| {
        let mut inc_90 = Vec::with_capacity(n_draws);
        let mut inc_90_alive = Vec::new();
        let mut ce = Vec::with_capacity(n_draws);
        let mut sf_count = 0usize;
        let idx_90 = usize::from(AGE_90.saturating_sub(params.purchase_age)).min(n_years - 1);
        let gross_shock = if sh.shock_cost > 0.0 {
            sh.shock_cost / sh.w_net
        } else {
            0.0
        };

        for i in 0..n_draws {
            let mut bal = (1.0 - alpha) * w_tot;
            let mut sf = false;
            let mut extra_hit = 0.0;
            let mut estate = 0.0;
            let end_t = sh.death_offsets[i].min(n_years - 1);
            let mut u_sum = 0.0;
            let mut w_sum = 0.0;

            for t in 0..n_years {
                let alive = sh.death_offsets[i] >= t;
                if t == sh.shock_idx && sh.shock_cost > 0.0 && sh.shock_hits[i] && alive {
                    let uncov = (sh.shock_cost - bal * sh.w_net).max(0.0);
                    bal = (bal - gross_shock).max(0.0);
                    extra_hit = uncov / LTC_SHORTFALL_SPREAD_YEARS as f64;
                }
                let r_t = ret[i][t];
                let half_g = (1.0 + r_t).powf(HALF_YEAR);
                let allowed = max_w.is_none_or(|mw| t < mw);
                let draw_gross = if allowed {
                    let want = w_targ[t] / sh.w_net;
                    let max_d = bal * half_g;
                    let d = want.min(max_d);
                    bal = ((max_d - d) * half_g).max(0.0);
                    d
                } else {
                    bal *= 1.0 + r_t;
                    0.0
                };
                let spia_t = alpha * w_tot * sh.spia_unit_net[i][t];
                let ss_t = sh.ss_flows[t];
                let c_min = SUBSISTENCE_MIN.max(SUBSISTENCE_SS_SHARE * ss_t);
                let ltc_pen = if t >= sh.shock_idx && t < sh.shock_idx + LTC_SHORTFALL_SPREAD_YEARS
                {
                    extra_hit
                } else {
                    0.0
                };
                let c_t = c_min.max(ss_t + spia_t + draw_gross * sh.w_net - ltc_pen);
                if alive && c_t < sh.essential_floor {
                    sf = true;
                }
                if sh.death_offsets[i] == t {
                    estate = bal * sh.beq_net;
                }
                if t <= end_t {
                    let bp = ctx.beta_pows[t];
                    u_sum += bp
                        * spending_utility(
                            c_t,
                            params.target_annual_spending,
                            params.risk_aversion,
                        );
                    w_sum += bp;
                }
                if t == idx_90 {
                    inc_90.push(c_t);
                    if alive {
                        inc_90_alive.push(c_t);
                    }
                }
            }
            if params.bequest_strength > 0.0 {
                let bp_d = ctx.beta_pows[end_t];
                let beq_arg = estate / BEQUEST_ANNUITY_YEARS + ctx.bequest_ref;
                u_sum += bp_d
                    * params.bequest_strength
                    * crra_utility(beq_arg, params.risk_aversion, params.target_annual_spending);
                w_sum += bp_d * params.bequest_strength;
            }
            ce.push(invert_spending_utility(
                u_sum / w_sum.max(1e-9),
                params.target_annual_spending,
                params.risk_aversion,
            ));
            if sf {
                sf_count += 1;
            }
        }
        let sample_90 = if inc_90_alive.is_empty() {
            inc_90
        } else {
            inc_90_alive
        };
        (
            sf_count as f64 / n_draws as f64,
            summarize_draws(&sample_90, 0),
            ce,
        )
    };

    let opt_pct = (opt.optimal_annuity_share * 100.0).round_ties_even() as i64;
    let results = [
        (
            StrategyId::Equities100,
            "100% Equities".to_string(),
            sim(&shared_base, 0.0, &eq_net, &w_gap, None),
        ),
        (
            StrategyId::SelfInsure6040,
            "60/40 Portfolio".to_string(),
            sim(&shared_base, 0.0, &port_net, &w_gap, None),
        ),
        (
            StrategyId::TipsLadder,
            format!("Safe TIPS Ladder (to Age {})", params.planning_age),
            sim(
                &shared_base,
                0.0,
                &res_mat,
                &w_tips,
                Some(usize::from(tips_years)),
            ),
        ),
        (
            StrategyId::OptimalPartialSpia,
            format!("Optimal Partial Annuity ({opt_pct}%)"),
            sim(
                &shared_opt,
                opt.optimal_annuity_share,
                &opt_ret,
                &w_opt,
                None,
            ),
        ),
        (
            StrategyId::FullSpia,
            "Full Annuity (100% SPIA)".to_string(),
            sim(&shared_base, 1.0, &res_mat, &w_zero, None),
        ),
    ];

    let ce_tips = &results[2].2 .2;
    let ce_60 = &results[1].2 .2;
    let rel_diff = |vals: &[f64], base: &[f64]| -> SpiaDecisionSummaryEntry {
        let diffs: Vec<f64> = vals
            .iter()
            .zip(base)
            .map(|(&v, &b)| 100.0 * (v - b) / b.max(1.0))
            .collect();
        summarize_draws(&diffs, 2)
    };

    Ok(results
        .iter()
        .map(|(sid, label, (sf, inc90, ce))| MonteCarloStrategyRow {
            strategy_id: *sid,
            label: label.clone(),
            shortfall_prob: round_dp(*sf, 4),
            real_income_at_90: inc90.clone(),
            realized_utility_gain_vs_tips_pct: (*sid != StrategyId::TipsLadder)
                .then(|| rel_diff(ce, ce_tips)),
            realized_utility_gain_vs_60_40_pct: (*sid != StrategyId::SelfInsure6040)
                .then(|| rel_diff(ce, ce_60)),
        })
        .collect())
}
