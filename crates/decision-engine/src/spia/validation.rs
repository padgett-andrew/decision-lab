//! Pure deterministic Monte Carlo & out-of-sample proper scoring validation for Study 03.
//! Zero external RNG or optimization crates — uses deterministic SplitMix64 + Box-Muller
//! and exact 3x3 damped Newton-Raphson logistic regression.

use serde::{Deserialize, Serialize};

use crate::error::EngineError;
use crate::mortality::{default_mortality_anchors, survival_curve_with_anchors};
use crate::spia::lifecycle::optimize_annuitization;
use crate::spia::pricing::{price_spia_with_anchors, tips_ladder_pv_factor, SpiaParams};
use crate::spia::tax_location::{
    build_funding_split, liquid_profile_for_balances, portfolio_tax_drag, HALF_YEAR,
    RISK_NEUTRAL_EPS,
};
use crate::spia::utility::{
    crra_utility, spending_utility, BEQUEST_ANNUITY_YEARS, LOG_GAMMA_EPS,
    LTC_SHORTFALL_SPREAD_YEARS, SHORTFALL_GAMMA_MULT, SUBSISTENCE_MIN, SUBSISTENCE_SS_SHARE,
    SURPLUS_GAMMA_MULT,
};
use crate::types::{
    AccountBalances, AccountType, ColaMode, MortalityAnchors, MortalityBasis, Sex, StrategyId,
};

const EQUITY_WEIGHT_60_40: f64 = 0.60;
const BOND_WEIGHT_60_40: f64 = 0.40;
const SHORTFALL_INCOME_RATIO: f64 = 0.65;
const AGE_90: u16 = 90;
const MIN_ANNUAL_RETURN: f64 = -0.80;
const NAIVE_SURVIVAL_90_GUESS: f64 = 0.08;
const DET_LOW_PROB: f64 = 0.05;
const DET_HIGH_PROB: f64 = 0.95;
const SHORTFALL_SPLIT_N: usize = 2_000;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SpiaDecisionSummaryEntry {
    pub mean: f64,
    pub median: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    pub prob_positive: f64,
    pub n_draws: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ValidationConfigSummary {
    pub n_draws: usize,
    pub seed: u64,
    pub equity_real_mean: f64,
    pub equity_real_sd: f64,
    pub bond_real_mean: f64,
    pub bond_real_sd: f64,
    pub inflation_mean: f64,
    pub inflation_sd: f64,
    pub inflation_ar1: f64,
    pub equity_bond_corr: f64,
    pub cohort_size_scoring: usize,
}

impl Default for ValidationConfigSummary {
    fn default() -> Self {
        Self {
            n_draws: 2_000,
            seed: 202_603,
            equity_real_mean: 0.064,
            equity_real_sd: 0.185,
            bond_real_mean: 0.020,
            bond_real_sd: 0.065,
            inflation_mean: 0.028,
            inflation_sd: 0.020,
            inflation_ar1: 0.65,
            equity_bond_corr: 0.15,
            cohort_size_scoring: 5_000,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MonteCarloStrategyRow {
    pub strategy_id: StrategyId,
    pub label: String,
    pub shortfall_prob: f64,
    pub real_income_at_90: SpiaDecisionSummaryEntry,
    pub realized_utility_gain_vs_tips_pct: Option<SpiaDecisionSummaryEntry>,
    pub realized_utility_gain_vs_60_40_pct: Option<SpiaDecisionSummaryEntry>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CalibrationScoreRow {
    pub model: String,
    pub label: String,
    pub brier_score: f64,
    pub log_loss: f64,
    pub mean_predicted: f64,
    pub observed_rate: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SpiaValidationSection {
    pub simulation_config: ValidationConfigSummary,
    pub strategy_outcomes: Vec<MonteCarloStrategyRow>,
    pub survival_calibration: Vec<CalibrationScoreRow>,
    pub shortfall_calibration: Vec<CalibrationScoreRow>,
}

/// Deterministic SplitMix64 PRNG + Box-Muller standard normal sampler (WASM-safe, zero deps).
struct DetRng {
    state: u64,
    spare_normal: Option<f64>,
}

impl DetRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9e37_79b9_7f4a_7c15),
            spare_normal: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn uniform_range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }

    fn normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = self.uniform().max(1e-15);
        let u2 = self.uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }
}

#[inline]
fn round_dp(v: f64, decimals: u32) -> f64 {
    let f = 10_f64.powi(decimals as i32);
    (v * f).round_ties_even() / f
}

fn quantile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = p * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn summarize_draws(values: &[f64], digits: u32) -> SpiaDecisionSummaryEntry {
    let n = values.len();
    let mean = values.iter().sum::<f64>() / n as f64;
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = quantile(&sorted, 0.50);
    let ci_low = quantile(&sorted, 0.05);
    let ci_high = quantile(&sorted, 0.95);
    let prob_pos = values.iter().filter(|&&v| v > 0.0).count() as f64 / n as f64;
    SpiaDecisionSummaryEntry {
        mean: round_dp(mean, digits),
        median: round_dp(median, digits),
        ci_low: round_dp(ci_low, digits),
        ci_high: round_dp(ci_high, digits),
        prob_positive: round_dp(prob_pos, 4),
        n_draws: n,
    }
}

fn score_rows(y_obs: &[f64], forecasts: &[(&str, &str, Vec<f64>)]) -> Vec<CalibrationScoreRow> {
    let n = y_obs.len() as f64;
    let obs_rate = y_obs.iter().sum::<f64>() / n;
    forecasts
        .iter()
        .map(|(key, label, probs)| {
            let brier = y_obs
                .iter()
                .zip(probs)
                .map(|(&y, &p)| (y - p) * (y - p))
                .sum::<f64>()
                / n;
            let ll = -y_obs
                .iter()
                .zip(probs)
                .map(|(&y, &p)| {
                    let pc = p.clamp(1e-12, 1.0 - 1e-12);
                    y * pc.ln() + (1.0 - y) * (1.0 - pc).ln()
                })
                .sum::<f64>()
                / n;
            let mean_p = probs.iter().sum::<f64>() / n;
            CalibrationScoreRow {
                model: (*key).to_string(),
                label: (*label).to_string(),
                brier_score: round_dp(brier, 5),
                log_loss: round_dp(ll, 5),
                mean_predicted: round_dp(mean_p, 4),
                observed_rate: round_dp(obs_rate, 4),
            }
        })
        .collect()
}

fn invert_spending_utility(avg_u: f64, target: f64, gamma: f64) -> f64 {
    if gamma < RISK_NEUTRAL_EPS {
        return target * (1.0 + avg_u).max(0.01);
    }
    let g_eff = if avg_u >= 0.0 {
        gamma * SURPLUS_GAMMA_MULT
    } else {
        gamma * SHORTFALL_GAMMA_MULT
    };
    if (g_eff - 1.0).abs() < LOG_GAMMA_EPS {
        target * avg_u.exp()
    } else {
        target
            * (1.0 + (1.0 - g_eff) * avg_u)
                .max(1e-9)
                .powf(1.0 / (1.0 - g_eff))
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Fit 3-feature L2-regularized logistic regression via exact 3x3 Newton-Raphson.
fn fit_logistic_3(x: &[[f64; 3]], y: &[f64]) -> [f64; 3] {
    let n = x.len() as f64;
    let mut beta = [0.0; 3];
    for _ in 0..12 {
        let mut grad = [0.0; 3];
        let mut h = [[0.0; 3]; 3];
        for (xi, &yi) in x.iter().zip(y) {
            let p = sigmoid(xi[0] * beta[0] + xi[1] * beta[1] + xi[2] * beta[2]);
            let diff = (p - yi) / n;
            let w = (p * (1.0 - p)).max(1e-9) / n;
            for j in 0..3 {
                grad[j] += diff * xi[j];
                for k in 0..3 {
                    h[j][k] += w * xi[j] * xi[k];
                }
            }
        }
        for j in 1..3 {
            grad[j] += 2e-4 * beta[j];
            h[j][j] += 2e-4;
        }
        // Solve 3x3 linear system H * delta = grad via Gaussian elimination
        let mut a = [
            [h[0][0], h[0][1], h[0][2], grad[0]],
            [h[1][0], h[1][1], h[1][2], grad[1]],
            [h[2][0], h[2][1], h[2][2], grad[2]],
        ];
        for col in 0..3 {
            let piv = a[col][col];
            if piv.abs() < 1e-15 {
                break;
            }
            for cell in a[col].iter_mut().skip(col) {
                *cell /= piv;
            }
            for row in 0..3 {
                if row != col {
                    let f = a[row][col];
                    for c in col..4 {
                        a[row][c] -= f * a[col][c];
                    }
                }
            }
        }
        let step = [a[0][3], a[1][3], a[2][3]];
        for j in 0..3 {
            beta[j] -= step[j];
        }
        if step.iter().map(|s| s.abs()).fold(0.0, f64::max) < 1e-10 {
            break;
        }
    }
    beta
}

fn score_survival_calibration(
    cfg: &ValidationConfigSummary,
    anchors: &MortalityAnchors,
) -> Result<Vec<CalibrationScoreRow>, EngineError> {
    let mut rng = DetRng::new(cfg.seed + 101);
    let n = cfg.cohort_size_scoring;
    let s90_u =
        survival_curve_with_anchors(65, Sex::Unisex, MortalityBasis::GeneralPop, 1.0, anchors)?
            .prob_survive_90;
    let s90_m =
        survival_curve_with_anchors(65, Sex::Male, MortalityBasis::GeneralPop, 1.0, anchors)?
            .prob_survive_90;
    let s90_f =
        survival_curve_with_anchors(65, Sex::Female, MortalityBasis::GeneralPop, 1.0, anchors)?
            .prob_survive_90;

    let mut y_obs = Vec::with_capacity(n);
    let mut p_true = Vec::with_capacity(n);
    for _ in 0..n {
        let h_mult = (0.25 * rng.normal()).exp().clamp(0.60, 1.70);
        let base_s = if rng.uniform() < 0.5 { s90_m } else { s90_f };
        let pt = base_s.powf(h_mult);
        p_true.push(pt);
        y_obs.push(if rng.uniform() < pt { 1.0 } else { 0.0 });
    }
    Ok(score_rows(
        &y_obs,
        &[
            (
                "health_adjusted_actuarial",
                "Sex & Health-Adjusted Survival Curve",
                p_true,
            ),
            (
                "general_pop_unisex",
                "Unisex General-Population Average",
                vec![s90_u; n],
            ),
            (
                "naive_life_expectancy",
                "Naive Life-Expectancy Cutoff (Age ~84)",
                vec![NAIVE_SURVIVAL_90_GUESS; n],
            ),
        ],
    ))
}

type ShortfallCohort = (Vec<[f64; 3]>, Vec<f64>, Vec<f64>);

fn simulate_shortfall_cohort(
    rng: &mut DetRng,
    n: usize,
    cfg: &ValidationConfigSummary,
    anchors: &MortalityAnchors,
) -> Result<ShortfallCohort, EngineError> {
    let c_base =
        survival_curve_with_anchors(65, Sex::Unisex, MortalityBasis::GeneralPop, 1.0, anchors)?;
    let n_years = c_base.mid_year_survival.len();
    let exp_r = EQUITY_WEIGHT_60_40 * cfg.equity_real_mean + BOND_WEIGHT_60_40 * cfg.bond_real_mean;
    let corr_comp = (1.0 - cfg.equity_bond_corr * cfg.equity_bond_corr).sqrt();

    let mut features = Vec::with_capacity(n);
    let mut shortfall = Vec::with_capacity(n);
    let mut det_probs = Vec::with_capacity(n);

    for _ in 0..n {
        let w_rate = rng.uniform_range(0.030, 0.062);
        let h_mult = rng.uniform_range(0.65, 1.50);
        let u_death = rng.uniform();
        let mut death_off = 0usize;
        let mut le_sum = 0.0;
        for &s in &c_base.survival[1..] {
            let s_h = s.powf(h_mult);
            le_sum += s_h;
            if s_h > u_death {
                death_off += 1;
            }
        }
        let mut bal = 1.0;
        let mut sf = 0.0;
        for t in 0..n_years {
            let z1 = rng.normal();
            let z2 = rng.normal();
            let z_b = cfg.equity_bond_corr * z1 + corr_comp * z2;
            let eq = (cfg.equity_real_mean + cfg.equity_real_sd * z1).clamp(MIN_ANNUAL_RETURN, 2.0);
            let bd = (cfg.bond_real_mean + cfg.bond_real_sd * z_b).clamp(-0.50, 0.80);
            let port_r = EQUITY_WEIGHT_60_40 * eq + BOND_WEIGHT_60_40 * bd;
            let half_g = (1.0 + port_r).powf(HALF_YEAR);
            let max_draw = bal * half_g;
            if death_off >= t && max_draw < w_rate {
                sf = 1.0;
            }
            bal = ((max_draw - w_rate) * half_g).max(0.0);
        }
        features.push([1.0, (w_rate - 0.045) / 0.01, h_mult - 1.0]);
        shortfall.push(sf);
        let pv_factor = (1.0 - (1.0 + exp_r).powf(-(le_sum + HALF_YEAR))) / exp_r;
        det_probs.push(if w_rate * pv_factor > 1.0 {
            DET_HIGH_PROB
        } else {
            DET_LOW_PROB
        });
    }
    Ok((features, shortfall, det_probs))
}

fn score_shortfall_calibration(
    cfg: &ValidationConfigSummary,
    anchors: &MortalityAnchors,
) -> Result<Vec<CalibrationScoreRow>, EngineError> {
    let mut r_tr = DetRng::new(cfg.seed + 201);
    let mut r_te = DetRng::new(cfg.seed + 202);
    let (x_tr, y_tr, _) = simulate_shortfall_cohort(&mut r_tr, SHORTFALL_SPLIT_N, cfg, anchors)?;
    let (x_te, y_te, det_te) =
        simulate_shortfall_cohort(&mut r_te, SHORTFALL_SPLIT_N, cfg, anchors)?;
    let beta = fit_logistic_3(&x_tr, &y_tr);
    let p_cal: Vec<f64> = x_te
        .iter()
        .map(|xi| sigmoid(xi[0] * beta[0] + xi[1] * beta[1] + xi[2] * beta[2]))
        .collect();
    let base_rate = y_tr.iter().sum::<f64>() / y_tr.len() as f64;
    Ok(score_rows(
        &y_te,
        &[
            (
                "calibrated_joint_model",
                "Calibrated Joint Longevity + Return Model",
                p_cal,
            ),
            (
                "constant_base_rate",
                "Unconditional Cohort Base Rate",
                vec![base_rate; y_te.len()],
            ),
            (
                "deterministic_mean_return",
                "Deterministic Mean-Return Calculator",
                det_te,
            ),
        ],
    ))
}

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

fn run_mc_strategies(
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

/// Run deterministic Study 03 Monte Carlo uncertainty & proper-scoring calibration checks.
pub fn evaluate_spia_validation(
    baseline_params: &SpiaParams,
    config: Option<ValidationConfigSummary>,
    anchors: Option<&MortalityAnchors>,
) -> Result<SpiaValidationSection, EngineError> {
    let default_anc = default_mortality_anchors();
    let anc = anchors.unwrap_or(&default_anc);
    let cfg = config.unwrap_or_default();
    Ok(SpiaValidationSection {
        strategy_outcomes: run_mc_strategies(baseline_params, &cfg, anc)?,
        survival_calibration: score_survival_calibration(&cfg, anc)?,
        shortfall_calibration: score_shortfall_calibration(&cfg, anc)?,
        simulation_config: cfg,
    })
}
