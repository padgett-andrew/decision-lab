//! Pure deterministic Monte Carlo & out-of-sample proper scoring validation for Study 03.
//! Zero external RNG or optimization crates — uses deterministic SplitMix64 + Box-Muller
//! and exact 3x3 damped Newton-Raphson logistic regression.

use serde::{Deserialize, Serialize};

use crate::error::EngineError;
use crate::mortality::{default_mortality_anchors, survival_curve_with_anchors};
use crate::spia::pricing::SpiaParams;
use crate::spia::tax_location::{HALF_YEAR, RISK_NEUTRAL_EPS};
use crate::spia::utility::{LOG_GAMMA_EPS, SHORTFALL_GAMMA_MULT, SURPLUS_GAMMA_MULT};
use crate::types::{MortalityAnchors, MortalityBasis, Sex, StrategyId};

pub(super) const EQUITY_WEIGHT_60_40: f64 = 0.60;
pub(super) const BOND_WEIGHT_60_40: f64 = 0.40;
pub(super) const SHORTFALL_INCOME_RATIO: f64 = 0.65;
pub(super) const AGE_90: u16 = 90;
pub(super) const MIN_ANNUAL_RETURN: f64 = -0.80;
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
pub(super) struct DetRng {
    state: u64,
    spare_normal: Option<f64>,
}

impl DetRng {
    pub(super) fn new(seed: u64) -> Self {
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

    pub(super) fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn uniform_range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }

    pub(super) fn normal(&mut self) -> f64 {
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
pub(super) fn round_dp(v: f64, decimals: u32) -> f64 {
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

pub(super) fn summarize_draws(values: &[f64], digits: u32) -> SpiaDecisionSummaryEntry {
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

pub(super) fn invert_spending_utility(avg_u: f64, target: f64, gamma: f64) -> f64 {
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

pub fn evaluate_spia_validation(
    baseline_params: &SpiaParams,
    config: Option<ValidationConfigSummary>,
    anchors: Option<&MortalityAnchors>,
) -> Result<SpiaValidationSection, EngineError> {
    let default_anc = default_mortality_anchors();
    let anc = anchors.unwrap_or(&default_anc);
    let cfg = config.unwrap_or_default();
    Ok(SpiaValidationSection {
        strategy_outcomes: crate::spia::validation_mc::run_mc_strategies(
            baseline_params,
            &cfg,
            anc,
        )?,
        survival_calibration: score_survival_calibration(&cfg, anc)?,
        shortfall_calibration: score_shortfall_calibration(&cfg, anc)?,
        simulation_config: cfg,
    })
}
