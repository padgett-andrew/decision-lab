//! Exact Bayesian diagnostic confusion matrices, asymmetric-cost Pauker-Kassirer
//! decision thresholds, piecewise-linear dominance regime maps, and prevalence sweeps.

use serde::{Deserialize, Serialize};

use crate::error::EngineError;
use crate::screening::copula::{bivariate_normal_joint_prob, MAX_ABS_RHO};

/// Default lower prevalence bound for log-spaced interactive curves (`0.05%`).
pub const MIN_SCREENING_PREVALENCE: f64 = 0.0005;
/// Default upper prevalence bound for log-spaced interactive curves (`50%`).
pub const MAX_SCREENING_PREVALENCE: f64 = 0.5;
const NUMERICAL_EPS: f64 = 1e-12;
const DEFAULT_COHORT_SIZE: f64 = 1_000.0;

/// Four mutually exclusive screening decision regimes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ScreeningRegime {
    NeverTest,
    SingleTest,
    TwoStageConfirm,
    AlwaysIntervene,
}

/// Interactive parameter payload for Study 02 (`evaluateScreening` / `buildScreeningPrevalenceCurve`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct ScreeningParams {
    pub prevalence: f64,
    pub sensitivity: f64,
    pub specificity: f64,
    pub fp_cost: f64,
    pub harm_ratio: f64,
    pub test_cost: f64,
    pub confirm_sensitivity: f64,
    pub confirm_specificity: f64,
    pub confirm_test_cost: f64,
    pub correlation: f64,
    #[serde(default)]
    pub two_stage_enabled: bool,
}

/// Exact Bayesian posterior metrics and per-1,000 cohort counts.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct ConfusionMetrics {
    pub tp_per_1000: f64,
    pub fp_per_1000: f64,
    pub fn_per_1000: f64,
    pub tn_per_1000: f64,
    pub positive_rate: f64,
    pub ppv: f64,
    pub npv: f64,
    pub fdr: f64,
    pub for_rate: f64,
    pub fp_per_tp: Option<f64>,
}

/// Effective operating characteristics of serial confirmatory testing (T1+ AND T2+) under correlation `rho`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct TwoStageOperatingChars {
    pub rho: f64,
    pub effective_sensitivity: f64,
    pub effective_specificity: f64,
    pub joint_fpr: f64,
    pub stage2_cond_se: f64,
    pub stage2_cond_fpr: f64,
}

/// Two-stage confirmatory screening metrics combining confusion counts and effective Se/Sp.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct TwoStageMetrics {
    pub tp_per_1000: f64,
    pub fp_per_1000: f64,
    pub fn_per_1000: f64,
    pub tn_per_1000: f64,
    pub positive_rate: f64,
    pub ppv: f64,
    pub npv: f64,
    pub fdr: f64,
    pub for_rate: f64,
    pub fp_per_tp: Option<f64>,
    pub stage1_positives_per_1000: f64,
    pub effective_se: f64,
    pub effective_sp: f64,
    pub joint_fpr: f64,
}

/// Expected misclassification + testing losses across all 4 regimes (`camelCase` wire fields).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct RegimeLosses {
    pub never_test: f64,
    pub single_test: f64,
    pub two_stage_confirm: f64,
    pub always_intervene: f64,
}

/// Pauker-Kassirer (1980) single-test boundaries `(pTest, pStar, pTreat)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct SingleTestThresholds {
    pub p_test: f64,
    pub p_star: f64,
    pub p_treat: f64,
}

/// Contiguous piecewise-linear prevalence interval `[pMin, pMax]` where `regime` minimizes expected loss.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct RegimeInterval {
    pub regime: ScreeningRegime,
    pub p_min: f64,
    pub p_max: f64,
}

/// Complete Study 02 interactive evaluation output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct ScreeningEvaluation {
    pub single: ConfusionMetrics,
    pub two_stage: TwoStageMetrics,
    pub active: ConfusionMetrics,
    pub losses_per_case: RegimeLosses,
    pub losses_per_1000: RegimeLosses,
    pub optimal_regime: ScreeningRegime,
    pub threshold_p_star: f64,
    pub single_test_thresholds: SingleTestThresholds,
    pub regime_intervals: Vec<RegimeInterval>,
    pub single_test_net_benefit_per_1000: f64,
    pub two_stage_net_benefit_per_1000: f64,
    pub optimal_savings_vs_never_per_1000: f64,
}

/// Request payload for `build_prevalence_curve`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct PrevalenceCurveRequest {
    pub params: ScreeningParams,
    #[serde(default = "default_curve_points")]
    pub n_points: usize,
    #[serde(default = "default_min_prevalence")]
    pub min_prevalence: f64,
    #[serde(default = "default_max_prevalence")]
    pub max_prevalence: f64,
}

const fn default_curve_points() -> usize {
    85
}
const fn default_min_prevalence() -> f64 {
    MIN_SCREENING_PREVALENCE
}
const fn default_max_prevalence() -> f64 {
    MAX_SCREENING_PREVALENCE
}

/// One log-spaced prevalence point for the interactive Study 02 PPV & regime curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct PrevalenceCurvePoint {
    pub prevalence: f64,
    pub ppv_single: f64,
    pub ppv_two_stage: f64,
    pub optimal_regime: ScreeningRegime,
    pub single_net_benefit_per_1000: f64,
}

fn clamp_prob(p: f64, eps: f64) -> f64 {
    p.clamp(eps, 1.0 - eps)
}

fn ensure_finite(name: &'static str, val: f64) -> Result<(), EngineError> {
    if !val.is_finite() {
        return Err(EngineError::InvalidInput(format!("{name} must be finite")));
    }
    Ok(())
}

/// Compute exact Bayes PPV, NPV, FDR, FOR, and per-1,000 cohort counts.
///
/// Passing explicit `fpr` prevents float64 catastrophic cancellation when `1.0 - effective_specificity`
/// underflows for ultra-specific two-stage cascades.
pub fn compute_diagnostic_metrics(
    prevalence: f64,
    sensitivity: f64,
    specificity: f64,
    fpr: Option<f64>,
) -> Result<ConfusionMetrics, EngineError> {
    ensure_finite("prevalence", prevalence)?;
    ensure_finite("sensitivity", sensitivity)?;
    ensure_finite("specificity", specificity)?;
    let p = prevalence.clamp(0.0, 1.0);
    let se = sensitivity.clamp(0.0, 1.0);
    let sp = specificity.clamp(0.0, 1.0);
    let eff_fpr = match fpr {
        Some(f) => {
            ensure_finite("fpr", f)?;
            f.clamp(0.0, 1.0)
        }
        None => (1.0 - sp).max(0.0),
    };

    let p_tp = p * se;
    let p_fn = p * (1.0 - se);
    let p_fp = (1.0 - p) * eff_fpr;
    let p_tn = (1.0 - p) * sp;
    let p_pos = p_tp + p_fp;
    let p_neg = p_tn + p_fn;

    let ppv = if p_pos > 0.0 { p_tp / p_pos } else { 0.0 };
    let npv = if p_neg > 0.0 { p_tn / p_neg } else { 1.0 };
    let fp_per_tp = if p_tp > NUMERICAL_EPS {
        Some(p_fp / p_tp)
    } else {
        None
    };

    Ok(ConfusionMetrics {
        tp_per_1000: p_tp * DEFAULT_COHORT_SIZE,
        fp_per_1000: p_fp * DEFAULT_COHORT_SIZE,
        fn_per_1000: p_fn * DEFAULT_COHORT_SIZE,
        tn_per_1000: p_tn * DEFAULT_COHORT_SIZE,
        positive_rate: p_pos,
        ppv,
        npv,
        fdr: 1.0 - ppv,
        for_rate: 1.0 - npv,
        fp_per_tp,
    })
}

/// Compute effective Se, Sp, and joint FPR of serial confirmatory testing under Gaussian copula `rho`.
pub fn two_stage_effective_chars(
    se1: f64,
    sp1: f64,
    se2: f64,
    sp2: f64,
    rho: f64,
) -> Result<TwoStageOperatingChars, EngineError> {
    if !rho.is_finite() || !(0.0..=MAX_ABS_RHO).contains(&rho) {
        return Err(EngineError::out_of_range("rho", rho, 0.0, MAX_ABS_RHO));
    }
    let se1_c = clamp_prob(se1, 1e-7);
    let sp1_c = clamp_prob(sp1, 1e-7);
    let se2_c = clamp_prob(se2, 1e-7);
    let sp2_c = clamp_prob(sp2, 1e-7);

    let se_joint = bivariate_normal_joint_prob(se1_c, se2_c, rho)?;
    let fpr1 = 1.0 - sp1_c;
    let fpr2 = 1.0 - sp2_c;
    let fpr_joint = bivariate_normal_joint_prob(fpr1, fpr2, rho)?;

    Ok(TwoStageOperatingChars {
        rho,
        effective_sensitivity: se_joint,
        effective_specificity: 1.0 - fpr_joint,
        joint_fpr: fpr_joint,
        stage2_cond_se: se_joint / se1_c,
        stage2_cond_fpr: fpr_joint / fpr1,
    })
}

/// Compute Pauker-Kassirer (1980) single-test prevalence boundaries `(pTest, pStar, pTreat)`.
#[must_use]
pub fn single_test_thresholds(
    sensitivity: f64,
    specificity: f64,
    test_cost: f64,
    fp_cost: f64,
    fn_cost: f64,
) -> SingleTestThresholds {
    let fpr1 = 1.0 - specificity;
    let p_star = fp_cost / (fp_cost + fn_cost);
    let denom_test = sensitivity * fn_cost + fpr1 * fp_cost;
    let p_test = if denom_test > NUMERICAL_EPS {
        ((test_cost + fpr1 * fp_cost) / denom_test).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let denom_treat = (1.0 - sensitivity) * fn_cost + specificity * fp_cost;
    let p_treat = if denom_treat > NUMERICAL_EPS {
        ((specificity * fp_cost - test_cost) / denom_treat).clamp(0.0, 1.0)
    } else {
        0.0
    };
    SingleTestThresholds {
        p_test,
        p_star,
        p_treat,
    }
}

fn select_optimal_regime(losses: RegimeLosses) -> ScreeningRegime {
    let candidates = [
        (ScreeningRegime::NeverTest, losses.never_test),
        (ScreeningRegime::TwoStageConfirm, losses.two_stage_confirm),
        (ScreeningRegime::SingleTest, losses.single_test),
        (ScreeningRegime::AlwaysIntervene, losses.always_intervene),
    ];
    let mut best = candidates[0];
    for candidate in &candidates[1..] {
        if candidate.1 < best.1 {
            best = *candidate;
        }
    }
    best.0
}

fn deduplicate_cutpoints(raw_cuts: &mut [f64]) -> Vec<f64> {
    raw_cuts.sort_by(f64::total_cmp);
    let mut merged = Vec::with_capacity(raw_cuts.len());
    merged.push(0.0);
    for &pt in raw_cuts.iter() {
        if pt <= NUMERICAL_EPS || pt >= 1.0 - NUMERICAL_EPS {
            continue;
        }
        if let Some(&last) = merged.last() {
            if pt - last > NUMERICAL_EPS {
                merged.push(pt);
            }
        }
    }
    merged.push(1.0);
    merged
}

/// Compute exact contiguous piecewise-linear dominance intervals over prevalence `p in [0, 1]`.
pub fn regime_map_intervals(
    params: &ScreeningParams,
    two: &TwoStageOperatingChars,
) -> Result<Vec<RegimeInterval>, EngineError> {
    let se1 = clamp_prob(params.sensitivity, 1e-7);
    let sp1 = clamp_prob(params.specificity, 1e-7);
    let fpr1 = 1.0 - sp1;
    let fp_cost = params.fp_cost.max(1e-6);
    let fn_cost = fp_cost * params.harm_ratio.max(0.05);
    let c1 = params.test_cost.max(0.0);
    let c2 = params.confirm_test_cost.max(0.0);

    let lines = [
        (ScreeningRegime::NeverTest, 0.0, fn_cost),
        (ScreeningRegime::AlwaysIntervene, fp_cost, -fp_cost),
        (
            ScreeningRegime::SingleTest,
            c1 + fpr1 * fp_cost,
            (1.0 - se1) * fn_cost - fpr1 * fp_cost,
        ),
        (
            ScreeningRegime::TwoStageConfirm,
            c1 + fpr1 * c2 + two.joint_fpr * fp_cost,
            (se1 + sp1 - 1.0) * c2 + (1.0 - two.effective_sensitivity) * fn_cost
                - two.joint_fpr * fp_cost,
        ),
    ];

    let mut raw_cuts = vec![0.0, 1.0];
    for i in 0..lines.len() {
        let (_, a_i, b_i) = lines[i];
        for &(_, a_j, b_j) in &lines[(i + 1)..] {
            let denom = b_i - b_j;
            if denom.abs() > NUMERICAL_EPS {
                let p_cross = (a_j - a_i) / denom;
                if p_cross > 0.0 && p_cross < 1.0 {
                    raw_cuts.push(p_cross);
                }
            }
        }
    }

    let cuts = deduplicate_cutpoints(&mut raw_cuts);
    let mut intervals: Vec<RegimeInterval> = Vec::with_capacity(cuts.len());
    for win in cuts.windows(2) {
        let lo = win[0];
        let hi = win[1];
        let mid = 0.5 * (lo + hi);
        let mid_losses = RegimeLosses {
            never_test: lines[0].1 + lines[0].2 * mid,
            always_intervene: lines[1].1 + lines[1].2 * mid,
            single_test: lines[2].1 + lines[2].2 * mid,
            two_stage_confirm: lines[3].1 + lines[3].2 * mid,
        };
        let winner = select_optimal_regime(mid_losses);
        if let Some(last) = intervals.last_mut() {
            if last.regime == winner {
                last.p_max = hi;
                continue;
            }
        }
        intervals.push(RegimeInterval {
            regime: winner,
            p_min: lo,
            p_max: hi,
        });
    }
    Ok(intervals)
}

/// Evaluate single-stage & Plackett-correlated two-stage screening metrics, losses, and thresholds.
pub fn evaluate_screening(params: &ScreeningParams) -> Result<ScreeningEvaluation, EngineError> {
    ensure_finite("prevalence", params.prevalence)?;
    ensure_finite("sensitivity", params.sensitivity)?;
    ensure_finite("specificity", params.specificity)?;
    ensure_finite("fpCost", params.fp_cost)?;
    ensure_finite("harmRatio", params.harm_ratio)?;
    ensure_finite("testCost", params.test_cost)?;
    ensure_finite("confirmSensitivity", params.confirm_sensitivity)?;
    ensure_finite("confirmSpecificity", params.confirm_specificity)?;
    ensure_finite("confirmTestCost", params.confirm_test_cost)?;
    ensure_finite("correlation", params.correlation)?;

    let p = clamp_prob(params.prevalence, 1e-7);
    let se1 = clamp_prob(params.sensitivity, 1e-7);
    let sp1 = clamp_prob(params.specificity, 1e-7);
    let se2 = clamp_prob(params.confirm_sensitivity, 1e-7);
    let sp2 = clamp_prob(params.confirm_specificity, 1e-7);
    let rho = params.correlation.clamp(0.0, MAX_ABS_RHO);

    let fp_cost = params.fp_cost.max(1e-6);
    let harm_ratio = params.harm_ratio.max(0.05);
    let fn_cost = fp_cost * harm_ratio;
    let c1 = params.test_cost.max(0.0);
    let c2 = params.confirm_test_cost.max(0.0);

    let single = compute_diagnostic_metrics(p, se1, sp1, None)?;
    let two_chars = two_stage_effective_chars(se1, sp1, se2, sp2, rho)?;
    let two_conf = compute_diagnostic_metrics(
        p,
        two_chars.effective_sensitivity,
        two_chars.effective_specificity,
        Some(two_chars.joint_fpr),
    )?;
    let stage1_pos = p * se1 + (1.0 - p) * (1.0 - sp1);

    let two_stage = TwoStageMetrics {
        tp_per_1000: two_conf.tp_per_1000,
        fp_per_1000: two_conf.fp_per_1000,
        fn_per_1000: two_conf.fn_per_1000,
        tn_per_1000: two_conf.tn_per_1000,
        positive_rate: two_conf.positive_rate,
        ppv: two_conf.ppv,
        npv: two_conf.npv,
        fdr: two_conf.fdr,
        for_rate: two_conf.for_rate,
        fp_per_tp: two_conf.fp_per_tp,
        stage1_positives_per_1000: stage1_pos * DEFAULT_COHORT_SIZE,
        effective_se: two_chars.effective_sensitivity,
        effective_sp: two_chars.effective_specificity,
        joint_fpr: two_chars.joint_fpr,
    };

    let never_loss = p * fn_cost * DEFAULT_COHORT_SIZE;
    let always_loss = (1.0 - p) * fp_cost * DEFAULT_COHORT_SIZE;
    let single_loss =
        c1 * DEFAULT_COHORT_SIZE + single.fn_per_1000 * fn_cost + single.fp_per_1000 * fp_cost;
    let two_stage_loss = c1 * DEFAULT_COHORT_SIZE
        + two_stage.stage1_positives_per_1000 * c2
        + two_stage.fn_per_1000 * fn_cost
        + two_stage.fp_per_1000 * fp_cost;

    let losses_per_1000 = RegimeLosses {
        never_test: never_loss,
        single_test: single_loss,
        two_stage_confirm: two_stage_loss,
        always_intervene: always_loss,
    };
    let losses_per_case = RegimeLosses {
        never_test: never_loss / DEFAULT_COHORT_SIZE,
        single_test: single_loss / DEFAULT_COHORT_SIZE,
        two_stage_confirm: two_stage_loss / DEFAULT_COHORT_SIZE,
        always_intervene: always_loss / DEFAULT_COHORT_SIZE,
    };

    let optimal_regime = select_optimal_regime(losses_per_1000);
    let min_loss = match optimal_regime {
        ScreeningRegime::NeverTest => never_loss,
        ScreeningRegime::SingleTest => single_loss,
        ScreeningRegime::TwoStageConfirm => two_stage_loss,
        ScreeningRegime::AlwaysIntervene => always_loss,
    };
    let thresholds = single_test_thresholds(se1, sp1, c1, fp_cost, fn_cost);
    let intervals = regime_map_intervals(params, &two_chars)?;

    Ok(ScreeningEvaluation {
        single,
        two_stage,
        active: if params.two_stage_enabled {
            two_conf
        } else {
            single
        },
        losses_per_case,
        losses_per_1000,
        optimal_regime,
        threshold_p_star: thresholds.p_star,
        single_test_thresholds: thresholds,
        regime_intervals: intervals,
        single_test_net_benefit_per_1000: never_loss - single_loss,
        two_stage_net_benefit_per_1000: never_loss - two_stage_loss,
        optimal_savings_vs_never_per_1000: never_loss - min_loss,
    })
}

/// Evaluate a log-spaced prevalence curve across `[minPrevalence, maxPrevalence]` in one call.
pub fn build_prevalence_curve(
    req: &PrevalenceCurveRequest,
) -> Result<Vec<PrevalenceCurvePoint>, EngineError> {
    if req.n_points == 0 || req.n_points > 1_000 {
        return Err(EngineError::int_out_of_range(
            "nPoints",
            req.n_points as i64,
            1,
            1_000,
        ));
    }
    ensure_finite("minPrevalence", req.min_prevalence)?;
    ensure_finite("maxPrevalence", req.max_prevalence)?;
    if req.min_prevalence <= 0.0
        || req.max_prevalence >= 1.0
        || req.min_prevalence > req.max_prevalence
    {
        return Err(EngineError::InvalidInput(
            "prevalence bounds must satisfy 0 < minPrevalence <= maxPrevalence < 1".into(),
        ));
    }

    let log_min = req.min_prevalence.log10();
    let log_max = req.max_prevalence.log10();
    let mut out = Vec::with_capacity(req.n_points);

    for i in 0..req.n_points {
        let t = if req.n_points == 1 {
            0.0
        } else {
            i as f64 / (req.n_points - 1) as f64
        };
        let prevalence = 10_f64.powf(log_min + t * (log_max - log_min));
        let mut p = req.params;
        p.prevalence = prevalence;
        let ev = evaluate_screening(&p)?;
        out.push(PrevalenceCurvePoint {
            prevalence,
            ppv_single: ev.single.ppv,
            ppv_two_stage: ev.two_stage.ppv,
            optimal_regime: ev.optimal_regime,
            single_net_benefit_per_1000: ev.single_test_net_benefit_per_1000,
        });
    }
    Ok(out)
}
