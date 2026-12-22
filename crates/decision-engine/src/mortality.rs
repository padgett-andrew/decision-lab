//! Pure actuarial mortality curves: SSA 2023 Period Life Table (2026 TR),
//! SOA 2012 IAM Basic (IDs 2581/2582), proportional-hazard health scaling,
//! single-life survival curves, and couples Joint-and-Survivor survival math.

use crate::error::EngineError;
use crate::types::{
    ColaMode, JointSurvivalCurve, MortalityAnchors, MortalityBasis, Sex, SurvivalCurve,
    SurvivorReductionRule,
};

pub const MIN_TABLE_AGE: u16 = 40;
pub const MAX_PURCHASE_AGE: u16 = 80;
pub const TERMINAL_AGE: u16 = 115;
pub const MIN_HEALTH_MULT: f64 = 0.25;
pub const MAX_HEALTH_MULT: f64 = 3.50;
pub const MAX_PERIOD_CERTAIN: u16 = 20;
const HALF: f64 = 0.5;

/// Verified primary source attribution matching Python `spia_annuities/mortality.py`.
pub const MORTALITY_SOURCE_LABEL: &str =
    "SSA 2023 Period Life Table (2026 TR) & SOA 2012 IAM Basic (IDs 2581/2582)";

/// 16 five-year anchor ages spanning `[40, 115]`.
#[rustfmt::skip]
pub const ANCHOR_AGES: [u16; 16] = [
    40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115,
];

/// Verified SSA 2023 Period Life Table (2026 Trustees Report) male single-year `q_x` anchors.
#[rustfmt::skip]
pub const SSA_MALE_QX_ANCHORS: [f64; 16] = [
    0.003115, 0.003931, 0.005126, 0.007491, 0.011337, 0.016455, 0.022903, 0.033802,
    0.055633, 0.092680, 0.159458, 0.262268, 0.366568, 0.467998, 0.597297, 0.762319,
];

/// Verified SSA 2023 Period Life Table (2026 Trustees Report) female single-year `q_x` anchors.
#[rustfmt::skip]
pub const SSA_FEMALE_QX_ANCHORS: [f64; 16] = [
    0.001643, 0.002187, 0.003030, 0.004532, 0.006923, 0.010188, 0.014769, 0.023846,
    0.041183, 0.071752, 0.129176, 0.216846, 0.329680, 0.451031, 0.597297, 0.762319,
];

/// Verified SOA 2012 IAM Basic (unloaded voluntary annuitant, Table ID 2581) male `q_x` anchors.
#[rustfmt::skip]
pub const IAM_2012_BASIC_MALE_QX_ANCHORS: [f64; 16] = [
    0.000955, 0.001355, 0.002285, 0.003616, 0.005662, 0.009007, 0.012619, 0.020905,
    0.036927, 0.066505, 0.122214, 0.205844, 0.298452, 0.400000, 0.400000, 0.400000,
];

/// Verified SOA 2012 IAM Basic (unloaded voluntary annuitant, Table ID 2582) female `q_x` anchors.
#[rustfmt::skip]
pub const IAM_2012_BASIC_FEMALE_QX_ANCHORS: [f64; 16] = [
    0.000613, 0.000866, 0.001290, 0.002166, 0.003844, 0.006829, 0.010083, 0.015869,
    0.027579, 0.054441, 0.098197, 0.162722, 0.256357, 0.367898, 0.400000, 0.400000,
];

/// Build the canonical default mortality anchor table matching `DEFAULT_MORTALITY_ANCHORS`.
#[must_use]
pub fn default_mortality_anchors() -> MortalityAnchors {
    MortalityAnchors {
        source_label: MORTALITY_SOURCE_LABEL.to_string(),
        terminal_age: TERMINAL_AGE,
        anchor_ages: ANCHOR_AGES.to_vec(),
        male_qx: SSA_MALE_QX_ANCHORS.to_vec(),
        female_qx: SSA_FEMALE_QX_ANCHORS.to_vec(),
        annuitant_male_qx: IAM_2012_BASIC_MALE_QX_ANCHORS.to_vec(),
        annuitant_female_qx: IAM_2012_BASIC_FEMALE_QX_ANCHORS.to_vec(),
    }
}

fn log_linear_interp(age: u16, xs: &[u16], ys: &[f64]) -> f64 {
    if age <= xs[0] {
        return ys[0];
    }
    let last = xs.len() - 1;
    if age >= xs[last] {
        return ys[last];
    }
    for idx in 0..last {
        let (x0, x1) = (xs[idx], xs[idx + 1]);
        if x0 <= age && age <= x1 {
            if age == x0 {
                return ys[idx];
            }
            if age == x1 {
                return ys[idx + 1];
            }
            let w = f64::from(age - x0) / f64::from(x1 - x0);
            return ((1.0 - w) * ys[idx].ln() + w * ys[idx + 1].ln()).exp();
        }
    }
    ys[last]
}

fn apply_hazard_multiplier(qx: f64, multiplier: f64) -> f64 {
    if qx >= 1.0 {
        1.0
    } else if qx <= 0.0 {
        0.0
    } else if (multiplier - 1.0).abs() == 0.0 {
        qx
    } else {
        1.0 - (1.0 - qx).powf(multiplier)
    }
}

fn validate_health_multiplier(m: f64) -> Result<(), EngineError> {
    if !m.is_finite() || !(MIN_HEALTH_MULT..=MAX_HEALTH_MULT).contains(&m) {
        return Err(EngineError::out_of_range(
            "health_multiplier",
            m,
            MIN_HEALTH_MULT,
            MAX_HEALTH_MULT,
        ));
    }
    Ok(())
}

fn mid_year_averages(values: &[f64]) -> Vec<f64> {
    values.windows(2).map(|w| HALF * (w[0] + w[1])).collect()
}

fn compute_median_remaining_years(survival: &[f64]) -> f64 {
    for (idx, pair) in survival.windows(2).enumerate() {
        let (s0, s1) = (pair[0], pair[1]);
        if s0 >= HALF && HALF >= s1 {
            let span = s0 - s1;
            return if span <= 0.0 {
                idx as f64
            } else {
                idx as f64 + (s0 - HALF) / span
            };
        }
    }
    survival.len().saturating_sub(1) as f64
}

fn prob_at_age(purchase_age: u16, survival: &[f64], target_age: u16) -> f64 {
    if target_age <= purchase_age {
        1.0
    } else {
        survival
            .get(usize::from(target_age - purchase_age))
            .copied()
            .unwrap_or(0.0)
    }
}

/// Return single-year mortality probability `q_x` at integer age using default anchors.
pub fn annual_qx_at_age(
    age: u16,
    sex: Sex,
    basis: MortalityBasis,
    health_multiplier: f64,
) -> Result<f64, EngineError> {
    let anchors = default_mortality_anchors();
    annual_qx_at_age_with_anchors(age, sex, basis, health_multiplier, &anchors)
}

/// Return single-year mortality probability `q_x` at integer age using explicit mortality anchors.
pub fn annual_qx_at_age_with_anchors(
    age: u16,
    sex: Sex,
    basis: MortalityBasis,
    health_multiplier: f64,
    anchors: &MortalityAnchors,
) -> Result<f64, EngineError> {
    anchors.validate()?;
    if age < MIN_TABLE_AGE || age > anchors.terminal_age {
        return Err(EngineError::int_out_of_range(
            "age",
            i64::from(age),
            i64::from(MIN_TABLE_AGE),
            i64::from(anchors.terminal_age),
        ));
    }
    validate_health_multiplier(health_multiplier)?;

    let (male, female) = match basis {
        MortalityBasis::Annuitant => (&anchors.annuitant_male_qx, &anchors.annuitant_female_qx),
        MortalityBasis::GeneralPop => (&anchors.male_qx, &anchors.female_qx),
    };
    let q_base = match sex {
        Sex::Male => log_linear_interp(age, &anchors.anchor_ages, male),
        Sex::Female => log_linear_interp(age, &anchors.anchor_ages, female),
        Sex::Unisex => {
            let q_m = log_linear_interp(age, &anchors.anchor_ages, male);
            let q_f = log_linear_interp(age, &anchors.anchor_ages, female);
            HALF * (q_m + q_f)
        }
    };
    Ok(apply_hazard_multiplier(q_base, health_multiplier))
}

/// Return survival probability `S(target_age - purchase_age)`, clamped to `[0, 1]`.
#[must_use]
pub fn survival_prob_at_age(curve: &SurvivalCurve, target_age: u16) -> f64 {
    prob_at_age(curve.purchase_age, &curve.survival, target_age)
}

/// Build the complete single-life discrete survival table using default mortality anchors.
pub fn survival_curve(
    purchase_age: u16,
    sex: Sex,
    basis: MortalityBasis,
    health_multiplier: f64,
) -> Result<SurvivalCurve, EngineError> {
    let anchors = default_mortality_anchors();
    survival_curve_with_anchors(purchase_age, sex, basis, health_multiplier, &anchors)
}

/// Build the complete single-life discrete survival table from `purchase_age` through `terminal_age`.
pub fn survival_curve_with_anchors(
    purchase_age: u16,
    sex: Sex,
    basis: MortalityBasis,
    health_multiplier: f64,
    anchors: &MortalityAnchors,
) -> Result<SurvivalCurve, EngineError> {
    anchors.validate()?;
    if !(MIN_TABLE_AGE..=MAX_PURCHASE_AGE).contains(&purchase_age) {
        return Err(EngineError::int_out_of_range(
            "purchase_age",
            i64::from(purchase_age),
            i64::from(MIN_TABLE_AGE),
            i64::from(MAX_PURCHASE_AGE),
        ));
    }
    validate_health_multiplier(health_multiplier)?;

    let n = usize::from(anchors.terminal_age - purchase_age) + 1;
    let mut qx = Vec::with_capacity(n);
    let mut survival = Vec::with_capacity(n + 1);
    let mut ages = Vec::with_capacity(n + 1);
    survival.push(1.0);
    ages.push(purchase_age);

    for age in purchase_age..=anchors.terminal_age {
        let q = annual_qx_at_age_with_anchors(age, sex, basis, health_multiplier, anchors)?;
        let prev = *survival.last().expect("survival initialized with 1.0");
        let next_s = if age == anchors.terminal_age {
            0.0
        } else {
            prev * (1.0 - q)
        };
        qx.push(q);
        survival.push(next_s);
        ages.push(age + 1);
    }

    let mid_year_survival = mid_year_averages(&survival);
    let death_probs = survival.windows(2).map(|w| w[0] - w[1]).collect();
    let life_expectancy = survival[1..].iter().sum::<f64>() + HALF;

    Ok(SurvivalCurve {
        purchase_age,
        sex,
        basis,
        health_multiplier,
        ages,
        qx,
        prob_survive_85: prob_at_age(purchase_age, &survival, 85),
        prob_survive_90: prob_at_age(purchase_age, &survival, 90),
        prob_survive_95: prob_at_age(purchase_age, &survival, 95),
        median_remaining_years: compute_median_remaining_years(&survival),
        survival,
        mid_year_survival,
        death_probs,
        life_expectancy,
    })
}

/// Build a couples Joint-and-Survivor survival distribution using default mortality anchors.
pub fn joint_survival_curve(
    primary_age: u16,
    primary_sex: Sex,
    primary_health_multiplier: f64,
    partner_age: u16,
    partner_sex: Sex,
    partner_health_multiplier: f64,
    basis: MortalityBasis,
) -> Result<JointSurvivalCurve, EngineError> {
    let anchors = default_mortality_anchors();
    joint_survival_curve_with_anchors(
        primary_age,
        primary_sex,
        primary_health_multiplier,
        partner_age,
        partner_sex,
        partner_health_multiplier,
        basis,
        &anchors,
    )
}

/// Build a couples Joint-and-Survivor survival distribution from explicit mortality anchors.
#[allow(clippy::too_many_arguments)]
pub fn joint_survival_curve_with_anchors(
    primary_age: u16,
    primary_sex: Sex,
    primary_health_multiplier: f64,
    partner_age: u16,
    partner_sex: Sex,
    partner_health_multiplier: f64,
    basis: MortalityBasis,
    anchors: &MortalityAnchors,
) -> Result<JointSurvivalCurve, EngineError> {
    let c1 = survival_curve_with_anchors(
        primary_age,
        primary_sex,
        basis,
        primary_health_multiplier,
        anchors,
    )?;
    let c2 = survival_curve_with_anchors(
        partner_age,
        partner_sex,
        basis,
        partner_health_multiplier,
        anchors,
    )?;
    Ok(joint_survival_from_curves(&c1, &c2))
}

/// Combine two independent single-life `SurvivalCurve`s into a `JointSurvivalCurve`.
#[must_use]
pub fn joint_survival_from_curves(
    primary: &SurvivalCurve,
    partner: &SurvivalCurve,
) -> JointSurvivalCurve {
    let len = primary.qx.len().max(partner.qx.len()) + 1;
    let year_offsets: Vec<u16> = (0..len).map(|t| t as u16).collect();
    let primary_ages = year_offsets
        .iter()
        .map(|&t| primary.purchase_age + t)
        .collect();
    let partner_ages = year_offsets
        .iter()
        .map(|&t| partner.purchase_age + t)
        .collect();
    let pad =
        |s: &[f64]| -> Vec<f64> { (0..len).map(|t| s.get(t).copied().unwrap_or(0.0)).collect() };
    let (survival_primary, survival_partner) = (pad(&primary.survival), pad(&partner.survival));
    let zip_map = |f: fn(f64, f64) -> f64| -> Vec<f64> {
        survival_primary
            .iter()
            .zip(&survival_partner)
            .map(|(&a, &b)| f(a, b))
            .collect()
    };
    let s_joint_first = zip_map(|s1, s2| s1 * s2);
    let s_joint_last = zip_map(|s1, s2| 1.0 - (1.0 - s1) * (1.0 - s2));
    let s_only_primary = zip_map(|s1, s2| s1 * (1.0 - s2));
    let s_only_partner = zip_map(|s1, s2| (1.0 - s1) * s2);

    let mid_year_joint_first = mid_year_averages(&s_joint_first);
    let mid_year_joint_last = mid_year_averages(&s_joint_last);
    let mid_year_only_primary = mid_year_averages(&s_only_primary);
    let mid_year_only_partner = mid_year_averages(&s_only_partner);
    let last_survivor_death_probs = s_joint_last.windows(2).map(|w| w[0] - w[1]).collect();

    JointSurvivalCurve {
        primary_age: primary.purchase_age,
        partner_age: partner.purchase_age,
        primary_sex: primary.sex,
        partner_sex: partner.sex,
        basis: primary.basis,
        primary_health_multiplier: primary.health_multiplier,
        partner_health_multiplier: partner.health_multiplier,
        year_offsets,
        primary_ages,
        partner_ages,
        survival_primary,
        survival_partner,
        first_to_die_life_expectancy: s_joint_first[1..].iter().sum::<f64>() + HALF,
        last_survivor_life_expectancy: s_joint_last[1..].iter().sum::<f64>() + HALF,
        median_last_survivor_years: compute_median_remaining_years(&s_joint_last),
        prob_last_survivor_primary_85: prob_at_age(primary.purchase_age, &s_joint_last, 85),
        prob_last_survivor_primary_90: prob_at_age(primary.purchase_age, &s_joint_last, 90),
        prob_last_survivor_primary_95: prob_at_age(primary.purchase_age, &s_joint_last, 95),
        s_joint_first,
        s_joint_last,
        s_only_primary,
        s_only_partner,
        mid_year_joint_first,
        mid_year_joint_last,
        mid_year_only_primary,
        mid_year_only_partner,
        last_survivor_death_probs,
    }
}

impl JointSurvivalCurve {
    /// Expected mid-year payment multiplier at offset `t` for a Joint-and-Survivor annuity.
    #[must_use]
    pub fn effective_mid_year_payout_weight(
        &self,
        t: usize,
        survivor_pct: f64,
        rule: SurvivorReductionRule,
    ) -> f64 {
        let both = self.mid_year_joint_first[t];
        let only_p = self.mid_year_only_primary[t];
        let only_s = self.mid_year_only_partner[t];
        match rule {
            SurvivorReductionRule::EitherDeath => both + survivor_pct * (only_p + only_s),
            SurvivorReductionRule::PrimaryDeathOnly => (both + only_p) + survivor_pct * only_s,
        }
    }
}

fn weighted_annuity_pv_factor(
    weights: impl Iterator<Item = f64>,
    real_rate: f64,
    inflation_rate: f64,
    cola_mode: ColaMode,
    period_certain_years: u16,
) -> Result<f64, EngineError> {
    if !real_rate.is_finite() || real_rate <= -0.99 {
        return Err(EngineError::out_of_range(
            "real_rate",
            real_rate,
            -0.99,
            1.0,
        ));
    }
    if !inflation_rate.is_finite() || inflation_rate < 0.0 {
        return Err(EngineError::out_of_range(
            "inflation_rate",
            inflation_rate,
            0.0,
            1.0,
        ));
    }
    if period_certain_years > MAX_PERIOD_CERTAIN {
        return Err(EngineError::int_out_of_range(
            "period_certain_years",
            i64::from(period_certain_years),
            0,
            i64::from(MAX_PERIOD_CERTAIN),
        ));
    }
    let real_growth =
        (1.0 + cola_mode.effective_cola_rate(inflation_rate)) / (1.0 + inflation_rate);
    let disc_base = 1.0 + real_rate;
    let pc = usize::from(period_certain_years);
    Ok(weights
        .enumerate()
        .map(|(t, w)| {
            let pay_prob = if t < pc { 1.0 } else { w };
            pay_prob * real_growth.powi(t as i32) * disc_base.powf(-(t as f64 + HALF))
        })
        .sum())
}

/// Exact mid-year actuarial PV factor per $1 of initial annual payout for a single-life SPIA.
pub fn single_annuity_pv_factor(
    curve: &SurvivalCurve,
    real_rate: f64,
    inflation_rate: f64,
    cola_mode: ColaMode,
    period_certain_years: u16,
) -> Result<f64, EngineError> {
    weighted_annuity_pv_factor(
        curve.mid_year_survival.iter().copied(),
        real_rate,
        inflation_rate,
        cola_mode,
        period_certain_years,
    )
}

/// Exact mid-year actuarial PV factor per $1 of initial annual payout for a Joint-and-Survivor SPIA.
pub fn joint_annuity_pv_factor(
    curve: &JointSurvivalCurve,
    survivor_pct: f64,
    rule: SurvivorReductionRule,
    real_rate: f64,
    inflation_rate: f64,
    cola_mode: ColaMode,
    period_certain_years: u16,
) -> Result<f64, EngineError> {
    if !survivor_pct.is_finite() || !(0.0..=1.0).contains(&survivor_pct) {
        return Err(EngineError::out_of_range(
            "survivor_pct",
            survivor_pct,
            0.0,
            1.0,
        ));
    }
    let weights = (0..curve.mid_year_joint_last.len())
        .map(|t| curve.effective_mid_year_payout_weight(t, survivor_pct, rule));
    weighted_annuity_pv_factor(
        weights,
        real_rate,
        inflation_rate,
        cola_mode,
        period_certain_years,
    )
}
