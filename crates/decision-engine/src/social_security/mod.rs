//! Pure Social Security claiming & bridge engine:
//! - Statutory 1960+ cohort rules (FRA = 67, claiming ages 62–70, DRCs, spousal top-up, survivor step-up)
//! - Exact Python `spia_annuities/social_security.py` parity (`build_ss_claiming_table`, `compare_ss_delay_to_spia`)
//! - Full Single & Couples Social Security Claiming & Bridge Lab (`evaluate_social_security_lab`)

mod bridge;
mod lab;
mod lab_eval;
mod lab_types;

pub use bridge::{
    build_ss_claiming_table, compare_ss_delay_to_spia, evaluate_social_security_bridge,
    SocialSecurityBridgeResult, SocialSecurityClaimOptionResult,
};
pub use lab::evaluate_social_security_lab;
pub use lab_types::{
    BridgeFundingMode, CumulativeSsPoint, PartnerSsInput, SocialSecurityLabInput,
    SocialSecurityLabResult, SsAgeGridEntry,
};

use crate::error::EngineError;
use crate::mortality::default_mortality_anchors;
use crate::types::{FilingStatus, MortalityAnchors};

pub const SS_EARLY_AGE: u16 = 62;
pub const SS_FRA_AGE: u16 = 67;
pub const SS_MAX_DELAY_AGE: u16 = 70;
pub const SS_FACTOR_62: f64 = 0.70;
pub const SS_FACTOR_67: f64 = 1.00;
pub const SS_FACTOR_70: f64 = 1.24;
pub const SS_BRIDGE_YEARS: u16 = 3;
pub const HEALTHY_BRIDGE_MULT: f64 = 0.70;
pub const CUM_AGE_85: u16 = 85;
pub const CUM_AGE_90: u16 = 90;
pub const CUM_SERIES_END_AGE: u16 = 95;
pub(super) const HALF_YEAR: f64 = 0.5;
pub(super) const MONTHS_PER_YEAR: f64 = 12.0;

/// Exact statutory SSA worker retirement benefit factor for 1960+ birth cohorts (FRA = 67).
///
/// - `62..=64`: `-5/12%` per month beyond 36 months early (`0.70`, `0.75`, `0.80`)
/// - `65..=66`: `-5/9%` per month for first 36 months early (`13/15`, `14/15`)
/// - `67`: `1.00` (Full Retirement Age)
/// - `68..=70`: `+8%` per year Delayed Retirement Credits (`1.08`, `1.16`, `1.24`)
#[must_use]
pub const fn ss_benefit_factor(claim_age: u32) -> f64 {
    match claim_age {
        0..=62 => SS_FACTOR_62,
        63 => 0.75,
        64 => 0.80,
        65 => 13.0 / 15.0,
        66 => 14.0 / 15.0,
        67 => SS_FACTOR_67,
        68 => 1.08,
        69 => 1.16,
        _ => SS_FACTOR_70,
    }
}

/// Exact statutory SSA early-claim reduction factor on spousal benefits (FRA = 67).
///
/// First 36 months early reduce by `25/36%` per month (`1/12` per year); beyond 36 months
/// early reduce by `5/12%` per month (`5%` per year). Spousal benefits earn no DRCs past 67.
#[must_use]
pub const fn spousal_benefit_factor(claim_age: u32) -> f64 {
    match claim_age {
        0..=62 => 0.65,
        63 => 0.70,
        64 => 0.75,
        65 => 5.0 / 6.0,
        66 => 11.0 / 12.0,
        _ => 1.00,
    }
}

/// Infer a worker's Full Retirement Age (67) monthly PIA from an estimated monthly benefit at `claim_age`.
#[must_use]
pub fn infer_pia_from_benefit(monthly_est: f64, claim_age: u32) -> f64 {
    if !monthly_est.is_finite() || monthly_est <= 0.0 {
        return 0.0;
    }
    monthly_est / ss_benefit_factor(claim_age)
}

/// Exact mid-year present value factor of a constant `$1/yr` real TIPS ladder over `years`.
pub fn tips_ladder_pv_factor(years: u16, real_rate: f64) -> Result<f64, EngineError> {
    if years == 0 {
        return Err(EngineError::int_out_of_range("years", 0, 1, 100));
    }
    if !real_rate.is_finite() || real_rate <= -0.99 {
        return Err(EngineError::out_of_range(
            "real_rate",
            real_rate,
            -0.99,
            1.0,
        ));
    }
    let disc_base = 1.0 + real_rate;
    Ok((0..usize::from(years))
        .map(|t| disc_base.powf(-(t as f64 + HALF_YEAR)))
        .sum())
}

/// IRS Publication 915 / IRC § 86 federally taxable Social Security dollars (0% / 50% / 85% tiers).
#[must_use]
pub fn taxable_social_security_amount(
    ss_gross: f64,
    other_taxable_income: f64,
    filing_status: FilingStatus,
) -> f64 {
    if !ss_gross.is_finite() || ss_gross <= 0.0 {
        return 0.0;
    }
    let (t1, t2) = match filing_status {
        FilingStatus::Single => (25_000.0, 34_000.0),
        FilingStatus::Mfj => (32_000.0, 44_000.0),
    };
    let provisional = other_taxable_income.max(0.0) + HALF_YEAR * ss_gross;
    if provisional <= t1 {
        0.0
    } else if provisional <= t2 {
        (0.5 * (provisional - t1)).min(0.5 * ss_gross)
    } else {
        let tier1 = (0.5 * (t2 - t1)).min(0.5 * ss_gross);
        let tier2 = 0.85 * (provisional - t2);
        (tier1 + tier2).min(0.85 * ss_gross)
    }
}

pub(super) fn resolve_anchors(
    anchors: Option<&MortalityAnchors>,
) -> Result<MortalityAnchors, EngineError> {
    match anchors {
        Some(a) => {
            a.validate()?;
            Ok(a.clone())
        }
        None => Ok(default_mortality_anchors()),
    }
}

pub(super) fn check_claim_age(name: &'static str, age: u16) -> Result<(), EngineError> {
    if !(SS_EARLY_AGE..=SS_MAX_DELAY_AGE).contains(&age) {
        return Err(EngineError::int_out_of_range(
            name,
            i64::from(age),
            i64::from(SS_EARLY_AGE),
            i64::from(SS_MAX_DELAY_AGE),
        ));
    }
    Ok(())
}

pub(super) fn check_f64_bound(
    name: &'static str,
    val: f64,
    min: f64,
    max: f64,
) -> Result<(), EngineError> {
    if !val.is_finite() || !(min..=max).contains(&val) {
        return Err(EngineError::out_of_range(name, val, min, max));
    }
    Ok(())
}
