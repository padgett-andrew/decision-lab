//! Exact IRS Social Security provisional-income taxation (IRC §86, 0% / 50% / 85% tiers)
//! and optional state Social Security taxability toggle.

use serde::{Deserialize, Serialize};

use crate::types::FilingStatus;

/// Statutory unindexed provisional-income Tier 1 (50%) threshold — Single.
pub const SS_BASE1_SINGLE: f64 = 25_000.0;
/// Statutory unindexed provisional-income Tier 2 (85%) threshold — Single.
pub const SS_BASE2_SINGLE: f64 = 34_000.0;
/// Statutory unindexed provisional-income Tier 1 (50%) threshold — Married Filing Jointly.
pub const SS_BASE1_MFJ: f64 = 32_000.0;
/// Statutory unindexed provisional-income Tier 2 (85%) threshold — Married Filing Jointly.
pub const SS_BASE2_MFJ: f64 = 44_000.0;

/// Statutory Tier 1 inclusion factor (50%).
pub const SS_TIER1_RATE: f64 = 0.50;
/// Statutory Tier 2 inclusion factor (85%).
pub const SS_TIER2_RATE: f64 = 0.85;

/// Detailed result of the IRS Form 1040 Social Security Benefits Worksheet.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct SocialSecurityTaxResult {
    /// Gross annual Social Security benefits received.
    pub ss_gross: f64,
    /// Provisional (combined) income: `other_magi + 0.5 * ss_gross`.
    pub provisional_income: f64,
    /// Federally taxable Social Security dollars (`0.0 ..= 0.85 * ss_gross`).
    pub taxable_ss: f64,
    /// Share of gross Social Security subject to federal tax (`0.0 ..= 0.85`).
    pub taxable_fraction: f64,
    /// Social Security dollars included in state taxable income (`taxable_ss` if taxed, else `0.0`).
    pub state_taxable_ss: f64,
    /// Right-hand marginal derivative `d(taxable_ss) / d(other_magi)` (`0.0`, `0.50`, or `0.85`),
    /// capturing the Social Security "tax torpedo" amplification.
    pub torpedo_marginal_inclusion: f64,
}

/// Return statutory `(base1, base2)` provisional-income thresholds for `filing_status`.
#[must_use]
pub const fn ss_thresholds(filing_status: FilingStatus) -> (f64, f64) {
    match filing_status {
        FilingStatus::Single => (SS_BASE1_SINGLE, SS_BASE2_SINGLE),
        FilingStatus::Mfj => (SS_BASE1_MFJ, SS_BASE2_MFJ),
    }
}

/// Compute exact federally and state-taxable Social Security benefits per IRC §86.
///
/// Follows the IRS Form 1040 Social Security Benefits Worksheet line-for-line, including
/// the small-benefit cap `min(0.5 * ss_gross, 0.5 * (base2 - base1))` in Tier 1.
#[must_use]
pub fn compute_taxable_social_security(
    ss_gross: f64,
    other_magi: f64,
    filing_status: FilingStatus,
    state_taxes_social_security: bool,
) -> SocialSecurityTaxResult {
    let ss = if ss_gross.is_finite() {
        ss_gross.max(0.0)
    } else {
        0.0
    };
    let other = if other_magi.is_finite() {
        other_magi.max(0.0)
    } else {
        0.0
    };
    let provisional = other + 0.5 * ss;

    if ss <= 0.0 {
        return SocialSecurityTaxResult {
            ss_gross: 0.0,
            provisional_income: provisional,
            taxable_ss: 0.0,
            taxable_fraction: 0.0,
            state_taxable_ss: 0.0,
            torpedo_marginal_inclusion: 0.0,
        };
    }

    let (base1, base2) = ss_thresholds(filing_status);
    let half_ss = 0.5 * ss;
    let max_taxable = SS_TIER2_RATE * ss;

    let (taxable_ss, torpedo) = if provisional <= base1 {
        let marginal = if (provisional - base1).abs() < 1e-9 {
            SS_TIER1_RATE
        } else {
            0.0
        };
        (0.0, marginal)
    } else if provisional <= base2 {
        let raw_tier1 = SS_TIER1_RATE * (provisional - base1);
        let taxable = raw_tier1.min(half_ss);
        let marginal = if (provisional - base2).abs() < 1e-9 {
            if taxable < max_taxable - 1e-9 {
                SS_TIER2_RATE
            } else {
                0.0
            }
        } else if taxable < half_ss - 1e-9 {
            SS_TIER1_RATE
        } else {
            0.0
        };
        (taxable, marginal)
    } else {
        let tier1_cap = (SS_TIER1_RATE * (base2 - base1)).min(half_ss);
        let tier2 = SS_TIER2_RATE * (provisional - base2);
        let taxable = (tier1_cap + tier2).min(max_taxable);
        let marginal = if taxable < max_taxable - 1e-9 {
            SS_TIER2_RATE
        } else {
            0.0
        };
        (taxable, marginal)
    };

    let state_taxable_ss = if state_taxes_social_security {
        taxable_ss
    } else {
        0.0
    };

    SocialSecurityTaxResult {
        ss_gross: ss,
        provisional_income: provisional,
        taxable_ss,
        taxable_fraction: taxable_ss / ss,
        state_taxable_ss,
        torpedo_marginal_inclusion: torpedo,
    }
}

/// Maximum non-Social-Security MAGI allowed while keeping 0% of Social Security federally taxable.
#[must_use]
pub fn max_other_magi_for_zero_ss_tax(ss_gross: f64, filing_status: FilingStatus) -> f64 {
    let ss = if ss_gross.is_finite() {
        ss_gross.max(0.0)
    } else {
        0.0
    };
    let (base1, _) = ss_thresholds(filing_status);
    (base1 - 0.5 * ss).max(0.0)
}
