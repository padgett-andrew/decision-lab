//! SECURE 2.0 Required Minimum Distributions (IRS Uniform Lifetime Table, ages 72..=120)
//! and 2026 Medicare Part B & Part D IRMAA cliff tiers with 2-year lookback support.
//!
//! Sources:
//! - IRS Publication 590-B, Appendix B, Table III (Uniform Lifetime Table, 26 CFR §1.401(a)(9)-9)
//! - SECURE 2.0 Act of 2022 (birth year <= 1959 -> RMD age 73; birth year >= 1960 -> RMD age 75)
//! - CMS 2026 Medicare Parts A & B Premiums and Part D IRMAA Final Notice (Nov 14, 2025)

use serde::{Deserialize, Serialize};

use crate::types::FilingStatus;

/// First age present in the IRS Uniform Lifetime Table (Table III).
pub const UNIFORM_LIFETIME_MIN_AGE: u16 = 72;
/// Terminal age in the IRS Uniform Lifetime Table (ages 120+ use divisor 2.0).
pub const UNIFORM_LIFETIME_MAX_AGE: u16 = 120;

/// Medicare Part B & D standard eligibility age.
pub const MEDICARE_ELIGIBILITY_AGE: u16 = 65;
/// Statutory IRS MAGI lookback lag for Medicare IRMAA determinations (2 years).
pub const IRMAA_LOOKBACK_YEARS: u16 = 2;

/// IRS Uniform Lifetime Table (Table III, effective 2022–present) for ages `72..=120`.
#[rustfmt::skip]
pub const UNIFORM_LIFETIME_TABLE: [f64; 49] = [
    27.4, 26.5, 25.5, 24.6, 23.7, 22.9, 22.0, 21.1, 20.2, 19.4, // 72..=81
    18.5, 17.7, 16.8, 16.0, 15.2, 14.4, 13.7, 12.9, 12.2, 11.5, // 82..=91
    10.8, 10.1,  9.5,  8.9,  8.4,  7.8,  7.3,  6.8,  6.4,  6.0, // 92..=101
     5.6,  5.2,  4.9,  4.6,  4.3,  4.1,  3.9,  3.7,  3.5,  3.4, // 102..=111
     3.3,  3.1,  3.0,  2.9,  2.8,  2.7,  2.5,  2.3,  2.0,       // 112..=120
];

/// SECURE 2.0 RMD starting age (`73` for birth year `<= 1959`, `75` for birth year `>= 1960`).
#[must_use]
pub const fn rmd_start_age(birth_year: u16) -> u16 {
    if birth_year >= 1960 {
        75
    } else {
        73
    }
}

/// IRS Uniform Lifetime Table distribution period (divisor) for `age`.
///
/// Returns `None` below age 72, the exact Table III divisor for ages `72..=120`, and `Some(2.0)`
/// for ages above 120.
#[must_use]
pub const fn uniform_lifetime_divisor(age: u16) -> Option<f64> {
    if age < UNIFORM_LIFETIME_MIN_AGE {
        None
    } else if age >= UNIFORM_LIFETIME_MAX_AGE {
        Some(UNIFORM_LIFETIME_TABLE[48])
    } else {
        Some(UNIFORM_LIFETIME_TABLE[(age - UNIFORM_LIFETIME_MIN_AGE) as usize])
    }
}

/// Compute the Required Minimum Distribution for a Traditional IRA/401(k) balance.
///
/// Returns `0.0` before the owner's SECURE 2.0 RMD start age or for non-positive balances.
#[must_use]
pub fn compute_rmd(prior_year_end_traditional_balance: f64, age: u16, birth_year: u16) -> f64 {
    if !prior_year_end_traditional_balance.is_finite()
        || prior_year_end_traditional_balance <= 0.0
        || age < rmd_start_age(birth_year)
    {
        return 0.0;
    }
    match uniform_lifetime_divisor(age) {
        Some(divisor) if divisor > 0.0 => prior_year_end_traditional_balance / divisor,
        _ => 0.0,
    }
}

/// Compute combined household RMDs when primary and partner Traditional balances are tracked separately.
#[must_use]
pub fn compute_household_rmd(
    primary_traditional: f64,
    primary_age: u16,
    primary_birth_year: u16,
    partner_traditional: f64,
    partner_age: Option<u16>,
    partner_birth_year: Option<u16>,
) -> f64 {
    let primary_rmd = compute_rmd(primary_traditional, primary_age, primary_birth_year);
    let partner_rmd = match (partner_age, partner_birth_year) {
        (Some(age), Some(by)) => compute_rmd(partner_traditional, age, by),
        _ => 0.0,
    };
    primary_rmd + partner_rmd
}

/// One Medicare Part B + Part D IRMAA cliff tier (2026 CMS schedule, real-indexed USD).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct IrmaaTier {
    /// Zero-based tier index (`0` = no surcharge, `1..=5` = surcharge tiers).
    pub tier_index: u8,
    /// Upper MAGI bound (`None` for the top unbounded tier 5).
    pub upper_magi: Option<f64>,
    /// True when `magi <= upper_magi` stays in this tier; false for tier 4 (`magi < $500k / $750k`).
    pub upper_inclusive: bool,
    /// Monthly Part B IRMAA surcharge per covered Medicare beneficiary.
    pub monthly_part_b_surcharge: f64,
    /// Monthly Part D IRMAA surcharge per covered Medicare beneficiary.
    pub monthly_part_d_surcharge: f64,
    /// Combined annual Part B + Part D IRMAA surcharge per covered beneficiary.
    pub annual_surcharge_per_person: f64,
}

/// 2026 Medicare IRMAA tiers — Single (CMS Final Notice, Nov 14, 2025).
pub const IRMAA_TIERS_SINGLE: [IrmaaTier; 6] = [
    IrmaaTier {
        tier_index: 0,
        upper_magi: Some(109_000.0),
        upper_inclusive: true,
        monthly_part_b_surcharge: 0.0,
        monthly_part_d_surcharge: 0.0,
        annual_surcharge_per_person: 0.0,
    },
    IrmaaTier {
        tier_index: 1,
        upper_magi: Some(137_000.0),
        upper_inclusive: true,
        monthly_part_b_surcharge: 81.20,
        monthly_part_d_surcharge: 14.50,
        annual_surcharge_per_person: 1_148.40,
    },
    IrmaaTier {
        tier_index: 2,
        upper_magi: Some(171_000.0),
        upper_inclusive: true,
        monthly_part_b_surcharge: 202.90,
        monthly_part_d_surcharge: 37.50,
        annual_surcharge_per_person: 2_884.80,
    },
    IrmaaTier {
        tier_index: 3,
        upper_magi: Some(205_000.0),
        upper_inclusive: true,
        monthly_part_b_surcharge: 324.60,
        monthly_part_d_surcharge: 60.40,
        annual_surcharge_per_person: 4_620.00,
    },
    IrmaaTier {
        tier_index: 4,
        upper_magi: Some(500_000.0),
        upper_inclusive: false,
        monthly_part_b_surcharge: 446.30,
        monthly_part_d_surcharge: 83.30,
        annual_surcharge_per_person: 6_355.20,
    },
    IrmaaTier {
        tier_index: 5,
        upper_magi: None,
        upper_inclusive: false,
        monthly_part_b_surcharge: 487.00,
        monthly_part_d_surcharge: 91.00,
        annual_surcharge_per_person: 6_936.00,
    },
];

/// 2026 Medicare IRMAA tiers — Married Filing Jointly (CMS Final Notice, Nov 14, 2025).
pub const IRMAA_TIERS_MFJ: [IrmaaTier; 6] = [
    IrmaaTier {
        tier_index: 0,
        upper_magi: Some(218_000.0),
        upper_inclusive: true,
        monthly_part_b_surcharge: 0.0,
        monthly_part_d_surcharge: 0.0,
        annual_surcharge_per_person: 0.0,
    },
    IrmaaTier {
        tier_index: 1,
        upper_magi: Some(274_000.0),
        upper_inclusive: true,
        monthly_part_b_surcharge: 81.20,
        monthly_part_d_surcharge: 14.50,
        annual_surcharge_per_person: 1_148.40,
    },
    IrmaaTier {
        tier_index: 2,
        upper_magi: Some(342_000.0),
        upper_inclusive: true,
        monthly_part_b_surcharge: 202.90,
        monthly_part_d_surcharge: 37.50,
        annual_surcharge_per_person: 2_884.80,
    },
    IrmaaTier {
        tier_index: 3,
        upper_magi: Some(410_000.0),
        upper_inclusive: true,
        monthly_part_b_surcharge: 324.60,
        monthly_part_d_surcharge: 60.40,
        annual_surcharge_per_person: 4_620.00,
    },
    IrmaaTier {
        tier_index: 4,
        upper_magi: Some(750_000.0),
        upper_inclusive: false,
        monthly_part_b_surcharge: 446.30,
        monthly_part_d_surcharge: 83.30,
        annual_surcharge_per_person: 6_355.20,
    },
    IrmaaTier {
        tier_index: 5,
        upper_magi: None,
        upper_inclusive: false,
        monthly_part_b_surcharge: 487.00,
        monthly_part_d_surcharge: 91.00,
        annual_surcharge_per_person: 6_936.00,
    },
];

/// Return the 2026 IRMAA tier table for `filing_status`.
#[must_use]
pub const fn irmaa_tiers(filing_status: FilingStatus) -> &'static [IrmaaTier; 6] {
    match filing_status {
        FilingStatus::Single => &IRMAA_TIERS_SINGLE,
        FilingStatus::Mfj => &IRMAA_TIERS_MFJ,
    }
}

/// First IRMAA cliff MAGI threshold (`$109,000` Single / `$218,000` MFJ).
#[must_use]
pub const fn first_irmaa_cliff(filing_status: FilingStatus) -> f64 {
    match filing_status {
        FilingStatus::Single => 109_000.0,
        FilingStatus::Mfj => 218_000.0,
    }
}

/// Count household members eligible for Medicare Part B/D (`age >= 65`).
#[must_use]
pub const fn medicare_covered_persons(primary_age: u16, partner_age: Option<u16>) -> u8 {
    let p1 = if primary_age >= MEDICARE_ELIGIBILITY_AGE {
        1
    } else {
        0
    };
    let p2 = match partner_age {
        Some(age) if age >= MEDICARE_ELIGIBILITY_AGE => 1,
        _ => 0,
    };
    p1 + p2
}

/// Look up the exact 2026 IRMAA tier for `lookback_magi` and `filing_status`.
#[must_use]
pub fn irmaa_tier_for_magi(lookback_magi: f64, filing_status: FilingStatus) -> IrmaaTier {
    let magi = if lookback_magi.is_finite() {
        lookback_magi.max(0.0)
    } else {
        0.0
    };
    let tiers = irmaa_tiers(filing_status);
    for tier in tiers {
        match tier.upper_magi {
            Some(upper) if tier.upper_inclusive && magi <= upper => return *tier,
            Some(upper) if !tier.upper_inclusive && magi < upper => return *tier,
            None => return *tier,
            _ => {}
        }
    }
    tiers[tiers.len() - 1]
}

/// Combined annual Medicare Part B + Part D IRMAA surcharge across `covered_persons`.
#[must_use]
pub fn annual_irmaa_surcharge(
    lookback_magi: f64,
    filing_status: FilingStatus,
    covered_persons: u8,
) -> f64 {
    if covered_persons == 0 {
        return 0.0;
    }
    let tier = irmaa_tier_for_magi(lookback_magi, filing_status);
    tier.annual_surcharge_per_person * f64::from(covered_persons)
}

/// Remaining MAGI headroom before triggering the next IRMAA surcharge cliff.
///
/// Returns `None` if `magi` is already in the top IRMAA tier (tier 5).
/// Note that tiers `0..=3` allow `magi <= upper_magi` without triggering the next cliff,
/// while tier 4 requires strictly `magi < $500k` (Single) or `< $750k` (MFJ).
#[must_use]
pub fn headroom_before_next_irmaa_cliff(magi: f64, filing_status: FilingStatus) -> Option<f64> {
    let clean_magi = if magi.is_finite() { magi.max(0.0) } else { 0.0 };
    let tier = irmaa_tier_for_magi(clean_magi, filing_status);
    tier.upper_magi.map(|upper| (upper - clean_magi).max(0.0))
}

/// Next IRMAA cliff MAGI ceiling above `magi`, or `None` if already in tier 5.
#[must_use]
pub fn next_irmaa_cliff_threshold(magi: f64, filing_status: FilingStatus) -> Option<f64> {
    irmaa_tier_for_magi(magi, filing_status).upper_magi
}

/// Maximum safe MAGI that stays within the current IRMAA tier without crossing the next cliff.
///
/// Returns `None` if already in tier 5. Subtracts `$1.00` on tier 4's strict `<` boundary.
#[must_use]
pub fn safe_irmaa_magi_cap(magi: f64, filing_status: FilingStatus) -> Option<f64> {
    let tier = irmaa_tier_for_magi(magi, filing_status);
    tier.upper_magi.map(|upper| {
        if tier.upper_inclusive {
            upper
        } else {
            (upper - 1.0).max(0.0)
        }
    })
}

/// Zero-allocation 2-year MAGI shift register for multi-year IRMAA lookback simulations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IrmaaLookbackBuffer {
    magi_two_years_ago: f64,
    magi_one_year_ago: f64,
}

impl IrmaaLookbackBuffer {
    /// Initialize both prior-year slots with `initial_magi` (e.g. `0.0` or pre-retirement MAGI).
    #[must_use]
    pub fn new(initial_magi: f64) -> Self {
        let m = if initial_magi.is_finite() {
            initial_magi.max(0.0)
        } else {
            0.0
        };
        Self {
            magi_two_years_ago: m,
            magi_one_year_ago: m,
        }
    }

    /// MAGI from two years ago governing this year's IRMAA tier.
    #[must_use]
    pub const fn lookback_magi(&self) -> f64 {
        self.magi_two_years_ago
    }

    /// Advance the 2-year buffer by recording `current_year_magi`.
    pub fn record_year(&mut self, current_year_magi: f64) {
        self.magi_two_years_ago = self.magi_one_year_ago;
        self.magi_one_year_ago = if current_year_magi.is_finite() {
            current_year_magi.max(0.0)
        } else {
            0.0
        };
    }
}
