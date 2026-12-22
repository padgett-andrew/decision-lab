//! 2026 U.S. federal ordinary brackets, standard deduction (+65+ additional),
//! LTCG stacking (0%/15%/20%), 3.8% NIIT, tax-hike stress scaling, and flat state tax.
//!
//! Statutory figures are real-indexed 2026 USD from IRS Rev. Proc. 2025-32 (incorporating
//! permanent bracket and standard-deduction rules enacted by P.L. 119-21 / OBBBA) and
//! IRC §§1(h), 63, 1411.

use serde::{Deserialize, Serialize};

use crate::types::{FilingStatus, TaxConfig};

/// Reference tax year for real-indexed statutory thresholds.
pub const TAX_YEAR_ANCHOR: u16 = 2026;

/// 2026 base federal standard deduction — Single (IRS Rev. Proc. 2025-32).
pub const STD_DEDUCTION_SINGLE: f64 = 16_100.0;
/// 2026 base federal standard deduction — Married Filing Jointly (IRS Rev. Proc. 2025-32).
pub const STD_DEDUCTION_MFJ: f64 = 32_200.0;
/// 2026 additional standard deduction for age 65+ — Single (IRC §63(f)).
pub const SENIOR_EXTRA_DEDUCTION_SINGLE: f64 = 2_050.0;
/// 2026 additional standard deduction per spouse age 65+ — MFJ (IRC §63(f)).
pub const SENIOR_EXTRA_DEDUCTION_MFJ_PER_SPOUSE: f64 = 1_650.0;

/// Statutory Net Investment Income Tax rate (IRC §1411).
pub const NIIT_RATE: f64 = 0.038;
/// Statutory unindexed NIIT MAGI threshold — Single.
pub const NIIT_THRESHOLD_SINGLE: f64 = 200_000.0;
/// Statutory unindexed NIIT MAGI threshold — Married Filing Jointly.
pub const NIIT_THRESHOLD_MFJ: f64 = 250_000.0;

/// Single progressive bracket slice `(prev_upper, upper]` taxed at `rate`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TaxBracket {
    /// Upper taxable-income threshold (`f64::INFINITY` for the top bracket).
    pub upper: f64,
    /// Statutory marginal tax rate (decimal, e.g. `0.22`).
    pub rate: f64,
}

/// Remaining taxable ordinary income headroom in one finite federal bracket.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct BracketHeadroom {
    /// Effective bracket rate after any stress shift/multiplier (decimal).
    pub rate: f64,
    /// Statutory 2026 base rate (decimal, e.g. `0.12`, `0.22`, `0.24`).
    pub statutory_rate: f64,
    /// Upper taxable ordinary income ceiling of this bracket.
    pub upper_taxable_income: f64,
    /// Remaining ordinary taxable income room before exceeding this bracket.
    pub remaining_room: f64,
}

/// 2026 federal ordinary income brackets — Single (IRS Rev. Proc. 2025-32).
pub const FEDERAL_ORDINARY_BRACKETS_SINGLE: [TaxBracket; 7] = [
    TaxBracket {
        upper: 12_400.0,
        rate: 0.10,
    },
    TaxBracket {
        upper: 50_400.0,
        rate: 0.12,
    },
    TaxBracket {
        upper: 105_700.0,
        rate: 0.22,
    },
    TaxBracket {
        upper: 201_775.0,
        rate: 0.24,
    },
    TaxBracket {
        upper: 256_225.0,
        rate: 0.32,
    },
    TaxBracket {
        upper: 640_600.0,
        rate: 0.35,
    },
    TaxBracket {
        upper: f64::INFINITY,
        rate: 0.37,
    },
];

/// 2026 federal ordinary income brackets — Married Filing Jointly (IRS Rev. Proc. 2025-32).
pub const FEDERAL_ORDINARY_BRACKETS_MFJ: [TaxBracket; 7] = [
    TaxBracket {
        upper: 24_800.0,
        rate: 0.10,
    },
    TaxBracket {
        upper: 100_800.0,
        rate: 0.12,
    },
    TaxBracket {
        upper: 211_400.0,
        rate: 0.22,
    },
    TaxBracket {
        upper: 403_550.0,
        rate: 0.24,
    },
    TaxBracket {
        upper: 512_450.0,
        rate: 0.32,
    },
    TaxBracket {
        upper: 768_700.0,
        rate: 0.35,
    },
    TaxBracket {
        upper: f64::INFINITY,
        rate: 0.37,
    },
];

/// 2026 long-term capital gains & qualified dividend brackets — Single (IRS Rev. Proc. 2025-32).
pub const LTCG_BRACKETS_SINGLE: [TaxBracket; 3] = [
    TaxBracket {
        upper: 49_450.0,
        rate: 0.00,
    },
    TaxBracket {
        upper: 545_500.0,
        rate: 0.15,
    },
    TaxBracket {
        upper: f64::INFINITY,
        rate: 0.20,
    },
];

/// 2026 long-term capital gains & qualified dividend brackets — MFJ (IRS Rev. Proc. 2025-32).
pub const LTCG_BRACKETS_MFJ: [TaxBracket; 3] = [
    TaxBracket {
        upper: 98_900.0,
        rate: 0.00,
    },
    TaxBracket {
        upper: 613_700.0,
        rate: 0.15,
    },
    TaxBracket {
        upper: f64::INFINITY,
        rate: 0.20,
    },
];

/// Return the 2026 federal ordinary bracket schedule for `filing_status`.
#[must_use]
pub const fn ordinary_brackets(filing_status: FilingStatus) -> &'static [TaxBracket; 7] {
    match filing_status {
        FilingStatus::Single => &FEDERAL_ORDINARY_BRACKETS_SINGLE,
        FilingStatus::Mfj => &FEDERAL_ORDINARY_BRACKETS_MFJ,
    }
}

/// Return the 2026 LTCG & qualified dividend bracket schedule for `filing_status`.
#[must_use]
pub const fn ltcg_brackets(filing_status: FilingStatus) -> &'static [TaxBracket; 3] {
    match filing_status {
        FilingStatus::Single => &LTCG_BRACKETS_SINGLE,
        FilingStatus::Mfj => &LTCG_BRACKETS_MFJ,
    }
}

/// Return the statutory NIIT MAGI threshold (`$200k` Single, `$250k` MFJ).
#[must_use]
pub const fn niit_threshold(filing_status: FilingStatus) -> f64 {
    match filing_status {
        FilingStatus::Single => NIIT_THRESHOLD_SINGLE,
        FilingStatus::Mfj => NIIT_THRESHOLD_MFJ,
    }
}

/// Compute the 2026 federal standard deduction including age-65+ additional deductions.
#[must_use]
pub fn standard_deduction(
    filing_status: FilingStatus,
    primary_age: u16,
    partner_age: Option<u16>,
) -> f64 {
    match filing_status {
        FilingStatus::Single => {
            let extra = if primary_age >= 65 {
                SENIOR_EXTRA_DEDUCTION_SINGLE
            } else {
                0.0
            };
            STD_DEDUCTION_SINGLE + extra
        }
        FilingStatus::Mfj => {
            let mut senior_spouses = 0.0;
            if primary_age >= 65 {
                senior_spouses += 1.0;
            }
            if partner_age.is_some_and(|age| age >= 65) {
                senior_spouses += 1.0;
            }
            STD_DEDUCTION_MFJ + senior_spouses * SENIOR_EXTRA_DEDUCTION_MFJ_PER_SPOUSE
        }
    }
}

/// Apply `tax_hike_multiplier` and `future_tax_rate_shift` stress factors to an ordinary bracket rate.
#[must_use]
pub fn adjusted_ordinary_rate(base_rate: f64, config: &TaxConfig) -> f64 {
    let mult = if config.tax_hike_multiplier.is_finite() && config.tax_hike_multiplier >= 0.0 {
        config.tax_hike_multiplier
    } else {
        1.0
    };
    let shift = if config.future_tax_rate_shift.is_finite() {
        config.future_tax_rate_shift
    } else {
        0.0
    };
    (base_rate * mult + shift).clamp(0.0, 0.99)
}

/// Apply `tax_hike_multiplier` stress scaling to positive LTCG bracket rates (0% remains 0%).
#[must_use]
pub fn adjusted_ltcg_rate(base_rate: f64, config: &TaxConfig) -> f64 {
    if base_rate <= 0.0 {
        return 0.0;
    }
    let mult = if config.tax_hike_multiplier.is_finite() && config.tax_hike_multiplier >= 0.0 {
        config.tax_hike_multiplier
    } else {
        1.0
    };
    (base_rate * mult).clamp(0.0, 0.99)
}

/// Compute federal ordinary income tax and the peak marginal bracket rate reached.
///
/// Returns `(tax_dollars, marginal_rate)`. When `taxable_ordinary <= 0`, returns `(0.0, 0.0)`.
/// At an exact bracket boundary (e.g. `$105,700` Single), the peak bracket hit is that
/// bracket's rate (`0.22`) rather than the next higher bracket.
#[must_use]
pub fn compute_ordinary_income_tax(taxable_ordinary: f64, config: &TaxConfig) -> (f64, f64) {
    if !taxable_ordinary.is_finite() || taxable_ordinary <= 0.0 {
        return (0.0, 0.0);
    }
    let brackets = ordinary_brackets(config.filing_status);
    let mut prev_upper = 0.0;
    let mut total_tax = 0.0;
    let mut marginal_rate = 0.0;

    for bracket in brackets {
        let rate = adjusted_ordinary_rate(bracket.rate, config);
        if taxable_ordinary <= bracket.upper {
            total_tax += (taxable_ordinary - prev_upper) * rate;
            marginal_rate = rate;
            break;
        }
        total_tax += (bracket.upper - prev_upper) * rate;
        prev_upper = bracket.upper;
        marginal_rate = rate;
    }

    (total_tax, marginal_rate)
}

/// Marginal federal ordinary rate on the *next* dollar of taxable ordinary income.
///
/// Differs from the peak bracket rate only at exact boundary points (`taxable_ordinary == upper`).
#[must_use]
pub fn next_dollar_ordinary_rate(taxable_ordinary: f64, config: &TaxConfig) -> f64 {
    if !taxable_ordinary.is_finite() || taxable_ordinary < 0.0 {
        return 0.0;
    }
    let brackets = ordinary_brackets(config.filing_status);
    for bracket in brackets {
        if taxable_ordinary < bracket.upper {
            return adjusted_ordinary_rate(bracket.rate, config);
        }
    }
    adjusted_ordinary_rate(brackets[brackets.len() - 1].rate, config)
}

/// Compute federal LTCG & qualified dividend tax stacked strictly on top of `taxable_ordinary`.
///
/// Returns `(ltcg_tax, marginal_ltcg_rate)` following IRS Schedule D / Qualified Dividends
/// and Capital Gain Tax Worksheet stacking rules.
#[must_use]
pub fn compute_ltcg_tax(
    taxable_ordinary: f64,
    taxable_ltcg: f64,
    config: &TaxConfig,
) -> (f64, f64) {
    if !taxable_ltcg.is_finite() || taxable_ltcg <= 0.0 {
        return (0.0, 0.0);
    }
    let start = if taxable_ordinary.is_finite() {
        taxable_ordinary.max(0.0)
    } else {
        0.0
    };
    let end = start + taxable_ltcg;
    let brackets = ltcg_brackets(config.filing_status);

    let mut prev_upper: f64 = 0.0;
    let mut total_tax = 0.0;
    let mut marginal_rate = 0.0;

    for bracket in brackets {
        let slice_lo = prev_upper.max(start);
        let slice_hi = bracket.upper.min(end);
        if slice_hi > slice_lo {
            let rate = adjusted_ltcg_rate(bracket.rate, config);
            total_tax += (slice_hi - slice_lo) * rate;
            marginal_rate = rate;
        }
        prev_upper = bracket.upper;
        if end <= bracket.upper {
            break;
        }
    }

    (total_tax, marginal_rate)
}

/// Compute Net Investment Income Tax (`3.8%` of `min(nii, max(0, magi - threshold))`).
#[must_use]
pub fn compute_niit(magi: f64, net_investment_income: f64, config: &TaxConfig) -> f64 {
    if !config.include_niit
        || !magi.is_finite()
        || !net_investment_income.is_finite()
        || net_investment_income <= 0.0
    {
        return 0.0;
    }
    let excess_magi = (magi - niit_threshold(config.filing_status)).max(0.0);
    NIIT_RATE * net_investment_income.min(excess_magi)
}

/// Compute optional flat state income tax on `state_taxable_income`.
#[must_use]
pub fn compute_state_tax(state_taxable_income: f64, config: &TaxConfig) -> f64 {
    if !state_taxable_income.is_finite() || state_taxable_income <= 0.0 {
        return 0.0;
    }
    let rate = if config.state_tax_rate.is_finite() {
        config.state_tax_rate.clamp(0.0, 0.50)
    } else {
        0.0
    };
    state_taxable_income * rate
}

/// Upper taxable ordinary income cap for a target statutory federal bracket rate (decimal).
///
/// Examples (Single): `0.0 -> 0.0`, `0.12 -> 50_400.0`, `0.22 -> 105_700.0`, `0.24 -> 201_775.0`.
#[must_use]
pub fn bracket_cap_for_target_rate(target_rate_decimal: f64, filing_status: FilingStatus) -> f64 {
    if !target_rate_decimal.is_finite() || target_rate_decimal <= 0.0 {
        return 0.0;
    }
    let mut cap = 0.0;
    for bracket in ordinary_brackets(filing_status) {
        if bracket.rate <= target_rate_decimal + 1e-9 {
            cap = bracket.upper;
        }
    }
    cap
}

/// Remaining taxable ordinary income room to the top of each of the 6 finite ordinary brackets.
#[must_use]
pub fn compute_bracket_headroom(taxable_ordinary: f64, config: &TaxConfig) -> Vec<BracketHeadroom> {
    let base = if taxable_ordinary.is_finite() {
        taxable_ordinary.max(0.0)
    } else {
        0.0
    };
    ordinary_brackets(config.filing_status)
        .iter()
        .filter(|b| b.upper.is_finite())
        .map(|b| BracketHeadroom {
            rate: adjusted_ordinary_rate(b.rate, config),
            statutory_rate: b.rate,
            upper_taxable_income: b.upper,
            remaining_room: (b.upper - base).max(0.0),
        })
        .collect()
}
