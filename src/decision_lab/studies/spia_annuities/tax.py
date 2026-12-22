"""Pure U.S. federal tax, asset-location, and Merton liquid equity-bond sleeve calculations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from decision_lab.studies.spia_annuities.mortality import SurvivalCurve

AccountType = Literal["traditional_ira", "taxable", "roth_ira"]

VALID_ACCOUNT_TYPES: frozenset[str] = frozenset({"traditional_ira", "taxable", "roth_ira"})
MIN_MARGINAL_TAX_RATE = 0.10
MAX_MARGINAL_TAX_RATE = 0.37
MIN_EMBEDDED_GAIN_SHARE = 0.0
MAX_EMBEDDED_GAIN_SHARE = 0.80

LTCG_ZERO_MAX_ORD_RATE = 0.12
LTCG_MID_MAX_ORD_RATE = 0.32
LTCG_RATE_ZERO = 0.0
LTCG_RATE_MID = 0.15
LTCG_RATE_HIGH = 0.20

EQUITY_100_PREMIUM = 0.045
EQUITY_100_VOL = 0.16
PORTFOLIO_60_40_EQUITY_PREMIUM = 0.027
PORTFOLIO_60_40_VOL = 0.10
TAXABLE_EQUITY_DIVIDEND_YIELD = 0.015
RISK_NEUTRAL_EPS = 0.05
HALF_YEAR = 0.5
UNIT_PREMIUM = 100_000.0

# Verified IRS statutory limits (IRS Notice 2025-67 / Notice 2026-66 / SECURE 2.0)
QLAC_LIMIT_2026 = 210_000.0
QLAC_LIMIT_2027 = 220_000.0
RMD_START_AGE = 73


@dataclass(frozen=True)
class TaxAccountSpec:
    """Account-type and federal tax-rate inputs for after-tax portfolio & SPIA evaluation."""

    account_type: AccountType = "traditional_ira"
    marginal_tax_rate: float = 0.22
    embedded_gain_share: float = 0.40


@dataclass(frozen=True)
class SpiaContractTaxInput:
    """Pricing vectors needed to compute exact non-qualified exclusion ratio and after-tax MWR."""

    real_rate: float
    risk_aversion: float
    market_payout_rate: float
    life_expectancy_annuitant: float
    period_certain_years: int
    curve_buyer: SurvivalCurve
    unit_spia: tuple[float, ...]


@dataclass(frozen=True)
class TaxProfile:
    """Account-level after-tax multipliers, exclusion ratio, and liquid sleeve return."""

    account_type: AccountType
    marginal_tax_rate: float
    ltcg_rate: float
    embedded_gain_share: float
    liquid_equity_weight: float
    liquid_ce_real_return: float
    reserve_real_return: float
    withdrawal_net_factor: float
    bequest_net_factor: float
    upfront_tax_rate: float
    exclusion_ratio: float
    basis_recovery_years: int
    spia_payout_net_factors: tuple[float, ...]
    after_tax_mwr_buyer: float
    tax_summary_note: str


def ltcg_tax_rate(marginal_tax_rate: float) -> float:
    """Map federal ordinary marginal bracket to statutory 0% / 15% / 20% LTCG & qualified dividend rate."""
    if marginal_tax_rate <= LTCG_ZERO_MAX_ORD_RATE:
        return LTCG_RATE_ZERO
    if marginal_tax_rate <= LTCG_MID_MAX_ORD_RATE:
        return LTCG_RATE_MID
    return LTCG_RATE_HIGH


def optimal_liquid_equity_weight(risk_aversion: float) -> float:
    """Merton (1969) optimal stock weight w_eq = min(1, mu_e / (gamma * sigma_e^2)) for liquid savings."""
    if risk_aversion < RISK_NEUTRAL_EPS:
        return 1.0
    return min(1.0, EQUITY_100_PREMIUM / (risk_aversion * (EQUITY_100_VOL**2)))


def portfolio_tax_drag(
    *,
    account_type: AccountType,
    equity_weight: float,
    real_rate: float,
    marginal_tax_rate: float,
) -> float:
    """Ongoing annual real return drag from taxable dividends and bond interest (0% in IRA/Roth)."""
    if account_type != "taxable":
        return 0.0
    t_cg = ltcg_tax_rate(marginal_tax_rate)
    return (
        equity_weight * TAXABLE_EQUITY_DIVIDEND_YIELD * t_cg
        + (1.0 - equity_weight) * max(0.0, real_rate) * marginal_tax_rate
    )


def merton_after_tax_ce_return(
    real_rate: float,
    risk_aversion: float,
    equity_premium: float,
    volatility: float,
    *,
    tax_drag: float = 0.0,
) -> float:
    """Certainty-equivalent real return for a risky portfolio net of ongoing annual tax drag."""
    return real_rate + equity_premium - 0.5 * risk_aversion * (volatility**2) - tax_drag


def compute_exclusion_ratio(market_payout_rate: float, life_expectancy_annuitant: float) -> tuple[float, int]:
    """IRC §72(b) non-qualified SPIA return-of-basis exclusion ratio and recovery years."""
    expected_return_mult = max(market_payout_rate * life_expectancy_annuitant, 1.0)
    exclusion_ratio = min(1.0, 1.0 / expected_return_mult)
    recovery_years = max(1, round(life_expectancy_annuitant))
    return exclusion_ratio, recovery_years


def format_tax_summary_note(
    account: TaxAccountSpec,
    *,
    ltcg_rate: float,
    exclusion_ratio: float,
    basis_recovery_years: int,
) -> str:
    """Concise plain-English explanation of the active account's tax rules for a SPIA."""
    ord_pct = round(account.marginal_tax_rate * 100)
    if account.account_type == "traditional_ira":
        return (
            f"Pre-tax IRA/401(k): $0 upfront tax; payouts & withdrawals taxed at {ord_pct}%; "
            f"satisfies age-{RMD_START_AGE} RMDs."
        )
    if account.account_type == "roth_ira":
        return "Roth IRA: 0% tax on payouts, withdrawals & heirs with no RMDs; usually better saved for equities."
    cg_pct = round(ltcg_rate * 100)
    gain_pct = round(account.embedded_gain_share * 100)
    excl_pct = round(exclusion_ratio * 100)
    upfront_pct = account.embedded_gain_share * ltcg_rate * 100.0
    return (
        f"Taxable ({gain_pct}% gain, {cg_pct}% LTCG): {upfront_pct:.1f}% upfront tax, {excl_pct}% excluded "
        f"for {basis_recovery_years}y (§72(b)), {ord_pct}% tax on gains, no §1014 step-up."
    )


def evaluate_spia_tax_profile(
    account: TaxAccountSpec,
    contract: SpiaContractTaxInput,
    *,
    allow_liquid_equities: bool = True,
) -> TaxProfile:
    """Build exact after-tax SPIA payout schedule, exclusion ratio, liquid CE return, and after-tax MWR."""
    t_cg = ltcg_tax_rate(account.marginal_tax_rate)
    w_eq = optimal_liquid_equity_weight(contract.risk_aversion) if allow_liquid_equities else 0.0
    liq_drag = portfolio_tax_drag(
        account_type=account.account_type,
        equity_weight=w_eq,
        real_rate=contract.real_rate,
        marginal_tax_rate=account.marginal_tax_rate,
    )
    r_liq_net = merton_after_tax_ce_return(
        contract.real_rate,
        contract.risk_aversion,
        w_eq * EQUITY_100_PREMIUM,
        w_eq * EQUITY_100_VOL,
        tax_drag=liq_drag,
    )
    r_res_net = contract.real_rate - portfolio_tax_drag(
        account_type=account.account_type,
        equity_weight=0.0,
        real_rate=contract.real_rate,
        marginal_tax_rate=account.marginal_tax_rate,
    )

    n = len(contract.unit_spia)
    if account.account_type == "taxable":
        upfront_tax_rate = account.embedded_gain_share * t_cg
        w_net, beq_net = 1.0 - upfront_tax_rate, 1.0
        excl, rec_yrs = compute_exclusion_ratio(contract.market_payout_rate, contract.life_expectancy_annuitant)
        payout_factors = tuple(
            w_net * (1.0 - account.marginal_tax_rate * (1.0 - (excl if t < rec_yrs else 0.0))) for t in range(n)
        )
    elif account.account_type == "traditional_ira":
        upfront_tax_rate, excl, rec_yrs = 0.0, 0.0, 0
        w_net = 1.0 - account.marginal_tax_rate
        beq_net = w_net
        payout_factors = (w_net,) * n
    else:
        upfront_tax_rate, excl, rec_yrs = 0.0, 0.0, 0
        w_net, beq_net = 1.0, 1.0
        payout_factors = (1.0,) * n

    disc_real = 1.0 + contract.real_rate
    pv_after_tax = sum(
        (1.0 if t < contract.period_certain_years else contract.curve_buyer.mid_year_survival[t])
        * contract.unit_spia[t]
        * payout_factors[t]
        * (disc_real ** -(t + HALF_YEAR))
        for t in range(n)
    )
    after_tax_mwr = (
        pv_after_tax / max(1.0 - account.marginal_tax_rate, 1e-9)
        if account.account_type == "traditional_ira"
        else pv_after_tax
    )
    note = format_tax_summary_note(
        account,
        ltcg_rate=t_cg,
        exclusion_ratio=excl,
        basis_recovery_years=rec_yrs,
    )
    return TaxProfile(
        account_type=account.account_type,
        marginal_tax_rate=account.marginal_tax_rate,
        ltcg_rate=t_cg,
        embedded_gain_share=account.embedded_gain_share,
        liquid_equity_weight=w_eq,
        liquid_ce_real_return=r_liq_net,
        reserve_real_return=r_res_net,
        withdrawal_net_factor=w_net,
        bequest_net_factor=beq_net,
        upfront_tax_rate=upfront_tax_rate,
        exclusion_ratio=excl,
        basis_recovery_years=rec_yrs,
        spia_payout_net_factors=payout_factors,
        after_tax_mwr_buyer=after_tax_mwr,
        tax_summary_note=note,
    )
