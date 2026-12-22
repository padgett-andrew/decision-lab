"""Pure U.S. federal tax, multi-account asset-location waterfall, and Merton liquid sleeve math."""

from __future__ import annotations

from dataclasses import dataclass, replace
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
ZERO_BAL_EPS = 1e-9

# Verified IRS statutory limits (IRS Notice 2025-67 / Notice 2026-66 / SECURE 2.0)
QLAC_LIMIT_2026 = 210_000.0
QLAC_LIMIT_2027 = 220_000.0
RMD_START_AGE = 73


@dataclass(frozen=True)
class AccountBalances:
    """Gross investable retirement balances across Traditional, Taxable, and Roth tax buckets."""

    traditional: float = 500_000.0
    taxable: float = 0.0
    roth: float = 0.0

    @property
    def total(self) -> float:
        return self.traditional + self.taxable + self.roth

    @property
    def primary_account_type(self) -> AccountType:
        """First non-empty funding bucket in tax-optimal order (Traditional -> Taxable -> Roth)."""
        if self.traditional > ZERO_BAL_EPS:
            return "traditional_ira"
        if self.taxable > ZERO_BAL_EPS:
            return "taxable"
        return "roth_ira"

    @classmethod
    def single(cls, account_type: AccountType, wealth: float) -> AccountBalances:
        if account_type == "traditional_ira":
            return cls(traditional=wealth, taxable=0.0, roth=0.0)
        if account_type == "taxable":
            return cls(traditional=0.0, taxable=wealth, roth=0.0)
        return cls(traditional=0.0, taxable=0.0, roth=wealth)


@dataclass(frozen=True)
class TaxAccountSpec:
    """Single-account federal tax-rate inputs for reference tax comparisons."""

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
class LiquidBucketProfile:
    """Effective after-tax withdrawal, bequest, and return properties of remaining liquid balances."""

    withdrawal_net_factor: float
    bequest_net_factor: float
    liquid_ce_real_return: float
    reserve_real_return: float
    taxable_after_tax_weight: float


@dataclass(frozen=True)
class AnnuityFundingSplit:
    """Exact dollar funding split across accounts in Traditional -> Taxable -> Roth order."""

    traditional: float
    taxable: float
    roth: float
    liquid_traditional: float
    liquid_taxable: float
    liquid_roth: float
    upfront_tax_dollars: float
    effective_after_tax_mwr: float

    @property
    def total_annuity(self) -> float:
        return self.traditional + self.taxable + self.roth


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


@dataclass(frozen=True)
class PortfolioTaxContext:
    """Precomputed 3-bucket tax factors, per-bucket MWRs, and baseline liquid profile."""

    balances: AccountBalances
    marginal_tax_rate: float
    ltcg_rate: float
    embedded_gain_share: float
    real_rate: float
    risk_aversion: float
    taxable_upfront_rate: float
    exclusion_ratio: float
    basis_recovery_years: int
    liquid_equity_weight: float
    trad_spia_net_factors: tuple[float, ...]
    taxable_spia_net_factors: tuple[float, ...]
    roth_spia_net_factors: tuple[float, ...]
    mwr_after_tax_trad: float
    mwr_after_tax_taxable: float
    mwr_after_tax_roth: float
    base_liquid: LiquidBucketProfile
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


def allocate_funding_waterfall(balances: AccountBalances, annuity_dollars: float) -> tuple[float, float, float]:
    """Fund `annuity_dollars` strictly in tax-optimal order: Traditional -> Taxable -> Roth."""
    rem = max(0.0, min(annuity_dollars, balances.total))
    a_tr = min(rem, balances.traditional)
    rem = max(0.0, rem - a_tr)
    a_tx = min(rem, balances.taxable)
    rem = max(0.0, rem - a_tx)
    a_ro = min(rem, balances.roth)
    return a_tr, a_tx, a_ro


def _pv_after_tax_factors(
    contract: SpiaContractTaxInput,
    payout_factors: tuple[float, ...],
) -> float:
    disc_real = 1.0 + contract.real_rate
    return sum(
        (1.0 if t < contract.period_certain_years else contract.curve_buyer.mid_year_survival[t])
        * contract.unit_spia[t]
        * payout_factors[t]
        * (disc_real ** -(t + HALF_YEAR))
        for t in range(len(contract.unit_spia))
    )


def liquid_profile_for_balances(
    ctx: PortfolioTaxContext,
    remaining: AccountBalances,
) -> LiquidBucketProfile:
    """Compute exact after-tax withdrawal, bequest (with §1014 step-up), and return for remaining liquid cash."""
    total = remaining.total
    if total <= ZERO_BAL_EPS:
        return ctx.base_liquid
    w_tr = 1.0 - ctx.marginal_tax_rate
    w_tx = 1.0 - ctx.taxable_upfront_rate
    after_tax_spend = remaining.traditional * w_tr + remaining.taxable * w_tx + remaining.roth
    w_net = after_tax_spend / total
    beq_net = (remaining.traditional * w_tr + remaining.taxable + remaining.roth) / total
    tax_share = (remaining.taxable * w_tx) / max(after_tax_spend, ZERO_BAL_EPS)
    liq_drag = tax_share * portfolio_tax_drag(
        account_type="taxable",
        equity_weight=ctx.liquid_equity_weight,
        real_rate=ctx.real_rate,
        marginal_tax_rate=ctx.marginal_tax_rate,
    )
    res_drag = tax_share * portfolio_tax_drag(
        account_type="taxable",
        equity_weight=0.0,
        real_rate=ctx.real_rate,
        marginal_tax_rate=ctx.marginal_tax_rate,
    )
    r_liq = merton_after_tax_ce_return(
        ctx.real_rate,
        ctx.risk_aversion,
        ctx.liquid_equity_weight * EQUITY_100_PREMIUM,
        ctx.liquid_equity_weight * EQUITY_100_VOL,
        tax_drag=liq_drag,
    )
    return LiquidBucketProfile(
        withdrawal_net_factor=w_net,
        bequest_net_factor=beq_net,
        liquid_ce_real_return=r_liq,
        reserve_real_return=ctx.real_rate - res_drag,
        taxable_after_tax_weight=tax_share,
    )


def build_funding_split(ctx: PortfolioTaxContext, annuity_dollars: float) -> AnnuityFundingSplit:
    """Compute per-account annuity funding, remaining liquid balances, upfront tax, and effective after-tax MWR."""
    a_tr, a_tx, a_ro = allocate_funding_waterfall(ctx.balances, annuity_dollars)
    total_ann = a_tr + a_tx + a_ro
    w_tr = max(1.0 - ctx.marginal_tax_rate, ZERO_BAL_EPS)
    if total_ann > ZERO_BAL_EPS:
        denom = a_tr * w_tr + a_tx + a_ro
        eff_mwr = (
            a_tr * w_tr * ctx.mwr_after_tax_trad + a_tx * ctx.mwr_after_tax_taxable + a_ro * ctx.mwr_after_tax_roth
        ) / max(denom, ZERO_BAL_EPS)
    else:
        primary = ctx.balances.primary_account_type
        eff_mwr = (
            ctx.mwr_after_tax_trad
            if primary == "traditional_ira"
            else (ctx.mwr_after_tax_taxable if primary == "taxable" else ctx.mwr_after_tax_roth)
        )
    return AnnuityFundingSplit(
        traditional=a_tr,
        taxable=a_tx,
        roth=a_ro,
        liquid_traditional=max(0.0, ctx.balances.traditional - a_tr),
        liquid_taxable=max(0.0, ctx.balances.taxable - a_tx),
        liquid_roth=max(0.0, ctx.balances.roth - a_ro),
        upfront_tax_dollars=a_tx * ctx.taxable_upfront_rate,
        effective_after_tax_mwr=eff_mwr,
    )


def format_tax_summary_note(
    account: TaxAccountSpec,
    *,
    ltcg_rate: float,
    exclusion_ratio: float,
    basis_recovery_years: int,
) -> str:
    """Concise plain-English explanation of one account's tax rules for a SPIA."""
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


def build_portfolio_tax_context(
    balances: AccountBalances,
    marginal_tax_rate: float,
    embedded_gain_share: float,
    contract: SpiaContractTaxInput,
    *,
    allow_liquid_equities: bool = True,
) -> PortfolioTaxContext:
    """Build exact 3-bucket tax factors, per-bucket after-tax MWRs, and initial liquid return profile."""
    t_cg = ltcg_tax_rate(marginal_tax_rate)
    w_eq = optimal_liquid_equity_weight(contract.risk_aversion) if allow_liquid_equities else 0.0
    upfront_tx = embedded_gain_share * t_cg
    excl, rec_yrs = compute_exclusion_ratio(contract.market_payout_rate, contract.life_expectancy_annuitant)
    n = len(contract.unit_spia)
    w_tr = 1.0 - marginal_tax_rate
    w_tx = 1.0 - upfront_tx
    trad_factors = (w_tr,) * n
    tax_factors = tuple(
        w_tx * (1.0 - marginal_tax_rate * (1.0 - (excl if t < rec_yrs else 0.0))) for t in range(n)
    )
    roth_factors = (1.0,) * n

    mwr_trad = _pv_after_tax_factors(contract, trad_factors) / max(w_tr, ZERO_BAL_EPS)
    mwr_tax = _pv_after_tax_factors(contract, tax_factors)
    mwr_roth = _pv_after_tax_factors(contract, roth_factors)
    primary = balances.primary_account_type
    note = format_tax_summary_note(
        TaxAccountSpec(primary, marginal_tax_rate, embedded_gain_share),
        ltcg_rate=t_cg,
        exclusion_ratio=excl,
        basis_recovery_years=rec_yrs,
    )
    placeholder = LiquidBucketProfile(1.0, 1.0, contract.real_rate, contract.real_rate, 0.0)
    shell = PortfolioTaxContext(
        balances=balances,
        marginal_tax_rate=marginal_tax_rate,
        ltcg_rate=t_cg,
        embedded_gain_share=embedded_gain_share,
        real_rate=contract.real_rate,
        risk_aversion=contract.risk_aversion,
        taxable_upfront_rate=upfront_tx,
        exclusion_ratio=excl,
        basis_recovery_years=rec_yrs,
        liquid_equity_weight=w_eq,
        trad_spia_net_factors=trad_factors,
        taxable_spia_net_factors=tax_factors,
        roth_spia_net_factors=roth_factors,
        mwr_after_tax_trad=mwr_trad,
        mwr_after_tax_taxable=mwr_tax,
        mwr_after_tax_roth=mwr_roth,
        base_liquid=placeholder,
        tax_summary_note=note,
    )
    return replace(shell, base_liquid=liquid_profile_for_balances(shell, balances))


def evaluate_spia_tax_profile(
    account: TaxAccountSpec,
    contract: SpiaContractTaxInput,
    *,
    allow_liquid_equities: bool = True,
) -> TaxProfile:
    """Single-account facade over `build_portfolio_tax_context` for clean unit-level tax inspection."""
    ctx = build_portfolio_tax_context(
        AccountBalances.single(account.account_type, UNIT_PREMIUM),
        account.marginal_tax_rate,
        account.embedded_gain_share,
        contract,
        allow_liquid_equities=allow_liquid_equities,
    )
    is_tax = account.account_type == "taxable"
    is_trad = account.account_type == "traditional_ira"
    factors = (
        ctx.trad_spia_net_factors
        if is_trad
        else (ctx.taxable_spia_net_factors if is_tax else ctx.roth_spia_net_factors)
    )
    mwr = ctx.mwr_after_tax_trad if is_trad else (ctx.mwr_after_tax_taxable if is_tax else ctx.mwr_after_tax_roth)
    return TaxProfile(
        account_type=account.account_type,
        marginal_tax_rate=account.marginal_tax_rate,
        ltcg_rate=ctx.ltcg_rate,
        embedded_gain_share=account.embedded_gain_share,
        liquid_equity_weight=ctx.liquid_equity_weight,
        liquid_ce_real_return=ctx.base_liquid.liquid_ce_real_return,
        reserve_real_return=ctx.base_liquid.reserve_real_return,
        withdrawal_net_factor=ctx.base_liquid.withdrawal_net_factor,
        bequest_net_factor=ctx.base_liquid.bequest_net_factor,
        upfront_tax_rate=ctx.taxable_upfront_rate if is_tax else 0.0,
        exclusion_ratio=ctx.exclusion_ratio if is_tax else 0.0,
        basis_recovery_years=ctx.basis_recovery_years if is_tax else 0,
        spia_payout_net_factors=factors,
        after_tax_mwr_buyer=mwr,
        tax_summary_note=ctx.tax_summary_note,
    )
