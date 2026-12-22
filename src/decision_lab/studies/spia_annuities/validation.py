"""Pure deterministic Monte Carlo & out-of-sample proper scoring validation for Study 03."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from decision_lab.core.evaluation import (
    DecisionSummary,
    brier_score,
    expected_value_comparison,
    log_loss,
    summarize_draws,
)
from decision_lab.studies.spia_annuities.lifecycle import (
    BEQUEST_ANNUITY_YEARS,
    LOG_GAMMA_EPS,
    LTC_SHORTFALL_SPREAD_YEARS,
    SHORTFALL_GAMMA_MULT,
    SUBSISTENCE_MIN,
    SUBSISTENCE_SS_SHARE,
    SURPLUS_GAMMA_MULT,
    crra_utility,
    optimize_annuitization,
    spending_utility,
)
from decision_lab.studies.spia_annuities.models import (
    HALF_YEAR,
    ColaMode,
    SpiaParams,
    effective_cola_rate,
    price_spia,
    tips_ladder_pv_factor,
)
from decision_lab.studies.spia_annuities.mortality import (
    DEFAULT_MORTALITY_ANCHORS,
    HALF,
    MortalityTableAnchors,
    survival_curve,
)
from decision_lab.studies.spia_annuities.tax import (
    RISK_NEUTRAL_EPS,
    AccountBalances,
    build_funding_split,
    liquid_profile_for_balances,
    portfolio_tax_drag,
)

MC_N_DRAWS, MC_SEED, COHORT_SIZE_SCORING, SHORTFALL_SPLIT_N = 2_000, 202603, 5_000, 2_000
EQUITY_REAL_MEAN, EQUITY_REAL_SD, BOND_REAL_MEAN, BOND_REAL_SD = 0.064, 0.185, 0.020, 0.065
EQUITY_BOND_CORR, EQUITY_WEIGHT_60_40, BOND_WEIGHT_60_40 = 0.15, 0.60, 0.40
INFLATION_MEAN, INFLATION_INNOV_SD, INFLATION_AR1 = 0.028, 0.020, 0.65
SHORTFALL_INCOME_RATIO, AGE_90, MIN_ANNUAL_RETURN = 0.65, 90, -0.80  # >35% cut below spending target
NAIVE_SURVIVAL_90_GUESS, DET_LOW_PROB, DET_HIGH_PROB = 0.08, 0.05, 0.95


@dataclass(frozen=True)
class ValidationConfig:
    """Deterministic simulation configuration for Study 03 uncertainty & calibration checks."""

    n_draws: int = MC_N_DRAWS
    seed: int = MC_SEED
    equity_real_mean: float = EQUITY_REAL_MEAN
    equity_real_sd: float = EQUITY_REAL_SD
    bond_real_mean: float = BOND_REAL_MEAN
    bond_real_sd: float = BOND_REAL_SD
    inflation_mean: float = INFLATION_MEAN
    inflation_sd: float = INFLATION_INNOV_SD
    inflation_ar1: float = INFLATION_AR1
    equity_bond_corr: float = EQUITY_BOND_CORR
    cohort_size_scoring: int = COHORT_SIZE_SCORING


@dataclass(frozen=True)
class _McSharedPaths:
    """Paired common-random-numbers draw tensors shared across all 5 after-tax strategies."""

    death_offsets: np.ndarray
    shock_hits: np.ndarray
    spia_unit_net: np.ndarray
    ss_flows: np.ndarray
    w_net: float
    beq_net: float
    shock_idx: int
    shock_cost: float
    essential_floor: float


def _summary_dict(s: DecisionSummary, *, digits: int = 2) -> dict[str, float | int]:
    return {
        "mean": round(s.mean, digits),
        "median": round(s.median, digits),
        "ci_low": round(s.ci_low, digits),
        "ci_high": round(s.ci_high, digits),
        "prob_positive": round(s.prob_positive, 4),
        "n_draws": s.n_draws,
    }


def _simulate_market_paths(
    rng: np.random.Generator, cfg: ValidationConfig, n_years: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate correlated (n_draws, n_years) equity, bond, 60/40 real returns, and AR(1) CPI paths."""
    z1, z2 = rng.standard_normal((cfg.n_draws, n_years)), rng.standard_normal((cfg.n_draws, n_years))
    z_bond = cfg.equity_bond_corr * z1 + np.sqrt(1.0 - cfg.equity_bond_corr**2) * z2
    eq_ret = np.clip(cfg.equity_real_mean + cfg.equity_real_sd * z1, MIN_ANNUAL_RETURN, 2.0)
    bd_ret = np.clip(cfg.bond_real_mean + cfg.bond_real_sd * z_bond, -0.50, 0.80)
    port_ret = EQUITY_WEIGHT_60_40 * eq_ret + BOND_WEIGHT_60_40 * bd_ret
    infl = np.empty((cfg.n_draws, n_years), dtype=float)
    eps = rng.normal(0.0, cfg.inflation_sd, size=(cfg.n_draws, n_years))
    infl[:, 0] = np.clip(cfg.inflation_mean + eps[:, 0], -0.02, 0.15)
    mean_rev = cfg.inflation_mean * (1.0 - cfg.inflation_ar1)
    for t in range(1, n_years):
        infl[:, t] = np.clip(mean_rev + cfg.inflation_ar1 * infl[:, t - 1] + eps[:, t], -0.02, 0.15)
    return eq_ret, bd_ret, port_ret, infl


def _cumulative_real_spia_factors(
    infl_paths: np.ndarray, *, cola_mode: ColaMode, market_payout_rate: float
) -> np.ndarray:
    """Compute realized real SPIA payout per $1 premium under stochastic inflation paths."""
    n_draws, n_years = infl_paths.shape
    factors = np.full((n_draws, n_years), market_payout_rate, dtype=float)
    if cola_mode == "real_cpi":
        return factors
    cola, cum_deflator = effective_cola_rate(cola_mode, INFLATION_MEAN), np.ones(n_draws, dtype=float)
    for t in range(1, n_years):
        cum_deflator *= (1.0 + cola) / (1.0 + infl_paths[:, t - 1])
        factors[:, t] = market_payout_rate * cum_deflator
    return factors


def _invert_spending_utility(avg_u: float, target: float, gamma: float) -> float:
    if gamma < RISK_NEUTRAL_EPS:
        return target * max(0.01, 1.0 + avg_u)
    g_eff = gamma * SURPLUS_GAMMA_MULT if avg_u >= 0.0 else gamma * SHORTFALL_GAMMA_MULT
    if abs(g_eff - 1.0) < LOG_GAMMA_EPS:
        return target * float(np.exp(avg_u))
    return target * float(max(1e-9, 1.0 + (1.0 - g_eff) * avg_u) ** (1.0 / (1.0 - g_eff)))


def _realized_ce_consumption(
    cons_path: np.ndarray,
    estate_at_death: np.ndarray,
    death_offsets: np.ndarray,
    beta_pows: np.ndarray,
    params: SpiaParams,
    bequest_ref: float,
) -> np.ndarray:
    """Convert each draw's realized lifetime utility into annualized certainty-equivalent consumption."""
    n_draws, n_years = cons_path.shape
    gamma, kappa, target = params.risk_aversion, params.bequest_strength, params.target_annual_spending
    ce_out = np.empty(n_draws, dtype=float)
    for i in range(n_draws):
        end_t = min(int(death_offsets[i]), n_years - 1)
        u_sum, w_sum = 0.0, 0.0
        for t in range(end_t + 1):
            bp = float(beta_pows[t])
            u_sum += bp * spending_utility(float(cons_path[i, t]), target, gamma)
            w_sum += bp
        if kappa > 0.0:
            bp_d = float(beta_pows[end_t])
            beq_arg = float(estate_at_death[i]) / BEQUEST_ANNUITY_YEARS + bequest_ref
            u_sum += bp_d * kappa * crra_utility(beq_arg, gamma, scale=target)
            w_sum += bp_d * kappa
        ce_out[i] = _invert_spending_utility(u_sum / max(w_sum, 1e-9), target, gamma)
    return ce_out


def _simulate_strategy_draws(
    params: SpiaParams,
    shared: _McSharedPaths,
    *,
    alpha: float,
    bal_return: np.ndarray | float,
    target_withdrawals: np.ndarray,
    max_w_years: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate paired after-tax consumption, estate, and essential-floor shortfall across draws."""
    n_draws, n_years = shared.spia_unit_net.shape
    bal = np.full(n_draws, (1.0 - alpha) * params.wealth, dtype=float)
    cons, shortfall = np.empty((n_draws, n_years), dtype=float), np.zeros(n_draws, dtype=bool)
    estate, extra_hit = np.zeros(n_draws, dtype=float), np.zeros(n_draws, dtype=float)
    t_s, w_net = shared.shock_idx, shared.w_net
    gross_shock = shared.shock_cost / w_net if shared.shock_cost > 0.0 else 0.0
    for t in range(n_years):
        alive = shared.death_offsets >= t
        if t == t_s and shared.shock_cost > 0.0:
            hit_now = shared.shock_hits & alive
            uncovered = np.maximum(0.0, shared.shock_cost - bal * w_net)
            bal = np.where(hit_now, np.maximum(0.0, bal - gross_shock), bal)
            extra_hit = np.where(hit_now, uncovered / float(LTC_SHORTFALL_SPREAD_YEARS), 0.0)
        r_t = bal_return if isinstance(bal_return, float) else bal_return[:, t]
        half_g = np.power(1.0 + r_t, HALF_YEAR)
        allowed = max_w_years is None or t < max_w_years
        want_gross = float(target_withdrawals[t]) / w_net if allowed else 0.0
        max_draw = bal * half_g
        draw_gross = np.minimum(want_gross, max_draw) if allowed else np.zeros(n_draws)
        bal = np.where(allowed, np.maximum(0.0, (max_draw - draw_gross) * half_g), bal * (1.0 + r_t))
        spia_t = alpha * params.wealth * shared.spia_unit_net[:, t]
        ss_t = float(shared.ss_flows[t])
        c_min = max(SUBSISTENCE_MIN, SUBSISTENCE_SS_SHARE * ss_t)
        ltc_pen = extra_hit if (t_s <= t < t_s + LTC_SHORTFALL_SPREAD_YEARS) else 0.0
        cons[:, t] = np.maximum(c_min, ss_t + spia_t + draw_gross * w_net - ltc_pen)
        shortfall |= alive & (cons[:, t] < shared.essential_floor)
        estate = np.where(shared.death_offsets == t, bal * shared.beq_net, estate)
    return cons, estate, shortfall


def _run_mc_strategies(
    params: SpiaParams, cfg: ValidationConfig, anchors: MortalityTableAnchors
) -> list[dict[str, Any]]:
    """Run paired 2,000-draw joint longevity + stochastic market + inflation after-tax Monte Carlo."""
    pr = price_spia(params, anchors=anchors)
    opt, opt_path, _, ctx = optimize_annuitization(params, pricing=pr, anchors=anchors)
    n_years, rng = len(ctx.curve.mid_year_survival), np.random.default_rng(cfg.seed)
    death_probs = np.asarray(ctx.curve.death_probs, dtype=float)
    death_probs /= death_probs.sum()
    eq_ret, bd_ret, port_ret, infl_paths = _simulate_market_paths(rng, cfg, n_years)
    ss_arr = np.asarray(ctx.ss_flows, dtype=float)
    has_ltc = params.ltc_shock_prob > 0.0 and params.ltc_shock_cost > 0.0
    spia_gross = _cumulative_real_spia_factors(
        infl_paths, cola_mode=params.cola_mode, market_payout_rate=pr.market_payout_rate
    )
    ptax = ctx.portfolio_tax
    base_liq = ptax.base_liquid
    opt_split = build_funding_split(ptax, opt.optimal_annuity_share * params.wealth)
    opt_rem = AccountBalances(opt_split.liquid_traditional, opt_split.liquid_taxable, opt_split.liquid_roth)
    opt_liq = liquid_profile_for_balances(ptax, opt_rem)
    trad_f = np.asarray(ptax.trad_spia_net_factors, dtype=float)
    tax_f = np.asarray(ptax.taxable_spia_net_factors, dtype=float)
    roth_f = np.asarray(ptax.roth_spia_net_factors, dtype=float)
    opt_ann_w = max(opt.optimal_annuity_share * params.wealth, 1e-9)
    opt_unit_factors = (
        opt_split.traditional * trad_f + opt_split.taxable * tax_f + opt_split.roth * roth_f
    ) / opt_ann_w
    full_unit_factors = (
        params.traditional_balance * trad_f + params.taxable_balance * tax_f + params.roth_balance * roth_f
    ) / params.wealth
    shared_base = _McSharedPaths(
        death_offsets=rng.choice(n_years, size=cfg.n_draws, p=death_probs),
        shock_hits=rng.random(cfg.n_draws) < (params.ltc_shock_prob if has_ltc else 0.0),
        spia_unit_net=spia_gross * full_unit_factors[None, :],
        ss_flows=ss_arr,
        w_net=base_liq.withdrawal_net_factor,
        beq_net=base_liq.bequest_net_factor,
        shock_idx=ctx.shock_idx,
        shock_cost=params.ltc_shock_cost if has_ltc else 0.0,
        essential_floor=SHORTFALL_INCOME_RATIO * params.target_annual_spending,
    )
    shared_opt = _McSharedPaths(
        death_offsets=shared_base.death_offsets,
        shock_hits=shared_base.shock_hits,
        spia_unit_net=spia_gross * opt_unit_factors[None, :],
        ss_flows=ss_arr,
        w_net=opt_liq.withdrawal_net_factor,
        beq_net=opt_liq.bequest_net_factor,
        shock_idx=ctx.shock_idx,
        shock_cost=shared_base.shock_cost,
        essential_floor=shared_base.essential_floor,
    )

    def _net_ret(raw: np.ndarray, eq_w: float, tax_weight: float) -> np.ndarray:
        drag = tax_weight * portfolio_tax_drag(
            account_type="taxable",
            equity_weight=eq_w,
            real_rate=params.real_rate,
            marginal_tax_rate=params.marginal_tax_rate,
        )
        return np.asarray(np.clip(raw - drag, MIN_ANNUAL_RETURN, 2.0), dtype=float)

    non_ann = max(1e-9, 1.0 - opt.optimal_annuity_share)
    opt_eq_w = (opt.optimal_drawdown_share / non_ann) * opt.liquid_equity_weight
    opt_ret = _net_ret(opt_eq_w * eq_ret + (1.0 - opt_eq_w) * bd_ret, opt_eq_w, opt_liq.taxable_after_tax_weight)
    tips_years = params.planning_age - params.purchase_age
    opt_spia_det = (
        opt.optimal_annuity_share * params.wealth * np.asarray(ctx.unit_spia, dtype=float) * opt_unit_factors
    )
    w_opt = np.maximum(0.0, np.asarray(opt_path.consumption, dtype=float) - ss_arr - opt_spia_det)
    w_gap = np.maximum(0.0, params.target_annual_spending - ss_arr)
    r_res = base_liq.reserve_real_return
    tips_draw = (params.wealth * base_liq.withdrawal_net_factor) / tips_ladder_pv_factor(tips_years, r_res)
    w_tips = np.full(n_years, tips_draw)
    opt_lbl = f"Optimal Partial Annuity ({round(opt.optimal_annuity_share * 100):.0f}%)"
    tips_lbl = f"Safe TIPS Ladder (to Age {params.planning_age})"
    base_tw = base_liq.taxable_after_tax_weight
    sim_args: list[tuple[str, str, _McSharedPaths, float, np.ndarray | float, np.ndarray, int | None]] = [
        ("equities_100", "100% Equities", shared_base, 0.0, _net_ret(eq_ret, 1.0, base_tw), w_gap, None),
        (
            "self_insure_60_40",
            "60/40 Portfolio",
            shared_base,
            0.0,
            _net_ret(port_ret, EQUITY_WEIGHT_60_40, base_tw),
            w_gap,
            None,
        ),
        ("tips_ladder", tips_lbl, shared_base, 0.0, r_res, w_tips, tips_years),
        ("optimal_partial_spia", opt_lbl, shared_opt, opt.optimal_annuity_share, opt_ret, w_opt, None),
        ("full_spia", "Full Annuity (100% SPIA)", shared_base, 1.0, r_res, np.zeros(n_years), None),
    ]
    specs = [
        (
            sid,
            lbl,
            _simulate_strategy_draws(params, sh, alpha=a, bal_return=r, target_withdrawals=w, max_w_years=m),
        )
        for sid, lbl, sh, a, r, w, m in sim_args
    ]
    beta_pows = np.asarray(ctx.beta_pows, dtype=float)
    ce_map = {
        sid: _realized_ce_consumption(c, e, shared_base.death_offsets, beta_pows, params, ctx.bequest_ref)
        for sid, _, (c, e, _) in specs
    }

    def _pct_vs(base: str) -> dict[str, DecisionSummary]:
        denom = np.maximum(ce_map[base], 1.0)
        return expected_value_comparison(
            {k: 100.0 * (v / denom) for k, v in ce_map.items()}, baseline=base, ci=0.90
        )

    pct_tips, pct_60 = _pct_vs("tips_ladder"), _pct_vs("self_insure_60_40")
    idx_90 = max(0, min(n_years - 1, AGE_90 - params.purchase_age))
    mask_90 = shared_base.death_offsets >= idx_90
    return [
        {
            "strategy_id": sid,
            "label": label,
            "shortfall_prob": round(float(np.mean(sf)), 4),
            "real_income_at_90": _summary_dict(
                summarize_draws(c[mask_90, idx_90] if np.any(mask_90) else c[:, idx_90], ci=0.90), digits=0
            ),
            "realized_utility_gain_vs_tips_pct": _summary_dict(pct_tips[sid]) if sid in pct_tips else None,
            "realized_utility_gain_vs_60_40_pct": _summary_dict(pct_60[sid]) if sid in pct_60 else None,
        }
        for sid, label, (c, _, sf) in specs
    ]


def _score_rows(y_obs: np.ndarray, forecasts: tuple[tuple[str, str, np.ndarray], ...]) -> list[dict[str, Any]]:
    return [
        {
            "model": key,
            "label": label,
            "brier_score": round(brier_score(y_obs, probs), 5),
            "log_loss": round(log_loss(y_obs, probs), 5),
            "mean_predicted": round(float(np.mean(probs)), 4),
            "observed_rate": round(float(np.mean(y_obs)), 4),
        }
        for key, label, probs in forecasts
    ]


def _score_survival_calibration(cfg: ValidationConfig, anchors: MortalityTableAnchors) -> list[dict[str, Any]]:
    """Evaluate out-of-sample Brier score & log loss for age-90 survival across heterogeneous retirees."""
    rng, n = np.random.default_rng(cfg.seed + 101), cfg.cohort_size_scoring
    h_mults = np.clip(np.exp(rng.normal(0.0, 0.25, size=n)), 0.60, 1.70)
    s90 = {s: survival_curve(65, s, anchors=anchors).prob_survive_90 for s in ("unisex", "male", "female")}
    p_true = np.power(np.where(rng.random(n) < HALF, s90["male"], s90["female"]), h_mults)
    p_naive = np.full(n, NAIVE_SURVIVAL_90_GUESS)
    return _score_rows(
        (rng.random(n) < p_true).astype(float),
        (
            ("health_adjusted_actuarial", "Sex & Health-Adjusted Survival Curve", p_true),
            ("general_pop_unisex", "Unisex General-Population Average", np.full(n, s90["unisex"])),
            ("naive_life_expectancy", "Naive Life-Expectancy Cutoff (Age ~84)", p_naive),
        ),
    )


def _simulate_shortfall_cohort(
    rng: np.random.Generator, n: int, cfg: ValidationConfig, anchors: MortalityTableAnchors
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate heterogeneous 60/40 drawdown cohorts for strict train/test shortfall calibration."""
    c_base = survival_curve(65, "unisex", basis="general_pop", anchors=anchors)
    n_years = len(c_base.mid_year_survival)
    w_rates, h_mults = rng.uniform(0.030, 0.062, size=n), rng.uniform(0.65, 1.50, size=n)
    surv_mat = np.power(np.asarray(c_base.survival, dtype=float)[None, :], h_mults[:, None])
    death_offsets = np.sum(surv_mat[:, 1:] > rng.random(n)[:, None], axis=1)
    z1, z2 = rng.standard_normal((n, n_years)), rng.standard_normal((n, n_years))
    z_b = cfg.equity_bond_corr * z1 + np.sqrt(1.0 - cfg.equity_bond_corr**2) * z2
    port_ret = EQUITY_WEIGHT_60_40 * np.clip(
        cfg.equity_real_mean + cfg.equity_real_sd * z1, MIN_ANNUAL_RETURN, 2.0
    ) + BOND_WEIGHT_60_40 * np.clip(cfg.bond_real_mean + cfg.bond_real_sd * z_b, -0.50, 0.80)
    bal, shortfall = np.ones(n, dtype=float), np.zeros(n, dtype=float)
    for t in range(n_years):
        half_g = np.power(1.0 + port_ret[:, t], HALF_YEAR)
        max_draw = bal * half_g
        shortfall = np.where((death_offsets >= t) & (max_draw < w_rates), 1.0, shortfall)
        bal = np.maximum(0.0, (max_draw - w_rates) * half_g)
    features = np.column_stack([np.ones(n), (w_rates - 0.045) / 0.01, h_mults - 1.0])
    exp_r = EQUITY_WEIGHT_60_40 * cfg.equity_real_mean + BOND_WEIGHT_60_40 * cfg.bond_real_mean
    pv_factor = (1.0 - np.power(1.0 + exp_r, -(np.sum(surv_mat[:, 1:], axis=1) + HALF_YEAR))) / exp_r
    return features, shortfall, np.where(w_rates * pv_factor > 1.0, DET_HIGH_PROB, DET_LOW_PROB)


def _score_shortfall_calibration(cfg: ValidationConfig, anchors: MortalityTableAnchors) -> list[dict[str, Any]]:
    """Train/test split out-of-sample proper scoring calibration of portfolio shortfall probabilities."""
    r_tr, r_te = np.random.default_rng(cfg.seed + 201), np.random.default_rng(cfg.seed + 202)
    x_tr, y_tr, _ = _simulate_shortfall_cohort(r_tr, SHORTFALL_SPLIT_N, cfg, anchors)
    x_te, y_te, det_te = _simulate_shortfall_cohort(r_te, SHORTFALL_SPLIT_N, cfg, anchors)

    def _neg_ll(beta: np.ndarray) -> float:
        p = np.clip(expit(x_tr @ beta), 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y_tr * np.log(p) + (1.0 - y_tr) * np.log(1.0 - p)) + 1e-4 * np.sum(beta[1:] ** 2))

    p_cal = np.asarray(expit(x_te @ minimize(_neg_ll, np.zeros(x_tr.shape[1]), method="BFGS").x), dtype=float)
    return _score_rows(
        y_te,
        (
            ("calibrated_joint_model", "Calibrated Joint Longevity + Return Model", p_cal),
            ("constant_base_rate", "Unconditional Cohort Base Rate", np.full_like(y_te, float(np.mean(y_tr)))),
            ("deterministic_mean_return", "Deterministic Mean-Return Calculator", det_te),
        ),
    )


def evaluate_spia_validation(
    baseline_params: SpiaParams,
    *,
    config: ValidationConfig | None = None,
    anchors: MortalityTableAnchors = DEFAULT_MORTALITY_ANCHORS,
) -> dict[str, Any]:
    """Run deterministic Monte Carlo uncertainty & out-of-sample proper scoring validation."""
    cfg = ValidationConfig() if config is None else config
    return {
        "simulation_config": asdict(cfg),
        "strategy_outcomes": _run_mc_strategies(baseline_params, cfg, anchors),
        "survival_calibration": _score_survival_calibration(cfg, anchors),
        "shortfall_calibration": _score_shortfall_calibration(cfg, anchors),
    }
