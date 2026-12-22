"""Deterministic compact JSON bundle builder for Study 03 (SPIAs & The Annuity Puzzle)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from decision_lab.schemas import (
    SPIA_SCHEMA_VERSION,
    SpiaWebBundle,
    write_validated_bundle,
)
from decision_lab.studies.spia_annuities.bridge import evaluate_early_retirement_bridge
from decision_lab.studies.spia_annuities.citations import (
    ALL_CITATIONS,
    METHODOLOGY_CITATIONS,
    Citation,
)
from decision_lab.studies.spia_annuities.models import price_spia
from decision_lab.studies.spia_annuities.mortality import DEFAULT_MORTALITY_ANCHORS
from decision_lab.studies.spia_annuities.presets import PRESETS, SpiaPreset, get_preset
from decision_lab.studies.spia_annuities.product_landscape import build_product_landscape
from decision_lab.studies.spia_annuities.social_security import evaluate_social_security_bridge
from decision_lab.studies.spia_annuities.strategies import evaluate_strategies
from decision_lab.studies.spia_annuities.sweeps import (
    HEALTH_SWEEP_GRID,
    build_asset_location_comparison,
    build_health_sweep,
    build_puzzle_waterfall,
)
from decision_lab.studies.spia_annuities.validation import evaluate_spia_validation


def _citation_dict(c: Citation) -> dict[str, str]:
    out: dict[str, str] = {"id": c.id, "short": c.short, "full": c.full}
    if c.url:
        out["url"] = c.url
    return out


def _collect_all_citations() -> list[dict[str, str]]:
    """Deduplicate all methodology and preset citations in stable declaration order."""
    seen: set[str] = set()
    items: list[dict[str, str]] = []
    for c in ALL_CITATIONS:
        if c.id not in seen:
            seen.add(c.id)
            items.append(_citation_dict(c))
    for preset in PRESETS:
        for c in preset.citations:
            if c.id not in seen:
                seen.add(c.id)
                items.append(_citation_dict(c))
    return items


def _build_preset_entry(preset: SpiaPreset) -> dict[str, Any]:
    p = preset.parameters
    pr = price_spia(p)
    opt, strategies, traj = evaluate_strategies(p, pricing=pr)
    traj_dict: dict[str, Any] = {
        "ages": list(traj.ages),
        "survival_buyer": [round(v, 3) for v in traj.survival_buyer],
        "survival_general_pop": [round(v, 3) for v in traj.survival_general_pop],
        "income_tips_ladder": [round(v) for v in traj.income_tips_ladder],
        "income_optimal_spia": [round(v) for v in traj.income_optimal_spia],
        "income_full_spia": [round(v) for v in traj.income_full_spia],
        "income_ss_floor": [round(v) for v in traj.income_ss_floor],
    }
    if traj.income_pre_ss_bridge is not None:
        traj_dict["income_pre_ss_bridge"] = [round(v) for v in traj.income_pre_ss_bridge]

    return {
        "id": preset.id,
        "name": preset.name,
        "short_name": preset.short_name,
        "tagline": preset.tagline,
        "summary": preset.summary,
        "parameters": {
            "purchase_age": p.purchase_age,
            "sex": p.sex,
            "wealth": round(p.wealth),
            "traditional_balance": round(p.traditional_balance),
            "taxable_balance": round(p.taxable_balance),
            "roth_balance": round(p.roth_balance),
            "target_annual_spending": round(p.target_annual_spending),
            "ss_annual_real": round(p.ss_annual_real),
            "ss_start_age": p.ss_start_age,
            "real_rate": p.real_rate,
            "inflation_rate": p.inflation_rate,
            "insurer_load": p.insurer_load,
            "cola_mode": p.cola_mode,
            "period_certain_years": p.period_certain_years,
            "health_multiplier": p.health_multiplier,
            "risk_aversion": p.risk_aversion,
            "bequest_strength": p.bequest_strength,
            "ltc_shock_prob": p.ltc_shock_prob,
            "ltc_shock_cost": round(p.ltc_shock_cost),
            "planning_age": p.planning_age,
            "marginal_tax_rate": p.marginal_tax_rate,
            "embedded_gain_share": p.embedded_gain_share,
        },
        "citation_ids": [c.id for c in preset.citations],
        "pricing": {
            "fair_payout_rate_general_pop": round(pr.fair_payout_rate_general_pop, 5),
            "fair_payout_rate_annuitant": round(pr.fair_payout_rate_annuitant, 5),
            "market_payout_rate": round(pr.market_payout_rate, 5),
            "annual_initial_income_per_100k": round(pr.annual_initial_income_per_100k, 1),
            "tips_ladder_payout_rate": round(pr.tips_ladder_payout_rate, 5),
            "mortality_credit_rate_boost": round(pr.mortality_credit_rate_boost, 5),
            "mortality_credit_annual_dollars": round(pr.mortality_credit_annual_dollars),
            "mwr_actuarially_fair": round(pr.mwr_actuarially_fair, 4),
            "mwr_annuitant": round(pr.mwr_annuitant, 4),
            "mwr_general_pop": round(pr.mwr_general_pop, 4),
            "mwr_buyer": round(pr.mwr_buyer, 4),
            "load_wedge": round(pr.load_wedge, 4),
            "adverse_selection_wedge": round(pr.adverse_selection_wedge, 4),
            "health_selection_edge": round(pr.health_selection_edge, 4),
            "breakeven_real_age": round(pr.breakeven_real_age, 2),
            "breakeven_pv_age": round(pr.breakeven_pv_age, 2),
            "prob_beat_breakeven_pv": round(pr.prob_beat_breakeven_pv, 4),
            "life_expectancy_buyer": round(pr.life_expectancy_buyer, 2),
            "life_expectancy_general_pop": round(pr.life_expectancy_general_pop, 2),
            "life_expectancy_annuitant": round(pr.life_expectancy_annuitant, 2),
            "prob_survive_85": round(pr.prob_survive_85, 4),
            "prob_survive_90": round(pr.prob_survive_90, 4),
            "prob_survive_95": round(pr.prob_survive_95, 4),
            "after_tax_mwr_buyer": round(pr.after_tax_mwr_buyer, 4),
            "exclusion_ratio": round(pr.exclusion_ratio, 4),
            "basis_recovery_years": pr.basis_recovery_years,
            "upfront_tax_rate": round(pr.upfront_tax_rate, 4),
            "ltcg_rate": round(pr.ltcg_rate, 4),
            "tax_summary_note": pr.tax_summary_note,
        },
        "optimal": {
            "optimal_annuity_share": round(opt.optimal_annuity_share, 4),
            "optimal_reserve_share": round(opt.optimal_reserve_share, 4),
            "optimal_drawdown_share": round(opt.optimal_drawdown_share, 4),
            "annuity_traditional_dollars": round(opt.annuity_traditional_dollars),
            "annuity_taxable_dollars": round(opt.annuity_taxable_dollars),
            "annuity_roth_dollars": round(opt.annuity_roth_dollars),
            "effective_after_tax_mwr": round(opt.effective_after_tax_mwr, 4),
            "liquid_equity_weight": round(opt.liquid_equity_weight, 4),
            "liquid_ce_real_return": round(opt.liquid_ce_real_return, 5),
            "upfront_tax_cost_dollars": round(opt.upfront_tax_cost_dollars),
            "initial_after_tax_spia_income": round(opt.initial_after_tax_spia_income),
            "initial_after_tax_guaranteed_income": round(opt.initial_after_tax_guaranteed_income),
            "aew_optimal": round(opt.aew_optimal, 4),
            "aew_full_spia": round(opt.aew_full_spia, 4),
            "welfare_gain_dollars": round(opt.welfare_gain_dollars),
            "guaranteed_floor_share_at_85": round(opt.guaranteed_floor_share_at_85, 4),
        },
        "strategies": [
            {
                "strategy_id": s.strategy_id,
                "label": s.label,
                "annuity_share": round(s.annuity_share, 4),
                "initial_annual_real_income": round(s.initial_annual_real_income),
                "income_at_85_real": round(s.income_at_85_real),
                "income_at_95_real": round(s.income_at_95_real),
                "expected_real_bequest": round(s.expected_real_bequest),
                "liquidity_at_age_80": round(s.liquidity_at_age_80),
                "aew": round(s.aew, 4),
                "shortfall_age": s.shortfall_age,
            }
            for s in strategies
        ],
        "trajectory": traj_dict,
    }


def _build_social_security_section() -> dict[str, Any]:
    ss = evaluate_social_security_bridge(
        pia_annual_real=30_000.0, real_rate=0.02, inflation_rate=0.0225, insurer_load=0.05
    )
    return {
        "pia_annual_real": round(ss.pia_annual_real),
        "real_rate": ss.real_rate,
        "insurer_load": ss.insurer_load,
        "claiming_options": [
            {
                "claim_age": opt.claim_age,
                "benefit_factor": opt.benefit_factor,
                "annual_real_benefit": round(opt.annual_real_benefit),
                "pv_at_62_general_pop": round(opt.pv_at_62_general_pop),
                "pv_at_62_healthy": round(opt.pv_at_62_healthy),
                "pv_at_62_female": round(opt.pv_at_62_female),
                "cumulative_real_at_85": round(opt.cumulative_real_at_85),
                "cumulative_real_at_90": round(opt.cumulative_real_at_90),
            }
            for opt in ss.claiming_options
        ],
        "bridge_67_to_70": {
            "bridge_tips_cost_at_67": round(ss.bridge_tips_cost_at_67),
            "extra_annual_real_benefit": round(ss.extra_annual_real_benefit),
            "implied_real_payout_rate_on_bridge_67": round(ss.implied_real_payout_rate_on_bridge_67, 5),
            "implied_immediate_real_payout_rate_at_70": round(ss.implied_immediate_real_payout_rate_at_70, 5),
            "private_real_spia_payout_rate_at_70": round(ss.private_real_spia_payout_rate_at_70, 5),
            "private_nominal_spia_payout_rate_at_70": round(ss.private_nominal_spia_payout_rate_at_70, 5),
            "mwr_delay_general_pop": round(ss.mwr_delay_general_pop, 4),
            "mwr_delay_healthy": round(ss.mwr_delay_healthy, 4),
            "mwr_delay_female": round(ss.mwr_delay_female, 4),
            "mwr_private_real_spia_general_pop": round(ss.mwr_private_real_spia_general_pop, 4),
            "mwr_private_real_spia_healthy": round(ss.mwr_private_real_spia_healthy, 4),
            "breakeven_age_real": round(ss.breakeven_age_real, 2),
            "breakeven_age_pv": round(ss.breakeven_age_pv, 2),
        },
    }


def _build_early_retirement_bridge_section() -> dict[str, Any]:
    early_preset = get_preset("early_retiree_50")
    br = evaluate_early_retirement_bridge(early_preset.parameters)
    if br is None:
        raise ValueError("early_retiree_50 must have purchase_age < ss_start_age")
    return {
        "preset_id": early_preset.id,
        "purchase_age": br.purchase_age,
        "ss_start_age": br.ss_start_age,
        "bridge_years": br.bridge_years,
        "bridge_annual_real": round(br.bridge_annual_real),
        "tips_bridge_cost": round(br.tips_bridge_cost),
        "tips_bridge_payout_rate": round(br.tips_bridge_payout_rate, 6),
        "period_certain_spia_cost": round(br.period_certain_spia_cost),
        "period_certain_payout_rate": round(br.period_certain_payout_rate, 6),
        "period_certain_cost_diff": round(br.period_certain_cost_diff),
        "period_certain_mortality_credit_bps": round(br.period_certain_mortality_credit_bps, 2),
        "temp_life_gross_payout_rate": round(br.temp_life_gross_payout_rate, 6),
        "temp_life_net_payout_rate": round(br.temp_life_net_payout_rate, 6),
        "temp_life_mortality_credit_bps": round(br.temp_life_mortality_credit_bps, 1),
        "temp_life_cum_mortality_prob": round(br.temp_life_cum_mortality_prob, 4),
        "remaining_investable_wealth": round(br.remaining_investable_wealth),
        "bridge_share_of_wealth": round(br.bridge_share_of_wealth, 4),
    }


def _build_asset_location_section() -> dict[str, Any]:
    baseline = get_preset("healthy_retiree_65")
    alc = build_asset_location_comparison(baseline.parameters, preset_id=baseline.id)
    return {
        "preset_id": alc.preset_id,
        "marginal_tax_rate": alc.marginal_tax_rate,
        "ltcg_rate": alc.ltcg_rate,
        "embedded_gain_share": alc.embedded_gain_share,
        "qlac_limit_2026": round(alc.qlac_limit_2026),
        "qlac_limit_2027": round(alc.qlac_limit_2027),
        "rmd_start_age": alc.rmd_start_age,
        "accounts": [
            {
                "account_type": row.account_type,
                "label": row.label,
                "priority_rank": row.priority_rank,
                "priority_verdict": row.priority_verdict,
                "upfront_tax_rate": round(row.upfront_tax_rate, 4),
                "upfront_tax_per_100k": round(row.upfront_tax_per_100k),
                "upfront_tax_cost_dollars": round(row.upfront_tax_cost_dollars),
                "exclusion_ratio": round(row.exclusion_ratio, 4),
                "basis_recovery_years": row.basis_recovery_years,
                "after_tax_mwr_buyer": round(row.after_tax_mwr_buyer, 4),
                "optimal_annuity_share": round(row.optimal_annuity_share, 4),
                "optimal_reserve_share": round(row.optimal_reserve_share, 4),
                "optimal_drawdown_share": round(row.optimal_drawdown_share, 4),
                "aew_optimal": round(row.aew_optimal, 4),
                "aew_full_spia": round(row.aew_full_spia, 4),
                "initial_after_tax_guaranteed_income": round(row.initial_after_tax_guaranteed_income),
                "expected_after_tax_bequest": round(row.expected_after_tax_bequest),
                "tax_treatment_summary": row.tax_treatment_summary,
                "asset_location_note": row.asset_location_note,
            }
            for row in alc.accounts
        ],
        "citation_ids": list(alc.citation_ids),
    }


def _build_health_sweep_section() -> dict[str, Any]:
    by_preset: dict[str, dict[str, list[float]]] = {}
    for preset in PRESETS:
        sw = build_health_sweep(preset.parameters, grid=HEALTH_SWEEP_GRID)
        by_preset[preset.id] = {
            "mwr_buyer": [round(v, 4) for v in sw.mwr_buyer],
            "optimal_annuity_share": [round(v, 4) for v in sw.optimal_annuity_share],
            "aew_optimal": [round(v, 4) for v in sw.aew_optimal],
            "life_expectancy": [round(v, 2) for v in sw.life_expectancy],
            "breakeven_pv_age": [round(v, 2) for v in sw.breakeven_pv_age],
        }
    return {"health_multiplier_grid": list(HEALTH_SWEEP_GRID), "by_preset": by_preset}


def build_spia_bundle(*, generated_utc: str | None = None) -> dict[str, Any]:
    """Assemble and contract-validate the complete deterministic Study 03 JSON bundle (< 76 KB)."""
    timestamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ") if generated_utc is None else generated_utc
    anc = DEFAULT_MORTALITY_ANCHORS
    baseline_preset = get_preset("healthy_retiree_65")

    payload: dict[str, Any] = {
        "meta": {
            "study_slug": "spia_annuities",
            "title": "Why Almost Nobody Buys Annuities",
            "subtitle": (
                "Mortality credits, adverse selection, Social Security as a public SPIA, "
                "liquid stock-bond portfolios, tax location, and why rational retirees stop short."
            ),
            "domain": "Longevity Insurance & Public Finance",
            "schema_version": SPIA_SCHEMA_VERSION,
            "generated_utc": timestamp,
            "methodology": {
                "mortality_model": (
                    "Piecewise log-linear Gompertz interpolation across 16 5-year anchors (ages 40–115) "
                    "from SSA 2023 Period Life Tables and SOA 2012 IAM Basic tables, scaled via "
                    "proportional hazards q' = 1 - (1 - q)^h over [0.25, 3.50]."
                ),
                "pricing_model": (
                    "Mid-year actuarial PV discounting at real TIPS rate r_real with Fisher COLA "
                    "((1+cola)/(1+pi))^t, period-certain guarantees, pre-SS bridge pricing, and load."
                ),
                "mwr_decomposition": (
                    "Exact additive MWR bridge (1.000 + load + adverse selection + health edge = MWR_buyer), "
                    "adjusted for upfront LTCG tax and IRC §72(b) exclusion ratios."
                ),
                "social_security_model": (
                    "Statutory SSA 1960+ rules (FRA 67, -30% at 62, +8%/yr real DRC to 124% at 70) "
                    "with time-varying SS start age (62–70) and pre-SS early-retirement bridges."
                ),
                "utility_model": (
                    "Target-anchored two-curvature CRRA utility (linear limit at gamma = 0), Merton (1969) "
                    "liquid stock-bond sleeve w_eq = min(1, 0.045 / (gamma * 0.16^2)), Yaari-Merton Euler "
                    "drawdown, warm-glow bequests, HHS ASPE care bills, and 3-state inflation risk."
                ),
                "tax_model": (
                    "Traditional IRA ($0 upfront tax, ordinary income, age-73 RMDs, $210k 2026 / $220k "
                    "2027 QLAC limits), Taxable brokerage (upfront LTCG tax, IRC §72(b) exclusion ratio, "
                    "dividend/bond drag, IRC §1014 basis step-up), and Roth IRA (0% tax, no RMDs)."
                ),
                "validation_model": (
                    "2,000-draw paired longevity + equity/bond + AR(1) CPI after-tax Monte Carlo with "
                    "90% credible intervals plus out-of-sample Brier and log-loss calibration."
                ),
            },
            "mortality_table_anchors": {
                "source_label": anc.source_label,
                "terminal_age": anc.terminal_age,
                "anchor_ages": list(anc.anchor_ages),
                "male_qx": list(anc.male_qx),
                "female_qx": list(anc.female_qx),
                "annuitant_male_qx": list(anc.annuitant_male_qx),
                "annuitant_female_qx": list(anc.annuitant_female_qx),
            },
            "methodology_citation_ids": [c.id for c in METHODOLOGY_CITATIONS],
            "citations": _collect_all_citations(),
        },
        "presets": [_build_preset_entry(preset) for preset in PRESETS],
        "puzzle_waterfall": [
            {
                "step_id": step.step_id,
                "label": step.label,
                "friction_added": step.friction_added,
                "optimal_annuity_share": round(step.optimal_annuity_share, 4),
                "delta_share": round(step.delta_share, 4),
                "aew": round(step.aew, 4),
                "mwr_buyer": round(step.mwr_buyer, 4),
                "is_empirical_benchmark": step.is_empirical_benchmark,
            }
            for step in build_puzzle_waterfall()
        ],
        "social_security_bridge": _build_social_security_section(),
        "early_retirement_bridge": _build_early_retirement_bridge_section(),
        "asset_location_comparison": _build_asset_location_section(),
        "health_sweep": _build_health_sweep_section(),
        "validation": evaluate_spia_validation(baseline_preset.parameters),
        "product_landscape": build_product_landscape(),
    }
    SpiaWebBundle.model_validate(payload)
    return payload


def export_spia_bundle(out_path: Path, *, generated_utc: str | None = None) -> Path:
    """Write the deterministic Study 03 JSON bundle atomically via shared strict serializer."""
    payload = build_spia_bundle(generated_utc=generated_utc)
    write_validated_bundle(SpiaWebBundle, payload, out_path)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Exported SPIA bundle -> {out_path} ({size_kb:.1f} KB)")
    return out_path
