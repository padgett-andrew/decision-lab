"""Deterministic compact JSON bundle builder for Study 02 (Screening & Decision Thresholds)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from decision_lab.schemas import (
    SCREENING_SCHEMA_VERSION,
    ScreeningWebBundle,
    write_validated_bundle,
)
from decision_lab.studies.screening_thresholds.calibration import evaluate_binormal_calibration
from decision_lab.studies.screening_thresholds.models import (
    DiagnosticMetrics,
    compute_diagnostic_metrics,
    expected_loss_all_regimes,
    optimal_regime,
    regime_map_intervals,
    single_test_thresholds,
    two_stage_effective_chars,
)
from decision_lab.studies.screening_thresholds.presets import (
    METHODOLOGY_CITATIONS,
    PRESETS,
    Citation,
    ScreeningPreset,
)

COHORT_SIZE = 1000.0
RHO_GRID: tuple[float, ...] = tuple(round(0.05 * k, 2) for k in range(11))


def _citation_dict(c: Citation) -> dict[str, str]:
    out: dict[str, str] = {"id": c.id, "short": c.short, "full": c.full}
    if c.url:
        out["url"] = c.url
    return out


def _collect_all_citations() -> list[dict[str, str]]:
    """Deduplicate methodology and preset citations in stable declaration order."""
    seen: set[str] = set()
    items: list[dict[str, str]] = []
    for c in METHODOLOGY_CITATIONS:
        if c.id not in seen:
            seen.add(c.id)
            items.append(_citation_dict(c))
    for preset in PRESETS:
        for c in preset.citations:
            if c.id not in seen:
                seen.add(c.id)
                items.append(_citation_dict(c))
    return items


def _metrics_dict(m: DiagnosticMetrics) -> dict[str, float | None]:
    return {
        "tp": round(m.tp, 2),
        "fp": round(m.fp, 2),
        "fn": round(m.fn, 2),
        "tn": round(m.tn, 2),
        "flagged": round(m.flagged, 2),
        "ppv": round(m.ppv, 4),
        "npv": round(m.npv, 4),
        "fdr": round(m.fdr, 4),
        "for_rate": round(m.for_rate, 4),
        "lr_pos": round(m.lr_pos, 2),
        "lr_neg": round(m.lr_neg, 4),
        "fp_per_tp": round(m.fp_per_tp, 2) if m.fp_per_tp is not None else None,
    }


def _build_preset_entry(preset: ScreeningPreset) -> dict[str, Any]:
    p = preset.prevalence
    m_single = compute_diagnostic_metrics(
        p, preset.test1.sensitivity, preset.test1.specificity, cohort_size=COHORT_SIZE
    )
    two_indep = two_stage_effective_chars(preset.test1, preset.test2, rho=0.0)
    m_two_indep = compute_diagnostic_metrics(
        p,
        two_indep.effective_sensitivity,
        two_indep.effective_specificity,
        cohort_size=COHORT_SIZE,
        fpr=two_indep.joint_fpr,
    )
    two_def = two_stage_effective_chars(preset.test1, preset.test2, rho=preset.default_rho)
    m_two_def = compute_diagnostic_metrics(
        p,
        two_def.effective_sensitivity,
        two_def.effective_specificity,
        cohort_size=COHORT_SIZE,
        fpr=two_def.joint_fpr,
    )

    losses_indep = expected_loss_all_regimes(p, preset.test1, preset.test2, preset.costs, rho=0.0)
    losses_def = expected_loss_all_regimes(p, preset.test1, preset.test2, preset.costs, rho=preset.default_rho)
    p_test, p_star, p_treat = single_test_thresholds(preset.test1, preset.costs)

    intervals_def = [
        {"regime": iv.regime, "p_min": round(iv.p_min, 5), "p_max": round(iv.p_max, 5)}
        for iv in regime_map_intervals(preset.test1, preset.test2, preset.costs, rho=preset.default_rho)
    ]

    return {
        "id": preset.id,
        "name": preset.name,
        "short_name": preset.short_name,
        "domain": preset.domain,
        "tagline": preset.tagline,
        "summary": preset.summary,
        "cost_unit": preset.cost_unit,
        "cost_unit_detail": preset.cost_unit_detail,
        "test1_label": preset.test1_label,
        "test2_label": preset.test2_label,
        "intervention_label": preset.intervention_label,
        "parameters": {
            "prevalence": preset.prevalence,
            "test1": {
                "sensitivity": preset.test1.sensitivity,
                "specificity": preset.test1.specificity,
                "cost": preset.test1.cost,
            },
            "test2": {
                "sensitivity": preset.test2.sensitivity,
                "specificity": preset.test2.specificity,
                "cost": preset.test2.cost,
            },
            "costs": {
                "fp_cost": preset.costs.fp_cost,
                "fn_cost": preset.costs.fn_cost,
            },
            "default_rho": preset.default_rho,
        },
        "citation_ids": [c.id for c in preset.citations],
        "cohort_1000": {
            "expected_positives": round(COHORT_SIZE * p, 2),
            "expected_negatives": round(COHORT_SIZE * (1.0 - p), 2),
            "single_test": _metrics_dict(m_single),
            "two_stage_independent": {
                **_metrics_dict(m_two_indep),
                "eff_se": round(two_indep.effective_sensitivity, 4),
                "eff_sp": round(two_indep.effective_specificity, 5),
            },
            "two_stage_default_rho": {
                **_metrics_dict(m_two_def),
                "rho": preset.default_rho,
                "eff_se": round(two_def.effective_sensitivity, 4),
                "eff_sp": round(two_def.effective_specificity, 5),
            },
        },
        "regimes": {
            "p_star": round(p_star, 5),
            "p_test_single": round(p_test, 5),
            "p_treat_single": round(p_treat, 5),
            "expected_loss": {
                "never_test": round(losses_indep["never_test"], 5),
                "always_intervene": round(losses_indep["always_intervene"], 5),
                "single_test": round(losses_indep["single_test"], 5),
                "two_stage_independent": round(losses_indep["two_stage_confirm"], 5),
                "two_stage_default_rho": round(losses_def["two_stage_confirm"], 5),
            },
            "optimal_regime_independent": optimal_regime(losses_indep),
            "optimal_regime_default_rho": optimal_regime(losses_def),
            "single_vs_never_delta": round(losses_indep["single_test"] - losses_indep["never_test"], 5),
            "two_stage_savings_independent": round(
                losses_indep["single_test"] - losses_indep["two_stage_confirm"], 5
            ),
            "two_stage_savings_default_rho": round(losses_def["single_test"] - losses_def["two_stage_confirm"], 5),
            "intervals_default_rho": intervals_def,
        },
    }


def _build_prevalence_curves() -> dict[str, Any]:
    """Compute log-spaced prevalence PPV & expected-loss curves for all presets."""
    p_grid = [round(float(v), 5) for v in np.geomspace(0.0005, 0.50, 17)]
    by_preset: dict[str, dict[str, Any]] = {}
    for preset in PRESETS:
        two_indep = two_stage_effective_chars(preset.test1, preset.test2, rho=0.0)
        two_def = two_stage_effective_chars(preset.test1, preset.test2, rho=preset.default_rho)
        ppv_single: list[float] = []
        ppv_two_indep: list[float] = []
        ppv_two_rho: list[float] = []
        loss_never: list[float] = []
        loss_always: list[float] = []
        loss_single: list[float] = []
        loss_two_rho: list[float] = []
        opt_regimes: list[str] = []

        for p in p_grid:
            m1 = compute_diagnostic_metrics(p, preset.test1.sensitivity, preset.test1.specificity)
            m2i = compute_diagnostic_metrics(
                p,
                two_indep.effective_sensitivity,
                two_indep.effective_specificity,
                fpr=two_indep.joint_fpr,
            )
            m2r = compute_diagnostic_metrics(
                p,
                two_def.effective_sensitivity,
                two_def.effective_specificity,
                fpr=two_def.joint_fpr,
            )
            losses = expected_loss_all_regimes(p, preset.test1, preset.test2, preset.costs, rho=preset.default_rho)
            ppv_single.append(round(m1.ppv, 4))
            ppv_two_indep.append(round(m2i.ppv, 4))
            ppv_two_rho.append(round(m2r.ppv, 4))
            loss_never.append(round(losses["never_test"], 4))
            loss_always.append(round(losses["always_intervene"], 4))
            loss_single.append(round(losses["single_test"], 4))
            loss_two_rho.append(round(losses["two_stage_confirm"], 4))
            opt_regimes.append(optimal_regime(losses))

        by_preset[preset.id] = {
            "ppv_single": ppv_single,
            "ppv_two_stage_indep": ppv_two_indep,
            "ppv_two_stage_rho": ppv_two_rho,
            "loss_never": loss_never,
            "loss_always": loss_always,
            "loss_single": loss_single,
            "loss_two_stage_rho": loss_two_rho,
            "optimal_regime": opt_regimes,
        }

    return {"prevalence_grid": p_grid, "by_preset": by_preset}


def _build_rho_attenuation_table() -> dict[str, Any]:
    """11-point rho attenuation table (columnar) across all presets."""
    by_preset: dict[str, dict[str, Any]] = {}
    for preset in PRESETS:
        p = preset.prevalence
        eff_se: list[float] = []
        eff_sp: list[float] = []
        ppv_arr: list[float] = []
        fp_arr: list[float] = []
        loss_arr: list[float] = []
        gain_arr: list[float] = []
        opt_arr: list[str] = []
        for rho in RHO_GRID:
            two = two_stage_effective_chars(preset.test1, preset.test2, rho=rho)
            m = compute_diagnostic_metrics(
                p,
                two.effective_sensitivity,
                two.effective_specificity,
                cohort_size=COHORT_SIZE,
                fpr=two.joint_fpr,
            )
            losses = expected_loss_all_regimes(p, preset.test1, preset.test2, preset.costs, rho=rho)
            eff_se.append(round(two.effective_sensitivity, 4))
            eff_sp.append(round(two.effective_specificity, 5))
            ppv_arr.append(round(m.ppv, 4))
            fp_arr.append(round(m.fp, 2))
            loss_arr.append(round(losses["two_stage_confirm"], 5))
            gain_arr.append(round(losses["single_test"] - losses["two_stage_confirm"], 5))
            opt_arr.append(optimal_regime(losses))
        by_preset[preset.id] = {
            "eff_se": eff_se,
            "eff_sp": eff_sp,
            "ppv": ppv_arr,
            "fp_1000": fp_arr,
            "loss_two_stage": loss_arr,
            "net_gain_vs_single": gain_arr,
            "optimal": opt_arr,
        }
    return {"rho_grid": list(RHO_GRID), "by_preset": by_preset}


def build_screening_bundle(*, generated_utc: str | None = None) -> dict[str, Any]:
    """Assemble and contract-validate the complete, deterministic Study 02 JSON payload (< 50 KB)."""
    timestamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ") if generated_utc is None else generated_utc
    payload: dict[str, Any] = {
        "meta": {
            "study_slug": "screening_thresholds",
            "title": "Why More Tests Is Bad, Actually",
            "subtitle": ("Base rates, asymmetric error costs, and why correlated tests erode confirmatory value."),
            "schema_version": SCREENING_SCHEMA_VERSION,
            "generated_utc": timestamp,
            "cohort_size": int(COHORT_SIZE),
            "rho_grid": list(RHO_GRID),
            "methodology": {
                "bayes_formula": "PPV = (p * Se) / (p * Se + (1 - p) * (1 - Sp))",
                "decision_threshold": "p* = c_FP / (c_FP + c_FN)",
                "regimes": [
                    "never_test",
                    "always_intervene",
                    "single_test",
                    "two_stage_confirm",
                ],
                "dependence_model": (
                    "Gaussian copula via Plackett's identity (32-point Gauss-Legendre quadrature) "
                    "on latent conditional test scores (Z1, Z2) | D ~ N(0, [[1, rho], [rho, 1]])."
                ),
                "calibration_model": (
                    "Symmetric binormal ROC score simulator (AUC = 0.90, p = 0.01, c_FP = 1, "
                    "c_FN = 20) evaluated with proper scoring rules (Brier score, log loss) and "
                    "paired multinomial bootstrap expected-value intervals."
                ),
            },
            "methodology_citation_ids": [c.id for c in METHODOLOGY_CITATIONS],
            "citations": _collect_all_citations(),
        },
        "presets": [_build_preset_entry(preset) for preset in PRESETS],
        "prevalence_curves": _build_prevalence_curves(),
        "rho_attenuation": _build_rho_attenuation_table(),
        "binormal_calibration": evaluate_binormal_calibration(),
    }
    ScreeningWebBundle.model_validate(payload)
    return payload


def export_screening_bundle(out_path: Path, *, generated_utc: str | None = None) -> Path:
    """Write the deterministic Study 02 JSON bundle atomically via shared strict serializer."""
    payload = build_screening_bundle(generated_utc=generated_utc)
    write_validated_bundle(ScreeningWebBundle, payload, out_path)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Exported screening bundle -> {out_path} ({size_kb:.1f} KB)")
    return out_path
