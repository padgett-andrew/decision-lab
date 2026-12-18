"""Study 02: Why More Tests Is Bad, Actually — Bayesian screening & asymmetric-cost thresholds."""

from decision_lab.studies.screening_thresholds.calibration import (
    BinormalScenario,
    evaluate_binormal_calibration,
)
from decision_lab.studies.screening_thresholds.export import (
    build_screening_bundle,
    export_screening_bundle,
)
from decision_lab.studies.screening_thresholds.models import (
    CostStructure,
    DiagnosticMetrics,
    RegimeInterval,
    TestOperatingChars,
    TwoStageOperatingChars,
    bivariate_normal_joint_prob,
    compute_diagnostic_metrics,
    expected_loss_all_regimes,
    optimal_regime,
    regime_map_intervals,
    single_test_thresholds,
    two_stage_effective_chars,
)
from decision_lab.studies.screening_thresholds.presets import (
    PRESETS,
    PRESETS_BY_ID,
    ScreeningPreset,
    get_preset,
)

__all__ = [
    "BinormalScenario",
    "CostStructure",
    "DiagnosticMetrics",
    "PRESETS",
    "PRESETS_BY_ID",
    "RegimeInterval",
    "ScreeningPreset",
    "TestOperatingChars",
    "TwoStageOperatingChars",
    "bivariate_normal_joint_prob",
    "build_screening_bundle",
    "compute_diagnostic_metrics",
    "evaluate_binormal_calibration",
    "expected_loss_all_regimes",
    "export_screening_bundle",
    "get_preset",
    "optimal_regime",
    "regime_map_intervals",
    "single_test_thresholds",
    "two_stage_effective_chars",
]
