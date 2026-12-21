"""Study 03: Why Almost Nobody Buys Annuities — SPIAs, mortality credits, and adverse selection."""

from decision_lab.studies.spia_annuities.export import build_spia_bundle, export_spia_bundle
from decision_lab.studies.spia_annuities.lifecycle import (
    LifecycleContext,
    OptimalAnnuitizationResult,
    PathResult,
    build_lifecycle_context,
    crra_utility,
    optimize_annuitization,
)
from decision_lab.studies.spia_annuities.models import (
    SpiaParams,
    SpiaPricingResult,
    annuity_pv_factor,
    effective_cola_rate,
    price_spia,
    real_payout_path_per_dollar,
    tips_ladder_pv_factor,
)
from decision_lab.studies.spia_annuities.mortality import (
    DEFAULT_MORTALITY_ANCHORS,
    MortalityTableAnchors,
    SurvivalCurve,
    annual_qx_at_age,
    survival_curve,
    survival_prob_at_age,
)
from decision_lab.studies.spia_annuities.presets import PRESETS, PRESETS_BY_ID, SpiaPreset, get_preset
from decision_lab.studies.spia_annuities.social_security import (
    SocialSecurityBridgeResult,
    SocialSecurityClaimOptionResult,
    evaluate_social_security_bridge,
)
from decision_lab.studies.spia_annuities.strategies import (
    HEALTH_SWEEP_GRID,
    AgeTrajectory,
    HealthSweepResult,
    StrategyOutcome,
    WaterfallStepResult,
    build_health_sweep,
    build_puzzle_waterfall,
    evaluate_four_strategies,
)
from decision_lab.studies.spia_annuities.validation import ValidationConfig, evaluate_spia_validation

__all__ = [
    "AgeTrajectory",
    "DEFAULT_MORTALITY_ANCHORS",
    "HEALTH_SWEEP_GRID",
    "HealthSweepResult",
    "LifecycleContext",
    "MortalityTableAnchors",
    "OptimalAnnuitizationResult",
    "PRESETS",
    "PRESETS_BY_ID",
    "PathResult",
    "SocialSecurityBridgeResult",
    "SocialSecurityClaimOptionResult",
    "SpiaParams",
    "SpiaPreset",
    "SpiaPricingResult",
    "StrategyOutcome",
    "SurvivalCurve",
    "ValidationConfig",
    "WaterfallStepResult",
    "annual_qx_at_age",
    "annuity_pv_factor",
    "build_health_sweep",
    "build_lifecycle_context",
    "build_puzzle_waterfall",
    "build_spia_bundle",
    "crra_utility",
    "effective_cola_rate",
    "evaluate_four_strategies",
    "evaluate_social_security_bridge",
    "evaluate_spia_validation",
    "export_spia_bundle",
    "get_preset",
    "optimize_annuitization",
    "price_spia",
    "real_payout_path_per_dollar",
    "survival_curve",
    "survival_prob_at_age",
    "tips_ladder_pv_factor",
]
