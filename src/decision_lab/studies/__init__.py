"""Registry of self-contained decision & policy studies in Decision Lab."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StudySpec:
    """Metadata describing a quantitative decision or policy study."""

    slug: str
    cli_name: str
    title: str
    domain: str
    status: str
    summary: str
    engine: str = "python"


STUDIES: tuple[StudySpec, ...] = (
    StudySpec(
        slug="nfl_fourth_down",
        cli_name="nfl",
        title="Weather, Timeouts & NFL 4th-Down Decisions",
        domain="Sequential Decisions & Physics",
        status="published",
        engine="python+wasm",
        summary=(
            "Weather-adjusted hierarchical Bayesian field goal physics and "
            "option-value timeout pricing across 11 NFL seasons (2016-2026)."
        ),
    ),
    StudySpec(
        slug="screening_thresholds",
        cli_name="screening",
        title="Why More Tests Is Bad, Actually",
        domain="Bayesian Screening & Asymmetric Costs",
        status="published",
        engine="python+wasm",
        summary=(
            "Base-rate illusions, asymmetric error thresholds, correlated two-stage "
            "testing, and proper probabilistic calibration across clinical, FinTech, and AI evals."
        ),
    ),
    StudySpec(
        slug="spia_annuities",
        cli_name="spia",
        title="Why Almost Nobody Buys Annuities",
        domain="Longevity Insurance & Public Finance",
        status="published",
        engine="rust/wasm",
        summary=(
            "Mortality credits, adverse selection, Social Security delay bridges, "
            "tax asset location, and lifecycle CRRA/AEW optimality (via `decision-engine-cli`)."
        ),
    ),
)

PYTHON_STUDIES: tuple[StudySpec, ...] = tuple(s for s in STUDIES if "python" in s.engine)
