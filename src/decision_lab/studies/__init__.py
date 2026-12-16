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


STUDIES: tuple[StudySpec, ...] = (
    StudySpec(
        slug="nfl_fourth_down",
        cli_name="nfl",
        title="Weather, Timeouts & NFL 4th-Down Decisions",
        domain="Sequential Decisions & Physics",
        status="published",
        summary=(
            "Weather-adjusted hierarchical Bayesian field goal physics and "
            "option-value timeout pricing across 11 NFL seasons (2016-2026)."
        ),
    ),
)
