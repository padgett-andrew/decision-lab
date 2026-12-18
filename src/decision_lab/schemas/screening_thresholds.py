"""Pydantic v2 contract schema for Study 02 (Screening & Decision Thresholds) web JSON bundle."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SCREENING_SCHEMA_VERSION = "1.0.0"
SCREENING_SCHEMA_ID = "https://apadgett.com/schemas/decision-lab/screening-thresholds.v1.schema.json"
SCREENING_SCHEMA_FILENAME = "screening-thresholds.v1.schema.json"

RegimeId = Literal["never_test", "always_intervene", "single_test", "two_stage_confirm"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CitationEntry(_StrictModel):
    id: str
    short: str
    full: str
    url: str | None = None


class ScreeningMethodology(_StrictModel):
    bayes_formula: str
    decision_threshold: str
    regimes: list[RegimeId]
    dependence_model: str
    calibration_model: str


class ScreeningBundleMeta(_StrictModel):
    study_slug: Literal["screening_thresholds"]
    title: str
    subtitle: str
    schema_version: Literal["1.0.0"]
    cohort_size: int = Field(gt=0)
    rho_grid: list[float] = Field(min_length=2)
    methodology: ScreeningMethodology
    methodology_citation_ids: list[str]
    citations: list[CitationEntry]


class TestOperatingParams(_StrictModel):
    sensitivity: float = Field(gt=0.0, lt=1.0)
    specificity: float = Field(gt=0.0, lt=1.0)
    cost: float = Field(ge=0.0)


class CostParams(_StrictModel):
    fp_cost: float = Field(gt=0.0)
    fn_cost: float = Field(gt=0.0)


class PresetParameters(_StrictModel):
    prevalence: float = Field(gt=0.0, lt=1.0)
    test1: TestOperatingParams
    test2: TestOperatingParams
    costs: CostParams
    default_rho: float = Field(ge=0.0, le=0.95)


class CohortMetrics(_StrictModel):
    tp: float = Field(ge=0.0)
    fp: float = Field(ge=0.0)
    fn: float = Field(ge=0.0)
    tn: float = Field(ge=0.0)
    flagged: float = Field(ge=0.0)
    ppv: float = Field(ge=0.0, le=1.0)
    npv: float = Field(ge=0.0, le=1.0)
    fdr: float = Field(ge=0.0, le=1.0)
    for_rate: float = Field(ge=0.0, le=1.0)
    lr_pos: float = Field(ge=0.0)
    lr_neg: float = Field(ge=0.0)
    fp_per_tp: float | None = None


class TwoStageIndependentMetrics(CohortMetrics):
    eff_se: float = Field(ge=0.0, le=1.0)
    eff_sp: float = Field(ge=0.0, le=1.0)


class TwoStageCorrelatedMetrics(TwoStageIndependentMetrics):
    rho: float = Field(ge=0.0, le=0.95)


class PresetCohort1000(_StrictModel):
    expected_positives: float = Field(ge=0.0)
    expected_negatives: float = Field(ge=0.0)
    single_test: CohortMetrics
    two_stage_independent: TwoStageIndependentMetrics
    two_stage_default_rho: TwoStageCorrelatedMetrics


class RegimeExpectedLosses(_StrictModel):
    never_test: float = Field(ge=0.0)
    always_intervene: float = Field(ge=0.0)
    single_test: float = Field(ge=0.0)
    two_stage_independent: float = Field(ge=0.0)
    two_stage_default_rho: float = Field(ge=0.0)


class RegimeIntervalEntry(_StrictModel):
    regime: RegimeId
    p_min: float = Field(ge=0.0, le=1.0)
    p_max: float = Field(ge=0.0, le=1.0)


class PresetRegimes(_StrictModel):
    p_star: float = Field(ge=0.0, le=1.0)
    p_test_single: float = Field(ge=0.0, le=1.0)
    p_treat_single: float = Field(ge=0.0, le=1.0)
    expected_loss: RegimeExpectedLosses
    optimal_regime_independent: RegimeId
    optimal_regime_default_rho: RegimeId
    single_vs_never_delta: float
    two_stage_savings_independent: float
    two_stage_savings_default_rho: float
    intervals_default_rho: list[RegimeIntervalEntry] = Field(min_length=1)


class ScreeningPresetEntry(_StrictModel):
    id: str
    name: str
    short_name: str
    domain: str
    tagline: str
    summary: str
    cost_unit: str
    cost_unit_detail: str
    test1_label: str
    test2_label: str
    intervention_label: str
    parameters: PresetParameters
    citation_ids: list[str]
    cohort_1000: PresetCohort1000
    regimes: PresetRegimes


class PrevalenceCurveSeries(_StrictModel):
    ppv_single: list[float]
    ppv_two_stage_indep: list[float]
    ppv_two_stage_rho: list[float]
    loss_never: list[float]
    loss_always: list[float]
    loss_single: list[float]
    loss_two_stage_rho: list[float]
    optimal_regime: list[RegimeId]


class PrevalenceCurvesSection(_StrictModel):
    prevalence_grid: list[float] = Field(min_length=2)
    by_preset: dict[str, PrevalenceCurveSeries]


class RhoAttenuationSeries(_StrictModel):
    eff_se: list[float]
    eff_sp: list[float]
    ppv: list[float]
    fp_1000: list[float]
    loss_two_stage: list[float]
    net_gain_vs_single: list[float]
    optimal: list[RegimeId]


class RhoAttenuationSection(_StrictModel):
    rho_grid: list[float] = Field(min_length=2)
    by_preset: dict[str, RhoAttenuationSeries]


class BinormalScenarioSummary(_StrictModel):
    prevalence: float = Field(gt=0.0, lt=1.0)
    auc: float = Field(gt=0.5, lt=1.0)
    mu: float = Field(gt=0.0)
    fp_cost: float = Field(gt=0.0)
    fn_cost: float = Field(gt=0.0)
    p_star: float = Field(ge=0.0, le=1.0)
    n_samples: int = Field(ge=1)
    n_bootstrap: int = Field(ge=1)
    seed: int


class ProbabilityScoringRow(_StrictModel):
    model: str
    label: str
    brier_score: float = Field(ge=0.0)
    log_loss: float = Field(ge=0.0)
    mean_predicted: float = Field(ge=0.0, le=1.0)
    observed_rate: float = Field(ge=0.0, le=1.0)


class DecisionSummaryEntry(_StrictModel):
    mean: float
    median: float
    ci_low: float
    ci_high: float
    prob_positive: float = Field(ge=0.0, le=1.0)
    n_draws: int = Field(ge=1)


class ThresholdPolicyRow(_StrictModel):
    policy: str
    label: str
    prob_threshold: float = Field(ge=0.0, le=1.0)
    score_threshold: float | None = None
    sensitivity: float = Field(ge=0.0, le=1.0)
    specificity: float = Field(ge=0.0, le=1.0)
    ppv: float = Field(ge=0.0, le=1.0)
    accuracy: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    flag_rate: float = Field(ge=0.0, le=1.0)
    expected_loss: float = Field(ge=0.0)
    expected_loss_per_1000: float = Field(ge=0.0)
    ev_gain_vs_never_per_1000: DecisionSummaryEntry | None = None
    ev_gain_vs_accuracy_per_1000: DecisionSummaryEntry | None = None


class ThresholdSweepColumns(_StrictModel):
    prob_threshold: list[float]
    sensitivity: list[float]
    specificity: list[float]
    ppv: list[float]
    accuracy: list[float]
    f1: list[float]
    expected_loss_per_1000: list[float]


class BinormalCalibrationSection(_StrictModel):
    scenario: BinormalScenarioSummary
    probability_scoring: list[ProbabilityScoringRow]
    threshold_policies: list[ThresholdPolicyRow]
    threshold_sweep: ThresholdSweepColumns


class ScreeningWebBundle(_StrictModel):
    """Versioned contract for `apadgett-com/src/data/decision-lab-screening.json`."""

    meta: ScreeningBundleMeta
    presets: list[ScreeningPresetEntry] = Field(min_length=1)
    prevalence_curves: PrevalenceCurvesSection
    rho_attenuation: RhoAttenuationSection
    binormal_calibration: BinormalCalibrationSection
