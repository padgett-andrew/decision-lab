"""Pydantic v2 contract schema for Study 02 (Screening & Decision Thresholds) web JSON bundle."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from decision_lab.schemas.base import StrictSchemaModel

SCREENING_SCHEMA_VERSION: Literal["1.0.0"] = "1.0.0"
SCREENING_SCHEMA_ID = "https://apadgett.com/schemas/decision-lab/screening-thresholds.v1.schema.json"
SCREENING_SCHEMA_FILENAME = "screening-thresholds.v1.schema.json"

RegimeId = Literal["never_test", "always_intervene", "single_test", "two_stage_confirm"]


class CitationEntry(StrictSchemaModel):
    id: str
    short: str
    full: str
    url: str | None = None


class ScreeningMethodology(StrictSchemaModel):
    bayes_formula: str
    decision_threshold: str
    regimes: list[RegimeId]
    dependence_model: str
    calibration_model: str


class ScreeningBundleMeta(StrictSchemaModel):
    study_slug: Literal["screening_thresholds"]
    title: str
    subtitle: str
    schema_version: Literal["1.0.0"]
    generated_utc: str
    cohort_size: int = Field(gt=0)
    rho_grid: list[float] = Field(min_length=2)
    methodology: ScreeningMethodology
    methodology_citation_ids: list[str]
    citations: list[CitationEntry]


class TestOperatingParams(StrictSchemaModel):
    sensitivity: float = Field(gt=0.0, lt=1.0)
    specificity: float = Field(gt=0.0, lt=1.0)
    cost: float = Field(ge=0.0)


class CostParams(StrictSchemaModel):
    fp_cost: float = Field(gt=0.0)
    fn_cost: float = Field(gt=0.0)


class PresetParameters(StrictSchemaModel):
    prevalence: float = Field(gt=0.0, lt=1.0)
    test1: TestOperatingParams
    test2: TestOperatingParams
    costs: CostParams
    default_rho: float = Field(ge=0.0, le=0.95)


class CohortMetrics(StrictSchemaModel):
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
    fp_per_tp: float | None = Field(default=None, ge=0.0)


class TwoStageIndependentMetrics(CohortMetrics):
    eff_se: float = Field(ge=0.0, le=1.0)
    eff_sp: float = Field(ge=0.0, le=1.0)


class TwoStageCorrelatedMetrics(TwoStageIndependentMetrics):
    rho: float = Field(ge=0.0, le=0.95)


class PresetCohort1000(StrictSchemaModel):
    expected_positives: float = Field(ge=0.0)
    expected_negatives: float = Field(ge=0.0)
    single_test: CohortMetrics
    two_stage_independent: TwoStageIndependentMetrics
    two_stage_default_rho: TwoStageCorrelatedMetrics


class RegimeExpectedLosses(StrictSchemaModel):
    never_test: float = Field(ge=0.0)
    always_intervene: float = Field(ge=0.0)
    single_test: float = Field(ge=0.0)
    two_stage_independent: float = Field(ge=0.0)
    two_stage_default_rho: float = Field(ge=0.0)


class RegimeIntervalEntry(StrictSchemaModel):
    regime: RegimeId
    p_min: float = Field(ge=0.0, le=1.0)
    p_max: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> RegimeIntervalEntry:
        if self.p_min > self.p_max:
            raise ValueError(f"Expected p_min <= p_max, got ({self.p_min}, {self.p_max})")
        return self


class PresetRegimes(StrictSchemaModel):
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


class ScreeningPresetEntry(StrictSchemaModel):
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


class PrevalenceCurveSeries(StrictSchemaModel):
    ppv_single: list[float] = Field(min_length=2)
    ppv_two_stage_indep: list[float] = Field(min_length=2)
    ppv_two_stage_rho: list[float] = Field(min_length=2)
    loss_never: list[float] = Field(min_length=2)
    loss_always: list[float] = Field(min_length=2)
    loss_single: list[float] = Field(min_length=2)
    loss_two_stage_rho: list[float] = Field(min_length=2)
    optimal_regime: list[RegimeId] = Field(min_length=2)

    @model_validator(mode="after")
    def _validate_equal_lengths(self) -> PrevalenceCurveSeries:
        lengths = {
            len(self.ppv_single),
            len(self.ppv_two_stage_indep),
            len(self.ppv_two_stage_rho),
            len(self.loss_never),
            len(self.loss_always),
            len(self.loss_single),
            len(self.loss_two_stage_rho),
            len(self.optimal_regime),
        }
        if len(lengths) != 1:
            raise ValueError(f"PrevalenceCurveSeries column lengths mismatch: {sorted(lengths)}")
        return self


class PrevalenceCurvesSection(StrictSchemaModel):
    prevalence_grid: list[float] = Field(min_length=2)
    by_preset: dict[str, PrevalenceCurveSeries]

    @model_validator(mode="after")
    def _validate_grid_alignment(self) -> PrevalenceCurvesSection:
        expected = len(self.prevalence_grid)
        for pid, series in self.by_preset.items():
            if len(series.ppv_single) != expected:
                raise ValueError(
                    f"Prevalence curve for {pid!r} has length {len(series.ppv_single)}, expected {expected}"
                )
        return self


class RhoAttenuationSeries(StrictSchemaModel):
    eff_se: list[float] = Field(min_length=2)
    eff_sp: list[float] = Field(min_length=2)
    ppv: list[float] = Field(min_length=2)
    fp_1000: list[float] = Field(min_length=2)
    loss_two_stage: list[float] = Field(min_length=2)
    net_gain_vs_single: list[float] = Field(min_length=2)
    optimal: list[RegimeId] = Field(min_length=2)

    @model_validator(mode="after")
    def _validate_equal_lengths(self) -> RhoAttenuationSeries:
        lengths = {
            len(self.eff_se),
            len(self.eff_sp),
            len(self.ppv),
            len(self.fp_1000),
            len(self.loss_two_stage),
            len(self.net_gain_vs_single),
            len(self.optimal),
        }
        if len(lengths) != 1:
            raise ValueError(f"RhoAttenuationSeries column lengths mismatch: {sorted(lengths)}")
        return self


class RhoAttenuationSection(StrictSchemaModel):
    rho_grid: list[float] = Field(min_length=2)
    by_preset: dict[str, RhoAttenuationSeries]

    @model_validator(mode="after")
    def _validate_grid_alignment(self) -> RhoAttenuationSection:
        expected = len(self.rho_grid)
        for pid, series in self.by_preset.items():
            if len(series.ppv) != expected:
                raise ValueError(f"Rho series for {pid!r} has length {len(series.ppv)}, expected {expected}")
        return self


class BinormalScenarioSummary(StrictSchemaModel):
    prevalence: float = Field(gt=0.0, lt=1.0)
    auc: float = Field(gt=0.5, lt=1.0)
    mu: float = Field(gt=0.0)
    fp_cost: float = Field(gt=0.0)
    fn_cost: float = Field(gt=0.0)
    p_star: float = Field(ge=0.0, le=1.0)
    n_samples: int = Field(ge=1)
    n_bootstrap: int = Field(ge=1)
    seed: int


class ProbabilityScoringRow(StrictSchemaModel):
    model: str
    label: str
    brier_score: float = Field(ge=0.0, le=1.0)
    log_loss: float = Field(ge=0.0)
    mean_predicted: float = Field(ge=0.0, le=1.0)
    observed_rate: float = Field(ge=0.0, le=1.0)


class DecisionSummaryEntry(StrictSchemaModel):
    mean: float
    median: float
    ci_low: float
    ci_high: float
    prob_positive: float = Field(ge=0.0, le=1.0)
    n_draws: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_ci_order(self) -> DecisionSummaryEntry:
        if not (self.ci_low <= self.median <= self.ci_high):
            raise ValueError(
                f"Expected ci_low <= median <= ci_high, got ({self.ci_low}, {self.median}, {self.ci_high})"
            )
        return self


class ThresholdPolicyRow(StrictSchemaModel):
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


class ThresholdSweepColumns(StrictSchemaModel):
    prob_threshold: list[float] = Field(min_length=2)
    sensitivity: list[float] = Field(min_length=2)
    specificity: list[float] = Field(min_length=2)
    ppv: list[float] = Field(min_length=2)
    accuracy: list[float] = Field(min_length=2)
    f1: list[float] = Field(min_length=2)
    expected_loss_per_1000: list[float] = Field(min_length=2)

    @model_validator(mode="after")
    def _validate_equal_lengths(self) -> ThresholdSweepColumns:
        lengths = {
            len(self.prob_threshold),
            len(self.sensitivity),
            len(self.specificity),
            len(self.ppv),
            len(self.accuracy),
            len(self.f1),
            len(self.expected_loss_per_1000),
        }
        if len(lengths) != 1:
            raise ValueError(f"ThresholdSweepColumns column lengths mismatch: {sorted(lengths)}")
        return self


class BinormalCalibrationSection(StrictSchemaModel):
    scenario: BinormalScenarioSummary
    probability_scoring: list[ProbabilityScoringRow]
    threshold_policies: list[ThresholdPolicyRow]
    threshold_sweep: ThresholdSweepColumns


class ScreeningWebBundle(StrictSchemaModel):
    """Versioned contract for `apadgett-com/src/data/decision-lab-screening.json`."""

    meta: ScreeningBundleMeta
    presets: list[ScreeningPresetEntry] = Field(min_length=1)
    prevalence_curves: PrevalenceCurvesSection
    rho_attenuation: RhoAttenuationSection
    binormal_calibration: BinormalCalibrationSection

    @model_validator(mode="after")
    def _validate_referential_integrity(self) -> ScreeningWebBundle:
        citation_ids = {c.id for c in self.meta.citations}
        missing_method = [cid for cid in self.meta.methodology_citation_ids if cid not in citation_ids]
        if missing_method:
            raise ValueError(f"Unknown methodology citation IDs: {missing_method}")
        for preset in self.presets:
            missing = [cid for cid in preset.citation_ids if cid not in citation_ids]
            if missing:
                raise ValueError(f"Unknown citation IDs in preset {preset.id!r}: {missing}")
            if preset.id not in self.prevalence_curves.by_preset:
                raise ValueError(f"Preset {preset.id!r} missing from prevalence_curves.by_preset")
            if preset.id not in self.rho_attenuation.by_preset:
                raise ValueError(f"Preset {preset.id!r} missing from rho_attenuation.by_preset")
        return self
