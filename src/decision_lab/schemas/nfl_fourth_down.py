"""Pydantic v2 contract schema for Study 01 (NFL 4th-Down & Kicking) web JSON bundle."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from decision_lab.schemas.base import StrictSchemaModel

NFL_SCHEMA_VERSION: Literal["1.0.0"] = "1.0.0"
NFL_SCHEMA_ID = "https://apadgett.com/schemas/decision-lab/nfl-fourth-down.v1.schema.json"
NFL_SCHEMA_FILENAME = "nfl-fourth-down.v1.schema.json"

RecommendedAction = Literal["punt", "punt_delay", "field_goal", "go_for_it"]
FixedVector10 = Annotated[list[float], Field(min_length=10, max_length=10)]


class NflBundleMeta(StrictSchemaModel):
    """Top-level provenance and coverage metadata for the NFL 4th-down bundle."""

    schema_version: Literal["1.0.0"]
    generated_utc: str
    seasons: str
    total_kicks: int = Field(ge=0)
    kicks_30plus: int = Field(ge=0)
    n_kickers: int = Field(ge=0)
    outdoor_kicks: int = Field(ge=0)
    metar_matched_outdoor_kicks: int = Field(ge=0)
    metar_match_pct: float = Field(ge=0.0, le=100.0)
    standard_dome_air_density: float = Field(gt=0.0)


class MetarObs(StrictSchemaModel):
    """Hourly ASOS/METAR atmospheric observation for the flagship kick."""

    temp_f: float
    dewpoint_f: float | None = None
    wind_mph: float = Field(ge=0.0)
    wind_dir_deg: float | None = None
    altimeter_inhg: float
    air_density_kg_m3: float = Field(gt=0.0)
    air_density_pct_vs_dome: float
    crosswind_mph: float = Field(ge=0.0)
    axial_wind_mph: float = Field(ge=0.0)
    metar_matched: bool
    raw_nflverse_weather: str


class RealizedPlayOutcome(StrictSchemaModel):
    """Realized play-by-play win probability swing for the flagship kick."""

    pre_vegas_wp_pct: float = Field(ge=0.0, le=100.0)
    vegas_wpa_pct: float = Field(ge=-100.0, le=100.0)
    post_vegas_wp_pct: float = Field(ge=0.0, le=100.0)
    result: str
    desc: str


class KickPosteriorSummary(StrictSchemaModel):
    """Posterior distribution summary for P(make) on a field goal attempt."""

    mean: float = Field(ge=0.0, le=1.0)
    p05: float = Field(ge=0.0, le=1.0)
    p95: float = Field(ge=0.0, le=1.0)
    kicker_log_odds: float

    @model_validator(mode="after")
    def _validate_interval_order(self) -> KickPosteriorSummary:
        if not (self.p05 <= self.mean <= self.p95):
            raise ValueError(f"Expected p05 <= mean <= p95, got ({self.p05}, {self.mean}, {self.p95})")
        return self


class WpOutcomesSummary(StrictSchemaModel):
    """Counterfactual Win Probability outcomes across 4th-down choices."""

    fg_make_keep_to: float = Field(ge=0.0, le=1.0)
    fg_make_burn_to: float = Field(ge=0.0, le=1.0)
    fg_miss_keep_to: float = Field(ge=0.0, le=1.0)
    fg_miss_burn_to: float = Field(ge=0.0, le=1.0)
    punt_now: float = Field(ge=0.0, le=1.0)
    punt_delay: float = Field(ge=0.0, le=1.0)
    go_for_it: float = Field(ge=0.0, le=1.0)
    p_convert_4th: float = Field(ge=0.0, le=1.0)


class PuntDetailsSummary(StrictSchemaModel):
    """Expected net-punt field position and delay-of-game penalty metrics."""

    now_median_opp_yd: float = Field(ge=0.0, le=100.0)
    now_tb_pct: float = Field(ge=0.0, le=100.0)
    delay_median_opp_yd: float = Field(ge=0.0, le=100.0)
    delay_tb_pct: float = Field(ge=0.0, le=100.0)
    delay_cost_wp_pct: float


class EwpaDecisionSummary(StrictSchemaModel):
    """Timeout-aware Expected Win Probability Added summary with 90% CIs."""

    kick_vs_punt_pct: float
    kick_vs_punt_p05_pct: float
    kick_vs_punt_p95_pct: float
    prob_kick_beats_punt: float = Field(ge=0.0, le=1.0)
    timeout_cost_wp_pct: float = Field(ge=0.0)
    timeout_option_value_pct: float
    close_finish_prob_pct: float = Field(ge=0.0, le=100.0)
    breakeven_keep_to_pct: float = Field(ge=0.0, le=100.0)
    breakeven_burn_to_pct: float = Field(ge=0.0, le=100.0)
    recommended: RecommendedAction

    @model_validator(mode="after")
    def _validate_ci_order(self) -> EwpaDecisionSummary:
        if not (self.kick_vs_punt_p05_pct <= self.kick_vs_punt_p95_pct):
            raise ValueError(
                f"Expected kick_vs_punt_p05_pct <= kick_vs_punt_p95_pct, "
                f"got ({self.kick_vs_punt_p05_pct}, {self.kick_vs_punt_p95_pct})"
            )
        return self


class FourthDownEvaluation(StrictSchemaModel):
    """Complete evaluation of a single 4th-down decision scenario."""

    kick_distance: int = Field(ge=15, le=85)
    dome_equiv_distance: float
    weather_yardage_penalty: float
    air_density_kg_m3: float = Field(gt=0.0)
    crosswind_mph: float = Field(ge=0.0)
    axial_wind_mph: float = Field(ge=0.0)
    p_make: KickPosteriorSummary
    wp_outcomes: WpOutcomesSummary
    punt_details: PuntDetailsSummary
    ewpa: EwpaDecisionSummary


class KickerSeasonLongKick(StrictSchemaModel):
    """Individual 50+ yard kick in the flagship kicker's season log."""

    week: int
    date: str
    opponent: str
    stadium: str
    is_outdoor: bool
    temp_f: float
    wind_mph: float = Field(ge=0.0)
    distance: int
    result: str


class ColdTwinKick(StrictSchemaModel):
    """Historical cold-weather long-kick comparison play."""

    season: int
    week: int
    posteam: str
    home_team: str
    kicker: str
    distance: int
    temp_f: float
    wind_mph: float = Field(ge=0.0)
    result: str
    qtr: int
    time: str
    score_diff: int
    is_end_of_half: bool


class ColdPrecedentPlay(StrictSchemaModel):
    """Comparable cold-weather coaching call in the modern era."""

    season: int
    week: int
    posteam: str
    defteam: str
    qtr: int
    time: str
    score_diff: int
    yardline_100: int
    ydstogo: int
    temp_f: float
    wind_mph: float = Field(ge=0.0)
    play_type: str
    result: str | None = None


class CoachingPrecedent(StrictSchemaModel):
    """Aggregate and play-level coaching precedent counts."""

    all_total: int = Field(ge=0)
    all_punts: int = Field(ge=0)
    all_fgs: int = Field(ge=0)
    cold_total: int = Field(ge=0)
    cold_punts: int = Field(ge=0)
    cold_fgs: int = Field(ge=0)
    cold_plays: list[ColdPrecedentPlay]


class FlagshipSection(StrictSchemaModel):
    """Flagship Week 14 SNF case study teardown."""

    title: str
    game_id: str
    situation: str
    stadium: str
    metar_obs: MetarObs
    realized: RealizedPlayOutcome
    actual_burn_to: FourthDownEvaluation
    without_to_burn: FourthDownEvaluation
    dome_counterfactual: FourthDownEvaluation
    smack_50plus_2026: list[KickerSeasonLongKick]
    cold_twins: list[ColdTwinKick]
    coaching_precedent: CoachingPrecedent


class KickTrainMetrics(StrictSchemaModel):
    n_kicks: int = Field(ge=0)
    n_kickers: int = Field(ge=0)
    tau_kicker_sd: float = Field(ge=0.0)
    log_marginal_likelihood: float
    in_sample_brier: float = Field(ge=0.0, le=1.0)
    in_sample_logloss: float = Field(ge=0.0)


class KickWalkforwardMetrics(StrictSchemaModel):
    train_seasons: str
    test_seasons: str
    test_n: int = Field(ge=0)
    brier_full: float = Field(ge=0.0, le=1.0)
    brier_dist_only: float = Field(ge=0.0, le=1.0)
    logloss_full: float = Field(ge=0.0)
    logloss_dist_only: float = Field(ge=0.0)
    brier_50plus_full: float = Field(ge=0.0, le=1.0)
    brier_50plus_dist_only: float = Field(ge=0.0, le=1.0)
    mean_pred_test: float = Field(ge=0.0, le=1.0)
    obs_rate_test: float = Field(ge=0.0, le=1.0)


class CalibrationBin(StrictSchemaModel):
    pred_mean: float = Field(ge=0.0, le=1.0)
    obs_rate: float = Field(ge=0.0, le=1.0)
    n: int = Field(ge=1)


class WpWalkforwardMetrics(StrictSchemaModel):
    test_plays: int = Field(ge=0)
    brier_model: float = Field(ge=0.0, le=1.0)
    brier_nflverse_vegas_wp: float = Field(ge=0.0, le=1.0)
    logloss_model: float = Field(ge=0.0)
    logloss_nflverse_vegas_wp: float = Field(ge=0.0)


class ConvWalkforwardMetrics(StrictSchemaModel):
    test_plays: int = Field(ge=0)
    brier_full: float = Field(ge=0.0, le=1.0)
    brier_dist_only: float = Field(ge=0.0, le=1.0)
    logloss_full: float = Field(ge=0.0)
    logloss_dist_only: float = Field(ge=0.0)


class SelectionEnvBucket(StrictSchemaModel):
    bucket: str
    fourth_downs: int = Field(ge=0)
    fg_attempts: int = Field(ge=0)
    attempt_rate_pct: float = Field(ge=0.0, le=100.0)
    fg_make_rate_pct: float | None = Field(default=None, ge=0.0, le=100.0)


class SelectionDiagnostics(StrictSchemaModel):
    range_label: str
    attempt_rate_by_env: list[SelectionEnvBucket]
    cold_58plus_end_of_half_share_pct: float = Field(ge=0.0, le=100.0)


class EmpiricalGridCell(StrictSchemaModel):
    distance_band: str
    environment: str
    made: int = Field(ge=0)
    attempts: int = Field(ge=0)
    make_pct: float | None = Field(default=None, ge=0.0, le=100.0)


class KickCoefficient(StrictSchemaModel):
    name: str
    beta: float
    se: float = Field(ge=0.0)


class ValidationSection(StrictSchemaModel):
    """Out-of-sample scoring rules, calibration, selection diagnostics, and coefficients."""

    kick_train: KickTrainMetrics
    kick_walkforward: KickWalkforwardMetrics
    kick_calibration_bins: list[CalibrationBin]
    wp_walkforward: WpWalkforwardMetrics
    conv_walkforward: ConvWalkforwardMetrics
    selection_diagnostics: SelectionDiagnostics
    empirical_modern_2021_2026: list[EmpiricalGridCell]
    kick_coefficients: list[KickCoefficient]


class PuntLookupEntry(StrictSchemaModel):
    opp_yl100_quantiles: list[float] = Field(min_length=19, max_length=19)
    median_opp_own: float = Field(ge=0.0, le=100.0)
    tb_pct: float = Field(ge=0.0, le=100.0)


class KickerProfileEntry(StrictSchemaModel):
    id: str
    name: str
    team: str
    attempts: int = Field(ge=0)
    attempts_50plus: int = Field(ge=0)
    theta_mean: float
    theta_sd: float = Field(ge=0.0)
    cov_beta_theta: FixedVector10 | None = None
    fg_oe_50yd_pct: float
    note: str


class InteractiveSection(StrictSchemaModel):
    """Compact fitted model parameters for client-side interactive simulation."""

    kick_beta: FixedVector10
    kick_cov_fixed: list[FixedVector10] = Field(min_length=10, max_length=10)
    kick_tau: float = Field(ge=0.0)
    wp_beta: list[float] = Field(min_length=13, max_length=13)
    close_finish_beta: list[float] = Field(min_length=5, max_length=5)
    late_to_value_wp: float = Field(ge=0.0)
    conv_beta: list[float] = Field(min_length=5, max_length=5)
    punt_lookup: dict[str, PuntLookupEntry]
    kickers: list[KickerProfileEntry] = Field(min_length=2)


class SeasonExplorerPlay(StrictSchemaModel):
    """Individual 2026 gray-zone 4th-down kick evaluated in the interactive explorer."""

    game_id: str
    week: int
    date: str
    posteam: str
    defteam: str
    home_team: str
    qtr: int
    time: str
    score_diff: int
    posteam_spread: float
    total_line: float
    yardline_100: int
    ydstogo: int
    kick_distance: int
    kicker: str
    result: str
    is_outdoor: bool
    temp_f: float
    wind_mph: float = Field(ge=0.0)
    wind_angle_deg: float | None = Field(default=None, ge=0.0, le=90.0)
    elevation_ft: float
    has_precip: bool
    timeouts_before: int = Field(ge=0, le=3)
    defteam_timeouts: int = Field(ge=0, le=3)
    burned_to: bool
    p_make_pct: float = Field(ge=0.0, le=100.0)
    dome_equiv_yd: float
    ewpa_vs_punt_pct: float
    breakeven_pct: float = Field(ge=0.0, le=100.0)
    timeout_cost_pct: float = Field(ge=0.0)
    recommended: RecommendedAction
    realized_vegas_wpa_pct: float | None = None


class NflWebBundle(StrictSchemaModel):
    """Versioned contract for `apadgett-com/src/data/decision-lab-nfl.json`."""

    meta: NflBundleMeta
    flagship: FlagshipSection
    validation: ValidationSection
    interactive: InteractiveSection
    season_2026_explorer: list[SeasonExplorerPlay]
