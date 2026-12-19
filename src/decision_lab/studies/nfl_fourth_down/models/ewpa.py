"""Timeout-aware Expected Win Probability Added (EWPA) 4th-down decision engine."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from decision_lab.core.evaluation import breakeven_probability, summarize_draws
from decision_lab.studies.nfl_fourth_down.models.kicking import HierarchicalKickModel
from decision_lab.studies.nfl_fourth_down.models.types import (
    DecisionOptions,
    GameState,
    KickConditions,
)
from decision_lab.studies.nfl_fourth_down.models.win_prob import GameDecisionModels
from decision_lab.studies.nfl_fourth_down.models.wp_features import (
    advance_game_clock,
    is_first_half_state,
)

FG_CLOCK_SECONDS = 5.0
GO_CLOCK_SECONDS = 6.0
MIN_HOLD_OFFSET_YARDS = 7.0
ENDZONE_DEPTH_YARDS = 10.0
MIN_MISSED_FG_OPP_OWN_YD = 20.0
MAX_MISSED_FG_OPP_OWN_YD = 99.0
KICKOFF_OPP_YL100 = 70.0
DELAY_PENALTY_YARDS = 5.0


@dataclass(frozen=True)
class _FgBranchWps:
    """Counterfactual Win Probability endpoints for made/missed FG with and without burning a TO."""

    make_keep_to: float
    make_burn_to: float
    miss_keep_to: float
    miss_burn_to: float
    close_finish_p: float


def missed_fg_opp_yardline_100(yardline_100: float, kick_distance: float) -> float:
    """Return opponent's yardline_100 (yards to kicking team's endzone) after a missed FG.

    Under NFL rules, the opponent takes possession at the spot of the kick
    (`yardline_100 + hold_offset` from the opponent's own goal line) or at its own 20-yard line
    (`opp_yl100 = 80.0`) whenever the kick spot is inside the opponent's 20.
    """
    hold_offset = max(MIN_HOLD_OFFSET_YARDS, float(kick_distance) - float(yardline_100) - ENDZONE_DEPTH_YARDS)
    opp_own_spot = min(
        MAX_MISSED_FG_OPP_OWN_YD,
        max(MIN_MISSED_FG_OPP_OWN_YD, float(yardline_100) + hold_offset),
    )
    return 100.0 - opp_own_spot


def _safe_breakeven(value_success: float, value_failure: float, value_alternative: float) -> float:
    """Compute breakeven success probability via core primitive, handling degenerate spread safely."""
    if value_success <= value_failure:
        return 1.0 if value_alternative > value_success else 0.0
    return breakeven_probability(value_success, value_failure, value_alternative)


def _evaluate_fg_branches(
    game_models: GameDecisionModels,
    state: GameState,
    kick_distance: float,
) -> _FgBranchWps:
    """Compute WP for FG make/miss under both keep-timeout and burn-timeout branches."""
    gsr_after, hsr_after = advance_game_clock(state, FG_CLOCK_SECONDS)
    first_half = is_first_half_state(state)
    to_keep = state.posteam_timeouts

    close_finish_p = (
        0.0
        if first_half
        else game_models.close_finish_prob(
            score_diff=state.score_diff,
            game_seconds_remaining=state.game_seconds_remaining,
            posteam_spread=state.posteam_spread,
        )
    )

    # WP if FG made (score_diff + 3, opp starts ~own 30 -> yl100=70 under 2024+ dynamic kickoff)
    wp_make_keep = 1.0 - game_models.predict_wp(
        GameState(
            score_diff=-(state.score_diff + 3.0),
            game_seconds_remaining=gsr_after,
            yardline_100=KICKOFF_OPP_YL100,
            posteam_spread=-state.posteam_spread,
            posteam_timeouts=state.defteam_timeouts,
            defteam_timeouts=to_keep,
            down=1,
            ydstogo=10,
            total_line=state.total_line,
            half_seconds_remaining=hsr_after,
        )
    )
    to_cost_make = (
        0.0
        if first_half
        else game_models.timeout_value_wp(
            score_diff=state.score_diff + 3.0,
            game_seconds_remaining=gsr_after,
            posteam_spread=state.posteam_spread,
            timeouts_before=to_keep,
        )
    )
    wp_make_burn = max(0.0, wp_make_keep - to_cost_make)

    # WP if FG missed (opp takes over at spot of kick, or own 20 -> opp_yl100 = 80 if spot inside 20)
    opp_yl100_on_miss = missed_fg_opp_yardline_100(state.yardline_100, kick_distance)
    wp_miss_keep = 1.0 - game_models.predict_wp(
        GameState(
            score_diff=-state.score_diff,
            game_seconds_remaining=gsr_after,
            yardline_100=opp_yl100_on_miss,
            posteam_spread=-state.posteam_spread,
            posteam_timeouts=state.defteam_timeouts,
            defteam_timeouts=to_keep,
            down=1,
            ydstogo=10,
            total_line=state.total_line,
            half_seconds_remaining=hsr_after,
        )
    )
    to_cost_miss = (
        0.0
        if first_half
        else game_models.timeout_value_wp(
            score_diff=state.score_diff,
            game_seconds_remaining=gsr_after,
            posteam_spread=state.posteam_spread,
            timeouts_before=to_keep,
        )
    )
    wp_miss_burn = max(0.0, wp_miss_keep - to_cost_miss)

    return _FgBranchWps(
        make_keep_to=wp_make_keep,
        make_burn_to=wp_make_burn,
        miss_keep_to=wp_miss_keep,
        miss_burn_to=wp_miss_burn,
        close_finish_p=close_finish_p,
    )


def _evaluate_go_for_it_from_state(
    game_models: GameDecisionModels,
    state: GameState,
    *,
    burn_timeout: bool = False,
) -> tuple[float, float]:
    """Compute (ewp_go, p_conv) from a concrete 4th-down state, handling 4th-and-goal TDs cleanly."""
    p_conv = game_models.predict_fourth_down_conversion(
        state.ydstogo,
        state.yardline_100,
        posteam_spread=state.posteam_spread,
        total_line=state.total_line,
    )
    gsr_after, hsr_after = advance_game_clock(state, GO_CLOCK_SECONDS)
    first_half = is_first_half_state(state)
    is_goal_to_go_td = float(state.ydstogo) >= float(state.yardline_100)

    if is_goal_to_go_td:
        conv_score_diff = state.score_diff + 7.0
        wp_conv = 1.0 - game_models.predict_wp(
            GameState(
                score_diff=-conv_score_diff,
                game_seconds_remaining=gsr_after,
                yardline_100=KICKOFF_OPP_YL100,
                posteam_spread=-state.posteam_spread,
                posteam_timeouts=state.defteam_timeouts,
                defteam_timeouts=state.posteam_timeouts,
                down=1,
                ydstogo=10,
                total_line=state.total_line,
                half_seconds_remaining=hsr_after,
            )
        )
    else:
        conv_score_diff = state.score_diff
        conv_yl100 = max(1.0, float(state.yardline_100 - state.ydstogo - 3))
        wp_conv = game_models.predict_wp(
            GameState(
                score_diff=conv_score_diff,
                game_seconds_remaining=gsr_after,
                yardline_100=conv_yl100,
                posteam_spread=state.posteam_spread,
                posteam_timeouts=state.posteam_timeouts,
                defteam_timeouts=state.defteam_timeouts,
                down=1,
                ydstogo=min(10, max(1, int(round(conv_yl100)))),
                total_line=state.total_line,
                half_seconds_remaining=hsr_after,
            )
        )

    wp_fail_go = 1.0 - game_models.predict_wp(
        GameState(
            score_diff=-state.score_diff,
            game_seconds_remaining=gsr_after,
            yardline_100=float(100.0 - state.yardline_100),
            posteam_spread=-state.posteam_spread,
            posteam_timeouts=state.defteam_timeouts,
            defteam_timeouts=state.posteam_timeouts,
            down=1,
            ydstogo=10,
            total_line=state.total_line,
            half_seconds_remaining=hsr_after,
        )
    )

    if burn_timeout and not first_half:
        to_cost_conv = game_models.timeout_value_wp(
            score_diff=conv_score_diff,
            game_seconds_remaining=gsr_after,
            posteam_spread=state.posteam_spread,
            timeouts_before=state.posteam_timeouts,
        )
        to_cost_fail = game_models.timeout_value_wp(
            score_diff=state.score_diff,
            game_seconds_remaining=gsr_after,
            posteam_spread=state.posteam_spread,
            timeouts_before=state.posteam_timeouts,
        )
        wp_conv = max(0.0, wp_conv - to_cost_conv)
        wp_fail_go = max(0.0, wp_fail_go - to_cost_fail)

    return p_conv * wp_conv + (1.0 - p_conv) * wp_fail_go, p_conv


def _evaluate_go_for_it(
    game_models: GameDecisionModels,
    state: GameState,
    *,
    burned_timeout: bool = False,
) -> tuple[float, float]:
    """Compute counterfactual (ewp_go, p_conv) respecting play-clock constraints when `burned_timeout=True`."""
    if not burned_timeout:
        return _evaluate_go_for_it_from_state(game_models, state, burn_timeout=False)

    delayed_state = replace(
        state,
        yardline_100=min(MAX_MISSED_FG_OPP_OWN_YD, state.yardline_100 + DELAY_PENALTY_YARDS),
        ydstogo=state.ydstogo + int(DELAY_PENALTY_YARDS),
    )
    ewp_delay, p_conv_delay = _evaluate_go_for_it_from_state(game_models, delayed_state, burn_timeout=False)
    if state.posteam_timeouts <= 0:
        return ewp_delay, p_conv_delay

    ewp_burn, p_conv_burn = _evaluate_go_for_it_from_state(game_models, state, burn_timeout=True)
    return (ewp_burn, p_conv_burn) if ewp_burn >= ewp_delay else (ewp_delay, p_conv_delay)


def _summarize_ewpa(
    p_draws: np.ndarray,
    fg: _FgBranchWps,
    punt_now: dict[str, float],
    punt_delay: dict[str, float],
    ewp_go: float,
    *,
    burned_timeout: bool,
) -> dict[str, float | str]:
    """Combine posterior kick draws with punt/go-for-it alternatives into EWPA metrics."""
    ewp_kick_keep_draws = p_draws * fg.make_keep_to + (1.0 - p_draws) * fg.miss_keep_to
    ewp_kick_burn_draws = p_draws * fg.make_burn_to + (1.0 - p_draws) * fg.miss_burn_to

    ewp_kick_keep = float(np.mean(ewp_kick_keep_draws))
    ewp_kick_burn = float(np.mean(ewp_kick_burn_draws))
    timeout_cost_wp = max(0.0, ewp_kick_keep - ewp_kick_burn) if burned_timeout else 0.0

    active_draws = ewp_kick_burn_draws if burned_timeout else ewp_kick_keep_draws
    baseline_punt = punt_delay["ewp"] if burned_timeout else punt_now["ewp"]
    ewpa_summary = summarize_draws(active_draws - baseline_punt, ci=0.90)

    breakeven_keep = _safe_breakeven(fg.make_keep_to, fg.miss_keep_to, punt_now["ewp"])
    breakeven_burn = _safe_breakeven(fg.make_burn_to, fg.miss_burn_to, punt_delay["ewp"])

    best_option = max(
        [
            ("punt_delay" if burned_timeout else "punt", baseline_punt),
            ("field_goal", float(np.mean(active_draws))),
            ("go_for_it", ewp_go),
        ],
        key=lambda x: x[1],
    )[0]

    return {
        "kick_vs_punt_pct": round(ewpa_summary.mean * 100.0, 2),
        "kick_vs_punt_p05_pct": round(ewpa_summary.ci_low * 100.0, 2),
        "kick_vs_punt_p95_pct": round(ewpa_summary.ci_high * 100.0, 2),
        "prob_kick_beats_punt": round(ewpa_summary.prob_positive, 3),
        "timeout_cost_wp_pct": round(timeout_cost_wp * 100.0, 2),
        "timeout_option_value_pct": round((ewp_kick_keep - ewp_kick_burn) * 100.0, 2),
        "close_finish_prob_pct": round(fg.close_finish_p * 100.0, 1),
        "breakeven_keep_to_pct": round(breakeven_keep * 100.0, 1),
        "breakeven_burn_to_pct": round(breakeven_burn * 100.0, 1),
        "recommended": best_option,
    }


def evaluate_fourth_down_decision(
    kick_model: HierarchicalKickModel,
    game_models: GameDecisionModels,
    state: GameState,
    conditions: KickConditions,
    options: DecisionOptions | None = None,
) -> dict[str, Any]:
    """Evaluate Kick (keep or burn TO) vs. Delay+Punt vs. Punt vs. Go For It with 90% CIs."""
    opts = options or DecisionOptions()
    kick_distance = (
        float(opts.kick_distance_override)
        if opts.kick_distance_override is not None
        else float(conditions.kick_distance)
    )
    kick_cond = replace(conditions, kick_distance=kick_distance)

    post = kick_model.predict_posterior(kick_cond, kicker_id=opts.kicker_id)
    dome_equiv = kick_model.dome_equivalent_distance(kick_cond)

    fg = _evaluate_fg_branches(game_models, state, kick_distance)
    punt_now = game_models.expected_punt_wp(state)
    punt_delay = game_models.expected_punt_wp(
        replace(state, yardline_100=min(80.0, state.yardline_100 + DELAY_PENALTY_YARDS))
    )
    ewp_go, p_conv = _evaluate_go_for_it(
        game_models,
        state,
        burned_timeout=opts.burned_timeout_to_kick,
    )

    ewpa = _summarize_ewpa(
        post["draws"],
        fg,
        punt_now,
        punt_delay,
        ewp_go,
        burned_timeout=opts.burned_timeout_to_kick,
    )

    return {
        "kick_distance": int(kick_distance),
        "dome_equiv_distance": round(dome_equiv, 1),
        "weather_yardage_penalty": round(dome_equiv - kick_distance, 1),
        "air_density_kg_m3": round(float(post["air_density_kg_m3"]), 3),
        "crosswind_mph": round(float(post["crosswind_mph"]), 1),
        "axial_wind_mph": round(float(post["axial_wind_mph"]), 1),
        "p_make": {
            "mean": round(float(post["mean"]), 4),
            "p05": round(float(post["p05"]), 4),
            "p95": round(float(post["p95"]), 4),
            "kicker_log_odds": round(float(post["kicker_log_odds"]), 4),
        },
        "wp_outcomes": {
            "fg_make_keep_to": round(fg.make_keep_to, 4),
            "fg_make_burn_to": round(fg.make_burn_to, 4),
            "fg_miss_keep_to": round(fg.miss_keep_to, 4),
            "fg_miss_burn_to": round(fg.miss_burn_to, 4),
            "punt_now": round(punt_now["ewp"], 4),
            "punt_delay": round(punt_delay["ewp"], 4),
            "go_for_it": round(ewp_go, 4),
            "p_convert_4th": round(p_conv, 4),
        },
        "punt_details": {
            "now_median_opp_yd": round(punt_now["median_opp_own_yd"], 1),
            "now_tb_pct": round(punt_now["touchback_pct"], 1),
            "delay_median_opp_yd": round(punt_delay["median_opp_own_yd"], 1),
            "delay_tb_pct": round(punt_delay["touchback_pct"], 1),
            "delay_cost_wp_pct": round((punt_now["ewp"] - punt_delay["ewp"]) * 100.0, 2),
        },
        "ewpa": ewpa,
    }


__all__ = ["evaluate_fourth_down_decision", "missed_fg_opp_yardline_100"]
