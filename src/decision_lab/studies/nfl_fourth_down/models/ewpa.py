"""Timeout-aware Expected Win Probability Added (EWPA) 4th-down decision engine."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from decision_lab.studies.nfl_fourth_down.models.kicking import HierarchicalKickModel
from decision_lab.studies.nfl_fourth_down.models.types import (
    DecisionOptions,
    GameState,
    KickConditions,
)
from decision_lab.studies.nfl_fourth_down.models.win_prob import GameDecisionModels


@dataclass(frozen=True)
class _FgBranchWps:
    """Counterfactual Win Probability endpoints for made/missed FG with and without burning a TO."""

    make_keep_to: float
    make_burn_to: float
    miss_keep_to: float
    miss_burn_to: float
    close_finish_p: float


def _evaluate_fg_branches(
    game_models: GameDecisionModels,
    state: GameState,
    kick_distance: float,
) -> _FgBranchWps:
    """Compute WP for FG make/miss under both keep-timeout and burn-timeout branches."""
    gsr_after = max(5.0, state.game_seconds_remaining - 5.0)
    to_keep = state.posteam_timeouts

    timeout_cost_miss = game_models.timeout_value_wp(
        score_diff=state.score_diff,
        game_seconds_remaining=state.game_seconds_remaining,
        posteam_spread=state.posteam_spread,
        timeouts_before=to_keep,
    )
    close_finish_p = game_models.close_finish_prob(
        score_diff=state.score_diff,
        game_seconds_remaining=state.game_seconds_remaining,
        posteam_spread=state.posteam_spread,
    )

    # WP if FG made (score_diff + 3, opp starts ~own 30 -> yl100=70 under 2024+ dynamic kickoff)
    wp_make_keep = 1.0 - game_models.predict_wp(
        GameState(
            score_diff=-(state.score_diff + 3.0),
            game_seconds_remaining=gsr_after,
            yardline_100=70.0,
            posteam_spread=-state.posteam_spread,
            posteam_timeouts=state.defteam_timeouts,
            defteam_timeouts=to_keep,
            down=1,
            ydstogo=10,
            total_line=state.total_line,
        )
    )
    to_cost_make = game_models.timeout_value_wp(
        score_diff=state.score_diff + 3.0,
        game_seconds_remaining=gsr_after,
        posteam_spread=state.posteam_spread,
        timeouts_before=to_keep,
    )
    wp_make_burn = max(0.0, wp_make_keep - to_cost_make)

    # WP if FG missed (opp takes over at spot of kick = yardline_100 + hold_offset)
    hold_offset = max(7.0, kick_distance - float(state.yardline_100) - 10.0)
    spot_from_own = max(20.0, 100.0 - float(state.yardline_100 + hold_offset))
    opp_yl100_on_miss = 100.0 - spot_from_own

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
        )
    )
    wp_miss_burn = max(0.0, wp_miss_keep - timeout_cost_miss)

    return _FgBranchWps(
        make_keep_to=wp_make_keep,
        make_burn_to=wp_make_burn,
        miss_keep_to=wp_miss_keep,
        miss_burn_to=wp_miss_burn,
        close_finish_p=close_finish_p,
    )


def _evaluate_go_for_it(
    game_models: GameDecisionModels,
    state: GameState,
) -> tuple[float, float]:
    """Compute (ewp_go, p_conv) for going for it on 4th down while keeping timeout."""
    p_conv = game_models.predict_fourth_down_conversion(
        state.ydstogo,
        state.yardline_100,
        posteam_spread=state.posteam_spread,
        total_line=state.total_line,
    )
    gsr_after = max(5.0, state.game_seconds_remaining - 6.0)
    conv_yl100 = max(1.0, float(state.yardline_100 - state.ydstogo - 3))
    wp_conv = game_models.predict_wp(
        GameState(
            score_diff=state.score_diff,
            game_seconds_remaining=gsr_after,
            yardline_100=conv_yl100,
            posteam_spread=state.posteam_spread,
            posteam_timeouts=state.posteam_timeouts,
            defteam_timeouts=state.defteam_timeouts,
            down=1,
            ydstogo=10,
            total_line=state.total_line,
        )
    )
    wp_fail_go = 1.0 - game_models.predict_wp(
        GameState(
            score_diff=-state.score_diff,
            game_seconds_remaining=gsr_after,
            yardline_100=float(100 - state.yardline_100),
            posteam_spread=-state.posteam_spread,
            posteam_timeouts=state.defteam_timeouts,
            defteam_timeouts=state.posteam_timeouts,
            down=1,
            ydstogo=10,
            total_line=state.total_line,
        )
    )
    return p_conv * wp_conv + (1.0 - p_conv) * wp_fail_go, p_conv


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
    ewpa_vs_punt_draws = active_draws - baseline_punt

    denom_keep = max(1e-6, fg.make_keep_to - fg.miss_keep_to)
    denom_burn = max(1e-6, fg.make_burn_to - fg.miss_burn_to)
    breakeven_keep = float(np.clip((punt_now["ewp"] - fg.miss_keep_to) / denom_keep, 0.0, 1.0))
    breakeven_burn = float(np.clip((punt_delay["ewp"] - fg.miss_burn_to) / denom_burn, 0.0, 1.0))

    best_option = max(
        [
            ("punt_delay" if burned_timeout else "punt", baseline_punt),
            ("field_goal", float(np.mean(active_draws))),
            ("go_for_it", ewp_go),
        ],
        key=lambda x: x[1],
    )[0]

    return {
        "kick_vs_punt_pct": round(float(np.mean(ewpa_vs_punt_draws)) * 100.0, 2),
        "kick_vs_punt_p05_pct": round(float(np.percentile(ewpa_vs_punt_draws, 5)) * 100.0, 2),
        "kick_vs_punt_p95_pct": round(float(np.percentile(ewpa_vs_punt_draws, 95)) * 100.0, 2),
        "prob_kick_beats_punt": round(float(np.mean(ewpa_vs_punt_draws > 0.0)), 3),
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
) -> dict:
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
    punt_delay = game_models.expected_punt_wp(replace(state, yardline_100=min(80.0, state.yardline_100 + 5.0)))
    ewp_go, p_conv = _evaluate_go_for_it(game_models, state)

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
