"""Timeout-aware Expected Win Probability Added (EWPA) 4th-down decision engine."""

from __future__ import annotations

import numpy as np

from decision_lab.studies.nfl_fourth_down.models.kicking import HierarchicalKickModel
from decision_lab.studies.nfl_fourth_down.models.win_prob import GameDecisionModels


def evaluate_fourth_down_decision(
    kick_model: HierarchicalKickModel,
    game_models: GameDecisionModels,
    yardline_100: int,
    ydstogo: int,
    score_diff: float,
    game_seconds_remaining: float,
    posteam_spread: float,
    posteam_timeouts: int,
    defteam_timeouts: int,
    is_outdoor: int,
    temp_f: float,
    wind_mph: float,
    wind_dir_deg: float | None = None,
    stadium_azimuth_deg: float = 0.0,
    elevation_ft: float = 640.0,
    dewpoint_f: float | None = None,
    altimeter_inhg: float = 29.92,
    has_precip: int = 0,
    season: int = 2026,
    kicker_id: str | None = None,
    burned_timeout_to_kick: bool = False,
    kick_distance_override: float | None = None,
    total_line: float = 45.0,
) -> dict:
    """Evaluate Kick (keep or burn TO) vs. Delay+Punt vs. Punt vs. Go For It with 90% CIs."""
    # Modern NFL field goals snap 8 yds behind LOS (+ 10 yd endzone = yardline_100 + 18)
    kick_distance = (
        float(kick_distance_override)
        if kick_distance_override is not None
        else float(yardline_100 + 18)
    )

    # 1. Posterior distribution for P(make)
    post = kick_model.predict_posterior(
        kick_distance=kick_distance,
        is_outdoor=is_outdoor,
        temp_f=temp_f,
        wind_mph=wind_mph,
        wind_dir_deg=wind_dir_deg,
        stadium_azimuth_deg=stadium_azimuth_deg,
        elevation_ft=elevation_ft,
        dewpoint_f=dewpoint_f,
        altimeter_inhg=altimeter_inhg,
        has_precip=has_precip,
        season=season,
        kicker_id=kicker_id,
    )
    p_draws = post["draws"]
    dome_equiv = kick_model.dome_equivalent_distance(
        kick_distance=kick_distance,
        is_outdoor=is_outdoor,
        temp_f=temp_f,
        wind_mph=wind_mph,
        wind_dir_deg=wind_dir_deg,
        stadium_azimuth_deg=stadium_azimuth_deg,
        elevation_ft=elevation_ft,
        dewpoint_f=dewpoint_f,
        altimeter_inhg=altimeter_inhg,
        has_precip=has_precip,
        season=season,
    )

    # Timeouts remaining if kept; option-value timeout cost if burned to switch into FG
    to_keep = posteam_timeouts
    timeout_cost_if_burned = game_models.timeout_value_wp(
        score_diff=score_diff,
        game_seconds_remaining=game_seconds_remaining,
        yardline_100=float(yardline_100),
        posteam_spread=posteam_spread,
        timeouts_before=posteam_timeouts,
        defteam_timeouts=defteam_timeouts,
    )
    close_finish_p = game_models.close_finish_prob(
        score_diff=score_diff,
        game_seconds_remaining=game_seconds_remaining,
        posteam_spread=posteam_spread,
    )

    # 2. WP if FG made (score_diff + 3, opp starts ~own 30 -> yl100=70 under 2024+ dynamic kickoff)
    wp_make_keep_to = 1.0 - game_models.predict_wp(
        score_diff=-(score_diff + 3.0),
        game_seconds_remaining=max(5.0, game_seconds_remaining - 5.0),
        yardline_100=70.0,
        posteam_spread=-posteam_spread,
        posteam_timeouts=defteam_timeouts,
        defteam_timeouts=to_keep,
        down=1,
        ydstogo=10,
        total_line=total_line,
    )
    # Option-value timeout cost if a timeout was burned before making the kick (slightly lower if up +3 more)
    to_cost_make = game_models.timeout_value_wp(
        score_diff=score_diff + 3.0,
        game_seconds_remaining=max(5.0, game_seconds_remaining - 5.0),
        yardline_100=70.0,
        posteam_spread=posteam_spread,
        timeouts_before=posteam_timeouts,
        defteam_timeouts=defteam_timeouts,
    )
    wp_make_burn_to = max(0.0, wp_make_keep_to - to_cost_make)

    # 3. WP if FG missed (opp takes over at spot of kick = yardline_100 + hold_offset)
    hold_offset = max(7.0, kick_distance - float(yardline_100) - 10.0)
    spot_from_own = max(20.0, 100.0 - float(yardline_100 + hold_offset))
    opp_yl100_on_miss = 100.0 - spot_from_own

    wp_miss_keep_to = 1.0 - game_models.predict_wp(
        score_diff=-score_diff,
        game_seconds_remaining=max(5.0, game_seconds_remaining - 5.0),
        yardline_100=opp_yl100_on_miss,
        posteam_spread=-posteam_spread,
        posteam_timeouts=defteam_timeouts,
        defteam_timeouts=to_keep,
        down=1,
        ydstogo=10,
        total_line=total_line,
    )
    wp_miss_burn_to = max(0.0, wp_miss_keep_to - timeout_cost_if_burned)

    # 4. Punt options (keeping timeout!)
    punt_now = game_models.expected_punt_wp(
        score_diff=score_diff,
        game_seconds_remaining=game_seconds_remaining,
        yardline_100=yardline_100,
        posteam_spread=posteam_spread,
        posteam_timeouts=to_keep,
        defteam_timeouts=defteam_timeouts,
        total_line=total_line,
    )
    punt_delay = game_models.expected_punt_wp(
        score_diff=score_diff,
        game_seconds_remaining=game_seconds_remaining,
        yardline_100=min(80, yardline_100 + 5),
        posteam_spread=posteam_spread,
        posteam_timeouts=to_keep,
        defteam_timeouts=defteam_timeouts,
        total_line=total_line,
    )

    # 5. Go-for-it option (keeping timeout)
    p_conv = game_models.predict_fourth_down_conversion(
        ydstogo,
        yardline_100,
        posteam_spread=posteam_spread,
        total_line=total_line,
    )
    conv_yl100 = max(1.0, float(yardline_100 - ydstogo - 3))
    wp_conv = game_models.predict_wp(
        score_diff=score_diff,
        game_seconds_remaining=max(5.0, game_seconds_remaining - 6.0),
        yardline_100=conv_yl100,
        posteam_spread=posteam_spread,
        posteam_timeouts=to_keep,
        defteam_timeouts=defteam_timeouts,
        down=1,
        ydstogo=10,
        total_line=total_line,
    )
    wp_fail_go = 1.0 - game_models.predict_wp(
        score_diff=-score_diff,
        game_seconds_remaining=max(5.0, game_seconds_remaining - 6.0),
        yardline_100=float(100 - yardline_100),
        posteam_spread=-posteam_spread,
        posteam_timeouts=defteam_timeouts,
        defteam_timeouts=to_keep,
        down=1,
        ydstogo=10,
        total_line=total_line,
    )
    ewp_go = p_conv * wp_conv + (1.0 - p_conv) * wp_fail_go

    # 6. Combine kick distributions
    ewp_kick_keep_draws = p_draws * wp_make_keep_to + (1.0 - p_draws) * wp_miss_keep_to
    ewp_kick_burn_draws = p_draws * wp_make_burn_to + (1.0 - p_draws) * wp_miss_burn_to

    ewp_kick_keep = float(np.mean(ewp_kick_keep_draws))
    ewp_kick_burn = float(np.mean(ewp_kick_burn_draws))
    timeout_cost_wp = max(0.0, ewp_kick_keep - ewp_kick_burn) if burned_timeout_to_kick else 0.0

    # Active kick branch based on burned_timeout_to_kick toggle
    active_draws = ewp_kick_burn_draws if burned_timeout_to_kick else ewp_kick_keep_draws
    baseline_punt = punt_delay["ewp"] if burned_timeout_to_kick else punt_now["ewp"]
    ewpa_vs_punt_draws = active_draws - baseline_punt

    # Breakeven P(make) to beat Punt
    denom_keep = max(1e-6, wp_make_keep_to - wp_miss_keep_to)
    denom_burn = max(1e-6, wp_make_burn_to - wp_miss_burn_to)
    breakeven_keep_to = float(np.clip((punt_now["ewp"] - wp_miss_keep_to) / denom_keep, 0.0, 1.0))
    breakeven_burn_to = float(np.clip((punt_delay["ewp"] - wp_miss_burn_to) / denom_burn, 0.0, 1.0))

    best_option = max(
        [
            ("punt_delay" if burned_timeout_to_kick else "punt", baseline_punt),
            ("field_goal", float(np.mean(active_draws))),
            ("go_for_it", ewp_go),
        ],
        key=lambda x: x[1],
    )[0]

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
            "fg_make_keep_to": round(wp_make_keep_to, 4),
            "fg_make_burn_to": round(wp_make_burn_to, 4),
            "fg_miss_keep_to": round(wp_miss_keep_to, 4),
            "fg_miss_burn_to": round(wp_miss_burn_to, 4),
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
        "ewpa": {
            "kick_vs_punt_pct": round(float(np.mean(ewpa_vs_punt_draws)) * 100.0, 2),
            "kick_vs_punt_p05_pct": round(float(np.percentile(ewpa_vs_punt_draws, 5)) * 100.0, 2),
            "kick_vs_punt_p95_pct": round(float(np.percentile(ewpa_vs_punt_draws, 95)) * 100.0, 2),
            "prob_kick_beats_punt": round(float(np.mean(ewpa_vs_punt_draws > 0.0)), 3),
            "timeout_cost_wp_pct": round(timeout_cost_wp * 100.0, 2),
            "timeout_option_value_pct": round((ewp_kick_keep - ewp_kick_burn) * 100.0, 2),
            "close_finish_prob_pct": round(close_finish_p * 100.0, 1),
            "breakeven_keep_to_pct": round(breakeven_keep_to * 100.0, 1),
            "breakeven_burn_to_pct": round(breakeven_burn_to * 100.0, 1),
            "recommended": best_option,
        },
    }
