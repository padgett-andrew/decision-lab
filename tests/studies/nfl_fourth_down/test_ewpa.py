"""Comprehensive offline unit tests for NFL EWPA spot geometry, counterfactuals, and clock boundaries."""

from __future__ import annotations

from dataclasses import replace

import pytest

from decision_lab.studies.nfl_fourth_down.models.ewpa import (
    evaluate_fourth_down_decision,
    missed_fg_opp_yardline_100,
)
from decision_lab.studies.nfl_fourth_down.models.types import (
    DecisionOptions,
    GameState,
    KickConditions,
)
from decision_lab.studies.nfl_fourth_down.models.wp_features import (
    WP_FEATURE_NAMES,
    advance_game_clock,
    build_wp_features_single,
)
from tests.studies.nfl_fourth_down.fixtures import make_synthetic_models


@pytest.mark.parametrize(
    ("yl100", "kick_dist", "expected_opp_yl100"),
    [
        # Spot opp 17 -> NFL 20-yd rule -> opponent takes over at own 20 -> opp_yl100 = 80
        (10.0, 27.0, 80.0),
        # Spot opp 32 -> opponent takes over at own 32 -> opp_yl100 = 68
        (25.0, 42.0, 68.0),
        # Spot opp 42 -> opponent takes over at own 42 -> opp_yl100 = 58
        (35.0, 52.0, 58.0),
        # Flagship BUF 41, 59-yd FG (8-yd hold) -> spot opp 49 -> opp_yl100 = 51
        (41.0, 59.0, 51.0),
        # Deep 66-yd FG from opp 48 (8-yd hold) -> spot kicking team's 44 -> opp_yl100 = 44
        (48.0, 66.0, 44.0),
    ],
)
def test_missed_fg_spot_geometry_and_wp_miss_exact_parity(
    yl100: float,
    kick_dist: float,
    expected_opp_yl100: float,
) -> None:
    """Pin missed-FG opponent field position across {10, 25, 35, 41, 48} and verify downstream wp_miss."""
    assert missed_fg_opp_yardline_100(yl100, kick_dist) == pytest.approx(expected_opp_yl100, abs=1e-12)

    km, gm = make_synthetic_models()
    state = GameState(
        score_diff=3.0,
        game_seconds_remaining=1100.0,
        yardline_100=yl100,
        posteam_spread=0.0,
        posteam_timeouts=3,
        defteam_timeouts=3,
        down=4,
        ydstogo=8,
    )
    cond = KickConditions(kick_distance=kick_dist, is_outdoor=0, temp_f=70.0, wind_mph=0.0)
    ev = evaluate_fourth_down_decision(km, gm, state, cond)

    gsr_after, hsr_after = advance_game_clock(state, 5.0)
    expected_wp_miss = 1.0 - gm.predict_wp(
        GameState(
            score_diff=-state.score_diff,
            game_seconds_remaining=gsr_after,
            yardline_100=expected_opp_yl100,
            posteam_spread=-state.posteam_spread,
            posteam_timeouts=state.defteam_timeouts,
            defteam_timeouts=state.posteam_timeouts,
            down=1,
            ydstogo=10,
            total_line=state.total_line,
            half_seconds_remaining=hsr_after,
        )
    )
    assert ev["wp_outcomes"]["fg_miss_keep_to"] == pytest.approx(round(expected_wp_miss, 4), abs=1e-4)


def test_missed_fg_wp_decreases_monotonically_as_kick_spot_retreats() -> None:
    """Missing a longer FG hands the opponent better field position, lowering kicking team's wp_miss."""
    km, gm = make_synthetic_models()
    wp_misses: list[float] = []
    for yl100, kd in ((10.0, 27.0), (25.0, 42.0), (35.0, 52.0), (41.0, 59.0), (48.0, 66.0)):
        state = GameState(0.0, 1000.0, yl100, 0.0, 3, 3, down=4, ydstogo=8)
        cond = KickConditions(kick_distance=kd, is_outdoor=0, temp_f=70.0, wind_mph=0.0)
        ev = evaluate_fourth_down_decision(km, gm, state, cond)
        wp_misses.append(ev["wp_outcomes"]["fg_miss_keep_to"])

    assert wp_misses[0] > wp_misses[1] > wp_misses[2] > wp_misses[3] > wp_misses[4]


def test_burned_timeout_eliminates_free_lunch_go_for_it_and_aligns_clock() -> None:
    """When burned_timeout_to_kick=True, go_for_it must pay either TO burn or 5-yd delay (no free lunch)."""
    km, gm = make_synthetic_models()
    state = GameState(
        score_diff=3.0,
        game_seconds_remaining=900.0,
        yardline_100=38.0,
        posteam_spread=0.0,
        posteam_timeouts=3,
        defteam_timeouts=3,
        down=4,
        ydstogo=3,
    )
    cond = KickConditions(kick_distance=55.0, is_outdoor=1, temp_f=35.0, wind_mph=10.0)

    keep = evaluate_fourth_down_decision(km, gm, state, cond, DecisionOptions(burned_timeout_to_kick=False))
    burn = evaluate_fourth_down_decision(km, gm, state, cond, DecisionOptions(burned_timeout_to_kick=True))
    assert burn["wp_outcomes"]["go_for_it"] < keep["wp_outcomes"]["go_for_it"]

    # With 0 timeouts remaining under play-clock crunch, go_for_it must take the 5-yd delay penalty
    no_to_state = replace(state, posteam_timeouts=0)
    keep_0 = evaluate_fourth_down_decision(
        km, gm, no_to_state, cond, DecisionOptions(burned_timeout_to_kick=False)
    )
    burn_0 = evaluate_fourth_down_decision(km, gm, no_to_state, cond, DecisionOptions(burned_timeout_to_kick=True))
    assert burn_0["wp_outcomes"]["go_for_it"] < keep_0["wp_outcomes"]["go_for_it"]
    assert burn_0["wp_outcomes"]["p_convert_4th"] < keep_0["wp_outcomes"]["p_convert_4th"]

    # Pre/post-kick timeout cost alignment: both make and miss timeout deductions use gsr_after
    gsr_after, _ = advance_game_clock(state, 5.0)
    expected_miss_to_cost = gm.timeout_value_wp(state.score_diff, gsr_after, state.posteam_spread, 3)
    actual_miss_delta = keep["wp_outcomes"]["fg_miss_keep_to"] - burn["wp_outcomes"]["fg_miss_burn_to"]
    assert actual_miss_delta == pytest.approx(expected_miss_to_cost, abs=2e-4)


def test_fourth_and_goal_conversion_scores_touchdown_and_recommends_go_for_it() -> None:
    """4th-and-goal conversions award +7 TD + kickoff rather than 1st-and-goal at the 1-yd line."""
    km, gm = make_synthetic_models()
    state = GameState(
        score_diff=-4.0,
        game_seconds_remaining=600.0,
        yardline_100=2.0,
        posteam_spread=0.0,
        posteam_timeouts=3,
        defteam_timeouts=3,
        down=4,
        ydstogo=2,
    )
    cond = KickConditions(kick_distance=19.0, is_outdoor=0, temp_f=70.0, wind_mph=0.0)
    ev = evaluate_fourth_down_decision(km, gm, state, cond)

    gsr_after, hsr_after = advance_game_clock(state, 6.0)
    wp_td = 1.0 - gm.predict_wp(
        GameState(-3.0, gsr_after, 70.0, 0.0, 3, 3, down=1, ydstogo=10, half_seconds_remaining=hsr_after)
    )
    wp_fail = 1.0 - gm.predict_wp(
        GameState(4.0, gsr_after, 98.0, 0.0, 3, 3, down=1, ydstogo=10, half_seconds_remaining=hsr_after)
    )
    p_conv = ev["wp_outcomes"]["p_convert_4th"]
    expected_go = p_conv * wp_td + (1.0 - p_conv) * wp_fail
    assert ev["wp_outcomes"]["go_for_it"] == pytest.approx(expected_go, abs=2e-4)
    assert ev["ewpa"]["recommended"] == "go_for_it"


def test_late_q2_halftime_and_final_seconds_clock_boundaries() -> None:
    """Late-Q2 plays never wrap into Q3 timeout pricing and gsr < 5 never increases the clock."""
    km, gm = make_synthetic_models()
    late_q2 = GameState(
        score_diff=3.0,
        game_seconds_remaining=1803.0,
        yardline_100=38.0,
        posteam_spread=0.0,
        posteam_timeouts=2,
        defteam_timeouts=2,
        down=4,
        ydstogo=8,
    )
    gsr_after, hsr_after = advance_game_clock(late_q2, 5.0)
    assert gsr_after == 1800.0
    assert hsr_after == 0.0

    # End-of-Q2 halftime (gsr=1800, hsr=0) must keep 2nd-half timeout equity = 0 and 2-min bonus = 0
    feats_ht = build_wp_features_single(
        GameState(3.0, gsr_after, 25.0, 0.0, 3, 0, down=1, ydstogo=10, half_seconds_remaining=hsr_after)
    )
    assert feats_ht[WP_FEATURE_NAMES.index("timeout_diff_equity")] == 0.0
    assert feats_ht[WP_FEATURE_NAMES.index("two_min_scoring_fp")] == 0.0

    cond = KickConditions(kick_distance=55.0, is_outdoor=1, temp_f=40.0, wind_mph=5.0)
    ev_q2 = evaluate_fourth_down_decision(km, gm, late_q2, cond, DecisionOptions(burned_timeout_to_kick=True))
    assert ev_q2["ewpa"]["timeout_cost_wp_pct"] == 0.0
    assert ev_q2["ewpa"]["close_finish_prob_pct"] == 0.0
    assert ev_q2["wp_outcomes"]["fg_make_burn_to"] == ev_q2["wp_outcomes"]["fg_make_keep_to"]

    # Late-Q4 gsr < 5 clamps monotonically down to 0.0 (never jumps up to 5.0)
    late_q4 = replace(late_q2, game_seconds_remaining=3.0)
    gsr_q4, hsr_q4 = advance_game_clock(late_q4, 5.0)
    assert gsr_q4 == 0.0
    assert hsr_q4 == 0.0


def test_ewpa_timeout_cost_invariants() -> None:
    """Burning a 2nd-half timeout lowers EWPA and raises breakeven; 1st half and 0 TO have zero cost."""
    km, gm = make_synthetic_models()
    state = GameState(
        score_diff=10.0,
        game_seconds_remaining=1100.0,
        yardline_100=41.0,
        posteam_spread=-2.5,
        posteam_timeouts=3,
        defteam_timeouts=3,
        down=4,
        ydstogo=11,
    )
    cond = KickConditions(
        kick_distance=59.0,
        is_outdoor=1,
        temp_f=31.0,
        wind_mph=8.0,
        wind_dir_deg=225.0,
        stadium_azimuth_deg=0.0,
    )
    keep = evaluate_fourth_down_decision(km, gm, state, cond, DecisionOptions(burned_timeout_to_kick=False))
    burn = evaluate_fourth_down_decision(km, gm, state, cond, DecisionOptions(burned_timeout_to_kick=True))

    assert keep["ewpa"]["timeout_cost_wp_pct"] == 0.0
    assert burn["ewpa"]["timeout_cost_wp_pct"] > 0.0
    assert burn["ewpa"]["breakeven_burn_to_pct"] > keep["ewpa"]["breakeven_keep_to_pct"]
    assert burn["ewpa"]["kick_vs_punt_pct"] < keep["ewpa"]["kick_vs_punt_pct"]

    first_half = evaluate_fourth_down_decision(
        km, gm, replace(state, game_seconds_remaining=2400.0), cond, DecisionOptions(burned_timeout_to_kick=True)
    )
    assert first_half["ewpa"]["timeout_cost_wp_pct"] == 0.0

    no_to = evaluate_fourth_down_decision(
        km, gm, replace(state, posteam_timeouts=0), cond, DecisionOptions(burned_timeout_to_kick=True)
    )
    assert no_to["ewpa"]["timeout_cost_wp_pct"] == 0.0
