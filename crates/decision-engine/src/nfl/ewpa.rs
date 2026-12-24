//! Timeout-aware Expected Win Probability Added (EWPA) 4th-down decision engine.
//!
//! Matches `src/decision_lab/studies/nfl_fourth_down/models/ewpa.py` and replaces
//! `apadgett-com/src/scripts/sports-lab/model.ts`.

use crate::error::EngineError;
use crate::nfl::kicking::{dome_equivalent_distance, expit, predict_kick_posterior};
use crate::nfl::types::{
    NflEwpaCurvePoint, NflFourthDownEval, NflKickerProfile, NflLabState, NflModelParams,
    NflRecommendedAction,
};
use crate::nfl::win_prob::{
    advance_game_clock, close_finish_prob, expected_punt_wp, is_first_half_state, predict_wp,
    timeout_option_value,
};

const MIN_HOLD_OFFSET_YARDS: f64 = 7.0;
const ENDZONE_DEPTH_YARDS: f64 = 10.0;
const MIN_MISSED_FG_OPP_OWN_YD: f64 = 20.0;
const MAX_MISSED_FG_OPP_OWN_YD: f64 = 99.0;
const DELAY_PENALTY_YARDS: f64 = 5.0;
const KICKOFF_OPP_YL100: f64 = 70.0;

fn resolve_yardline100(state: &NflLabState) -> f64 {
    match state.yardline100 {
        Some(yl) if yl.is_finite() => yl.clamp(1.0, 99.0),
        _ => (state.kick_distance - 18.0).clamp(22.0, 55.0),
    }
}

/// Return opponent's `yardline_100` (yards to kicking team's endzone) after a missed FG.
///
/// Opponent takes over at `yardline100 + holdOffset` from its own goal line,
/// or at its own 20-yard line (`oppYl100 = 80`) whenever the spot is inside the 20.
#[must_use]
pub fn missed_fg_opp_yardline_100(yardline100: f64, kick_distance: f64) -> f64 {
    let hold_offset =
        (kick_distance - yardline100 - ENDZONE_DEPTH_YARDS).max(MIN_HOLD_OFFSET_YARDS);
    let opp_own_spot =
        (yardline100 + hold_offset).clamp(MIN_MISSED_FG_OPP_OWN_YD, MAX_MISSED_FG_OPP_OWN_YD);
    100.0 - opp_own_spot
}

struct KickBranchWps {
    wp_make_keep: f64,
    wp_make_burn: f64,
    wp_miss_keep: f64,
    wp_miss_burn: f64,
}

fn evaluate_kick_branch_wp(
    model: &NflModelParams,
    state: &NflLabState,
    yardline100: f64,
) -> KickBranchWps {
    let clock_after = advance_game_clock(state.gsr, 5.0, state.hsr);
    let first_half = is_first_half_state(state.gsr, state.hsr);
    let def_to = state.defteam_timeouts;

    let wp_make_keep = 1.0
        - predict_wp(
            &model.wp_beta,
            -(state.score_diff + 3.0),
            clock_after.gsr,
            KICKOFF_OPP_YL100,
            -state.spread,
            def_to,
            state.timeouts_before,
            1,
            10.0,
            state.total_line,
            Some(clock_after.hsr),
        );
    let to_cost_make = if first_half {
        0.0
    } else {
        timeout_option_value(
            &model.close_finish_beta,
            model.late_to_value_wp,
            state.score_diff + 3.0,
            clock_after.gsr,
            state.spread,
            state.timeouts_before,
            Some(clock_after.hsr),
        )
    };
    let wp_make_burn = (wp_make_keep - to_cost_make).max(0.0);

    let opp_yl_miss = missed_fg_opp_yardline_100(yardline100, state.kick_distance);
    let wp_miss_keep = 1.0
        - predict_wp(
            &model.wp_beta,
            -state.score_diff,
            clock_after.gsr,
            opp_yl_miss,
            -state.spread,
            def_to,
            state.timeouts_before,
            1,
            10.0,
            state.total_line,
            Some(clock_after.hsr),
        );
    let to_cost_miss = if first_half {
        0.0
    } else {
        timeout_option_value(
            &model.close_finish_beta,
            model.late_to_value_wp,
            state.score_diff,
            clock_after.gsr,
            state.spread,
            state.timeouts_before,
            Some(clock_after.hsr),
        )
    };
    let wp_miss_burn = (wp_miss_keep - to_cost_miss).max(0.0);

    KickBranchWps {
        wp_make_keep,
        wp_make_burn,
        wp_miss_keep,
        wp_miss_burn,
    }
}

fn evaluate_go_for_it_from_state(
    model: &NflModelParams,
    state: &NflLabState,
    yardline100: f64,
    ydstogo: f64,
    burn_timeout: bool,
) -> (f64, f64) {
    let cb = &model.conv_beta;
    let implied_pos_pts = 0.5 * (state.total_line + state.spread);
    let eta_conv = cb.first().copied().unwrap_or(0.0)
        + cb.get(1).copied().unwrap_or(0.0) * ydstogo
        + cb.get(2).copied().unwrap_or(0.0) * ydstogo.ln_1p()
        + cb.get(3).copied().unwrap_or(0.0) * (yardline100 / 100.0)
        + cb.get(4).copied().unwrap_or(0.0) * ((implied_pos_pts - 22.5) / 5.0);
    let p_conv = expit(eta_conv);

    let clock_after = advance_game_clock(state.gsr, 6.0, state.hsr);
    let first_half = is_first_half_state(state.gsr, state.hsr);
    let def_to = state.defteam_timeouts;
    let is_goal_to_go_td = ydstogo >= yardline100;

    let (conv_score_diff, mut wp_conv) = if is_goal_to_go_td {
        let sd = state.score_diff + 7.0;
        let wp = 1.0
            - predict_wp(
                &model.wp_beta,
                -sd,
                clock_after.gsr,
                KICKOFF_OPP_YL100,
                -state.spread,
                def_to,
                state.timeouts_before,
                1,
                10.0,
                state.total_line,
                Some(clock_after.hsr),
            );
        (sd, wp)
    } else {
        let conv_yl = (yardline100 - ydstogo - 3.0).max(1.0);
        let conv_ytg = conv_yl.round().clamp(1.0, 10.0);
        let wp = predict_wp(
            &model.wp_beta,
            state.score_diff,
            clock_after.gsr,
            conv_yl,
            state.spread,
            state.timeouts_before,
            def_to,
            1,
            conv_ytg,
            state.total_line,
            Some(clock_after.hsr),
        );
        (state.score_diff, wp)
    };

    let mut wp_fail = 1.0
        - predict_wp(
            &model.wp_beta,
            -state.score_diff,
            clock_after.gsr,
            100.0 - yardline100,
            -state.spread,
            def_to,
            state.timeouts_before,
            1,
            10.0,
            state.total_line,
            Some(clock_after.hsr),
        );

    if burn_timeout && !first_half {
        let to_cost_conv = timeout_option_value(
            &model.close_finish_beta,
            model.late_to_value_wp,
            conv_score_diff,
            clock_after.gsr,
            state.spread,
            state.timeouts_before,
            Some(clock_after.hsr),
        );
        let to_cost_fail = timeout_option_value(
            &model.close_finish_beta,
            model.late_to_value_wp,
            state.score_diff,
            clock_after.gsr,
            state.spread,
            state.timeouts_before,
            Some(clock_after.hsr),
        );
        wp_conv = (wp_conv - to_cost_conv).max(0.0);
        wp_fail = (wp_fail - to_cost_fail).max(0.0);
    }

    (p_conv, p_conv * wp_conv + (1.0 - p_conv) * wp_fail)
}

fn evaluate_go_for_it_branch(
    model: &NflModelParams,
    state: &NflLabState,
    yardline100: f64,
) -> (f64, f64) {
    if !state.burned_timeout {
        return evaluate_go_for_it_from_state(model, state, yardline100, state.ydstogo, false);
    }
    let delayed = evaluate_go_for_it_from_state(
        model,
        state,
        (yardline100 + DELAY_PENALTY_YARDS).min(MAX_MISSED_FG_OPP_OWN_YD),
        state.ydstogo + DELAY_PENALTY_YARDS,
        false,
    );
    if state.timeouts_before == 0 {
        return delayed;
    }
    let burned = evaluate_go_for_it_from_state(model, state, yardline100, state.ydstogo, true);
    if burned.1 >= delayed.1 {
        burned
    } else {
        delayed
    }
}

fn select_recommended(
    burned_timeout: bool,
    baseline_punt: f64,
    ewp_kick_mean: f64,
    ewp_go: f64,
) -> NflRecommendedAction {
    let mut best_action = if burned_timeout {
        NflRecommendedAction::DelayPunt
    } else {
        NflRecommendedAction::Punt
    };
    let mut best_ewp = baseline_punt;
    if ewp_kick_mean > best_ewp {
        best_ewp = ewp_kick_mean;
        best_action = NflRecommendedAction::FieldGoal;
    }
    if ewp_go > best_ewp {
        best_action = NflRecommendedAction::GoForIt;
    }
    best_action
}

/// Evaluate a complete NFL 4th-down decision (FG vs. Punt vs. Delay+Punt vs. Go For It).
pub fn evaluate_fourth_down(
    model: &NflModelParams,
    state: &NflLabState,
    kicker: &NflKickerProfile,
) -> Result<NflFourthDownEval, EngineError> {
    let yardline100 = resolve_yardline100(state);
    let post = predict_kick_posterior(
        model,
        state.kick_distance,
        state.is_outdoor,
        state.temp_f,
        state.wind_mph,
        state.wind_angle_deg,
        state.elevation_ft,
        kicker,
        state.has_precip,
    )?;
    let dome_equiv = dome_equivalent_distance(model, post.eta_mean)?;
    let fg = evaluate_kick_branch_wp(model, state, yardline100);
    let punt_now = expected_punt_wp(
        &model.wp_beta,
        &model.punt_lookup,
        yardline100,
        state.score_diff,
        state.gsr,
        state.hsr,
        state.spread,
        state.timeouts_before,
        state.defteam_timeouts,
        state.total_line,
    );
    let punt_delay = expected_punt_wp(
        &model.wp_beta,
        &model.punt_lookup,
        (yardline100 + DELAY_PENALTY_YARDS).min(60.0),
        state.score_diff,
        state.gsr,
        state.hsr,
        state.spread,
        state.timeouts_before,
        state.defteam_timeouts,
        state.total_line,
    );
    let (p_conv, ewp_go) = evaluate_go_for_it_branch(model, state, yardline100);

    let (wp_make, wp_miss, baseline_punt) = if state.burned_timeout {
        (fg.wp_make_burn, fg.wp_miss_burn, punt_delay.ewp)
    } else {
        (fg.wp_make_keep, fg.wp_miss_keep, punt_now.ewp)
    };

    let ewp_kick_mean = post.mean * wp_make + (1.0 - post.mean) * wp_miss;
    let ewp_kick_p05 = post.p05 * wp_make + (1.0 - post.p05) * wp_miss;
    let ewp_kick_p95 = post.p95 * wp_make + (1.0 - post.p95) * wp_miss;

    let ewp_kick_keep = post.mean * fg.wp_make_keep + (1.0 - post.mean) * fg.wp_miss_keep;
    let ewp_kick_burn = post.mean * fg.wp_make_burn + (1.0 - post.mean) * fg.wp_miss_burn;
    let timeout_cost = (ewp_kick_keep - ewp_kick_burn).max(0.0);

    let breakeven_keep = ((punt_now.ewp - fg.wp_miss_keep)
        / (fg.wp_make_keep - fg.wp_miss_keep).max(1e-6))
    .clamp(0.0, 1.0);
    let breakeven_burn = ((punt_delay.ewp - fg.wp_miss_burn)
        / (fg.wp_make_burn - fg.wp_miss_burn).max(1e-6))
    .clamp(0.0, 1.0);

    let close_finish_pct = close_finish_prob(
        &model.close_finish_beta,
        state.score_diff,
        state.gsr,
        state.spread,
        state.hsr,
    ) * 100.0;

    Ok(NflFourthDownEval {
        yardline100,
        post,
        dome_equiv,
        weather_penalty: dome_equiv - state.kick_distance,
        ewp_kick_mean,
        ewpa_mean: (ewp_kick_mean - baseline_punt) * 100.0,
        ewpa_p05: (ewp_kick_p05 - baseline_punt) * 100.0,
        ewpa_p95: (ewp_kick_p95 - baseline_punt) * 100.0,
        punt_now,
        punt_delay,
        ewp_go,
        p_conv,
        wp_make,
        wp_miss,
        breakeven_active: if state.burned_timeout {
            breakeven_burn
        } else {
            breakeven_keep
        },
        breakeven_keep,
        breakeven_burn,
        timeout_cost_pct: timeout_cost * 100.0,
        close_finish_pct,
        recommended: select_recommended(state.burned_timeout, baseline_punt, ewp_kick_mean, ewp_go),
    })
}

/// Evaluate EWPA across an array of kick distances in a single WASM call (for SVG curve rendering).
pub fn evaluate_ewpa_curve(
    model: &NflModelParams,
    state: &NflLabState,
    kicker: &NflKickerProfile,
    distances: &[f64],
) -> Result<Vec<NflEwpaCurvePoint>, EngineError> {
    let mut out = Vec::with_capacity(distances.len());
    for &d in distances {
        let mut s = *state;
        s.kick_distance = d;
        s.yardline100 = None;
        let yardline100 = resolve_yardline100(&s);
        let post = predict_kick_posterior(
            model,
            d,
            s.is_outdoor,
            s.temp_f,
            s.wind_mph,
            s.wind_angle_deg,
            s.elevation_ft,
            kicker,
            s.has_precip,
        )?;
        let fg = evaluate_kick_branch_wp(model, &s, yardline100);
        let punt_yl = if s.burned_timeout {
            (yardline100 + DELAY_PENALTY_YARDS).min(60.0)
        } else {
            yardline100
        };
        let baseline_punt = expected_punt_wp(
            &model.wp_beta,
            &model.punt_lookup,
            punt_yl,
            s.score_diff,
            s.gsr,
            s.hsr,
            s.spread,
            s.timeouts_before,
            s.defteam_timeouts,
            s.total_line,
        )
        .ewp;
        let (wp_make, wp_miss) = if s.burned_timeout {
            (fg.wp_make_burn, fg.wp_miss_burn)
        } else {
            (fg.wp_make_keep, fg.wp_miss_keep)
        };
        out.push(NflEwpaCurvePoint {
            distance: d,
            ewpa_mean: (post.mean * wp_make + (1.0 - post.mean) * wp_miss - baseline_punt) * 100.0,
            ewpa_p05: (post.p05 * wp_make + (1.0 - post.p05) * wp_miss - baseline_punt) * 100.0,
            ewpa_p95: (post.p95 * wp_make + (1.0 - post.p95) * wp_miss - baseline_punt) * 100.0,
        });
    }
    Ok(out)
}
