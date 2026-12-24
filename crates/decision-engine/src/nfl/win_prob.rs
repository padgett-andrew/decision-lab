//! Half-aware clock transitions, 13-feature calibrated Win Probability,
//! close-finish probability, option-value timeout pricing, and expected punt WP.

use std::collections::BTreeMap;

use crate::nfl::kicking::expit;
use crate::nfl::types::{NflClockState, NflPuntLookupEntry, NflPuntSummary};

/// Regulation half length in seconds (`30 min = 1800 s`).
pub const HALF_SECONDS: f64 = 1_800.0;
const FINAL_FOUR_MIN_SECONDS: f64 = 240.0;
const LATE_Q4_SECONDS: f64 = 300.0;
const TWO_MIN_WARNING_SECONDS: f64 = 120.0;
const ONE_SCORE_MARGIN: f64 = 8.0;

fn dot_product(x: &[f64], b: &[f64]) -> f64 {
    x.iter().zip(b.iter()).map(|(&xi, &bi)| xi * bi).sum()
}

/// Resolve `half_seconds_remaining` from explicit override or `gsr`.
#[must_use]
pub fn resolve_half_seconds(gsr: f64, hsr: Option<f64>) -> f64 {
    let clamped_gsr = gsr.max(0.0);
    if let Some(h) = hsr {
        return h.max(0.0);
    }
    if clamped_gsr > HALF_SECONDS {
        clamped_gsr - HALF_SECONDS
    } else {
        clamped_gsr
    }
}

/// Return `true` when state is in the 1st half (including expired end-of-Q2 halftime `(1800, 0)`).
#[must_use]
pub fn is_first_half_state(gsr: f64, hsr: Option<f64>) -> bool {
    let clamped_gsr = gsr.max(0.0);
    let resolved_hsr = resolve_half_seconds(clamped_gsr, hsr);
    clamped_gsr > HALF_SECONDS || (clamped_gsr == HALF_SECONDS && resolved_hsr == 0.0)
}

/// Advance `(gsr, hsr)` without wrapping across halftime (`1800 s`) or increasing near `0`.
#[must_use]
pub fn advance_game_clock(gsr: f64, elapsed_sec: f64, hsr: Option<f64>) -> NflClockState {
    let elapsed = elapsed_sec.max(0.0);
    let clamped_gsr = gsr.max(0.0);
    let resolved_hsr = resolve_half_seconds(clamped_gsr, hsr);
    if is_first_half_state(clamped_gsr, Some(resolved_hsr)) {
        NflClockState {
            gsr: (clamped_gsr - elapsed).max(HALF_SECONDS),
            hsr: (resolved_hsr - elapsed).max(0.0),
        }
    } else {
        NflClockState {
            gsr: (clamped_gsr - elapsed).max(0.0),
            hsr: (resolved_hsr - elapsed).max(0.0),
        }
    }
}

/// Predict possession team's calibrated Win Probability (`0..1`) from the 13-feature WP model.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn predict_wp(
    wp_beta: &[f64],
    score_diff: f64,
    gsr: f64,
    yardline100: f64,
    posteam_spread: f64,
    posteam_to: u8,
    defteam_to: u8,
    down: u8,
    ydstogo: f64,
    total_line: f64,
    hsr: Option<f64>,
) -> f64 {
    let clamped_gsr = gsr.max(0.0);
    let t_frac = (clamped_gsr / 3_600.0).clamp(0.002, 1.0);
    let resolved_hsr = resolve_half_seconds(clamped_gsr, hsr);

    let score_time_scaled = score_diff / (clamped_gsr + 45.0).sqrt();
    let spread_time_scaled = posteam_spread * t_frac.sqrt();
    let field_pos_adv = (50.0 - yardline100) / 50.0;
    let down_penalty = (f64::from(down) - 1.0) * (1.0 - 0.3 * (yardline100 / 100.0));
    let ydstogo_penalty = ydstogo.clamp(1.0, 30.0).ln_1p() * if down >= 2 { 1.0 } else { 0.0 };

    let second_half =
        if clamped_gsr < HALF_SECONDS || (clamped_gsr == HALF_SECONDS && resolved_hsr > 0.0) {
            1.0
        } else {
            0.0
        };
    let closeness = (-((score_diff.abs() / 11.5).powf(1.5))).exp();
    let half_weight = second_half * (0.45 + 0.55 * (-clamped_gsr / 600.0).exp());
    let off_to_sqrt = f64::from(posteam_to.min(3)).sqrt();
    let def_to_sqrt = f64::from(defteam_to.min(3)).sqrt();
    let to_diff = (off_to_sqrt - def_to_sqrt) * closeness * half_weight;
    let late_q4 = if clamped_gsr <= LATE_Q4_SECONDS {
        1.0
    } else {
        0.0
    };
    let late_bonus = off_to_sqrt * (-((score_diff.abs() / 7.5).powf(1.5))).exp() * late_q4;

    let scoring_zone_fp = field_pos_adv.max(0.0);
    let scoring_zone_fp_sq = scoring_zone_fp * scoring_zone_fp;
    let field_pos_late_q4 = field_pos_adv * (-clamped_gsr / 450.0).exp();
    let two_min_scoring_fp = if resolved_hsr > 0.0 && resolved_hsr <= TWO_MIN_WARNING_SECONDS {
        scoring_zone_fp
    } else {
        0.0
    };
    let score_total_interaction = score_time_scaled * ((total_line - 45.0) / 10.0);

    let x = [
        1.0,
        score_time_scaled,
        score_diff / 10.0,
        spread_time_scaled,
        field_pos_adv,
        down_penalty,
        ydstogo_penalty,
        to_diff,
        late_bonus,
        scoring_zone_fp_sq,
        field_pos_late_q4,
        two_min_scoring_fp,
        score_total_interaction,
    ];
    expit(dot_product(&x, wp_beta))
}

/// Probability the game enters the final 4 minutes within one score (`<= 8` pts).
#[must_use]
pub fn close_finish_prob(
    close_finish_beta: &[f64],
    score_diff: f64,
    gsr: f64,
    posteam_spread: f64,
    hsr: Option<f64>,
) -> f64 {
    if is_first_half_state(gsr, hsr) {
        return 0.0;
    }
    if gsr <= FINAL_FOUR_MIN_SECONDS {
        return if score_diff.abs() <= ONE_SCORE_MARGIN {
            1.0
        } else {
            (-((score_diff.abs() - ONE_SCORE_MARGIN) / 5.0)).exp()
        };
    }
    let lead_sign = if score_diff > 0.0 {
        1.0
    } else if score_diff < 0.0 {
        -1.0
    } else {
        0.0
    };
    let leader_spread = lead_sign * posteam_spread;
    let x = [
        1.0,
        score_diff.abs(),
        gsr / HALF_SECONDS,
        score_diff.abs() / (gsr - 200.0).max(60.0).sqrt(),
        leader_spread / 10.0,
    ];
    expit(dot_product(&x, close_finish_beta))
}

/// Option-value marginal Win Probability lost by burning 1 timeout in the 2nd half.
#[must_use]
pub fn timeout_option_value(
    close_finish_beta: &[f64],
    late_to_value_wp: f64,
    score_diff: f64,
    gsr: f64,
    posteam_spread: f64,
    timeouts_before: u8,
    hsr: Option<f64>,
) -> f64 {
    if timeouts_before == 0 || is_first_half_state(gsr, hsr) {
        return 0.0;
    }
    let p_close = close_finish_prob(close_finish_beta, score_diff, gsr, posteam_spread, hsr);
    let mult = match timeouts_before {
        3 => 0.78,
        2 => 1.0,
        _ => 1.28,
    };
    p_close * late_to_value_wp * mult
}

/// Integrate opponent Win Probability over empirical net-punt landing quantiles.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn expected_punt_wp(
    wp_beta: &[f64],
    punt_lookup: &BTreeMap<String, NflPuntLookupEntry>,
    yardline100: f64,
    score_diff: f64,
    gsr: f64,
    hsr: Option<f64>,
    spread: f64,
    off_to: u8,
    def_to: u8,
    total_line: f64,
) -> NflPuntSummary {
    let clamped = (yardline100.round() as i32).clamp(30, 60);
    let key = clamped.to_string();
    let entry = punt_lookup
        .get(&key)
        .or_else(|| punt_lookup.get("41"))
        .or_else(|| punt_lookup.values().next());
    let Some(entry) = entry else {
        return NflPuntSummary {
            ewp: 0.5,
            median_opp_own: 20.0,
            tb_pct: 0.0,
        };
    };
    if entry.opp_yl100_quantiles.is_empty() {
        return NflPuntSummary {
            ewp: 0.5,
            median_opp_own: 20.0,
            tb_pct: 0.0,
        };
    }

    let clock_after = advance_game_clock(gsr, 6.0, hsr);
    let sum_opp: f64 = entry
        .opp_yl100_quantiles
        .iter()
        .map(|&opp_yl| {
            predict_wp(
                wp_beta,
                -score_diff,
                clock_after.gsr,
                opp_yl,
                -spread,
                def_to,
                off_to,
                1,
                10.0,
                total_line,
                Some(clock_after.hsr),
            )
        })
        .sum();
    NflPuntSummary {
        ewp: 1.0 - sum_opp / (entry.opp_yl100_quantiles.len() as f64),
        median_opp_own: entry.median_opp_own,
        tb_pct: entry.tb_pct,
    }
}
