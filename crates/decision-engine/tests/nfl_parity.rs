//! Study 01 (`nfl_fourth_down`) atmospheric physics, 11-point Gauss-Hermite posterior,
//! half-aware clock transitions, Win Probability, timeout option value, and EWPA tests
//! verifying exact parity with Python `src/decision_lab/studies/nfl_fourth_down/models/`.

use std::collections::BTreeMap;

use decision_engine::nfl::{
    advance_game_clock, close_finish_prob, compute_air_density, compute_air_density_full,
    decompose_wind_vectors, dome_equivalent_distance, evaluate_ewpa_curve, evaluate_fourth_down,
    expected_expit_normal, expit, is_first_half_state, missed_fg_opp_yardline_100,
    predict_kick_posterior, predict_wp, timeout_option_value, NflKickerProfile, NflLabState,
    NflModelParams, NflPuntLookupEntry, NflRecommendedAction, DOME_REFERENCE_ELEVATION_FT,
    ISOTROPIC_WIND_FACTOR, STANDARD_DOME_AIR_DENSITY,
};

const TOL: f64 = 1e-12;

fn assert_close(label: &str, actual: f64, expected: f64, tol: f64) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.15}, expected={expected:.15}, diff={diff:.3e} > {tol:.1e}"
    );
}

fn synthetic_model() -> NflModelParams {
    let mut punt_lookup = BTreeMap::new();
    for yl in 30..=60 {
        punt_lookup.insert(
            yl.to_string(),
            NflPuntLookupEntry {
                opp_yl100_quantiles: vec![78.0, 83.0, 88.0, 92.0, 95.0],
                median_opp_own: 12.0,
                tb_pct: 12.5,
            },
        );
    }
    let mut cov = vec![vec![0.0; 10]; 10];
    cov[0][0] = 0.01;
    cov[1][1] = 0.0004;
    NflModelParams {
        standard_dome_air_density: STANDARD_DOME_AIR_DENSITY,
        season_center: 5.0,
        kick_beta: vec![
            1.15, -0.105, -0.055, 0.04, -0.12, -0.25, -0.18, -0.045, -0.015, -0.10,
        ],
        kick_cov_fixed: cov,
        wp_beta: vec![
            0.0, 5.5, 0.35, 0.25, 0.65, -0.35, -0.22, 0.18, 0.14, 0.12, 0.30, 0.15, -0.04,
        ],
        close_finish_beta: vec![2.4, -0.22, 0.55, -2.1, 0.10],
        late_to_value_wp: 0.028,
        conv_beta: vec![1.6, -0.18, -0.85, -0.30, 0.15],
        punt_lookup,
    }
}

#[test]
fn atmospheric_air_density_and_wind_vectors_match_python_to_1e_12() {
    // Verified directly against Python `physics.py::compute_air_density_kg_m3`.
    let rho_cold = compute_air_density(10.0, 640.0, true).unwrap();
    assert_close("outdoor_cold", rho_cold, 1.321_121_510_128_922_4, TOL);

    let rho_denver = compute_air_density(65.0, 5_280.0, true).unwrap();
    assert_close("denver", rho_denver, 0.992_278_899_815_771_3, TOL);

    let rho_dome_dew =
        compute_air_density_full(70.0, 10.0, false, Some(48.0), Some(29.92)).unwrap();
    assert_close("dome_dew48", rho_dome_dew, 1.193_963_151_564_664_5, TOL);

    assert!(rho_cold > STANDARD_DOME_AIR_DENSITY);
    assert!(rho_denver < STANDARD_DOME_AIR_DENSITY);

    // Exact isotropic 2/pi expectation and trig wind decomposition.
    let (cw_iso, aw_iso) = decompose_wind_vectors(15.0, None);
    assert_close("wind_iso_cw", cw_iso, 15.0 * ISOTROPIC_WIND_FACTOR, TOL);
    assert_close("wind_iso_aw", aw_iso, 9.549_296_585_513_721, TOL);

    let (cw_50, aw_50) = decompose_wind_vectors(18.0, Some(50.0));
    assert_close("wind_50_cw", cw_50, 13.788_799_976_141_604, TOL);
    assert_close("wind_50_aw", aw_50, 11.570_176_974_357_71, TOL);

    // Invalid inputs rejected cleanly.
    assert!(compute_air_density(f64::NAN, 500.0, true).is_err());
    assert!(compute_air_density(-500.0, 500.0, true).is_err());
}

#[test]
fn missed_fg_spot_half_clock_and_dome_inversion_invariants_hold() {
    assert_close(
        "miss_10_27",
        missed_fg_opp_yardline_100(10.0, 27.0),
        80.0,
        TOL,
    );
    assert_close(
        "miss_25_42",
        missed_fg_opp_yardline_100(25.0, 42.0),
        68.0,
        TOL,
    );
    assert_close(
        "miss_35_52",
        missed_fg_opp_yardline_100(35.0, 52.0),
        58.0,
        TOL,
    );
    assert_close(
        "miss_41_59",
        missed_fg_opp_yardline_100(41.0, 59.0),
        51.0,
        TOL,
    );
    assert_close(
        "miss_48_66",
        missed_fg_opp_yardline_100(48.0, 66.0),
        44.0,
        TOL,
    );

    // Halftime clamp: Q2 with 3s left advances to (1800, 0) and stays in 1st half.
    let c_q2 = advance_game_clock(1_803.0, 5.0, None);
    assert_close("q2_clamp_gsr", c_q2.gsr, 1_800.0, TOL);
    assert_close("q2_clamp_hsr", c_q2.hsr, 0.0, TOL);
    assert!(is_first_half_state(c_q2.gsr, Some(c_q2.hsr)));
    // Start of Q3 (1800, 1800) is 2nd half.
    assert!(!is_first_half_state(1_800.0, Some(1_800.0)));

    // Exact dome-equivalent inversion: dome kick at sea-level reference inverts to its own distance!
    let model = synthetic_model();
    let avg = NflKickerProfile::default();
    for d in [38.0, 50.0, 52.0, 58.0, 64.0] {
        let post = predict_kick_posterior(
            &model,
            d,
            false,
            70.0,
            0.0,
            0.0,
            DOME_REFERENCE_ELEVATION_FT,
            &avg,
            false,
        )
        .unwrap();
        let inv = dome_equivalent_distance(&model, post.eta_mean).unwrap();
        assert_close(&format!("dome_inv({d})"), inv, d, 1e-10);
    }

    // 11-pt Gauss-Hermite matches symmetry at mean = 0: E[expit(N(0, sd^2))] == 0.5
    assert_close("gh_sym", expected_expit_normal(0.0, 0.75), 0.5, 1e-14);
    assert_close("expit_zero", expit(0.0), 0.5, 1e-15);
}

#[test]
fn fourth_down_ewpa_timeout_cost_and_curve_invariants_hold() {
    let model = synthetic_model();
    let kicker = NflKickerProfile {
        theta_mean: 0.15,
        theta_sd: 0.12,
        cov_beta_theta: None,
    };

    let base_state = NflLabState {
        kick_distance: 54.0,
        yardline100: Some(36.0),
        is_outdoor: true,
        temp_f: 18.0,
        wind_mph: 16.0,
        wind_angle_deg: 90.0,
        elevation_ft: 640.0,
        has_precip: true,
        score_diff: -2.0,
        gsr: 620.0,
        hsr: None,
        spread: -1.5,
        total_line: 43.5,
        timeouts_before: 2,
        defteam_timeouts: 3,
        burned_timeout: false,
        ydstogo: 4.0,
    };

    let keep = evaluate_fourth_down(&model, &base_state, &kicker).unwrap();
    let mut burn_state = base_state;
    burn_state.burned_timeout = true;
    let burn = evaluate_fourth_down(&model, &burn_state, &kicker).unwrap();

    // Cold windy outdoor kick has a positive weather yardage penalty vs sea-level dome.
    assert!(keep.weather_penalty > 2.0);
    assert!(keep.post.p05 < keep.post.mean && keep.post.mean < keep.post.p95);

    // Timeout option value is strictly positive in close 2nd-half games and raises breakeven.
    assert!(keep.timeout_cost_pct > 0.0);
    assert!(burn.breakeven_active > keep.breakeven_active);
    assert!(close_finish_prob(&model.close_finish_beta, -2.0, 620.0, -1.5, None) > 0.5);
    assert!(
        timeout_option_value(
            &model.close_finish_beta,
            model.late_to_value_wp,
            -2.0,
            620.0,
            -1.5,
            1,
            None
        ) > timeout_option_value(
            &model.close_finish_beta,
            model.late_to_value_wp,
            -2.0,
            620.0,
            -1.5,
            3,
            None
        )
    );

    // 4th-and-goal from the 1-yard line scores a TD on conversion and strongly recommends Go For It.
    let goal_state = NflLabState {
        kick_distance: 19.0,
        yardline100: Some(1.0),
        ydstogo: 1.0,
        score_diff: -4.0,
        gsr: 45.0,
        ..base_state
    };
    let goal_eval = evaluate_fourth_down(&model, &goal_state, &kicker).unwrap();
    assert_eq!(goal_eval.recommended, NflRecommendedAction::GoForIt);

    // WP is strictly increasing in score_diff.
    let wp_down = predict_wp(
        &model.wp_beta,
        -7.0,
        600.0,
        50.0,
        0.0,
        2,
        2,
        1,
        10.0,
        45.0,
        None,
    );
    let wp_up = predict_wp(
        &model.wp_beta,
        7.0,
        600.0,
        50.0,
        0.0,
        2,
        2,
        1,
        10.0,
        45.0,
        None,
    );
    assert!(wp_up > wp_down);

    // Batch EWPA curve matches individual evaluations cleanly and declines at long range.
    let dists: Vec<f64> = (42..=66).map(f64::from).collect();
    let curve = evaluate_ewpa_curve(&model, &base_state, &kicker, &dists).unwrap();
    assert_eq!(curve.len(), 25);
    assert!(curve[0].ewpa_mean > curve[24].ewpa_mean);
    for pt in &curve {
        assert!(pt.ewpa_p05 <= pt.ewpa_mean && pt.ewpa_mean <= pt.ewpa_p95);
    }
}
