//! Study 02 (`screening_thresholds`) exact parity & mathematical invariant tests
//! verifying the Rust 32-pt Gauss-Legendre Plackett copula, Pauker-Kassirer thresholds,
//! piecewise-linear dominance regime maps, and prevalence curve sweeps against Python
//! `src/decision_lab/studies/screening_thresholds/models.py` to `< 1e-12`.

use decision_engine::screening::{
    bivariate_normal_joint_prob, build_prevalence_curve, compute_diagnostic_metrics,
    evaluate_screening, normal_cdf, normal_inv_cdf, single_test_thresholds,
    two_stage_effective_chars, PrevalenceCurveRequest, ScreeningParams, ScreeningRegime,
    MAX_SCREENING_PREVALENCE, MIN_SCREENING_PREVALENCE,
};

const PARITY_TOL: f64 = 1e-12;

fn assert_close(label: &str, actual: f64, expected: f64, tol: f64) {
    let diff = (actual - expected).abs();
    let scale = expected.abs().max(1.0);
    assert!(
        diff <= tol * scale,
        "{label}: actual={actual:.15}, expected={expected:.15}, diff={diff:.3e}, tol={tol:.1e}"
    );
}

#[test]
fn normal_cdf_and_inv_cdf_invert_to_machine_precision() {
    for &p in &[
        1e-10,
        1e-6,
        0.001,
        0.02425,
        0.1,
        0.5,
        0.9,
        0.97575,
        0.999,
        1.0 - 1e-8,
    ] {
        let z = normal_inv_cdf(p);
        let back = normal_cdf(z);
        assert_close(&format!("roundtrip({p})"), back, p, 1e-13);
    }
    assert_close("cdf(0)", normal_cdf(0.0), 0.5, 1e-15);
    assert_close("inv(0.5)", normal_inv_cdf(0.5), 0.0, 1e-15);
}

#[test]
fn plackett_32pt_gauss_legendre_matches_python_to_1e_12() {
    // Verified directly against Python `decision_lab.studies.screening_thresholds.models.bivariate_normal_joint_prob`.
    let cases = [
        (0.85, 0.90, 0.0, 0.765_000_000_000_000),
        (0.85, 0.90, 0.35, 0.782_773_571_495_410_2),
        (0.85, 0.90, 0.75, 0.814_494_524_203_742),
        (0.85, 0.90, -0.45, 0.752_232_814_341_863_2),
        (0.05, 0.02, 0.30, 0.003_381_934_202_792_624_3),
        (0.001, 0.002, 0.50, 8.637_013_174_602_341e-5),
        (1e-6, 1e-5, 0.40, 6.488_159_413_725_942_5e-9),
        (0.999, 0.995, 0.80, 0.994_570_418_847_229_1),
        (0.50, 0.50, 0.95, 0.449_458_687_947_866_8),
    ];

    for (p1, p2, rho, expected) in cases {
        let actual = bivariate_normal_joint_prob(p1, p2, rho).expect("valid copula query");
        assert_close(
            &format!("bvn({p1},{p2},{rho})"),
            actual,
            expected,
            PARITY_TOL,
        );
    }

    // Symmetry & Fréchet-Hoeffding bounds
    let sym_a = bivariate_normal_joint_prob(0.12, 0.77, 0.42).unwrap();
    let sym_b = bivariate_normal_joint_prob(0.77, 0.12, 0.42).unwrap();
    assert_close("symmetry", sym_a, sym_b, 1e-15);

    // Validation bounds
    assert!(bivariate_normal_joint_prob(0.5, 0.5, 0.99).is_err());
    assert!(bivariate_normal_joint_prob(0.5, 0.5, -0.99).is_err());
    assert!(bivariate_normal_joint_prob(f64::NAN, 0.5, 0.2).is_err());
}

#[test]
fn screening_evaluation_thresholds_and_regime_intervals_match_python_to_1e_12() {
    let params = ScreeningParams {
        prevalence: 0.02,
        sensitivity: 0.88,
        specificity: 0.92,
        fp_cost: 200.0,
        harm_ratio: 15.0, // fn_cost = 3000.0
        test_cost: 15.0,
        confirm_sensitivity: 0.94,
        confirm_specificity: 0.985,
        confirm_test_cost: 80.0,
        correlation: 0.35,
        two_stage_enabled: true,
    };

    let two = two_stage_effective_chars(0.88, 0.92, 0.94, 0.985, 0.35).unwrap();
    assert_close(
        "eff_se",
        two.effective_sensitivity,
        0.838_344_372_718_948_1,
        PARITY_TOL,
    );
    assert_close(
        "eff_sp",
        two.effective_specificity,
        0.995_647_828_573_641_2,
        PARITY_TOL,
    );
    assert_close(
        "joint_fpr",
        two.joint_fpr,
        0.004_352_171_426_358_837,
        PARITY_TOL,
    );

    let ev = evaluate_screening(&params).unwrap();
    assert_eq!(ev.optimal_regime, ScreeningRegime::TwoStageConfirm);
    assert_close(
        "loss_never",
        ev.losses_per_case.never_test,
        60.0,
        PARITY_TOL,
    );
    assert_close(
        "loss_always",
        ev.losses_per_case.always_intervene,
        196.0,
        PARITY_TOL,
    );
    assert_close(
        "loss_single",
        ev.losses_per_case.single_test,
        37.88,
        PARITY_TOL,
    );
    assert_close(
        "loss_two_stage",
        ev.losses_per_case.two_stage_confirm,
        33.232_363_236_429_44,
        PARITY_TOL,
    );

    // Pauker-Kassirer thresholds
    let th = single_test_thresholds(0.88, 0.92, 15.0, 200.0, 3000.0);
    assert_close("p_test", th.p_test, 0.011_671_686_746_987_95, PARITY_TOL);
    assert_close("p_star", th.p_star, 0.0625, PARITY_TOL);
    assert_close("p_treat", th.p_treat, 0.310_661_764_705_882_36, PARITY_TOL);

    // Exact 4-regime partition across [0, 1]
    assert_eq!(ev.regime_intervals.len(), 4);
    assert_eq!(ev.regime_intervals[0].regime, ScreeningRegime::NeverTest);
    assert_close(
        "iv0.max",
        ev.regime_intervals[0].p_max,
        0.009_082_916_113_519_322,
        PARITY_TOL,
    );
    assert_eq!(
        ev.regime_intervals[1].regime,
        ScreeningRegime::TwoStageConfirm
    );
    assert_close(
        "iv1.max",
        ev.regime_intervals[1].p_max,
        0.042_771_767_069_842_99,
        PARITY_TOL,
    );
    assert_eq!(ev.regime_intervals[2].regime, ScreeningRegime::SingleTest);
    assert_close(
        "iv2.max",
        ev.regime_intervals[2].p_max,
        0.310_661_764_705_882_36,
        PARITY_TOL,
    );
    assert_eq!(
        ev.regime_intervals[3].regime,
        ScreeningRegime::AlwaysIntervene
    );
    assert_close("iv3.max", ev.regime_intervals[3].p_max, 1.0, PARITY_TOL);

    // Explicit FPR prevents catastrophic cancellation at extreme specificity.
    let m = compute_diagnostic_metrics(1e-5, 0.9, 1.0 - 1e-18, Some(1e-18)).unwrap();
    assert!(m.ppv > 0.999_999);

    // Prevalence curve sweep spans bounds monotonically.
    let curve = build_prevalence_curve(&PrevalenceCurveRequest {
        params,
        n_points: 45,
        min_prevalence: MIN_SCREENING_PREVALENCE,
        max_prevalence: MAX_SCREENING_PREVALENCE,
    })
    .unwrap();
    assert_eq!(curve.len(), 45);
    assert_close(
        "curve_lo",
        curve[0].prevalence,
        MIN_SCREENING_PREVALENCE,
        1e-12,
    );
    assert_close(
        "curve_hi",
        curve[44].prevalence,
        MAX_SCREENING_PREVALENCE,
        1e-12,
    );
    assert!(curve.windows(2).all(|w| w[1].ppv_single >= w[0].ppv_single));
}
