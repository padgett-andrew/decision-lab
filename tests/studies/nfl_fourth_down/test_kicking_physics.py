"""Standalone CI-runnable unit tests for atmospheric physics, Laplace kicking model, and JSON+NPZ persistence."""

from __future__ import annotations

import math
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from decision_lab.studies.nfl_fourth_down.ingest.datasets import load_model_bundle, save_model_bundle
from decision_lab.studies.nfl_fourth_down.models.kicking import (
    FEATURE_NAMES,
    HierarchicalKickModel,
    build_kick_feature_matrix,
    fit_hierarchical_kick_model,
)
from decision_lab.studies.nfl_fourth_down.models.kicking_laplace import (
    _compute_selection_diagnostics,
    _fit_laplace_given_tau,
    _select_optimal_tau,
)
from decision_lab.studies.nfl_fourth_down.models.physics import (
    DOME_REFERENCE_ELEVATION_FT,
    ISOTROPIC_WIND_FACTOR,
    STANDARD_DOME_AIR_DENSITY,
    compute_air_density_kg_m3,
    decompose_wind_vectors,
)
from decision_lab.studies.nfl_fourth_down.models.types import GameState, KickConditions
from decision_lab.studies.nfl_fourth_down.models.win_prob import GameDecisionModels
from tests.studies.nfl_fourth_down.fixtures import make_synthetic_models
from tests.studies.nfl_fourth_down.pbp_fixtures import build_synthetic_kick_dataset


def test_air_density_strict_monotonicity_and_domain_guards() -> None:
    temps = [10.0, 32.0, 70.0, 95.0]
    rhos_temp = [compute_air_density_kg_m3(t, 5.0, 29.92, 500.0) for t in temps]
    assert all(a > b for a, b in pairwise(rhos_temp))

    elevs = [0.0, 640.0, 5280.0]
    rhos_elev = [compute_air_density_kg_m3(70.0, 40.0, 29.92, e) for e in elevs]
    assert all(a > b for a, b in pairwise(rhos_elev))

    dewpoints = [10.0, 35.0, 60.0, 75.0]
    rhos_dewp = [compute_air_density_kg_m3(80.0, td, 29.92, 500.0) for td in dewpoints]
    assert all(a > b for a, b in pairwise(rhos_dewp))

    pressures = [29.20, 29.92, 30.50]
    rhos_pres = [compute_air_density_kg_m3(50.0, 35.0, p, 500.0) for p in pressures]
    assert all(a < b for a, b in pairwise(rhos_pres))

    baseline = compute_air_density_kg_m3(65.0, None, 29.92, 500.0)
    for bad_alti in (None, float("nan"), float("inf"), 0.0, -10.0, 20.0, 25.0):
        assert compute_air_density_kg_m3(65.0, None, bad_alti, 500.0) == pytest.approx(baseline, rel=1e-12)
    for bad_td in (float("nan"), float("inf"), -500.0):
        assert compute_air_density_kg_m3(65.0, bad_td, 29.92, 500.0) == pytest.approx(baseline, rel=1e-12)

    for bad_temp in (float("nan"), float("inf"), -460.0, -420.0):
        with pytest.raises(ValueError, match="temp_f"):
            compute_air_density_kg_m3(bad_temp)
    for bad_elev in (float("nan"), float("inf"), 200_000.0):
        with pytest.raises(ValueError, match="elevation_ft"):
            compute_air_density_kg_m3(60.0, elevation_ft=bad_elev)


def test_decompose_wind_vectors_identities_isotropic_2_over_pi_and_edge_cases() -> None:
    for speed in (5.0, 12.5, 24.0):
        for az in (0.0, 35.0, 90.0, 145.0):
            for wdir in (0.0, 17.0, 45.0, 90.0, 135.0, 180.0, 225.0, 312.0):
                cw, aw = decompose_wind_vectors(speed, wdir, az)
                assert cw >= 0.0 and aw >= 0.0
                assert (cw**2 + aw**2) == pytest.approx(speed**2, rel=1e-12, abs=1e-12)

                cw_opp, aw_opp = decompose_wind_vectors(speed, wdir + 180.0, az)
                assert cw_opp == pytest.approx(cw, abs=1e-12)
                assert aw_opp == pytest.approx(aw, abs=1e-12)

    # Exact isotropic expectation E[|sin theta|] = E[|cos theta|] = 2 / pi
    expected_iso = 14.0 * (2.0 / math.pi)
    assert expected_iso == pytest.approx(14.0 * ISOTROPIC_WIND_FACTOR, abs=1e-15)
    for missing_dir in (None, float("nan"), float("inf")):
        cw_iso, aw_iso = decompose_wind_vectors(14.0, missing_dir, 40.0)
        assert cw_iso == pytest.approx(expected_iso, abs=1e-12)
        assert aw_iso == pytest.approx(expected_iso, abs=1e-12)

    for bad_speed in (0.0, -5.0, None, float("nan"), float("inf")):
        assert decompose_wind_vectors(bad_speed, 90.0, 0.0) == (0.0, 0.0)


@pytest.fixture(scope="module")
def synthetic_kick_artifacts() -> tuple[pd.DataFrame, pd.DataFrame, HierarchicalKickModel]:
    kicks, fourth_downs = build_synthetic_kick_dataset()
    model = fit_hierarchical_kick_model(kicks, fourth_downs)
    return kicks, fourth_downs, model


def test_laplace_hessian_and_cholesky_covariance_are_exact_symmetric_spd(
    synthetic_kick_artifacts: tuple[pd.DataFrame, pd.DataFrame, HierarchicalKickModel],
) -> None:
    kicks, _, model = synthetic_kick_artifacts
    X = build_kick_feature_matrix(kicks)
    y = kicks["made"].to_numpy(dtype=float)
    kicker_ids = sorted(kicks["kicker_player_id"].unique())
    k2i = {k: i for i, k in enumerate(kicker_ids)}
    k_idx = kicks["kicker_player_id"].map(k2i).to_numpy(dtype=int)

    beta_hat, theta_hat, H, log_ml = _fit_laplace_given_tau(X, y, k_idx, len(kicker_ids), tau=0.25)
    assert beta_hat.shape == (len(FEATURE_NAMES),)
    assert theta_hat.shape == (len(kicker_ids),)
    assert H.shape == (len(FEATURE_NAMES) + len(kicker_ids),) * 2
    assert math.isfinite(log_ml)

    np.testing.assert_allclose(H, H.T, atol=1e-14)
    assert np.all(np.linalg.eigvalsh(H) > 0.0)

    np.testing.assert_allclose(model.cov_full, model.cov_full.T, atol=1e-14)
    assert np.all(np.linalg.eigvalsh(model.cov_full) > 0.0)
    cov_fixed = model.cov_full[: len(FEATURE_NAMES), : len(FEATURE_NAMES)]
    assert cov_fixed.shape == (10, 10)
    assert np.all(np.linalg.eigvalsh(cov_fixed) > 0.0)


def test_laplace_high_kicker_count_convergence_and_warm_start_parity() -> None:
    """Verify L-BFGS-B converges cleanly across the full tau grid with ~110 kickers (matching live NFL scale)."""
    rng = np.random.default_rng(2026)
    n_kickers = 110
    n_obs = 4500
    k_idx = rng.integers(0, n_kickers, size=n_obs)

    # Realistic unscaled design matrix matching build_kick_feature_matrix column scales
    dist = rng.uniform(30.0, 62.0, size=n_obs)
    season_c = rng.integers(-5, 6, size=n_obs).astype(float)
    is_outdoor = rng.binomial(1, 0.7, size=n_obs).astype(float)
    air_delta = is_outdoor * rng.normal(0.15, 0.55, size=n_obs)
    cold_stiff = is_outdoor * np.maximum(0.0, 45.0 - rng.normal(52.0, 18.0, size=n_obs)) / 10.0
    crosswind = is_outdoor * rng.exponential(4.5, size=n_obs)
    axial = is_outdoor * rng.exponential(4.5, size=n_obs)
    precip = is_outdoor * rng.binomial(1, 0.12, size=n_obs).astype(float)
    X = np.column_stack(
        [
            np.ones(n_obs),
            dist - 50.0,
            np.maximum(0.0, dist - 52.0),
            season_c,
            is_outdoor,
            air_delta,
            cold_stiff,
            crosswind,
            axial,
            precip,
        ]
    )
    true_beta = np.array([1.15, -0.10, -0.04, 0.05, -0.15, -0.12, -0.10, -0.03, -0.01, -0.18])
    true_theta = rng.normal(0.0, 0.22, size=n_kickers)
    probs = 1.0 / (1.0 + np.exp(-(X @ true_beta + true_theta[k_idx])))
    y = rng.binomial(1, probs).astype(float)

    # Verify both high-tau cold start and full warm-started tau-grid selection converge cleanly
    beta_hi, theta_hi, H_hi, log_ml_hi = _fit_laplace_given_tau(X, y, k_idx, n_kickers, tau=0.55)
    assert math.isfinite(log_ml_hi)
    assert np.all(np.linalg.eigvalsh(H_hi) > 0.0)

    tau_grid = np.linspace(0.08, 0.55, 16)
    fit = _select_optimal_tau(X, y, k_idx, n_kickers, tau_grid)
    assert 0.05 < fit.tau < 0.80
    assert math.isfinite(fit.log_ml)
    assert fit.beta.shape == (10,)
    assert fit.theta.shape == (n_kickers,)
    assert np.all(np.linalg.eigvalsh(fit.cov) > 0.0)

    # Warm-started optimal MAP must match cold-started MAP at fit.tau
    beta_cold, theta_cold, _, log_ml_cold = _fit_laplace_given_tau(X, y, k_idx, n_kickers, tau=fit.tau)
    assert fit.log_ml == pytest.approx(log_ml_cold, abs=1e-4)
    np.testing.assert_allclose(fit.beta, beta_cold, atol=1e-3)
    np.testing.assert_allclose(fit.theta, theta_cold, atol=2e-3)
    assert np.isfinite(beta_hi).all() and np.isfinite(theta_hi).all()


def test_kick_model_intervals_monotonicity_indoor_invariance_and_unknown_kicker_prior(
    synthetic_kick_artifacts: tuple[pd.DataFrame, pd.DataFrame, HierarchicalKickModel],
) -> None:
    _, _, model = synthetic_kick_artifacts

    post = model.predict_posterior(KickConditions(52, is_outdoor=1, temp_f=45.0, wind_mph=8.0))
    assert 0.0 < post["p05"] < post["median"] < post["p95"] < 1.0

    p_dists = [model.predict_posterior(KickConditions(d, 0, 70.0, 0.0))["mean"] for d in (35, 45, 55, 62)]
    assert all(a > b for a, b in pairwise(p_dists))

    p_temps = [model.predict_posterior(KickConditions(52, 1, t, 0.0))["mean"] for t in (75.0, 40.0, 15.0)]
    assert all(a > b for a, b in pairwise(p_temps))

    p_cw = [
        model.predict_posterior(KickConditions(52, 1, 60.0, w, wind_dir_deg=90.0, stadium_azimuth_deg=0.0))["mean"]
        for w in (0.0, 10.0, 20.0)
    ]
    assert all(a > b for a, b in pairwise(p_cw))

    dome_calm = model.predict_posterior(KickConditions(50, is_outdoor=0, temp_f=70.0, wind_mph=0.0))
    dome_blizzard = model.predict_posterior(
        KickConditions(50, is_outdoor=0, temp_f=5.0, wind_mph=30.0, wind_dir_deg=90.0, has_precip=1)
    )
    assert dome_calm["mean"] == pytest.approx(dome_blizzard["mean"], abs=1e-12)
    assert dome_blizzard["crosswind_mph"] == 0.0
    assert dome_blizzard["axial_wind_mph"] == 0.0

    # Unknown non-None kicker_id must propagate +tau^2 identically to "__new_kicker__"
    cond_52 = KickConditions(52, 0, 70.0, 0.0)
    league_post = model.predict_posterior(cond_52, kicker_id="league_avg")
    rookie_post = model.predict_posterior(cond_52, kicker_id="__new_kicker__")
    unknown_post = model.predict_posterior(cond_52, kicker_id="00-0099999")
    assert rookie_post["eta_sd"] > league_post["eta_sd"]
    assert unknown_post["eta_sd"] == pytest.approx(rookie_post["eta_sd"], abs=1e-12)
    assert (unknown_post["p95"] - unknown_post["p05"]) > (league_post["p95"] - league_post["p05"])


def test_dome_equivalent_distance_exact_analytical_inversion(
    synthetic_kick_artifacts: tuple[pd.DataFrame, pd.DataFrame, HierarchicalKickModel],
) -> None:
    _, _, model = synthetic_kick_artifacts

    # Exact machine-precision identity at sea-level dome reference both below, at, and above the 52-yd hinge
    for dist in (36.0, 45.0, 50.0, 52.0, 59.0, 65.0):
        eq_dome = model.dome_equivalent_distance(
            KickConditions(
                kick_distance=dist,
                is_outdoor=0,
                temp_f=70.0,
                wind_mph=0.0,
                elevation_ft=DOME_REFERENCE_ELEVATION_FT,
            )
        )
        assert eq_dome == pytest.approx(dist, abs=1e-10)

    eq_cold_windy = model.dome_equivalent_distance(
        KickConditions(
            kick_distance=50.0,
            is_outdoor=1,
            temp_f=20.0,
            wind_mph=15.0,
            wind_dir_deg=90.0,
            stadium_azimuth_deg=0.0,
            elevation_ft=640.0,
        )
    )
    assert eq_cold_windy > 50.5

    eq_mile_high = model.dome_equivalent_distance(
        KickConditions(kick_distance=50.0, is_outdoor=1, temp_f=70.0, wind_mph=0.0, elevation_ft=5280.0)
    )
    assert eq_mile_high < 49.5
    assert compute_air_density_kg_m3(70.0, 48.0, 29.92, 5280.0) < STANDARD_DOME_AIR_DENSITY


def test_kicker_meta_chronological_sort_and_contiguous_selection_buckets() -> None:
    kicks, fourth_downs = build_synthetic_kick_dataset()
    # Add an earlier team for K01 and shuffle rows to verify chronological sorting picks latest team
    kicks_mod = kicks.copy()
    kicks_mod.loc[(kicks_mod["kicker_player_id"] == "K01") & (kicks_mod["season"] == 2021), "posteam"] = "OLD"
    kicks_shuffled = kicks_mod.sample(frac=1.0, random_state=7).reset_index(drop=True)
    model = fit_hierarchical_kick_model(kicks_shuffled, fourth_downs)
    k01_row = model.kicker_meta.loc[model.kicker_meta["kicker_key"] == "K01"].iloc[0]
    assert k01_row["last_team"] == "BAL"
    assert int(k01_row["last_season"]) == 2026

    # Continuous temperature buckets must not drop 35.4°F, 49.995°F, or NaN outdoor rows
    fd_edge = pd.DataFrame(
        [
            {
                "down": 4,
                "yardline_100": 41,
                "play_type": "punt",
                "half_seconds_remaining": 400.0,
                "field_goal_result": None,
                "is_outdoor": 1,
                "temp_nfl_clean": 35.4,
            },
            {
                "down": 4,
                "yardline_100": 42,
                "play_type": "field_goal",
                "half_seconds_remaining": 400.0,
                "field_goal_result": "made",
                "is_outdoor": 1,
                "temp_nfl_clean": 49.995,
            },
            {
                "down": 4,
                "yardline_100": 43,
                "play_type": "punt",
                "half_seconds_remaining": 400.0,
                "field_goal_result": None,
                "is_outdoor": 1,
                "temp_nfl_clean": float("nan"),
            },
        ]
    )
    diag = _compute_selection_diagnostics(fd_edge, kicks)
    by_bucket = {b["bucket"]: b for b in diag["attempt_rate_by_env"]}
    assert by_bucket["Outdoor 36–49°F"]["fourth_downs"] == 2
    assert by_bucket["Outdoor 36–49°F"]["fg_attempts"] == 1
    assert by_bucket["Outdoor (Unknown Temp)"]["fourth_downs"] == 1


def test_model_artifact_json_npz_round_trip_exact_parity(
    tmp_path: Path,
    synthetic_kick_artifacts: tuple[pd.DataFrame, pd.DataFrame, HierarchicalKickModel],
) -> None:
    _, _, km = synthetic_kick_artifacts
    _, gm = make_synthetic_models()

    out_path = save_model_bundle({"kick_model": km, "game_models": gm}, artifacts_dir=tmp_path)
    assert out_path.name == "models.json"
    assert (tmp_path / "models.npz").is_file()
    assert not list(tmp_path.glob("*.pkl"))

    loaded = load_model_bundle(artifacts_dir=tmp_path)
    km_rt: HierarchicalKickModel = loaded["kick_model"]
    gm_rt: GameDecisionModels = loaded["game_models"]

    state = GameState(7.0, 900.0, 38.0, -2.5, 3, 2)
    punt_state = GameState(10.0, 1100.0, 41.0, -2.5, 3, 3)
    assert gm_rt.predict_wp(state) == gm.predict_wp(state)
    assert gm_rt.close_finish_prob(10.0, 1100.0, -2.5) == gm.close_finish_prob(10.0, 1100.0, -2.5)
    assert gm_rt.timeout_value_wp(10.0, 1100.0, -2.5, 3) == gm.timeout_value_wp(10.0, 1100.0, -2.5, 3)
    assert gm_rt.expected_punt_wp(punt_state) == gm.expected_punt_wp(punt_state)
    assert gm_rt.predict_fourth_down_conversion(4, 41.0, -2.5, 48.0) == (
        gm.predict_fourth_down_conversion(4, 41.0, -2.5, 48.0)
    )

    cond = KickConditions(56, 1, 28.0, 12.0, wind_dir_deg=225.0)
    post_orig = km.predict_posterior(cond, kicker_id="K01")
    post_rt = km_rt.predict_posterior(cond, kicker_id="K01")
    for key in ("mean", "median", "p05", "p95", "eta_mean", "eta_sd", "kicker_log_odds"):
        assert post_rt[key] == post_orig[key]
    assert km_rt.dome_equivalent_distance(cond) == km.dome_equivalent_distance(cond)
