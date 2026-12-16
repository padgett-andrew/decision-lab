"""Standalone CI-runnable unit tests for atmospheric physics, Laplace kicking model, EWPA, and pickle parity."""

from __future__ import annotations

import math
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from decision_lab.studies.nfl_fourth_down.ingest.metar import (
    STANDARD_DOME_AIR_DENSITY,
    compute_air_density_kg_m3,
    decompose_wind_vectors,
)
from decision_lab.studies.nfl_fourth_down.models.ewpa import evaluate_fourth_down_decision
from decision_lab.studies.nfl_fourth_down.models.kicking import (
    FEATURE_NAMES,
    HierarchicalKickModel,
    _fit_laplace_given_tau,
    build_kick_feature_matrix,
    fit_hierarchical_kick_model,
)
from decision_lab.studies.nfl_fourth_down.models.win_prob import WP_FEATURE_NAMES, GameDecisionModels

# --- 1. Atmospheric & Wind-Vector Physics Tests ---


def test_air_density_strict_monotonicity_in_temp_elevation_dewpoint_and_pressure():
    # Strictly decreasing with temperature (fixed dewpoint=5F, altimeter=29.92, elev=500ft)
    temps = [10.0, 32.0, 70.0, 95.0]
    rhos_temp = [compute_air_density_kg_m3(t, 5.0, 29.92, 500.0) for t in temps]
    assert all(a > b for a, b in zip(rhos_temp, rhos_temp[1:]))

    # Strictly decreasing with elevation (0 > 640 > 5280 ft)
    elevs = [0.0, 640.0, 5280.0]
    rhos_elev = [compute_air_density_kg_m3(70.0, 40.0, 29.92, e) for e in elevs]
    assert all(a > b for a, b in zip(rhos_elev, rhos_elev[1:]))

    # Strictly decreasing with dewpoint (moist air is lighter because R_VAPOR > R_DRY)
    dewpoints = [10.0, 35.0, 60.0, 75.0]
    rhos_dewp = [compute_air_density_kg_m3(80.0, td, 29.92, 500.0) for td in dewpoints]
    assert all(a > b for a, b in zip(rhos_dewp, rhos_dewp[1:]))

    # Strictly increasing with barometric altimeter setting
    pressures = [29.20, 29.92, 30.50]
    rhos_pres = [compute_air_density_kg_m3(50.0, 35.0, p, 500.0) for p in pressures]
    assert all(a < b for a, b in zip(rhos_pres, rhos_pres[1:]))


def test_air_density_handles_missing_nan_and_invalid_pressure_safely():
    baseline = compute_air_density_kg_m3(65.0, None, 29.92, 500.0)
    assert math.isfinite(baseline) and baseline > 0.0

    # None, NaN, and invalid pressure <= 25 inHg all fall back cleanly to 29.92 inHg
    for bad_alti in (None, float("nan"), 0.0, -10.0, 20.0, 25.0):
        rho = compute_air_density_kg_m3(65.0, None, bad_alti, 500.0)
        assert math.isfinite(rho)
        assert rho == pytest.approx(baseline, rel=1e-12)

    # NaN dewpoint falls back cleanly to the None (50% RH) branch
    rho_nan_td = compute_air_density_kg_m3(65.0, float("nan"), 29.92, 500.0)
    assert rho_nan_td == pytest.approx(baseline, rel=1e-12)


def test_decompose_wind_vectors_identities_and_edge_cases():
    # Pythagorean identity cw^2 + aw^2 == w^2 across angles & stadium azimuths
    for speed in (5.0, 12.5, 24.0):
        for az in (0.0, 35.0, 90.0, 145.0):
            for wdir in (0.0, 17.0, 45.0, 90.0, 135.0, 180.0, 225.0, 312.0):
                cw, aw = decompose_wind_vectors(speed, wdir, az)
                assert cw >= 0.0 and aw >= 0.0
                assert (cw**2 + aw**2) == pytest.approx(speed**2, rel=1e-12, abs=1e-12)

                # 180-degree symmetry
                cw_opp, aw_opp = decompose_wind_vectors(speed, wdir + 180.0, az)
                assert cw_opp == pytest.approx(cw, abs=1e-12)
                assert aw_opp == pytest.approx(aw, abs=1e-12)

    # Isotropic fallback when wind direction is None or NaN
    expected_iso = 14.0 * math.sqrt(0.5)
    for missing_dir in (None, float("nan")):
        cw_iso, aw_iso = decompose_wind_vectors(14.0, missing_dir, 40.0)
        assert cw_iso == pytest.approx(expected_iso, abs=1e-12)
        assert aw_iso == pytest.approx(expected_iso, abs=1e-12)
        assert (cw_iso**2 + aw_iso**2) == pytest.approx(14.0**2, abs=1e-12)

    # Zero, negative, None, and NaN wind speed -> exact (0.0, 0.0)
    for bad_speed in (0.0, -5.0, None, float("nan")):
        assert decompose_wind_vectors(bad_speed, 90.0, 0.0) == (0.0, 0.0)  # type: ignore[arg-type]


# --- 2. Synthetic Hierarchical Kick Model & Laplace Fit Fixtures ---


def _build_synthetic_kick_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate 162 deterministic kicks across 6 kickers & seasons 2021–2026 with balanced physics."""
    rng = np.random.default_rng(2026)
    kickers = [
        ("K01", "E.Accurate", "BAL", 0.55),
        ("K02", "S.Steady", "KC", 0.25),
        ("K03", "M.Middle", "GB", 0.05),
        ("K04", "A.Average", "BUF", -0.05),
        ("K05", "R.Rough", "CHI", -0.30),
        ("K06", "W.Wide", "DEN", -0.50),
    ]
    # True data-generating parameters aligned with FEATURE_NAMES:
    # [intercept, dist_c, dist_long_hinge, season_c, is_outdoor,
    #  air_density_delta, cold_ball_stiffness, crosswind_mph, axial_wind_mph, has_precip]
    true_beta = np.array(
        [1.10, -0.14, -0.05, 0.04, -0.05, -0.60, -0.35, -0.14, -0.11, -0.30],
        dtype=float,
    )

    kick_rows: list[dict] = []
    seasons = [2021, 2022, 2023, 2024, 2025, 2026]
    idx = 0
    for s_idx, season in enumerate(seasons):
        for k_pos, (k_id, k_name, team, theta_k) in enumerate(kickers):
            # 4 kicks/season for first 3 kickers, 5 for last 3 -> 162 kicks total (~150 range)
            n_kicks_cell = 4 if (k_pos + s_idx) % 2 == 0 else 5
            for j in range(n_kicks_cell):
                # Concentrate distances across 36..62 yds where logistic Fisher info p(1-p) is rich
                dist = float(rng.choice([36.0, 42.0, 47.0, 50.0, 53.0, 56.0, 59.0, 62.0]))
                if j == n_kicks_cell - 1:
                    dist = float(rng.choice([52.0, 55.0, 58.0, 61.0]))

                # Balanced indoor vs outdoor and sea-level vs Mile High to avoid collinearity
                is_outdoor = 0 if (idx % 3 == 0) else 1
                elev = [10.0, 640.0, 5280.0][(idx // 2) % 3]
                if is_outdoor == 0:
                    eff_temp = 70.0
                    cw = 0.0
                    aw = 0.0
                    has_precip = 0
                    rho = compute_air_density_kg_m3(70.0, 48.0, 29.92, elev)
                else:
                    eff_temp = float([15.0, 28.0, 42.0, 62.0, 78.0][idx % 5])
                    wind = float([0.0, 5.0, 10.0, 16.0, 22.0][(idx // 3) % 5])
                    wdir = float([0.0, 30.0, 60.0, 90.0][idx % 4])
                    cw, aw = decompose_wind_vectors(wind, wdir, 0.0)
                    has_precip = 1 if (idx % 5 == 0) else 0
                    rho = compute_air_density_kg_m3(eff_temp, eff_temp - 10.0, 29.92, elev)

                row_df = pd.DataFrame(
                    [
                        {
                            "kick_distance": dist,
                            "season": season,
                            "is_outdoor": is_outdoor,
                            "air_density_kg_m3": rho,
                            "eff_temp_f": eff_temp,
                            "crosswind_mph": cw,
                            "axial_wind_mph": aw,
                            "has_precip": has_precip,
                        }
                    ]
                )
                x = build_kick_feature_matrix(row_df)[0]
                p_make = float(expit(x @ true_beta + theta_k))
                made = int(rng.binomial(1, p_make))
                kick_rows.append(
                    {
                        "season": season,
                        "posteam": team,
                        "kicker_player_id": k_id,
                        "kicker_player_name": k_name,
                        "kick_distance": dist,
                        "is_outdoor": is_outdoor,
                        "air_density_kg_m3": rho,
                        "eff_temp_f": eff_temp,
                        "crosswind_mph": cw,
                        "axial_wind_mph": aw,
                        "has_precip": has_precip,
                        "made": made,
                        "is_end_of_half": 1 if (dist >= 58.0 and idx % 3 == 0) else 0,
                    }
                )
                idx += 1

    kicks = pd.DataFrame(kick_rows)

    # Matching synthetic fourth_downs for selection diagnostics
    fd_rows: list[dict] = []
    for k, (is_out, temp, play_type, fg_res) in enumerate(
        [
            (0, 70.0, "field_goal", "made"),
            (0, 70.0, "punt", None),
            (1, 62.0, "field_goal", "made"),
            (1, 62.0, "punt", None),
            (1, 42.0, "field_goal", "missed"),
            (1, 42.0, "punt", None),
            (1, 28.0, "field_goal", "missed"),
            (1, 28.0, "punt", None),
        ]
    ):
        fd_rows.append(
            {
                "down": 4,
                "yardline_100": 41 + (k % 3),
                "play_type": play_type,
                "half_seconds_remaining": 400.0,
                "field_goal_result": fg_res,
                "is_outdoor": is_out,
                "temp_nfl_clean": temp,
            }
        )
    fourth_downs = pd.DataFrame(fd_rows)
    return kicks, fourth_downs


@pytest.fixture(scope="module")
def synthetic_kick_artifacts() -> tuple[pd.DataFrame, pd.DataFrame, HierarchicalKickModel]:
    kicks, fourth_downs = _build_synthetic_kick_dataset()
    model = fit_hierarchical_kick_model(kicks, fourth_downs)
    return kicks, fourth_downs, model


@pytest.fixture(scope="module")
def synthetic_game_models() -> GameDecisionModels:
    punt_dists = {yl: np.linspace(72.0, 92.0, 35) for yl in range(30, 81)}
    return GameDecisionModels(
        wp_beta=np.array(
            [
                0.339423,
                4.495394,
                0.423186,
                0.162953,
                0.331217,
                -0.111417,
                -0.006322,
                0.02,
                0.355322,
                0.05794,
                1.113925,
                0.324512,
                -0.584812,
            ],
            dtype=float,
        ),
        wp_feature_names=list(WP_FEATURE_NAMES),
        wp_validation={"test_plays": 500, "brier_model": 0.148},
        close_finish_beta=np.array([3.5919, -0.145149, -1.790733, -1.630255, -0.615252]),
        late_to_value_wp=0.014,
        punt_distributions=punt_dists,
        punt_touchback_rates={yl: 0.0 for yl in punt_dists},
        conv_beta=np.array([0.911914, -0.081469, -0.50003, 0.596434, 0.142457]),
        conv_validation={"test_plays": 200, "brier_full": 0.215},
    )


def test_laplace_hessian_and_covariance_are_symmetric_positive_definite(
    synthetic_kick_artifacts: tuple[pd.DataFrame, pd.DataFrame, HierarchicalKickModel],
):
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

    # Hessian must be symmetric and strictly positive definite
    np.testing.assert_allclose(H, H.T, atol=1e-10)
    eigvals_H = np.linalg.eigvalsh(H)
    assert np.all(eigvals_H > 0.0)

    # Fitted model's joint & fixed-effects covariance matrices must be symmetric positive definite
    np.testing.assert_allclose(model.cov_full, model.cov_full.T, atol=1e-9)
    assert np.all(np.linalg.eigvalsh(model.cov_full) > 0.0)
    cov_fixed = model.cov_full[: len(FEATURE_NAMES), : len(FEATURE_NAMES)]
    assert cov_fixed.shape == (10, 10)
    assert np.all(np.linalg.eigvalsh(cov_fixed) > 0.0)


def test_kick_model_intervals_monotonicity_indoor_invariance_and_rookie_prior(
    synthetic_kick_artifacts: tuple[pd.DataFrame, pd.DataFrame, HierarchicalKickModel],
):
    _, _, model = synthetic_kick_artifacts

    # 1. Credible interval ordering p05 < median < p95
    post = model.predict_posterior(52, is_outdoor=1, temp_f=45.0, wind_mph=8.0)
    assert 0.0 < post["p05"] < post["median"] < post["p95"] < 1.0

    # 2. Monotonic decrease with distance
    p_dists = [model.predict_posterior(d, 0, 70.0, 0.0)["mean"] for d in (35, 45, 55, 62)]
    assert all(a > b for a, b in zip(p_dists, p_dists[1:]))

    # 3. Monotonic decrease with colder/denser outdoor air
    p_temps = [model.predict_posterior(52, 1, t, 0.0)["mean"] for t in (75.0, 40.0, 15.0)]
    assert all(a > b for a, b in zip(p_temps, p_temps[1:]))

    # 4. Monotonic decrease with crosswind (90 deg to azimuth 0)
    p_cw = [
        model.predict_posterior(52, 1, 60.0, w, wind_dir_deg=90.0, stadium_azimuth_deg=0.0)["mean"]
        for w in (0.0, 10.0, 20.0)
    ]
    assert all(a > b for a, b in zip(p_cw, p_cw[1:]))

    # 5. Monotonic decrease with axial wind (0 deg along azimuth 0)
    p_aw = [
        model.predict_posterior(52, 1, 60.0, w, wind_dir_deg=0.0, stadium_azimuth_deg=0.0)["mean"]
        for w in (0.0, 10.0, 20.0)
    ]
    assert all(a > b for a, b in zip(p_aw, p_aw[1:]))

    # 6. Indoor invariance to outdoor temp, wind, direction, and precipitation
    dome_calm = model.predict_posterior(
        50, is_outdoor=0, temp_f=70.0, wind_mph=0.0, wind_dir_deg=0.0, has_precip=0
    )
    dome_blizzard = model.predict_posterior(
        50, is_outdoor=0, temp_f=5.0, wind_mph=30.0, wind_dir_deg=90.0, has_precip=1
    )
    assert dome_calm["mean"] == pytest.approx(dome_blizzard["mean"], abs=1e-12)
    assert dome_calm["eta_mean"] == pytest.approx(dome_blizzard["eta_mean"], abs=1e-12)
    assert dome_blizzard["crosswind_mph"] == 0.0
    assert dome_blizzard["axial_wind_mph"] == 0.0
    assert dome_blizzard["air_density_kg_m3"] == pytest.approx(
        dome_calm["air_density_kg_m3"], abs=1e-12
    )

    # 7. Unseen rookie ("__new_kicker__") strictly wider 90% CI than "league_avg"
    league_post = model.predict_posterior(52, 0, 70.0, 0.0, kicker_id="league_avg")
    rookie_post = model.predict_posterior(52, 0, 70.0, 0.0, kicker_id="__new_kicker__")
    league_width = league_post["p95"] - league_post["p05"]
    rookie_width = rookie_post["p95"] - rookie_post["p05"]
    assert rookie_post["eta_sd"] > league_post["eta_sd"]
    assert rookie_width > league_width


def test_dome_equivalent_distance_invariants(
    synthetic_kick_artifacts: tuple[pd.DataFrame, pd.DataFrame, HierarchicalKickModel],
):
    _, _, model = synthetic_kick_artifacts

    # Indoor sea-level dome kick equals nominal distance within grid resolution
    eq_dome = model.dome_equivalent_distance(
        kick_distance=50.0, is_outdoor=0, temp_f=70.0, wind_mph=0.0, elevation_ft=10.0
    )
    assert eq_dome == pytest.approx(50.0, abs=0.1)

    # Cold + windy outdoor kick plays strictly longer than nominal distance
    eq_cold_windy = model.dome_equivalent_distance(
        kick_distance=50.0,
        is_outdoor=1,
        temp_f=20.0,
        wind_mph=15.0,
        wind_dir_deg=90.0,
        stadium_azimuth_deg=0.0,
        elevation_ft=640.0,
    )
    assert eq_cold_windy > 50.5

    # Mile High (5280 ft, warm & calm) thinner air plays strictly shorter than nominal distance
    eq_mile_high = model.dome_equivalent_distance(
        kick_distance=50.0,
        is_outdoor=1,
        temp_f=70.0,
        wind_mph=0.0,
        elevation_ft=5280.0,
    )
    assert eq_mile_high < 49.5
    assert STANDARD_DOME_AIR_DENSITY > compute_air_density_kg_m3(70.0, 48.0, 29.92, 5280.0)


# --- 3. EWPA Timeout Cost Invariants ---


def test_ewpa_timeout_cost_invariants(
    synthetic_kick_artifacts: tuple[pd.DataFrame, pd.DataFrame, HierarchicalKickModel],
    synthetic_game_models: GameDecisionModels,
):
    _, _, km = synthetic_kick_artifacts
    gm = synthetic_game_models

    common = dict(
        kick_model=km,
        game_models=gm,
        yardline_100=41,
        ydstogo=11,
        score_diff=10.0,
        game_seconds_remaining=1100.0,
        posteam_spread=-2.5,
        posteam_timeouts=3,
        defteam_timeouts=3,
        is_outdoor=1,
        temp_f=31.0,
        wind_mph=8.0,
        wind_dir_deg=225.0,
        stadium_azimuth_deg=0.0,
    )
    keep = evaluate_fourth_down_decision(**common, burned_timeout_to_kick=False)
    burn = evaluate_fourth_down_decision(**common, burned_timeout_to_kick=True)

    assert keep["ewpa"]["timeout_cost_wp_pct"] == 0.0
    assert burn["ewpa"]["timeout_cost_wp_pct"] > 0.0
    assert burn["ewpa"]["breakeven_burn_to_pct"] > keep["ewpa"]["breakeven_keep_to_pct"]
    assert burn["ewpa"]["kick_vs_punt_pct"] < keep["ewpa"]["kick_vs_punt_pct"]

    # First half (gsr > 1800) collapses timeout cost to exact 0.0
    first_half = evaluate_fourth_down_decision(
        **{**common, "game_seconds_remaining": 2400.0},
        burned_timeout_to_kick=True,
    )
    assert first_half["ewpa"]["timeout_cost_wp_pct"] == 0.0

    # Zero remaining timeouts collapses timeout cost to exact 0.0
    no_to = evaluate_fourth_down_decision(
        **{**common, "posteam_timeouts": 0},
        burned_timeout_to_kick=True,
    )
    assert no_to["ewpa"]["timeout_cost_wp_pct"] == 0.0


# --- 4. Pickle Compatibility & Module Path Checks ---


def test_pickle_module_paths_and_round_trip_exact_parity(
    synthetic_kick_artifacts: tuple[pd.DataFrame, pd.DataFrame, HierarchicalKickModel],
    synthetic_game_models: GameDecisionModels,
):
    _, _, km = synthetic_kick_artifacts
    gm = synthetic_game_models

    # Dataclass module paths must stay pinned for models.pkl backward/forward compatibility
    assert GameDecisionModels.__module__ == "decision_lab.studies.nfl_fourth_down.models.win_prob"
    assert HierarchicalKickModel.__module__ == "decision_lab.studies.nfl_fourth_down.models.kicking"

    # Round-trip GameDecisionModels through pickle
    gm_rt: GameDecisionModels = pickle.loads(pickle.dumps(gm))
    assert gm_rt.predict_wp(7.0, 900.0, 38.0, -2.5, 3, 2) == gm.predict_wp(
        7.0, 900.0, 38.0, -2.5, 3, 2
    )
    assert gm_rt.close_finish_prob(10.0, 1100.0, -2.5) == gm.close_finish_prob(10.0, 1100.0, -2.5)
    assert gm_rt.timeout_value_wp(10.0, 1100.0, 41.0, -2.5, 3, 3) == gm.timeout_value_wp(
        10.0, 1100.0, 41.0, -2.5, 3, 3
    )
    assert gm_rt.expected_punt_wp(10.0, 1100.0, 41, -2.5, 3, 3) == gm.expected_punt_wp(
        10.0, 1100.0, 41, -2.5, 3, 3
    )
    assert gm_rt.predict_fourth_down_conversion(4, 41.0, -2.5, 48.0) == (
        gm.predict_fourth_down_conversion(4, 41.0, -2.5, 48.0)
    )

    # Round-trip HierarchicalKickModel through pickle
    km_rt: HierarchicalKickModel = pickle.loads(pickle.dumps(km))
    post_orig = km.predict_posterior(56, 1, 28.0, 12.0, wind_dir_deg=225.0, kicker_id="K01")
    post_rt = km_rt.predict_posterior(56, 1, 28.0, 12.0, wind_dir_deg=225.0, kicker_id="K01")
    for key in ("mean", "median", "p05", "p95", "eta_mean", "eta_sd", "kicker_log_odds"):
        assert post_rt[key] == post_orig[key]
    assert km_rt.dome_equivalent_distance(
        56, 1, 28.0, 12.0, wind_dir_deg=225.0
    ) == km.dome_equivalent_distance(56, 1, 28.0, 12.0, wind_dir_deg=225.0)
