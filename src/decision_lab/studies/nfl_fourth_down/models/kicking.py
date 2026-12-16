"""Hierarchical Bayesian logistic kick-make model with atmospheric physics & selection diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import brier_score_loss, log_loss

from decision_lab.studies.nfl_fourth_down.config import TRAIN_CUTOFF_SEASON
from decision_lab.studies.nfl_fourth_down.ingest.metar import (
    compute_air_density_kg_m3,
    decompose_wind_vectors,
)
from decision_lab.studies.nfl_fourth_down.models.kicking_features import (
    FEATURE_NAMES,
    build_kick_feature_matrix,
)
from decision_lab.studies.nfl_fourth_down.models.kicking_laplace import (
    _compute_calibration_bins,
    _compute_selection_diagnostics,
    _fit_laplace_given_tau,
)


@dataclass
class HierarchicalKickModel:
    """Empirical-Bayes Laplace-approximated Hierarchical Logistic Regression.

    Models log-odds of making a kick as:
        eta_i = X_i @ beta + theta_{kicker(i)},   theta_k ~ Normal(0, tau^2)

    Hyperparameter `tau` (between-kicker SD on log-odds scale) is chosen by maximizing
    the Laplace log marginal likelihood, yielding proper partial pooling and full
    joint posterior covariance for credible intervals.
    """

    beta: np.ndarray
    theta: np.ndarray
    tau: float
    cov_full: np.ndarray
    kicker_to_idx: dict[str, int]
    kicker_meta: pd.DataFrame
    feature_names: list[str]
    train_metrics: dict[str, float]
    validation_metrics: dict[str, float]
    calibration_bins: list[dict[str, float]]
    selection_diagnostics: dict[str, float | list[dict]]

    def _design_row(
        self,
        kick_distance: float,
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
    ) -> tuple[np.ndarray, float, float, float]:
        eff_temp = 70.0 if is_outdoor == 0 else float(temp_f)
        eff_wind = 0.0 if is_outdoor == 0 else float(wind_mph)
        rho = compute_air_density_kg_m3(
            eff_temp,
            48.0 if is_outdoor == 0 else dewpoint_f,
            29.92 if is_outdoor == 0 else altimeter_inhg,
            elevation_ft,
        )
        cw, aw = (
            (0.0, 0.0)
            if is_outdoor == 0
            else decompose_wind_vectors(eff_wind, wind_dir_deg, stadium_azimuth_deg)
        )
        df = pd.DataFrame(
            [
                {
                    "kick_distance": kick_distance,
                    "season": season,
                    "is_outdoor": is_outdoor,
                    "air_density_kg_m3": rho,
                    "eff_temp_f": eff_temp,
                    "crosswind_mph": cw,
                    "axial_wind_mph": aw,
                    "has_precip": 0 if is_outdoor == 0 else has_precip,
                }
            ]
        )
        return build_kick_feature_matrix(df)[0], rho, cw, aw

    def predict_posterior(
        self,
        kick_distance: float,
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
        n_draws: int = 4000,
        seed: int = 42,
    ) -> dict[str, float | np.ndarray]:
        """Return posterior mean, median, 90% credible interval, and Monte Carlo draws for P(make)."""
        x, rho, cw, aw = self._design_row(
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
        p_fixed = len(self.beta)
        n_total = p_fixed + len(self.theta)
        v = np.zeros(n_total, dtype=float)
        v[:p_fixed] = x

        extra_var = 0.0
        kicker_effect = 0.0
        if kicker_id is not None and kicker_id in self.kicker_to_idx:
            k_idx = self.kicker_to_idx[kicker_id]
            v[p_fixed + k_idx] = 1.0
            kicker_effect = float(self.theta[k_idx])
        elif kicker_id == "__new_kicker__":
            # Unseen rookie kicker draws from the prior Normal(0, tau^2)
            extra_var = self.tau**2

        phi_hat = np.concatenate([self.beta, self.theta])
        eta_mean = float(v @ phi_hat)
        eta_var = float(v @ self.cov_full @ v) + extra_var
        eta_sd = float(np.sqrt(max(1e-9, eta_var)))

        rng = np.random.default_rng(seed)
        eta_draws = rng.normal(eta_mean, eta_sd, size=n_draws)
        p_draws = expit(eta_draws)

        return {
            "mean": float(np.mean(p_draws)),
            "median": float(np.median(p_draws)),
            "p05": float(np.percentile(p_draws, 5)),
            "p95": float(np.percentile(p_draws, 95)),
            "eta_mean": eta_mean,
            "eta_sd": eta_sd,
            "kicker_log_odds": kicker_effect,
            "air_density_kg_m3": rho,
            "crosswind_mph": cw,
            "axial_wind_mph": aw,
            "draws": p_draws,
        }

    def dome_equivalent_distance(
        self,
        kick_distance: float,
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
    ) -> float:
        """Find the 70°F sea-level dome distance with the same league-average make probability."""
        target = self.predict_posterior(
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
            kicker_id=None,
            n_draws=200,
        )["eta_mean"]

        grid = np.linspace(25.0, 80.0, 2201)
        x_base, _, _, _ = self._design_row(
            kick_distance=50.0,
            is_outdoor=0,
            temp_f=70.0,
            wind_mph=0.0,
            elevation_ft=10.0,
            season=season,
        )
        etas = []
        for d in grid:
            xg = x_base.copy()
            xg[1] = d - 50.0
            xg[2] = max(0.0, d - 52.0)
            etas.append(float(xg @ self.beta))
        etas_arr = np.array(etas)
        return float(grid[int(np.argmin(np.abs(etas_arr - target)))])


def fit_hierarchical_kick_model(
    kicks: pd.DataFrame,
    fourth_downs: pd.DataFrame,
    min_distance: float = 30.0,
) -> HierarchicalKickModel:
    """Fit full Hierarchical Bayesian kick model + walk-forward 2024–2026 validation."""
    df = kicks[kicks["kick_distance"] >= min_distance].copy().reset_index(drop=True)
    df["kicker_key"] = df["kicker_player_id"].fillna(df["kicker_player_name"]).fillna("UNKNOWN")

    # 1. Walk-forward validation (train <= 2023, test 2024..2026)
    tr_df = df[df["season"] <= TRAIN_CUTOFF_SEASON].copy().reset_index(drop=True)
    te_df = df[df["season"] > TRAIN_CUTOFF_SEASON].copy().reset_index(drop=True)

    tr_kickers = sorted(tr_df["kicker_key"].unique())
    tr_k2i = {k: i for i, k in enumerate(tr_kickers)}
    X_tr = build_kick_feature_matrix(tr_df)
    y_tr = tr_df["made"].to_numpy(dtype=float)
    k_tr = tr_df["kicker_key"].map(tr_k2i).to_numpy(dtype=int)

    # Optimize tau on training split
    tau_grid = np.linspace(0.08, 0.55, 16)
    best_tr = max(
        (
            (*_fit_laplace_given_tau(X_tr, y_tr, k_tr, len(tr_kickers), t), t)
            for t in tau_grid
        ),
        key=lambda item: item[3],
    )
    beta_tr, theta_tr, _, _, tau_tr = best_tr

    # Predict on held-out 2024..2026 kicks (unseen rookies default to prior mean 0.0)
    X_te = build_kick_feature_matrix(te_df)
    y_te = te_df["made"].to_numpy(dtype=float)
    theta_te = np.array([theta_tr[tr_k2i[k]] if k in tr_k2i else 0.0 for k in te_df["kicker_key"]])
    p_te = expit(X_te @ beta_tr + theta_te)

    # Baseline: distance-only logistic regression on same training split
    X_tr_dist = X_tr[:, :3]
    X_te_dist = X_te[:, :3]
    b_dist, _, _, _ = _fit_laplace_given_tau(
        X_tr_dist, y_tr, np.zeros(len(tr_df), dtype=int), 1, 0.001
    )
    p_te_dist = expit(X_te_dist @ b_dist)

    long_mask = te_df["kick_distance"].to_numpy() >= 50.0
    val_metrics = {
        "train_seasons": f"2016–{TRAIN_CUTOFF_SEASON}",
        "test_seasons": f"{TRAIN_CUTOFF_SEASON + 1}–2026",
        "test_n": int(len(te_df)),
        "brier_full": round(float(brier_score_loss(y_te, p_te)), 5),
        "brier_dist_only": round(float(brier_score_loss(y_te, p_te_dist)), 5),
        "logloss_full": round(float(log_loss(y_te, p_te)), 5),
        "logloss_dist_only": round(float(log_loss(y_te, p_te_dist)), 5),
        "brier_50plus_full": round(float(brier_score_loss(y_te[long_mask], p_te[long_mask])), 5),
        "brier_50plus_dist_only": round(
            float(brier_score_loss(y_te[long_mask], p_te_dist[long_mask])), 5
        ),
        "mean_pred_test": round(float(np.mean(p_te)), 4),
        "obs_rate_test": round(float(np.mean(y_te)), 4),
    }
    cal_bins = _compute_calibration_bins(y_te, p_te, n_bins=8)

    # 2. Full-data refit (2016..2026) for production inference
    all_kickers = sorted(df["kicker_key"].unique())
    k2i = {k: i for i, k in enumerate(all_kickers)}
    X_all = build_kick_feature_matrix(df)
    y_all = df["made"].to_numpy(dtype=float)
    k_all = df["kicker_key"].map(k2i).to_numpy(dtype=int)

    best_full = max(
        ((*_fit_laplace_given_tau(X_all, y_all, k_all, len(all_kickers), t), t) for t in tau_grid),
        key=lambda item: item[3],
    )
    beta_hat, theta_hat, H_full, log_ml, tau_hat = best_full
    cov_full = np.linalg.inv(H_full)

    p_all = expit(X_all @ beta_hat + theta_hat[k_all])
    train_metrics = {
        "n_kicks": int(len(df)),
        "n_kickers": int(len(all_kickers)),
        "tau_kicker_sd": round(float(tau_hat), 4),
        "log_marginal_likelihood": round(float(log_ml), 2),
        "in_sample_brier": round(float(brier_score_loss(y_all, p_all)), 5),
        "in_sample_logloss": round(float(log_loss(y_all, p_all)), 5),
    }

    # Build kicker summary table with posterior SD & shrinkage diagnostics
    p_fixed = len(FEATURE_NAMES)
    kicker_sds = np.sqrt(np.diag(cov_full)[p_fixed:])
    k_stats = (
        df.groupby("kicker_key")
        .agg(
            kicker_name=("kicker_player_name", "last"),
            attempts=("made", "count"),
            made=("made", "sum"),
            attempts_50plus=("kick_distance", lambda s: int((s >= 50).sum())),
            made_50plus=(
                "made",
                lambda s: int(s[df.loc[s.index, "kick_distance"] >= 50].sum()),
            ),
            last_season=("season", "max"),
            last_team=("posteam", "last"),
        )
        .reset_index()
    )
    k_stats["theta_mean"] = k_stats["kicker_key"].map(lambda k: float(theta_hat[k2i[k]]))
    k_stats["theta_sd"] = k_stats["kicker_key"].map(lambda k: float(kicker_sds[k2i[k]]))
    # Express kicker skill as +/- percentage points on a 50-yd neutral kick (~75% baseline)
    base_50_logit = float(beta_hat[0] + 5.0 * beta_hat[3])  # 2026 dome 50-yd baseline
    k_stats["fg_over_expected_50yd_pct"] = (
        expit(base_50_logit + k_stats["theta_mean"]) - expit(base_50_logit)
    ) * 100.0

    selection_diag = _compute_selection_diagnostics(fourth_downs, kicks)

    return HierarchicalKickModel(
        beta=beta_hat,
        theta=theta_hat,
        tau=float(tau_hat),
        cov_full=cov_full,
        kicker_to_idx=k2i,
        kicker_meta=k_stats,
        feature_names=FEATURE_NAMES,
        train_metrics=train_metrics,
        validation_metrics=val_metrics,
        calibration_bins=cal_bins,
        selection_diagnostics=selection_diag,
    )


__all__ = [
    "FEATURE_NAMES",
    "build_kick_feature_matrix",
    "HierarchicalKickModel",
    "_fit_laplace_given_tau",
    "_compute_calibration_bins",
    "_compute_selection_diagnostics",
    "fit_hierarchical_kick_model",
]
