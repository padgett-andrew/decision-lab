"""Hierarchical Bayesian logistic kick-make model with atmospheric physics & selection diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import brier_score_loss, log_loss

from sports_decision_lab.config import TRAIN_CUTOFF_SEASON
from sports_decision_lab.ingest.metar import (
    STANDARD_DOME_AIR_DENSITY,
    compute_air_density_kg_m3,
    decompose_wind_vectors,
)

FEATURE_NAMES = [
    "intercept",
    "dist_c",
    "dist_long_hinge",
    "season_c",
    "is_outdoor",
    "air_density_delta",
    "cold_ball_stiffness",
    "crosswind_mph",
    "axial_wind_mph",
    "has_precip",
]


def build_kick_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Build fixed-effects design matrix for field goal make modeling."""
    dist = df["kick_distance"].to_numpy(dtype=float)
    season = df["season"].to_numpy(dtype=float)
    is_outdoor = df["is_outdoor"].to_numpy(dtype=float)
    air_density = df["air_density_kg_m3"].to_numpy(dtype=float)
    eff_temp = df["eff_temp_f"].to_numpy(dtype=float)
    crosswind = df["crosswind_mph"].to_numpy(dtype=float)
    axial_wind = df["axial_wind_mph"].to_numpy(dtype=float)
    has_precip = df["has_precip"].to_numpy(dtype=float)

    dist_c = dist - 50.0
    dist_long_hinge = np.maximum(0.0, dist - 52.0)
    season_c = season - 2021.0
    # Scaled in units of +0.1 kg/m^3 (~+8.3% air density)
    air_density_delta = (air_density - STANDARD_DOME_AIR_DENSITY) * 10.0
    # Additional cold football stiffness / footing penalty below 45°F outdoors
    cold_ball_stiffness = is_outdoor * np.maximum(0.0, 45.0 - eff_temp) / 10.0

    return np.column_stack(
        [
            np.ones(len(df), dtype=float),
            dist_c,
            dist_long_hinge,
            season_c,
            is_outdoor,
            air_density_delta,
            cold_ball_stiffness,
            crosswind,
            axial_wind,
            has_precip,
        ]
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


def _fit_laplace_given_tau(
    X: np.ndarray,
    y: np.ndarray,
    kicker_idx: np.ndarray,
    n_kickers: int,
    tau: float,
    beta_prior_sd: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Find MAP estimate (beta, theta), Hessian, and Laplace log marginal likelihood for a fixed tau."""
    p = X.shape[1]
    n_params = p + n_kickers
    inv_tau2 = 1.0 / (tau**2)
    inv_beta2 = 1.0 / (beta_prior_sd**2)

    # Prior precision vector (unpenalized intercept)
    prior_prec = np.zeros(n_params, dtype=float)
    prior_prec[1:p] = inv_beta2
    prior_prec[p:] = inv_tau2

    def neg_log_post_and_grad(phi: np.ndarray) -> tuple[float, np.ndarray]:
        beta = phi[:p]
        theta = phi[p:]
        eta = X @ beta + theta[kicker_idx]
        # Stable log(1 + exp(eta))
        log1pexp = np.logaddexp(0.0, eta)
        nll = float(np.sum(log1pexp - y * eta))
        penalty = 0.5 * float(np.sum(prior_prec * (phi**2)))

        prob = expit(eta)
        resid = prob - y
        grad_beta = X.T @ resid + prior_prec[:p] * beta
        grad_theta = np.bincount(kicker_idx, weights=resid, minlength=n_kickers) + inv_tau2 * theta
        return nll + penalty, np.concatenate([grad_beta, grad_theta])

    init = np.zeros(n_params, dtype=float)
    res = minimize(
        neg_log_post_and_grad,
        init,
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-8, "ftol": 1e-12, "maxiter": 400},
    )
    phi_hat = res.x
    beta_hat = phi_hat[:p]
    theta_hat = phi_hat[p:]
    eta_hat = X @ beta_hat + theta_hat[kicker_idx]
    prob_hat = expit(eta_hat)
    w = prob_hat * (1.0 - prob_hat)

    # Exact Hessian H = [X^T W X + P_b, X^T W Z; Z^T W X, diag(Z^T W Z) + P_t]
    H = np.zeros((n_params, n_params), dtype=float)
    Xw = X * w[:, None]
    H[:p, :p] = X.T @ Xw + np.diag(prior_prec[:p])

    # Cross block X^T W Z (p x K)
    for j in range(p):
        H[j, p:] = np.bincount(kicker_idx, weights=Xw[:, j], minlength=n_kickers)
    H[p:, :p] = H[:p, p:].T

    # Diagonal kicker block
    k_weights = np.bincount(kicker_idx, weights=w, minlength=n_kickers)
    H[p:, p:] = np.diag(k_weights + inv_tau2)

    sign, logdet_H = np.linalg.slogdet(H)
    if sign <= 0:
        raise RuntimeError("Non-positive-definite Hessian in Laplace approximation.")

    log_post_at_map = -float(res.fun)
    # Laplace approximation to log marginal likelihood (up to additive constant independent of tau)
    log_marg_lik = log_post_at_map - 0.5 * logdet_H - n_kickers * np.log(tau)
    return beta_hat, theta_hat, H, float(log_marg_lik)


def _compute_calibration_bins(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 8
) -> list[dict[str, float]]:
    """Compute quantile calibration bins for reliability diagram."""
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(y_prob, quantiles))
    bins: list[dict[str, float]] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (y_prob >= lo) & (y_prob <= hi if hi == edges[-1] else y_prob < hi)
        if mask.sum() == 0:
            continue
        bins.append(
            {
                "pred_mean": round(float(np.mean(y_prob[mask])), 4),
                "obs_rate": round(float(np.mean(y_true[mask])), 4),
                "n": int(mask.sum()),
            }
        )
    return bins


def _compute_selection_diagnostics(
    fourth_downs: pd.DataFrame, kicks: pd.DataFrame
) -> dict[str, float | list[dict]]:
    """Quantify coach attempt-selection bias on 4th downs in 52–63 yd FG range (opp 35–46)."""
    fd = fourth_downs[
        (fourth_downs["down"] == 4)
        & (fourth_downs["yardline_100"].between(35, 46))
        & (fourth_downs["play_type"].isin(["punt", "field_goal", "pass", "run"]))
    ].copy()
    fd["attempted_fg"] = (fd["play_type"] == "field_goal").astype(int)
    fd["fg_dist"] = fd["yardline_100"] + 17.0
    fd["is_eoh"] = (fd["half_seconds_remaining"].fillna(999) <= 25).astype(int)

    # Compare attempt rate in 57-61 yd range (opp 40-44) by dome vs outdoor warm vs outdoor cold
    long_fd = fd[(fd["yardline_100"].between(40, 44)) & (fd["is_eoh"] == 0)]

    def bucket_stats(sub: pd.DataFrame, label: str) -> dict:
        n = len(sub)
        n_fg = int(sub["attempted_fg"].sum())
        n_made = int(((sub["attempted_fg"] == 1) & (sub["field_goal_result"] == "made")).sum())
        return {
            "bucket": label,
            "fourth_downs": n,
            "fg_attempts": n_fg,
            "attempt_rate_pct": round(100.0 * n_fg / n, 1) if n else 0.0,
            "fg_make_rate_pct": round(100.0 * n_made / n_fg, 1) if n_fg else None,
        }

    buckets = [
        bucket_stats(long_fd[long_fd["is_outdoor"] == 0], "Dome / Closed Roof"),
        bucket_stats(
            long_fd[(long_fd["is_outdoor"] == 1) & (long_fd["temp_nfl_clean"] >= 50)],
            "Outdoor >= 50°F",
        ),
        bucket_stats(
            long_fd[(long_fd["is_outdoor"] == 1) & (long_fd["temp_nfl_clean"].between(36, 49))],
            "Outdoor 36–49°F",
        ),
        bucket_stats(
            long_fd[(long_fd["is_outdoor"] == 1) & (long_fd["temp_nfl_clean"] <= 35)],
            "Outdoor <= 35°F",
        ),
    ]

    # Share of 58+ yd <=35°F kicks that were end-of-half freebies
    cold_long = kicks[
        (kicks["is_outdoor"] == 1)
        & (kicks["eff_temp_f"] <= 35.0)
        & (kicks["kick_distance"] >= 58.0)
    ]
    eoh_share = (
        round(100.0 * float(cold_long["is_end_of_half"].mean()), 1) if len(cold_long) else 0.0
    )

    return {
        "range_label": "4th downs from opp 40–44 (57–61 yd FG range), non-end-of-half, 2016–2026",
        "attempt_rate_by_env": buckets,
        "cold_58plus_end_of_half_share_pct": eoh_share,
    }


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
