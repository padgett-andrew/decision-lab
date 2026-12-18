"""Pure model-fitting orchestration for the NFL 4th-Down & Kicking study."""

from __future__ import annotations

from typing import Any

import pandas as pd

from decision_lab.studies.nfl_fourth_down.models.kicking import fit_hierarchical_kick_model
from decision_lab.studies.nfl_fourth_down.models.win_prob import fit_game_decision_models


def fit_all_models(
    kicks: pd.DataFrame,
    fourth_downs: pd.DataFrame,
    wp_plays: pd.DataFrame,
    close_finish_plays: pd.DataFrame,
    late_q4_plays: pd.DataFrame,
) -> dict[str, Any]:
    """Fit both Hierarchical Bayesian kicking and Win Probability/Timeout decision models purely in memory."""
    kick_model = fit_hierarchical_kick_model(kicks, fourth_downs)
    game_models = fit_game_decision_models(
        fourth_downs=fourth_downs,
        wp_plays=wp_plays,
        close_finish_plays=close_finish_plays,
        late_q4_plays=late_q4_plays,
    )
    return {"kick_model": kick_model, "game_models": game_models}


__all__ = ["fit_all_models"]
