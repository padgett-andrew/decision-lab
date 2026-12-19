"""Configuration and path constants for the NFL 4th-Down study."""

from decision_lab.config import (
    DATA_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    REFERENCE_DIR,
    ROOT_DIR,
    get_study_paths,
)

STUDY_PATHS = get_study_paths(
    "nfl_fourth_down",
    raw_dir=RAW_DIR,
    processed_dir=PROCESSED_DIR,
    reference_dir=REFERENCE_DIR / "nfl",
    artifacts_dir=PROCESSED_DIR / "artifacts",
)

NFLVERSE_DIR = STUDY_PATHS.raw_dir / "nflverse"
METAR_DIR = STUDY_PATHS.raw_dir / "metar"
ARTIFACTS_DIR = STUDY_PATHS.artifacts_dir

STADIUMS_PATH = STUDY_PATHS.reference_dir / "stadiums.json"

START_SEASON = 2016
END_SEASON = 2026
MODERN_ERA_START = 2021
TRAIN_CUTOFF_SEASON = 2023  # Walk-forward validation: train <= 2023, test 2024..2026

NFLVERSE_PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.parquet"
IEM_ASOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"


def ensure_dirs() -> None:
    STUDY_PATHS.ensure_dirs()
    for d in (NFLVERSE_DIR, METAR_DIR):
        d.mkdir(parents=True, exist_ok=True)


__all__ = [
    "ARTIFACTS_DIR",
    "DATA_DIR",
    "END_SEASON",
    "IEM_ASOS_URL",
    "METAR_DIR",
    "MODERN_ERA_START",
    "NFLVERSE_DIR",
    "NFLVERSE_PBP_URL",
    "PROCESSED_DIR",
    "RAW_DIR",
    "REFERENCE_DIR",
    "ROOT_DIR",
    "STADIUMS_PATH",
    "START_SEASON",
    "STUDY_PATHS",
    "TRAIN_CUTOFF_SEASON",
    "ensure_dirs",
]
