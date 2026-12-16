"""Configuration and path constants for the NFL 4th-Down study."""

from decision_lab.config import DATA_DIR, PROCESSED_DIR, RAW_DIR, REFERENCE_DIR, ROOT_DIR

NFLVERSE_DIR = RAW_DIR / "nflverse"
METAR_DIR = RAW_DIR / "metar"
ARTIFACTS_DIR = PROCESSED_DIR / "artifacts"

STADIUMS_PATH = REFERENCE_DIR / "nfl" / "stadiums.json"

START_SEASON = 2016
END_SEASON = 2026
MODERN_ERA_START = 2021
TRAIN_CUTOFF_SEASON = 2023  # Walk-forward validation: train <= 2023, test 2024..2026

NFLVERSE_PBP_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.parquet"
)
IEM_ASOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"


def ensure_dirs() -> None:
    for d in (NFLVERSE_DIR, METAR_DIR, PROCESSED_DIR, ARTIFACTS_DIR):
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
    "TRAIN_CUTOFF_SEASON",
    "ensure_dirs",
]
