"""Central configuration and path constants for Sports Decision Lab."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
NFLVERSE_DIR = RAW_DIR / "nflverse"
METAR_DIR = RAW_DIR / "metar"
PROCESSED_DIR = DATA_DIR / "processed"
REFERENCE_DIR = DATA_DIR / "reference"
ARTIFACTS_DIR = PROCESSED_DIR / "artifacts"

STADIUMS_PATH = REFERENCE_DIR / "stadiums.json"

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
