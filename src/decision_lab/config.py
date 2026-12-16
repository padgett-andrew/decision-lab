"""Shared workspace paths and study directory conventions for Decision Lab."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REFERENCE_DIR = DATA_DIR / "reference"
DEFAULT_WEB_DATA_DIR = ROOT_DIR.parent / "apadgett-com" / "src" / "data"


@dataclass(frozen=True)
class StudyPaths:
    """Standardized on-disk data layout for a self-contained study."""

    slug: str
    raw_dir: Path
    processed_dir: Path
    reference_dir: Path
    artifacts_dir: Path

    def ensure_dirs(self) -> None:
        for directory in (self.raw_dir, self.processed_dir, self.artifacts_dir):
            directory.mkdir(parents=True, exist_ok=True)


def get_study_paths(slug: str) -> StudyPaths:
    """Return conventional raw/processed/reference/artifacts paths for a study."""
    return StudyPaths(
        slug=slug,
        raw_dir=RAW_DIR / slug,
        processed_dir=PROCESSED_DIR / slug,
        reference_dir=REFERENCE_DIR / slug,
        artifacts_dir=PROCESSED_DIR / slug / "artifacts",
    )
