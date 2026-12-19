"""Shared workspace paths and study directory conventions for Decision Lab."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REFERENCE_DIR = DATA_DIR / "reference"
DEFAULT_EXPORT_DIR = ROOT_DIR / "exports"
DEFAULT_WEB_DATA_DIR = DEFAULT_EXPORT_DIR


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


def get_study_paths(
    slug: str,
    *,
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    reference_dir: Path | None = None,
    artifacts_dir: Path | None = None,
) -> StudyPaths:
    """Return conventional raw/processed/reference/artifacts paths for a study."""
    resolved_processed = PROCESSED_DIR / slug if processed_dir is None else processed_dir
    return StudyPaths(
        slug=slug,
        raw_dir=RAW_DIR / slug if raw_dir is None else raw_dir,
        processed_dir=resolved_processed,
        reference_dir=REFERENCE_DIR / slug if reference_dir is None else reference_dir,
        artifacts_dir=resolved_processed / "artifacts" if artifacts_dir is None else artifacts_dir,
    )
