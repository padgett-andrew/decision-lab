"""Shared HTTPS fetch (with transient retries) and atomic disk persistence utilities for ingest."""

from __future__ import annotations

import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

USER_AGENT = "decision-lab/0.2 (research; apadgett.com)"
TRANSIENT_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
DEFAULT_MAX_ATTEMPTS = 4


def _validate_https_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        raise ValueError(f"Only https:// URLs are permitted, got scheme {parsed.scheme!r}")


def fetch_https_bytes(
    url: str,
    *,
    timeout: int = 60,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    backoff_base: float = 2.0,
) -> bytes:
    """Fetch bytes from an https:// URL with exponential backoff on transient failures."""
    _validate_https_url(url)
    req = urllib.request.Request(  # noqa: S310 - scheme explicitly validated as https above
        url, headers={"User-Agent": USER_AGENT}
    )
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - scheme validated above
                return bytes(resp.read())
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in TRANSIENT_HTTP_CODES and attempt < max_attempts - 1:
                time.sleep(backoff_base * (2**attempt))
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as exc:
            last_exc = exc
            if attempt < max_attempts - 1:
                time.sleep(backoff_base * (2**attempt))
                continue
            raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Failed to fetch {url} after {max_attempts} attempts")


def fetch_https_text(
    url: str,
    *,
    timeout: int = 60,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    backoff_base: float = 2.0,
) -> str:
    """Fetch UTF-8 text from an https:// URL with exponential backoff on transient failures."""
    raw = fetch_https_bytes(url, timeout=timeout, max_attempts=max_attempts, backoff_base=backoff_base)
    return raw.decode("utf-8", errors="ignore")


def atomic_write_bytes(data: bytes, dest: Path) -> Path:
    """Write bytes atomically via a same-directory temporary file and os.replace."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_bytes(data)
        tmp_path.replace(dest)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return dest


def atomic_write_text(text: str, dest: Path) -> Path:
    """Write UTF-8 text atomically via a same-directory temporary file and os.replace."""
    return atomic_write_bytes(text.encode("utf-8"), dest)


def atomic_write_parquet(df: pd.DataFrame, dest: Path) -> Path:
    """Write a pandas DataFrame to parquet atomically via a sibling temporary file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    try:
        df.to_parquet(tmp_path, index=False)
        tmp_path.replace(dest)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return dest


__all__ = [
    "DEFAULT_MAX_ATTEMPTS",
    "TRANSIENT_HTTP_CODES",
    "USER_AGENT",
    "atomic_write_bytes",
    "atomic_write_parquet",
    "atomic_write_text",
    "fetch_https_bytes",
    "fetch_https_text",
]
