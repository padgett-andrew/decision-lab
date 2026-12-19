"""Shared test helpers usable across all Decision Lab study test suites."""

from __future__ import annotations


def reject_non_finite(token: str) -> None:
    """`json.loads(..., parse_constant=...)` guard rejecting NaN/Infinity tokens."""
    raise ValueError(f"Non-finite JSON constant encountered: {token}")
