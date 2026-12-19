"""Shared strict Pydantic base model and atomic finite-JSON bundle writer."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict


class StrictSchemaModel(BaseModel):
    """Base contract model forbidding extra keys and rejecting NaN/Infinity floats."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


def write_validated_bundle(
    model_cls: type[StrictSchemaModel],
    payload: dict[str, Any],
    out_path: Path,
) -> Path:
    """Validate `payload` against `model_cls` and write strict minified UTF-8 JSON atomically."""
    model_cls.model_validate(payload)
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        tmp_path.replace(out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return out_path


__all__ = ["StrictSchemaModel", "write_validated_bundle"]
