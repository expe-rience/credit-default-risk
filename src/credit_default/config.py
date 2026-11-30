"""Config loading with optional deep-merge overrides (used by tests and CLI)."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = "configs/config.yaml"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(
    path: str | os.PathLike | None = None, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Load YAML config. Path precedence: argument > $CREDIT_DEFAULT_CONFIG > default."""
    path = Path(path or os.environ.get("CREDIT_DEFAULT_CONFIG", DEFAULT_CONFIG_PATH))
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return _deep_merge(cfg, overrides) if overrides else cfg
