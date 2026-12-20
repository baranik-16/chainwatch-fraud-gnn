"""YAML configuration loading, deep merging, and snapshot persistence."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    """Locate the repository root directory by walking up to pyproject.toml."""
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd().resolve()


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries without mutating inputs."""
    merged = deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(
    config_path: Path | str,
    base_config_path: Path | str | None = None,
) -> dict[str, Any]:
    """Load a YAML configuration file, optionally merging onto a base config."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    if not isinstance(cfg, dict):
        raise ValueError(f"Expected a YAML mapping in {path}, got {type(cfg).__name__}")

    if base_config_path is not None:
        base_cfg = load_config(base_config_path)
        return deep_merge(base_cfg, cfg)

    return cfg


def save_config(config: dict[str, Any], output_path: Path | str) -> Path:
    """Save a configuration dictionary as YAML next to experiment results."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config, fh, sort_keys=False, default_flow_style=False)
    return path
