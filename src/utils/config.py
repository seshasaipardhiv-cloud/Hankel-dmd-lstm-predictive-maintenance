"""Configuration loading and relative-path resolution helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    """Return the repository root directory containing ``configs/base.yaml``."""
    return Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and attach resolved absolute paths at runtime.

    All paths stored in YAML remain relative to the project root so no
    machine-specific absolute paths are hard-coded in configuration files.
    """
    root = get_project_root()
    cfg_file = Path(config_path) if config_path is not None else root / "configs" / "base.yaml"
    if not cfg_file.is_absolute():
        cfg_file = root / cfg_file
    if not cfg_file.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_file}")

    with cfg_file.open("r", encoding="utf-8") as handle:
        config: dict[str, Any] = yaml.safe_load(handle)

    resolved_root = cfg_file.resolve().parents[1] if cfg_file.parent.name == "configs" else root
    config["_project_root"] = str(resolved_root)
    return config


def resolve_path(config: dict[str, Any], path_key: str) -> Path:
    """Resolve a relative directory path under ``config['paths']``."""
    root = Path(config["_project_root"])
    rel_path = Path(config["paths"][path_key])
    return rel_path if rel_path.is_absolute() else (root / rel_path)
