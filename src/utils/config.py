"""Configuration management."""

import os
from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    """Get the project root directory."""
    return Path(__file__).parent.parent.parent


PROJECT_ROOT = get_project_root()


def load_config(config_name: str) -> dict[str, Any]:
    """Load a YAML configuration file."""
    config_path = PROJECT_ROOT / "configs" / f"{config_name}.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_path_config() -> dict[str, Any]:
    """Get path configuration."""
    return load_config("paths")


def get_data_config() -> dict[str, Any]:
    """Get data configuration."""
    return load_config("data")


def get_model_config() -> dict[str, Any]:
    """Get model configuration."""
    return load_config("model")


def get_inference_config() -> dict[str, Any]:
    """Get inference configuration."""
    return load_config("inference")


def ensure_dir(path: str | Path) -> Path:
    """Ensure directory exists and return Path object."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
