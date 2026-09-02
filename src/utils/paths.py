"""Path management utilities."""

import os
from pathlib import Path

from src.utils.config import get_path_config, ensure_dir


class PathManager:
    """Centralized path management for the project."""

    def __init__(self):
        self.config = get_path_config()
        self.project_root = Path(self.config["project_root"])

    @property
    def data_root(self) -> Path:
        return Path(self.config["data_root"])

    @property
    def raw_data(self) -> Path:
        return Path(self.config["raw_data"])

    @property
    def processed_data(self) -> Path:
        return Path(self.config["processed_data"])

    @property
    def splits_dir(self) -> Path:
        return Path(self.config["splits_dir"])

    @property
    def metadata_dir(self) -> Path:
        return Path(self.config["metadata_dir"])

    @property
    def models_dir(self) -> Path:
        return Path(self.config["models_dir"])

    @property
    def checkpoints_dir(self) -> Path:
        return Path(self.config["checkpoints_dir"])

    @property
    def logs_dir(self) -> Path:
        return Path(self.config["logs_dir"])

    @property
    def outputs_dir(self) -> Path:
        return Path(self.config["outputs_dir"])

    @property
    def figures_dir(self) -> Path:
        return Path(self.config["figures_dir"])

    @property
    def metrics_dir(self) -> Path:
        return Path(self.config["metrics_dir"])

    @property
    def cache_dir(self) -> Path:
        return Path(self.config["cache_dir"])

    @property
    def tmp_dir(self) -> Path:
        return Path(self.config["tmp_dir"])

    def ensure_all_dirs(self):
        """Create all project directories."""
        for attr_name in [
            "data_root", "raw_data", "processed_data", "splits_dir",
            "metadata_dir", "models_dir", "checkpoints_dir", "logs_dir",
            "outputs_dir", "figures_dir", "metrics_dir", "cache_dir", "tmp_dir"
        ]:
            ensure_dir(getattr(self, attr_name))


_path_manager = None


def get_path_manager() -> PathManager:
    """Get singleton path manager."""
    global _path_manager
    if _path_manager is None:
        _path_manager = PathManager()
    return _path_manager
