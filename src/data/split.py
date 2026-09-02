"""Data splitting module."""

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from src.utils.config import load_config, ensure_dir
from src.utils.logging import logger


class DataSplitter:
    """Split dataset into train/validation/test sets."""

    def __init__(self):
        self.config = load_config("data")
        self.paths_config = load_config("paths")
        self.splits_dir = Path(self.paths_config["splits_dir"])
        self.metadata_dir = Path(self.paths_config["metadata_dir"])
        ensure_dir(self.splits_dir)

    def split_food101_with_validation(
        self,
        train_files: list[str],
        val_ratio: float = 0.1,
        seed: int = 42,
    ) -> dict[str, list[str]]:
        """Split Food-101 training data into train + validation.

        Preserves the official test set.
        """
        rng = np.random.RandomState(seed)

        # Shuffle training files
        train_files_shuffled = train_files.copy()
        rng.shuffle(train_files_shuffled)

        # Split into train + validation
        val_count = int(len(train_files_shuffled) * val_ratio)
        val_files = train_files_shuffled[:val_count]
        new_train_files = train_files_shuffled[val_count:]

        return {
            "train": new_train_files,
            "val": val_files,
        }

    def create_split_files(
        self,
        train_files: list[str],
        val_files: list[str],
        test_files: list[str],
    ) -> dict[str, Path]:
        """Create split file lists."""
        split_files = {}

        for split_name, files in [("train", train_files), ("val", val_files), ("test", test_files)]:
            split_path = self.splits_dir / f"{split_name}.txt"
            with open(split_path, "w", encoding="utf-8") as f:
                f.write("\n".join(files) + "\n")
            split_files[split_name] = split_path
            logger.info(f"Split {split_name}: {len(files)} files -> {split_path}")

        return split_files

    def validate_splits(
        self,
        train_files: list[str],
        val_files: list[str],
        test_files: list[str],
    ) -> dict[str, Any]:
        """Validate split integrity."""
        train_set = set(train_files)
        val_set = set(val_files)
        test_set = set(test_files)

        # Check for overlaps
        train_val_overlap = len(train_set & val_set)
        train_test_overlap = len(train_set & test_set)
        val_test_overlap = len(val_set & test_set)

        # Check class distribution per split
        def get_class_from_path(path: str) -> str:
            # Path format: class_name/image_id.jpg or similar
            parts = path.replace("\\", "/").split("/")
            if len(parts) >= 2:
                return parts[-2]  # Parent directory is class name
            return path

        train_classes = set(get_class_from_path(f) for f in train_files)
        val_classes = set(get_class_from_path(f) for f in val_files)
        test_classes = set(get_class_from_path(f) for f in test_files)

        return {
            "train_count": len(train_files),
            "val_count": len(val_files),
            "test_count": len(test_files),
            "total": len(train_files) + len(val_files) + len(test_files),
            "train_val_overlap": train_val_overlap,
            "train_test_overlap": train_test_overlap,
            "val_test_overlap": val_test_overlap,
            "total_overlap": train_val_overlap + train_test_overlap + val_test_overlap,
            "train_classes": len(train_classes),
            "val_classes": len(val_classes),
            "test_classes": len(test_classes),
        }

    def save_split_metadata(
        self,
        split_info: dict[str, Any],
        food101_data: dict[str, Any],
        class_mapping: dict[str, Any],
    ) -> None:
        """Save split metadata."""
        metadata = {
            "split_info": split_info,
            "food101_source": food101_data.get("source", "unknown"),
            "food101_stats": food101_data.get("stats", {}),
            "class_mapping": {
                "num_classes": class_mapping["num_classes"],
                "classes": class_mapping["classes"],
            },
            "methodology": (
                "Food-101 official test set preserved as held-out test data. "
                "Food-101 official training data split into train + validation. "
                "Custom classes to be added in separate step."
            ),
        }

        metadata_path = self.metadata_dir / "split_metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        logger.info(f"Split metadata saved to: {metadata_path}")

    def load_splits(self) -> dict[str, list[str]]:
        """Load existing split files."""
        splits = {}
        for split_name in ["train", "val", "test"]:
            split_path = self.splits_dir / f"{split_name}.txt"
            if split_path.exists():
                with open(split_path, "r", encoding="utf-8") as f:
                    splits[split_name] = [line.strip() for line in f if line.strip()]
            else:
                splits[split_name] = []

        return splits
