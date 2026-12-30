"""Data preparation and preprocessing."""

import json
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

from src.utils.config import ensure_dir, load_config
from src.utils.logging import logger


class DataPreparator:
    """Prepare and preprocess dataset."""

    def __init__(self):
        self.config = load_config("data")
        self.paths_config = load_config("paths")
        self.raw_dir = Path(self.paths_config["raw_data"])
        self.processed_dir = Path(self.paths_config["processed_data"])
        self.splits_dir = Path(self.paths_config["splits_dir"])
        self.metadata_dir = Path(self.paths_config["metadata_dir"])

        ensure_dir(self.processed_dir)
        ensure_dir(self.splits_dir)
        ensure_dir(self.metadata_dir)

    def copy_and_preprocess_image(
        self,
        src_path: Path,
        dst_path: Path,
        target_size: tuple[int, int] = (224, 224),
    ) -> bool:
        """Copy and preprocess a single image."""
        try:
            with Image.open(src_path) as img:
                # Convert to RGB
                if img.mode != "RGB":
                    img = img.convert("RGB")

                # Resize
                img = img.resize(target_size, Image.Resampling.LANCZOS)

                # Save
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                img.save(dst_path, quality=95)

            return True
        except Exception as e:
            logger.warning(f"Failed to process {src_path}: {e}")
            return False

    def prepare_food101(self) -> dict[str, Any]:
        """Prepare Food-101 dataset with official split preservation."""
        food101_dir = self.raw_dir / "food-101"
        images_dir = food101_dir / "images"
        meta_dir = food101_dir / "meta"

        if not images_dir.exists():
            raise FileNotFoundError(f"Food-101 images not found: {images_dir}")

        # Get class names
        classes = sorted([d.name for d in images_dir.iterdir() if d.is_dir()])
        class_to_idx = {cls: idx for idx, cls in enumerate(classes)}

        # Get official splits
        splits = {"train": [], "test": []}
        for split_name in ["train", "test"]:
            split_file = meta_dir / f"{split_name}.txt"
            if split_file.exists():
                with open(split_file, "r") as f:
                    splits[split_name] = [line.strip() for line in f if line.strip()]

        # Create processed structure
        processed_food_dir = self.processed_dir / "food-101"
        for split_name in ["train", "test"]:
            for class_name in classes:
                ensure_dir(processed_food_dir / split_name / class_name)

        # Process images
        stats = {"train": 0, "test": 0, "errors": 0}
        for split_name, file_list in splits.items():
            for entry in file_list:
                # entry format: "class_name/image_id"
                parts = entry.split("/")
                if len(parts) != 2:
                    stats["errors"] += 1
                    continue

                class_name, image_id = parts
                src_path = images_dir / class_name / f"{image_id}.jpg"
                dst_path = processed_food_dir / split_name / class_name / f"{image_id}.jpg"

                if self.copy_and_preprocess_image(src_path, dst_path):
                    stats[split_name] += 1
                else:
                    stats["errors"] += 1

        return {
            "classes": classes,
            "class_to_idx": class_to_idx,
            "stats": stats,
            "source": "food-101",
        }

    def create_class_mapping(self, food101_data: dict[str, Any]) -> dict[str, Any]:
        """Create unified class mapping including custom classes."""
        # Food-101 classes
        food_classes = food101_data["classes"]

        # Custom refrigerator item classes
        custom_classes = [c["name"] for c in self.config["dataset"]["custom_classes"]]

        # Combined mapping (flat multi-class)
        all_classes = food_classes + custom_classes
        # Every output index must identify exactly one class. Reject collisions
        # before creating or replacing the metadata artifact.
        duplicates = [name for name, count in Counter(all_classes).items() if count > 1]
        if duplicates:
            raise ValueError(f"Duplicate class names: {duplicates}")
        class_to_idx = {cls: idx for idx, cls in enumerate(all_classes)}
        idx_to_class = {idx: cls for cls, idx in class_to_idx.items()}

        mapping = {
            "num_classes": len(all_classes),
            "classes": all_classes,
            "class_to_idx": class_to_idx,
            "idx_to_class": idx_to_class,
            "food_classes": food_classes,
            "custom_classes": custom_classes,
            "food_num_classes": len(food_classes),
            "custom_num_classes": len(custom_classes),
        }

        # Save mapping
        mapping_path = self.metadata_dir / "class_mapping.json"
        with open(mapping_path, "w", encoding="utf-8") as f:
            json.dump(mapping, f, indent=2, ensure_ascii=False)

        logger.info(f"Class mapping saved: {len(all_classes)} total classes")
        return mapping

    def get_dataset_info(self) -> dict[str, Any]:
        """Get information about prepared dataset."""
        info = {
            "processed_dir": str(self.processed_dir),
            "exists": self.processed_dir.exists(),
        }

        if self.processed_dir.exists():
            # Count files per split
            for split_name in ["train", "test"]:
                split_dir = self.processed_dir / "food-101" / split_name
                if split_dir.exists():
                    count = sum(1 for _ in split_dir.rglob("*.jpg"))
                    info[f"{split_name}_count"] = count

        # Load class mapping if exists
        mapping_path = self.metadata_dir / "class_mapping.json"
        if mapping_path.exists():
            with open(mapping_path, "r") as f:
                info["class_mapping"] = json.load(f)

        return info
