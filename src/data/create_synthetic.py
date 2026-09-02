"""Create synthetic dataset for pipeline validation when real data is unavailable."""

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.utils.config import load_config, ensure_dir
from src.utils.logging import logger


class SyntheticDataGenerator:
    """Generate synthetic data for pipeline validation."""

    # Subset of Food-101 classes for realistic testing
    FOOD_CLASSES = [
        "apple_pie", "baby_back_ribs", "baklava", "beef_carpaccio",
        "beef_tartare", "beet_salad", "beignets", "bibimbap",
        "bread_pudding", "breakfast_burrito", "caesar_salad",
        "cannoli", "carrot_cake", "ceviche", "cheese_plate",
        "chicken_curry", "chicken_quesadilla", "chicken_wings",
        "chocolate_cake", "chocolate_mousse", "churros",
        "clam_chowder", "club_sandwich", "crab_cakes",
        "creme_brulee", "croque_madame", "cup_cakes",
        "deviled_eggs", "donuts", "dumplings",
    ]

    CUSTOM_CLASSES = ["pots_and_pans", "bottles", "water_containers"]

    def __init__(self):
        self.config = load_config("data")
        self.paths_config = load_config("paths")
        self.processed_dir = Path(self.paths_config["processed_data"])
        self.metadata_dir = Path(self.paths_config["metadata_dir"])

    def generate_synthetic_image(
        self,
        class_name: str,
        img_size: tuple[int, int] = (224, 224),
        seed: int | None = None,
    ) -> Image.Image:
        """Generate a synthetic image with class-specific patterns."""
        if seed is not None:
            rng = np.random.RandomState(seed)
        else:
            rng = np.random.RandomState()

        # Create base image with class-specific colors
        class_hash = hash(class_name) % 256
        base_color = np.array([
            (class_hash * 37) % 256,
            (class_hash * 53) % 256,
            (class_hash * 71) % 256,
        ], dtype=np.uint8)

        # Create image with noise
        img_array = np.zeros((img_size[1], img_size[0], 3), dtype=np.uint8)
        for c in range(3):
            img_array[:, :, c] = np.clip(
                base_color[c] + rng.randint(-30, 30, img_array.shape[:2], dtype=np.int16),
                0, 255
            ).astype(np.uint8)

        # Add some patterns
        for _ in range(3):
            x1, y1 = rng.randint(0, img_size[0] - 50), rng.randint(0, img_size[1] - 50)
            x2, y2 = x1 + rng.randint(20, 80), y1 + rng.randint(20, 80)
            color = tuple(rng.randint(0, 255, 3).tolist())
            img_array[y1:min(y2, img_size[1]), x1:min(x2, img_size[0])] = color

        return Image.fromarray(img_array)

    def create_synthetic_dataset(
        self,
        num_classes: int = 33,
        images_per_class_train: int = 50,
        images_per_class_test: int = 20,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Create synthetic dataset for pipeline validation."""
        logger.info(f"Creating synthetic dataset: {num_classes} classes")

        all_classes = (self.FOOD_CLASSES + self.CUSTOM_CLASSES)[:num_classes]

        stats = {"train": 0, "test": 0, "errors": 0}
        class_counts = {}

        for class_idx, class_name in enumerate(all_classes):
            class_counts[class_name] = {"train": 0, "test": 0}

            for split, count in [("train", images_per_class_train), ("test", images_per_class_test)]:
                class_dir = self.processed_dir / "food-101" / split / class_name
                ensure_dir(class_dir)

                for img_idx in range(count):
                    try:
                        img = self.generate_synthetic_image(
                            class_name,
                            seed=seed + class_idx * 1000 + img_idx,
                        )
                        img_path = class_dir / f"{class_idx:04d}_{img_idx:04d}.jpg"
                        img.save(img_path, quality=90)
                        stats[split] += 1
                        class_counts[class_name][split] += 1
                    except Exception as e:
                        logger.warning(f"Error generating image: {e}")
                        stats["errors"] += 1

        # Create class mapping
        class_to_idx = {cls: idx for idx, cls in enumerate(all_classes)}
        idx_to_class = {idx: cls for cls, idx in class_to_idx.items()}

        mapping = {
            "num_classes": len(all_classes),
            "classes": all_classes,
            "class_to_idx": class_to_idx,
            "idx_to_class": {str(k): v for k, v in idx_to_class.items()},
            "food_classes": self.FOOD_CLASSES[:num_classes - len(self.CUSTOM_CLASSES)],
            "custom_classes": self.CUSTOM_CLASSES,
        }

        mapping_path = self.metadata_dir / "class_mapping.json"
        with open(mapping_path, "w", encoding="utf-8") as f:
            json.dump(mapping, f, indent=2, ensure_ascii=False)

        # Create split files
        splits_dir = Path(self.paths_config["splits_dir"])
        ensure_dir(splits_dir)

        for split in ["train", "test"]:
            split_files = []
            for class_name in all_classes:
                class_dir = self.processed_dir / "food-101" / split / class_name
                if class_dir.exists():
                    for img_path in sorted(class_dir.glob("*.jpg")):
                        split_files.append(f"{class_name}/{img_path.name}")

            split_path = splits_dir / f"{split}.txt"
            with open(split_path, "w", encoding="utf-8") as f:
                f.write("\n".join(split_files) + "\n")
            logger.info(f"Split {split}: {len(split_files)} files")

        # Create validation split from training data
        rng = np.random.RandomState(seed)
        train_files = []
        for class_name in all_classes:
            class_dir = self.processed_dir / "food-101" / "train" / class_name
            if class_dir.exists():
                for img_path in sorted(class_dir.glob("*.jpg")):
                    train_files.append(f"{class_name}/{img_path.name}")

        rng.shuffle(train_files)
        val_count = int(len(train_files) * 0.15)
        val_files = train_files[:val_count]
        new_train_files = train_files[val_count:]

        with open(splits_dir / "train.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(new_train_files) + "\n")
        with open(splits_dir / "val.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(val_files) + "\n")

        metadata = {
            "type": "synthetic",
            "num_classes": len(all_classes),
            "classes": all_classes,
            "stats": stats,
            "class_counts": class_counts,
            "splits": {
                "train": len(new_train_files),
                "val": len(val_files),
                "test": len([f for c in all_classes for f in
                           (self.processed_dir / "food-101" / "test" / c).glob("*.jpg")
                           if (self.processed_dir / "food-101" / "test" / c).exists()]),
            },
        }

        metadata_path = self.metadata_dir / "synthetic_dataset_metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        logger.info(f"Synthetic dataset created:")
        logger.info(f"  Classes: {len(all_classes)}")
        logger.info(f"  Train: {stats['train']} images")
        logger.info(f"  Test: {stats['test']} images")
        logger.info(f"  Errors: {stats['errors']}")

        return metadata


if __name__ == "__main__":
    generator = SyntheticDataGenerator()
    metadata = generator.create_synthetic_dataset()
    print(f"Created synthetic dataset with {metadata['num_classes']} classes")
