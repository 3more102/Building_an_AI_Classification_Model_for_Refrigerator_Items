"""Dataset loading and preprocessing for training."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from PIL import Image

from src.utils.config import load_config
from src.utils.logging import logger


def preprocess_image_static(image_path: str, input_shape: tuple = (224, 224)) -> np.ndarray:
    """Preprocess a single image statically."""
    img = Image.open(image_path).convert("RGB")
    img = img.resize(input_shape, Image.Resampling.LANCZOS)
    img_array = np.array(img, dtype=np.float32)
    img_array = tf.keras.applications.resnet50.preprocess_input(img_array)
    return img_array


class RefrigeratorDataset:
    """TensorFlow dataset pipeline for refrigerator items."""

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or load_config("data")
        self.paths_config = load_config("paths")
        self.input_shape = tuple(
            self.config["dataset"].get("preprocessing", {}).get("input_shape", [224, 224, 3])
        )[:2]  # height, width only

        # Load class mapping
        metadata_dir = Path(self.paths_config["metadata_dir"])
        mapping_path = metadata_dir / "class_mapping.json"
        if mapping_path.exists():
            with open(mapping_path, "r") as f:
                self.class_mapping = json.load(f)
        else:
            self.class_mapping = None

    def load_and_preprocess(self, file_path: tf.Tensor, label: tf.Tensor, augment: bool = False) -> tuple[tf.Tensor, tf.Tensor]:
        """Load, preprocess, and optionally augment an image."""
        path_str = file_path.numpy().decode("utf-8")
        img = Image.open(path_str).convert("RGB")
        img = img.resize(self.input_shape, Image.Resampling.LANCZOS)
        img_array = np.array(img, dtype=np.float32)
        img_array = tf.keras.applications.resnet50.preprocess_input(img_array)
        return img_array, label

    def _process_path(self, path, label, augment=False):
        """Wrapper for tf.py_function."""
        image, label = tf.py_function(
            self.load_and_preprocess,
            [path, label, augment],
            [tf.float32, tf.int32]
        )
        image.set_shape([self.input_shape[0], self.input_shape[1], 3])
        label.set_shape([])
        return image, label

    def create_dataset_from_directory(
        self,
        data_dir: Path,
        split: str = "train",
        batch_size: int = 32,
        shuffle: bool = True,
        augment: bool = False,
    ) -> tf.data.Dataset:
        """Create a tf.data.Dataset from a directory structure."""
        split_dir = data_dir / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        # Collect all images and labels
        image_paths = []
        labels = []

        class_dirs = sorted([d for d in split_dir.iterdir() if d.is_dir()])
        class_to_idx = {d.name: idx for idx, d in enumerate(class_dirs)}

        for class_dir in class_dirs:
            class_idx = class_to_idx[class_dir.name]
            for img_path in class_dir.glob("*.jpg"):
                image_paths.append(str(img_path))
                labels.append(class_idx)

        if not image_paths:
            raise ValueError(f"No images found in {split_dir}")

        logger.info(f"Loaded {len(image_paths)} images for {split}")

        # Create TF dataset
        path_dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))

        # Map preprocessing
        path_dataset = path_dataset.map(
            lambda p, l: self._process_path(p, l, augment),
            num_parallel_calls=tf.data.AUTOTUNE
        )

        # Shuffle training data
        if shuffle:
            path_dataset = path_dataset.shuffle(buffer_size=min(len(image_paths), 10000))

        # Batch and prefetch
        path_dataset = path_dataset.batch(batch_size)
        path_dataset = path_dataset.prefetch(tf.data.AUTOTUNE)

        return path_dataset

    def create_dataset_from_splits(
        self,
        splits_dir: Path,
        batch_size: int = 32,
        split: str = "train",
    ) -> tuple[tf.data.Dataset, dict[str, int]]:
        """Create dataset from split file list."""
        split_file = splits_dir / f"{split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")

        with open(split_file, "r", encoding="utf-8") as f:
            file_list = [line.strip() for line in f if line.strip()]

        # Parse file list
        image_paths = []
        labels = []
        class_names = set()

        for entry in file_list:
            parts = entry.split("/")
            if len(parts) >= 2:
                class_name = parts[0]
                class_names.add(class_name)
                image_paths.append(entry)
                labels.append(class_name)

        # Create class mapping
        sorted_classes = sorted(class_names)
        class_to_idx = {cls: idx for idx, cls in enumerate(sorted_classes)}

        # Convert labels to indices
        label_indices = [class_to_idx[lbl] for lbl in labels]

        # Create paths with full prefix
        # For "val" split, files physically live in the "train" directory
        data_dir = load_config("paths")["processed_data"]
        physical_split = "train" if split == "val" else split
        full_paths = [str(Path(data_dir) / "food-101" / physical_split / p) for p in image_paths]

        # Create TF dataset
        path_dataset = tf.data.Dataset.from_tensor_slices((full_paths, label_indices))

        path_dataset = path_dataset.map(
            lambda p, l: self._process_path(p, l, split == "train"),
            num_parallel_calls=tf.data.AUTOTUNE
        )

        if split == "train":
            path_dataset = path_dataset.shuffle(buffer_size=min(len(full_paths), 10000))

        path_dataset = path_dataset.batch(batch_size)
        path_dataset = path_dataset.prefetch(tf.data.AUTOTUNE)

        return path_dataset, class_to_idx

    def get_class_distribution(self, data_dir: Path, split: str = "train") -> dict[str, int]:
        """Get class distribution for a split."""
        split_dir = data_dir / split
        if not split_dir.exists():
            return {}

        distribution = {}
        for class_dir in split_dir.iterdir():
            if class_dir.is_dir():
                count = len(list(class_dir.glob("*.jpg")))
                distribution[class_dir.name] = count

        return distribution
