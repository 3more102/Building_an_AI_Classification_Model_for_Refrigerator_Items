"""Main training script."""

import json
import time
from pathlib import Path
from typing import Any

import tensorflow as tf
from tensorflow import keras

from src.data.dataset import RefrigeratorDataset
from src.models.classifier import RefrigeratorClassifier
from src.models.factory import ModelFactory
from src.training.callbacks import TrainingCallbacks
from src.utils.config import load_config
from src.utils.hardware import configure_memory_growth, get_device
from src.utils.logging import logger
from src.utils.seed import set_seed


class Trainer:
    """Manage model training pipeline."""

    def __init__(self, model_name: str = "resnet50", stage: str = "stage1"):
        self.model_name = model_name
        self.stage = stage
        self.config = load_config("model")
        self.paths_config = load_config("paths")
        self.dataset_config = load_config("data")

        # Initialize components
        set_seed(self.config["training"]["seed"])
        configure_memory_growth()
        self.device = get_device()

        self.dataset = RefrigeratorDataset(self.dataset_config)
        self.callbacks_manager = TrainingCallbacks(self.config)

        self.model = None
        self.history = None
        self.class_to_idx = None
        self.num_classes = None

    def load_data(self):
        """Load and prepare training data."""
        processed_dir = Path(self.paths_config["processed_data"])
        splits_dir = Path(self.paths_config["splits_dir"])

        batch_size = self.config["training"][self.stage]["batch_size"]

        # Try loading from splits first
        splits_path = splits_dir / "train.txt"
        if splits_path.exists():
            logger.info("Loading data from split files...")
            self.train_dataset, self.class_to_idx = self.dataset.create_dataset_from_splits(
                splits_dir, batch_size=batch_size, split="train"
            )
            self.val_dataset, _ = self.dataset.create_dataset_from_splits(
                splits_dir, batch_size=batch_size, split="val"
            )
        else:
            logger.info("Loading data from directory structure...")
            food101_dir = processed_dir / "food-101"
            self.train_dataset = self.dataset.create_dataset_from_directory(
                food101_dir, split="train", batch_size=batch_size, augment=True
            )
            self.val_dataset = self.dataset.create_dataset_from_directory(
                food101_dir, split="test", batch_size=batch_size, augment=False
            )

            # Create class mapping
            class_dirs = sorted([d for d in (food101_dir / "train").iterdir() if d.is_dir()])
            self.class_to_idx = {d.name: i for i, d in enumerate(class_dirs)}

        self.num_classes = len(self.class_to_idx)
        logger.info(f"Loaded {self.num_classes} classes")
        logger.info(f"Device: {self.device}")

    def build_model(self):
        """Build the model."""
        head_config = self.config.get("model", {}).get("classification_head", {})

        # Map model name to proper case
        backbone_map = {
            "resnet50": "ResNet50",
            "efficientnetb0": "EfficientNetB0",
            "mobilenetv3small": "MobileNetV3Small",
            "mobilenetv3large": "MobileNetV3Large",
        }
        backbone = backbone_map.get(self.model_name.lower().replace(" ", ""), self.model_name)

        self.model = ModelFactory.create_model(
            num_classes=self.num_classes,
            backbone=backbone,
            input_shape=tuple(self.config["model"]["input_shape"]),
            weights="imagenet",
            freeze_backbone=(self.stage == "stage1"),
            config=self.config["model"],
        )

        # Compile
        stage_config = self.config["training"][self.stage]
        self.model.compile(
            optimizer=stage_config["optimizer"],
            learning_rate=stage_config["learning_rate"],
        )

    def train(self):
        """Execute training."""
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")

        stage_config = self.config["training"][self.stage]
        epochs = stage_config.get("epochs", 30)

        # Get callbacks
        callbacks = self.callbacks_manager.get_callbacks(
            stage=self.stage,
            model_name=self.model_name,
        )

        # Save training config
        self.callbacks_manager.save_training_config(
            self.model_name,
            self.stage,
            {
                "backbone": self.model_name,
                "num_classes": self.num_classes,
                "learning_rate": stage_config["learning_rate"],
                "batch_size": stage_config["batch_size"],
                "epochs": epochs,
            },
            extra_info={
                "device": self.device,
                "stage": self.stage,
            }
        )

        # Train
        logger.info(f"Starting {self.stage} training for {self.model_name}")
        logger.info(f"Epochs: {epochs}, Batch size: {stage_config['batch_size']}")
        logger.info(f"Learning rate: {stage_config['learning_rate']}")

        start_time = time.time()

        self.history = self.model.model.fit(
            self.train_dataset,
            validation_data=self.val_dataset,
            epochs=epochs,
            callbacks=callbacks,
        )

        training_time = time.time() - start_time
        logger.info(f"Training completed in {training_time:.1f} seconds")

        return self.history

    def save_model(self, path: str | Path | None = None):
        """Save the trained model."""
        if self.model is None:
            raise ValueError("Model not built.")

        if path is None:
            models_dir = Path(self.paths_config["models_dir"])
            path = models_dir / f"{self.model_name}_{self.stage}.keras"

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.model.model.save(str(path))
        logger.info(f"Model saved to: {path}")

    def run(self):
        """Run complete training pipeline."""
        logger.info(f"=== Training {self.model_name} - {self.stage} ===")
        logger.info(f"Device: {self.device}")

        self.load_data()
        self.build_model()
        self.train()
        self.save_model()

        # Save class mapping
        mapping_path = Path(self.paths_config["metadata_dir"]) / "class_mapping.json"
        with open(mapping_path, "w") as f:
            json.dump({
                "num_classes": self.num_classes,
                "class_to_idx": self.class_to_idx,
                "idx_to_class": {v: k for k, v in self.class_to_idx.items()},
                "classes": list(self.class_to_idx.keys()),
            }, f, indent=2)

        logger.info("=== Training complete ===")
        return self.history


if __name__ == "__main__":
    trainer = Trainer(model_name="resnet50", stage="stage1")
    trainer.run()
