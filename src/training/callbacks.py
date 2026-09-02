"""Training callbacks."""

import json
from pathlib import Path
from typing import Any

import tensorflow as tf
from tensorflow import keras

from src.utils.config import load_config, ensure_dir
from src.utils.logging import logger


class TrainingCallbacks:
    """Manage training callbacks."""

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or load_config("model")
        self.paths_config = load_config("paths")
        self.checkpoints_dir = Path(self.paths_config["checkpoints_dir"])
        self.logs_dir = Path(self.paths_config["logs_dir"])
        ensure_dir(self.checkpoints_dir)
        ensure_dir(self.logs_dir)

    def get_callbacks(
        self,
        stage: str = "stage1",
        model_name: str = "resnet50",
    ) -> list[keras.callbacks.Callback]:
        """Get standard training callbacks."""
        stage_config = self.config["training"][stage]

        callbacks = []

        # Early stopping
        early_stopping = keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=stage_config.get("early_stopping_patience", 8),
            restore_best_weights=True,
            verbose=1,
        )
        callbacks.append(early_stopping)

        # Model checkpoint - best model
        best_checkpoint_path = self.checkpoints_dir / f"{model_name}_{stage}_best.keras"
        model_checkpoint_best = keras.callbacks.ModelCheckpoint(
            filepath=str(best_checkpoint_path),
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=False,
            verbose=1,
        )
        callbacks.append(model_checkpoint_best)

        # Model checkpoint - latest (for resumption)
        latest_checkpoint_path = self.checkpoints_dir / f"{model_name}_{stage}_latest.keras"
        model_checkpoint_latest = keras.callbacks.ModelCheckpoint(
            filepath=str(latest_checkpoint_path),
            monitor="val_accuracy",
            save_best_only=False,
            save_weights_only=False,
            verbose=0,
        )
        callbacks.append(model_checkpoint_latest)

        # Learning rate scheduler
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=stage_config.get("reduce_lr_factor", 0.5),
            patience=stage_config.get("reduce_lr_patience", 4),
            min_lr=stage_config.get("min_lr", 0.00001),
            verbose=1,
        )
        callbacks.append(reduce_lr)

        # CSV logger
        csv_path = self.logs_dir / f"{model_name}_{stage}_history.csv"
        csv_logger = keras.callbacks.CSVLogger(
            filename=str(csv_path),
            append=True,
        )
        callbacks.append(csv_logger)

        # TensorBoard
        tensorboard_path = self.logs_dir / f"{model_name}_{stage}_tensorboard"
        tensorboard = keras.callbacks.TensorBoard(
            log_dir=str(tensorboard_path),
            histogram_freq=1,
        )
        callbacks.append(tensorboard)

        logger.info(f"Callbacks configured for {stage}:")
        logger.info(f"  Best checkpoint: {best_checkpoint_path}")
        logger.info(f"  Latest checkpoint: {latest_checkpoint_path}")
        logger.info(f"  CSV log: {csv_path}")
        logger.info(f"  TensorBoard: {tensorboard_path}")

        return callbacks

    def save_training_config(
        self,
        model_name: str,
        stage: str,
        config: dict[str, Any],
        extra_info: dict[str, Any] | None = None,
    ) -> None:
        """Save training configuration for reproducibility."""
        save_config = {
            "model_name": model_name,
            "stage": stage,
            "config": config,
            "extra": extra_info or {},
        }

        config_path = self.logs_dir / f"{model_name}_{stage}_config.json"
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(save_config, f, indent=2, ensure_ascii=False)

        logger.info(f"Training config saved: {config_path}")

    def load_training_history(
        self,
        model_name: str,
        stage: str,
    ) -> dict[str, Any]:
        """Load training history from CSV."""
        import pandas as pd

        csv_path = self.logs_dir / f"{model_name}_{stage}_history.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            return df.to_dict(orient="records")
        return []
