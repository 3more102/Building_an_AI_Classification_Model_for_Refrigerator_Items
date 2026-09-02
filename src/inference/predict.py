"""Inference prediction module."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from PIL import Image

from src.utils.config import load_config
from src.utils.logging import logger


class RefrigeratorPredictor:
    """Make predictions on refrigerator items."""

    def __init__(self, model_path: str | Path | None = None, config: dict[str, Any] | None = None):
        self.config = config or load_config("inference")
        self.paths_config = load_config("paths")

        if model_path is None:
            model_path = self.config.get("model_path", "models/best_model.keras")
        self.model_path = Path(model_path)

        self.model = None
        self.class_mapping = None
        self.confidence_threshold = self.config.get("confidence_threshold", 0.3)

        self._load_class_mapping()

    def _load_class_mapping(self) -> None:
        """Load class mapping."""
        mapping_path = Path(self.paths_config["metadata_dir"]) / "class_mapping.json"
        if mapping_path.exists():
            with open(mapping_path, "r") as f:
                self.class_mapping = json.load(f)
        else:
            logger.warning("Class mapping not found")

    def load_model(self) -> None:
        """Load the trained model."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        logger.info(f"Loading model: {self.model_path}")
        self.model = tf.keras.models.load_model(str(self.model_path))
        logger.info(f"Model loaded: {self.model.count_params():,} parameters")

    def preprocess_image(self, image_input: str | Path | Image.Image | np.ndarray) -> np.ndarray:
        """Preprocess a single image."""
        if isinstance(image_input, (str, Path)):
            image = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, Image.Image):
            image = image_input.convert("RGB")
        elif isinstance(image_input, np.ndarray):
            image = Image.fromarray(image_input).convert("RGB")
        else:
            raise ValueError(f"Unsupported image type: {type(image_input)}")

        # Resize
        image = image.resize((224, 224), Image.Resampling.LANCZOS)

        # Convert to array
        img_array = np.array(image, dtype=np.float32)

        # ResNet50 preprocessing
        img_array = tf.keras.applications.resnet50.preprocess_input(img_array)

        # Add batch dimension
        return np.expand_dims(img_array, axis=0)

    def predict(
        self,
        image_input: str | Path | Image.Image | np.ndarray,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Make a prediction on a single image."""
        if self.model is None:
            self.load_model()

        # Preprocess
        processed_image = self.preprocess_image(image_input)

        # Predict
        predictions = self.model.predict(processed_image, verbose=0)
        probabilities = predictions[0]

        # Get top-k predictions
        top_k_indices = np.argsort(probabilities)[::-1][:top_k]
        top_k_predictions = []

        for idx in top_k_indices:
            class_name = self._get_class_name(int(idx))
            top_k_predictions.append({
                "class": class_name,
                "class_id": int(idx),
                "confidence": float(probabilities[idx]),
            })

        # Determine primary prediction
        primary = top_k_predictions[0]
        is_confident = primary["confidence"] >= self.confidence_threshold

        result = {
            "predicted_class": primary["class"] if is_confident else "LOW_CONFIDENCE",
            "confidence": float(primary["confidence"]),
            "is_confident": is_confident,
            "top_k": top_k_predictions,
            "model_path": str(self.model_path),
        }

        return result

    def predict_batch(
        self,
        image_paths: list[str | Path],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Make predictions on a batch of images."""
        results = []
        for path in image_paths:
            try:
                result = self.predict(path, top_k=top_k)
                result["image_path"] = str(path)
                results.append(result)
            except Exception as e:
                logger.error(f"Error predicting {path}: {e}")
                results.append({
                    "image_path": str(path),
                    "error": str(e),
                })

        return results

    def _get_class_name(self, class_id: int) -> str:
        """Get class name from ID."""
        if self.class_mapping and "idx_to_class" in self.class_mapping:
            return self.class_mapping["idx_to_class"].get(str(class_id), f"class_{class_id}")
        return f"class_{class_id}"

    def get_model_info(self) -> dict[str, Any]:
        """Get model information."""
        if self.model is None:
            self.load_model()

        return {
            "model_path": str(self.model_path),
            "total_params": self.model.count_params(),
            "input_shape": self.model.input_shape,
            "output_shape": self.model.output_shape,
            "num_classes": self.model.output_shape[-1],
        }
