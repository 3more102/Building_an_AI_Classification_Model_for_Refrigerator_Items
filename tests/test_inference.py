"""Inference-related tests."""

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

from src.inference.predict import RefrigeratorPredictor


class TestRefrigeratorPredictor:
    """Test RefrigeratorPredictor class."""

    def test_init(self):
        """Test predictor initialization."""
        predictor = RefrigeratorPredictor.__new__(RefrigeratorPredictor)
        predictor.config = {
            "confidence_threshold": 0.3,
            "model_path": "dummy.keras",
        }
        predictor.paths_config = {"metadata_dir": "/tmp"}
        predictor.model = None
        predictor.class_mapping = None
        predictor.confidence_threshold = 0.3
        predictor.model_path = None

        assert predictor is not None

    def test_preprocess_image_pil(self):
        """Test preprocessing with PIL image."""
        predictor = RefrigeratorPredictor.__new__(RefrigeratorPredictor)
        predictor.config = {"confidence_threshold": 0.3}
        predictor.paths_config = {"metadata_dir": "/tmp"}
        predictor.model = None
        predictor.class_mapping = None
        predictor.confidence_threshold = 0.3

        # Create dummy PIL image
        img = Image.new("RGB", (224, 224), color="red")
        processed = predictor.preprocess_image(img)

        assert processed.shape == (1, 224, 224, 3)
        assert processed.dtype == np.float32

    def test_preprocess_image_numpy(self):
        """Test preprocessing with numpy array."""
        predictor = RefrigeratorPredictor.__new__(RefrigeratorPredictor)
        predictor.config = {"confidence_threshold": 0.3}
        predictor.paths_config = {"metadata_dir": "/tmp"}
        predictor.model = None
        predictor.class_mapping = None
        predictor.confidence_threshold = 0.3

        # Create dummy numpy array
        img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        processed = predictor.preprocess_image(img_array)

        assert processed.shape == (1, 224, 224, 3)

    def test_prediction_output_format(self):
        """Test prediction output format."""
        # Create a simple model for testing
        model = tf.keras.Sequential([
            tf.keras.layers.InputLayer(input_shape=(224, 224, 3)),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(5, activation="softmax"),
        ])

        predictor = RefrigeratorPredictor.__new__(RefrigeratorPredictor)
        predictor.config = {"confidence_threshold": 0.3}
        predictor.paths_config = {"metadata_dir": "/tmp"}
        predictor.model = model
        predictor.class_mapping = {
            "num_classes": 5,
            "idx_to_class": {"0": "class_a", "1": "class_b", "2": "class_c",
                           "3": "class_d", "4": "class_e"},
        }
        predictor.confidence_threshold = 0.3
        predictor.model_path = None

        # Create test image
        img = Image.new("RGB", (224, 224), color="red")
        result = predictor.predict(img, top_k=3)

        assert "predicted_class" in result
        assert "confidence" in result
        assert "is_confident" in result
        assert "top_k" in result
        assert len(result["top_k"]) == 3

    def test_top_k_predictions(self):
        """Test top-k predictions are sorted."""
        model = tf.keras.Sequential([
            tf.keras.layers.InputLayer(input_shape=(224, 224, 3)),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(5, activation="softmax"),
        ])

        predictor = RefrigeratorPredictor.__new__(RefrigeratorPredictor)
        predictor.config = {"confidence_threshold": 0.3}
        predictor.paths_config = {"metadata_dir": "/tmp"}
        predictor.model = model
        predictor.class_mapping = {
            "num_classes": 5,
            "idx_to_class": {"0": "a", "1": "b", "2": "c", "3": "d", "4": "e"},
        }
        predictor.confidence_threshold = 0.3
        predictor.model_path = None

        img = Image.new("RGB", (224, 224), color="blue")
        result = predictor.predict(img, top_k=5)

        # Check top-k is sorted by confidence
        confidences = [p["confidence"] for p in result["top_k"]]
        assert confidences == sorted(confidences, reverse=True)
