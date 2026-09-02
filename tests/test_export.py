"""Export-related tests."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from src.deployment.export import ModelExporter


class TestModelExporter:
    """Test ModelExporter class."""

    def _create_simple_model(self) -> tf.keras.Model:
        """Create a simple model for testing."""
        model = tf.keras.Sequential([
            tf.keras.layers.InputLayer(input_shape=(224, 224, 3)),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(10, activation="softmax"),
        ])
        return model

    def test_export_keras(self):
        """Test .keras export."""
        model = self._create_simple_model()
        exporter = ModelExporter()

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "test_model.keras"
            exporter.export_keras(model, output_path.stem)

            # Check file exists
            actual_path = Path(exporter.exports_dir) / f"{output_path.stem}.keras"
            assert actual_path.exists()

    def test_export_saved_model(self):
        """Test SavedModel export."""
        model = self._create_simple_model()
        exporter = ModelExporter()

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "test_savedmodel"
            exporter.export_saved_model(model, "test_savedmodel")

            actual_dir = Path(exporter.exports_dir) / "test_savedmodel_savedmodel"
            assert actual_dir.exists()

    def test_export_tflite(self):
        """Test TFLite export."""
        model = self._create_simple_model()
        exporter = ModelExporter()

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "test_model.tflite"
            exporter.export_tflite(model, "test_model")

            actual_path = Path(exporter.exports_dir) / "test_model.tflite"
            assert actual_path.exists()

    def test_export_tflite_quantized(self):
        """Test quantized TFLite export."""
        model = self._create_simple_model()
        exporter = ModelExporter()

        exporter.export_tflite(model, "test_model", quantize=True)

        actual_path = Path(exporter.exports_dir) / "test_model_quantized.tflite"
        assert actual_path.exists()

    def test_verify_export(self):
        """Test export verification."""
        model = self._create_simple_model()
        exporter = ModelExporter()

        test_input = np.random.randn(1, 224, 224, 3).astype(np.float32)
        original_predictions = model.predict(test_input, verbose=0)

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "test_model.keras"
            model.save(str(output_path))

            result = exporter.verify_export(output_path, test_input, original_predictions)

            assert result["valid"]
            assert result.get("predictions_match", False)

    def test_measure_inference_time(self):
        """Test inference time measurement."""
        model = self._create_simple_model()
        exporter = ModelExporter()

        test_input = np.random.randn(1, 224, 224, 3).astype(np.float32)
        timing = exporter.measure_inference_time(model, test_input, num_runs=10)

        assert "mean_ms" in timing
        assert "median_ms" in timing
        assert timing["mean_ms"] > 0
