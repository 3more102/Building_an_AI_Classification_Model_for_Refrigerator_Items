"""Model quantization utilities."""

from pathlib import Path

import numpy as np
import tensorflow as tf

from src.utils.logging import logger


class ModelQuantizer:
    """Post-training model quantization."""

    @staticmethod
    def quantize_dynamic(
        model: tf.keras.Model,
        output_path: Path,
    ) -> Path:
        """Apply dynamic range quantization."""
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

        tflite_model = converter.convert()

        with open(output_path, "wb") as f:
            f.write(tflite_model)

        logger.info(f"Dynamic quantization saved: {output_path}")
        return output_path

    @staticmethod
    def quantize_float16(
        model: tf.keras.Model,
        output_path: Path,
    ) -> Path:
        """Apply float16 quantization."""
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]

        tflite_model = converter.convert()

        with open(output_path, "wb") as f:
            f.write(tflite_model)

        logger.info(f"Float16 quantization saved: {output_path}")
        return output_path

    @staticmethod
    def quantize_int8(
        model: tf.keras.Model,
        calibration_data: np.ndarray | None = None,
        output_path: Path | None = None,
    ) -> Path:
        """Apply full integer quantization (requires calibration data)."""
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

        if calibration_data is not None:
            def representative_dataset():
                for i in range(min(100, len(calibration_data))):
                    yield [calibration_data[i:i+1].astype(np.float32)]

            converter.representative_dataset = representative_dataset

        tflite_model = converter.convert()

        with open(output_path, "wb") as f:
            f.write(tflite_model)

        logger.info(f"Int8 quantization saved: {output_path}")
        return output_path

    @staticmethod
    def compare_sizes(original_path: Path, quantized_path: Path) -> dict[str, float]:
        """Compare model sizes."""
        original_size = original_path.stat().st_size / (1024 * 1024)
        quantized_size = quantized_path.stat().st_size / (1024 * 1024)
        reduction = (1 - quantized_size / original_size) * 100

        return {
            "original_mb": original_size,
            "quantized_mb": quantized_size,
            "reduction_percent": reduction,
        }
