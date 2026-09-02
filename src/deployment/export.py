"""Model export module."""

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from src.utils.config import load_config
from src.utils.logging import logger


class ModelExporter:
    """Export trained models in various formats."""

    def __init__(self):
        self.paths_config = load_config("paths")
        self.models_dir = Path(self.paths_config["models_dir"])
        self.exports_dir = self.models_dir / "exports"
        self.exports_dir.mkdir(parents=True, exist_ok=True)

    def export_keras(
        self,
        model: tf.keras.Model,
        name: str = "final_model",
    ) -> Path:
        """Export as .keras format."""
        output_path = self.exports_dir / f"{name}.keras"
        model.save(str(output_path))
        logger.info(f"Exported .keras: {output_path}")
        return output_path

    def export_saved_model(
        self,
        model: tf.keras.Model,
        name: str = "final_model",
    ) -> Path:
        """Export as SavedModel format."""
        output_dir = self.exports_dir / f"{name}_savedmodel"
        tf.saved_model.save(model, str(output_dir))
        logger.info(f"Exported SavedModel: {output_dir}")
        return output_dir

    def export_tflite(
        self,
        model: tf.keras.Model,
        name: str = "final_model",
        quantize: bool = False,
    ) -> Path:
        """Export as TFLite format."""
        # Convert to TFLite
        converter = tf.lite.TFLiteConverter.from_keras_model(model)

        if quantize:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            logger.info("Applying post-training quantization")

        tflite_model = converter.convert()

        # Save
        suffix = "_quantized" if quantize else ""
        output_path = self.exports_dir / f"{name}{suffix}.tflite"
        with open(output_path, "wb") as f:
            f.write(tflite_model)

        logger.info(f"Exported TFLite: {output_path} ({len(tflite_model) / 1024 / 1024:.2f} MB)")
        return output_path

    def verify_export(
        self,
        export_path: Path,
        test_input: np.ndarray,
        original_predictions: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Verify an exported model works."""
        result = {"path": str(export_path), "valid": False}

        try:
            if export_path.suffix == ".keras":
                # Keras format
                loaded_model = tf.keras.models.load_model(str(export_path))
                loaded_predictions = loaded_model.predict(test_input, verbose=0)
                result["valid"] = True
                result["params"] = loaded_model.count_params()

                if original_predictions is not None:
                    diff = np.abs(loaded_predictions - original_predictions).max()
                    result["max_prediction_diff"] = float(diff)
                    result["predictions_match"] = bool(diff < 1e-5)

            elif export_path.is_dir():
                # SavedModel - verify via TFSMLayer for Keras 3 compatibility
                try:
                    loaded_layer = keras.layers.TFSMLayer(
                        str(export_path), call_endpoint="serving_default"
                    )
                    loaded_predictions = loaded_layer(test_input)
                    if isinstance(loaded_predictions, dict):
                        loaded_predictions = list(loaded_predictions.values())[0]
                    loaded_predictions = loaded_predictions.numpy()
                    result["valid"] = True
                    result["format"] = "savedmodel"

                    if original_predictions is not None:
                        diff = np.abs(loaded_predictions - original_predictions).max()
                        result["max_prediction_diff"] = float(diff)
                        result["predictions_match"] = bool(diff < 1e-5)
                except Exception as e2:
                    result["valid"] = False
                    result["error"] = f"SavedModel load failed: {e2}"

            elif export_path.suffix == ".tflite":
                # TFLite
                interpreter = tf.lite.Interpreter(model_path=str(export_path))
                interpreter.allocate_tensors()

                input_details = interpreter.get_input_details()
                output_details = interpreter.get_output_details()

                # Run inference
                interpreter.set_tensor(input_details[0]["index"], test_input)
                interpreter.invoke()
                tflite_predictions = interpreter.get_tensor(output_details[0]["index"])

                result["valid"] = True
                result["input_shape"] = input_details[0]["shape"].tolist()
                result["output_shape"] = output_details[0]["shape"].tolist()

                if original_predictions is not None:
                    diff = np.abs(tflite_predictions - original_predictions).max()
                    result["max_prediction_diff"] = float(diff)

            logger.info(f"Export verification {'PASSED' if result['valid'] else 'FAILED'}: {export_path}")

        except Exception as e:
            result["error"] = str(e)
            logger.error(f"Export verification FAILED: {export_path}: {e}")

        return result

    def measure_inference_time(
        self,
        model: tf.keras.Model,
        test_input: np.ndarray,
        num_runs: int = 100,
    ) -> dict[str, float]:
        """Measure inference latency."""
        # Warmup
        for _ in range(5):
            model.predict(test_input, verbose=0)

        # Measure
        times = []
        for _ in range(num_runs):
            start = time.time()
            model.predict(test_input, verbose=0)
            end = time.time()
            times.append((end - start) * 1000)  # ms

        return {
            "mean_ms": float(np.mean(times)),
            "median_ms": float(np.median(times)),
            "min_ms": float(np.min(times)),
            "max_ms": float(np.max(times)),
            "std_ms": float(np.std(times)),
        }

    def export_all(
        self,
        model: tf.keras.Model,
        name: str = "final_model",
    ) -> dict[str, Any]:
        """Export model in all formats and verify."""
        logger.info("=== Exporting Model ===")

        # Test input
        test_input = np.random.randn(1, 224, 224, 3).astype(np.float32)
        original_predictions = model.predict(test_input, verbose=0)

        # Measure original inference time
        original_time = self.measure_inference_time(model, test_input)
        original_size = self._get_model_size(model)

        results = {
            "original": {
                "params": model.count_params(),
                "size_mb": original_size,
                "inference_time": original_time,
            }
        }

        # Export Keras
        keras_path = self.export_keras(model, name)
        keras_verification = self.verify_export(keras_path, test_input, original_predictions)
        keras_size = keras_path.stat().st_size / (1024 * 1024)
        results["keras"] = {"path": str(keras_path), "size_mb": keras_size, "verification": keras_verification}

        # Export SavedModel
        savedmodel_path = self.export_saved_model(model, name)
        savedmodel_verification = self.verify_export(savedmodel_path, test_input, original_predictions)
        savedmodel_size = sum(f.stat().st_size for f in savedmodel_path.rglob("*") if f.is_file()) / (1024 * 1024)
        results["savedmodel"] = {"path": str(savedmodel_path), "size_mb": savedmodel_size, "verification": savedmodel_verification}

        # Export TFLite (unquantized)
        tflite_path = self.export_tflite(model, name, quantize=False)
        tflite_verification = self.verify_export(tflite_path, test_input, original_predictions)
        tflite_size = tflite_path.stat().st_size / (1024 * 1024)
        results["tflite"] = {"path": str(tflite_path), "size_mb": tflite_size, "verification": tflite_verification}

        # Export TFLite (quantized)
        tflite_quant_path = self.export_tflite(model, name, quantize=True)
        tflite_quant_verification = self.verify_export(tflite_quant_path, test_input, original_predictions)
        tflite_quant_size = tflite_quant_path.stat().st_size / (1024 * 1024)
        results["tflite_quantized"] = {"path": str(tflite_quant_path), "size_mb": tflite_quant_size, "verification": tflite_quant_verification}

        # Save export report
        report_path = self.exports_dir / "export_report.json"
        
        class NumpyEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, (np.bool_, np.integer)):
                    return int(obj)
                if isinstance(obj, np.floating):
                    return float(obj)
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                if isinstance(obj, np.bool):
                    return bool(obj)
                return super().default(obj)
        
        with open(report_path, "w") as f:
            json.dump(results, f, indent=2, cls=NumpyEncoder)

        logger.info("=== Export Complete ===")
        logger.info(f"Report saved: {report_path}")

        return results

    def _get_model_size(self, model: tf.keras.Model) -> float:
        """Estimate model size in MB."""
        # Save temporarily to measure size
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".keras", delete=False) as f:
            temp_path = f.name
        try:
            model.save(temp_path)
            size = Path(temp_path).stat().st_size / (1024 * 1024)
        finally:
            Path(temp_path).unlink(missing_ok=True)
        return size
