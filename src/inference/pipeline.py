"""Inference pipeline module."""

from pathlib import Path
from typing import Any

from src.inference.predict import RefrigeratorPredictor
from src.utils.config import load_config
from src.utils.logging import logger


class InferencePipeline:
    """Complete inference pipeline."""

    def __init__(self, model_path: str | Path | None = None):
        self.config = load_config("inference")
        self.predictor = RefrigeratorPredictor(model_path)

    def process_single_image(
        self,
        image_path: str | Path,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Process a single image and return results."""
        return self.predictor.predict(image_path, top_k=top_k)

    def process_directory(
        self,
        dir_path: str | Path,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Process all images in a directory."""
        dir_path = Path(dir_path)

        if not dir_path.exists():
            raise FileNotFoundError(f"Directory not found: {dir_path}")

        # Collect image files
        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp"}
        image_files = [
            f for f in dir_path.iterdir()
            if f.is_file() and f.suffix.lower() in image_extensions
        ]

        if not image_files:
            logger.warning(f"No images found in {dir_path}")
            return []

        logger.info(f"Processing {len(image_files)} images from {dir_path}")

        # Process each image
        results = []
        for img_path in sorted(image_files):
            try:
                result = self.process_single_image(img_path, top_k=top_k)
                results.append(result)
            except Exception as e:
                logger.error(f"Error processing {img_path}: {e}")

        return results

    def get_summary(self, results: list[dict[str, Any]]) -> dict[str, Any]:
        """Get summary statistics from batch predictions."""
        if not results:
            return {"total": 0}

        # Count predictions per class
        class_counts = {}
        confident_count = 0
        low_confidence_count = 0

        for result in results:
            if "error" in result:
                continue

            predicted_class = result.get("predicted_class", "unknown")
            if predicted_class == "LOW_CONFIDENCE":
                low_confidence_count += 1
            else:
                confident_count += 1
                class_counts[predicted_class] = class_counts.get(predicted_class, 0) + 1

        return {
            "total": len(results),
            "confident": confident_count,
            "low_confidence": low_confidence_count,
            "class_distribution": class_counts,
        }
