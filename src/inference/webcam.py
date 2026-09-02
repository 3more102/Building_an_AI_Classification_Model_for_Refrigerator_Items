"""Webcam inference support."""

import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.inference.predict import RefrigeratorPredictor
from src.utils.logging import logger


class WebcamClassifier:
    """Real-time classification from webcam feed."""

    def __init__(self, model_path: str | Path | None = None):
        self.predictor = RefrigeratorPredictor(model_path)

    def process_frame(self, frame: np.ndarray) -> dict[str, Any]:
        """Process a single webcam frame."""
        return self.predictor.predict(frame)

    def run_webcam(self, camera_id: int = 0, max_frames: int = 100) -> list[dict[str, Any]]:
        """Run webcam classification loop.

        Note: Requires cv2 to be installed.
        """
        try:
            import cv2
        except ImportError:
            logger.error("OpenCV not installed. Install with: pip install opencv-python")
            return []

        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            logger.error(f"Cannot open camera {camera_id}")
            return []

        results = []
        frame_count = 0

        logger.info(f"Starting webcam feed (camera {camera_id})")
        logger.info("Press 'q' to quit")

        try:
            while frame_count < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break

                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Process frame
                result = self.process_frame(frame_rgb)
                result["frame"] = frame_count
                results.append(result)

                # Display
                predicted_class = result.get("predicted_class", "Unknown")
                confidence = result.get("confidence", 0.0)

                cv2.putText(
                    frame,
                    f"{predicted_class}: {confidence:.2f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

                cv2.imshow("Webcam Classification", frame)

                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

                frame_count += 1

        finally:
            cap.release()
            cv2.destroyAllWindows()

        return results
