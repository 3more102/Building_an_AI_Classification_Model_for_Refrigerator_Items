"""Main evaluation script."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from src.data.dataset import RefrigeratorDataset
from src.evaluation.metrics import ModelEvaluator
from src.evaluation.plots import EvaluationPlots
from src.utils.config import load_config
from src.utils.logging import logger


class ModelEvaluationPipeline:
    """Complete model evaluation pipeline."""

    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)
        self.config = load_config("data")
        self.paths_config = load_config("paths")

        self.evaluator = ModelEvaluator()
        self.plots = EvaluationPlots(Path(self.paths_config["figures_dir"]))

        # Load class mapping
        mapping_path = Path(self.paths_config["metadata_dir"]) / "class_mapping.json"
        if mapping_path.exists():
            with open(mapping_path, "r") as f:
                self.class_mapping = json.load(f)
        else:
            self.class_mapping = None

    def load_model(self) -> tf.keras.Model:
        """Load the trained model."""
        logger.info(f"Loading model from: {self.model_path}")
        model = tf.keras.models.load_model(self.model_path)
        logger.info(f"Model loaded: {model.count_params():,} parameters")
        return model

    def prepare_test_data(self, batch_size: int = 32) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Prepare test dataset."""
        dataset_loader = RefrigeratorDataset(self.config)
        processed_dir = Path(self.paths_config["processed_data"])
        food101_dir = processed_dir / "food-101"

        test_dataset = dataset_loader.create_dataset_from_directory(
            food101_dir, split="test", batch_size=batch_size, augment=False
        )

        # Collect all test images and labels
        all_images = []
        all_labels = []

        for images, labels in test_dataset:
            all_images.append(images.numpy())
            all_labels.append(labels.numpy())

        images = np.concatenate(all_images, axis=0)
        labels = np.concatenate(all_labels, axis=0)

        # Get class names
        class_dirs = sorted([d for d in (food101_dir / "train").iterdir() if d.is_dir()])
        class_names = [d.name for d in class_dirs]

        logger.info(f"Test set: {len(images)} images, {len(class_names)} classes")
        return images, labels, class_names

    def evaluate(self, model: tf.keras.Model, images: np.ndarray, labels: np.ndarray, class_names: list[str]) -> dict[str, Any]:
        """Run full evaluation."""
        # Get predictions
        logger.info("Running model predictions...")
        predictions = model.predict(images, batch_size=32, verbose=1)
        pred_labels = np.argmax(predictions, axis=1)
        confidences = np.max(predictions, axis=1)

        # Compute metrics
        logger.info("Computing metrics...")
        metrics = self.evaluator.compute_metrics(labels, pred_labels, class_names)

        # Find most confused pairs
        cm = np.array(metrics["confusion_matrix"])
        confused_pairs = self.evaluator.find_most_confused_pairs(cm, class_names)
        metrics["most_confused_pairs"] = confused_pairs

        # Find lowest F1 classes
        low_f1 = self.evaluator.find_lowest_f1_classes(metrics["per_class"])
        metrics["lowest_f1_classes"] = low_f1

        return metrics

    def generate_plots(
        self,
        metrics: dict[str, Any],
        class_names: list[str],
        images: np.ndarray | None = None,
        true_labels: np.ndarray | None = None,
        pred_labels: np.ndarray | None = None,
        confidences: np.ndarray | None = None,
    ) -> None:
        """Generate all evaluation plots."""
        # Confusion matrix
        cm = np.array(metrics["confusion_matrix"])
        if len(class_names) <= 50:
            self.plots.plot_confusion_matrix(cm, class_names, normalize=False, filename="confusion_matrix.png")
            self.plots.plot_confusion_matrix(cm, class_names, normalize=True, filename="confusion_matrix_normalized.png")
        else:
            # For many classes, show top confused only
            logger.info("Too many classes for full confusion matrix, skipping...")

        # Per-class F1
        self.plots.plot_per_class_f1(metrics["per_class"])

        # Prediction examples
        if images is not None and true_labels is not None and pred_labels is not None:
            # Correct predictions
            correct_mask = true_labels == pred_labels
            if np.any(correct_mask):
                correct_indices = np.where(correct_mask)[0][:16]
                self.plots.plot_prediction_examples(
                    images[correct_indices],
                    [class_names[i] for i in true_labels[correct_indices]],
                    [class_names[i] for i in pred_labels[correct_indices]],
                    confidences[correct_indices].tolist(),
                    correct=True,
                    filename="correct_predictions.png",
                )

            # Incorrect predictions
            incorrect_mask = ~correct_mask
            if np.any(incorrect_mask):
                incorrect_indices = np.where(incorrect_mask)[0][:16]
                self.plots.plot_prediction_examples(
                    images[incorrect_indices],
                    [class_names[i] for i in true_labels[incorrect_indices]],
                    [class_names[i] for i in pred_labels[incorrect_indices]],
                    confidences[incorrect_indices].tolist(),
                    correct=False,
                    filename="incorrect_predictions.png",
                )

    def run(self) -> dict[str, Any]:
        """Run complete evaluation pipeline."""
        logger.info("=== Starting Model Evaluation ===")

        # Load model
        model = self.load_model()

        # Prepare test data
        images, labels, class_names = self.prepare_test_data()

        # Evaluate
        metrics = self.evaluate(model, images, labels, class_names)

        # Generate plots
        self.generate_plots(metrics, class_names, images, labels,
                           np.argmax(model.predict(images, batch_size=32), axis=1),
                           np.max(model.predict(images, batch_size=32), axis=1))

        # Save results
        output_dir = Path(self.paths_config["metrics_dir"])
        self.evaluator.save_results(output_dir)

        # Print summary
        summary = self.evaluator.print_summary()

        # Generate evaluation report
        self._generate_report(metrics, class_names, summary)

        logger.info("=== Evaluation Complete ===")
        return metrics

    def _generate_report(
        self,
        metrics: dict[str, Any],
        class_names: list[str],
        summary: str,
    ) -> None:
        """Generate evaluation report."""
        report_dir = Path("reports")
        report_dir.mkdir(exist_ok=True)

        lines = [
            "# Evaluation Report",
            "",
            "## Overall Metrics",
            "",
            f"- **Accuracy:** {metrics['accuracy']:.4f}",
            f"- **Macro Precision:** {metrics['macro_precision']:.4f}",
            f"- **Macro Recall:** {metrics['macro_recall']:.4f}",
            f"- **Macro F1:** {metrics['macro_f1']:.4f}",
            f"- **Weighted F1:** {metrics['weighted_f1']:.4f}",
            f"- **Total Samples:** {metrics['num_samples']}",
            f"- **Number of Classes:** {metrics['num_classes']}",
            "",
            "## Most Confused Pairs",
            "",
        ]

        for pair in metrics.get("most_confused_pairs", [])[:10]:
            lines.append(
                f"- {pair['true_class']} -> {pair['predicted_class']}: {pair['count']} samples"
            )

        lines.extend([
            "",
            "## Lowest F1 Classes",
            "",
        ])

        for cls in metrics.get("lowest_f1_classes", [])[:10]:
            lines.append(
                f"- {cls['class']}: F1={cls['f1_score']:.3f}, "
                f"P={cls['precision']:.3f}, R={cls['recall']:.3f}, "
                f"N={int(cls['support'])}"
            )

        report = "\n".join(lines)
        report_path = report_dir / "evaluation_report.md"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)

        logger.info(f"Evaluation report saved: {report_path}")


if __name__ == "__main__":
    import sys

    model_path = sys.argv[1] if len(sys.argv) > 1 else "models/resnet50_stage1_best.keras"
    pipeline = ModelEvaluationPipeline(model_path)
    pipeline.run()
