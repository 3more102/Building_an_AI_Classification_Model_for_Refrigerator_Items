"""Evaluation metrics."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.utils.logging import logger


class ModelEvaluator:
    """Evaluate model performance."""

    def __init__(self):
        self.results = {}

    def compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        class_names: list[str] | None = None,
    ) -> dict[str, Any]:
        """Compute comprehensive classification metrics."""
        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        macro_precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
        macro_recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

        # Per-class metrics
        per_class_report = classification_report(
            y_true, y_pred,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)

        self.results = {
            "accuracy": float(accuracy),
            "macro_precision": float(macro_precision),
            "macro_recall": float(macro_recall),
            "macro_f1": float(macro_f1),
            "weighted_f1": float(weighted_f1),
            "per_class": per_class_report,
            "confusion_matrix": cm.tolist(),
            "num_samples": len(y_true),
            "num_classes": len(class_names) if class_names else len(np.unique(y_true)),
        }

        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"Macro F1: {macro_f1:.4f}")
        logger.info(f"Weighted F1: {weighted_f1:.4f}")

        return self.results

    def find_most_confused_pairs(
        self,
        cm: np.ndarray,
        class_names: list[str],
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Find most confused class pairs."""
        confused_pairs = []
        n_classes = len(class_names)

        for i in range(n_classes):
            for j in range(n_classes):
                if i != j and cm[i][j] > 0:
                    confused_pairs.append({
                        "true_class": class_names[i],
                        "predicted_class": class_names[j],
                        "count": int(cm[i][j]),
                        "true_index": i,
                        "pred_index": j,
                    })

        # Sort by count
        confused_pairs.sort(key=lambda x: x["count"], reverse=True)

        return confused_pairs[:top_k]

    def find_lowest_f1_classes(
        self,
        per_class_report: dict,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Find classes with lowest F1 scores."""
        low_f1_classes = []

        for class_name, metrics in per_class_report.items():
            if isinstance(metrics, dict) and "f1-score" in metrics:
                low_f1_classes.append({
                    "class": class_name,
                    "f1_score": metrics["f1-score"],
                    "precision": metrics.get("precision", 0),
                    "recall": metrics.get("recall", 0),
                    "support": metrics.get("support", 0),
                })

        # Sort by F1 score
        low_f1_classes.sort(key=lambda x: x["f1_score"])

        return low_f1_classes[:top_k]

    def save_results(
        self,
        output_dir: Path,
        prefix: str = "evaluation",
    ) -> None:
        """Save evaluation results."""
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save as JSON
        json_path = output_dir / f"{prefix}_results.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)

        # Save confusion matrix separately
        cm_path = output_dir / f"{prefix}_confusion_matrix.json"
        with open(cm_path, "w") as f:
            json.dump(self.results.get("confusion_matrix", []), f)

        logger.info(f"Results saved to: {output_dir}")

    def print_summary(self) -> str:
        """Print evaluation summary."""
        if not self.results:
            return "No results available."

        lines = [
            "=== Evaluation Summary ===",
            f"Accuracy: {self.results['accuracy']:.4f}",
            f"Macro Precision: {self.results['macro_precision']:.4f}",
            f"Macro Recall: {self.results['macro_recall']:.4f}",
            f"Macro F1: {self.results['macro_f1']:.4f}",
            f"Weighted F1: {self.results['weighted_f1']:.4f}",
            f"Total samples: {self.results['num_samples']}",
            f"Number of classes: {self.results['num_classes']}",
        ]

        summary = "\n".join(lines)
        logger.info(summary)
        return summary
