"""Evaluation plots and visualizations."""

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.utils.logging import logger


class EvaluationPlots:
    """Generate evaluation visualizations."""

    def __init__(self, output_dir: Path | None = None):
        self.output_dir = output_dir or Path("outputs/figures")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Set style
        plt.style.use("seaborn-v0_8-whitegrid")

    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        class_names: list[str],
        title: str = "Confusion Matrix",
        normalize: bool = False,
        filename: str = "confusion_matrix.png",
    ) -> None:
        """Plot confusion matrix."""
        if normalize:
            # A named class can have zero true samples in a split. Its row
            # has no empirical distribution; show zeros rather than NaN
            # cells that disappear from the heatmap.
            row_totals = cm.sum(axis=1, keepdims=True)
            cm_normalized = np.divide(
                cm, row_totals, out=np.zeros_like(cm, dtype=float),
                where=row_totals != 0,
            )
            plot_data = cm_normalized
            fmt = ".2f"
        else:
            plot_data = cm
            fmt = "d"

        # Limit display for many classes
        if len(class_names) > 30:
            # Show only top classes
            fig, ax = plt.subplots(figsize=(20, 20))
        else:
            fig, ax = plt.subplots(figsize=(12, 10))

        sns.heatmap(
            plot_data,
            annot=True,
            fmt=fmt,
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )

        ax.set_xlabel("Predicted", fontsize=12)
        ax.set_ylabel("True", fontsize=12)
        ax.set_title(title, fontsize=14)

        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=150, bbox_inches="tight")
        plt.close()

        logger.info(f"Confusion matrix saved: {filename}")

    def plot_training_curves(
        self,
        history: dict[str, list],
        title: str = "Training Curves",
        filename: str = "training_curves.png",
    ) -> None:
        """Plot training accuracy and loss curves."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Accuracy
        axes[0].plot(history.get("accuracy", []), label="Train Accuracy", linewidth=2)
        axes[0].plot(history.get("val_accuracy", []), label="Val Accuracy", linewidth=2)
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Accuracy")
        axes[0].set_title("Accuracy")
        axes[0].legend()
        axes[0].grid(True)

        # Loss
        axes[1].plot(history.get("loss", []), label="Train Loss", linewidth=2)
        axes[1].plot(history.get("val_loss", []), label="Val Loss", linewidth=2)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Loss")
        axes[1].set_title("Loss")
        axes[1].legend()
        axes[1].grid(True)

        plt.suptitle(title, fontsize=14)
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=150, bbox_inches="tight")
        plt.close()

        logger.info(f"Training curves saved: {filename}")

    def plot_class_distribution(
        self,
        class_counts: dict[str, int],
        title: str = "Class Distribution",
        filename: str = "class_distribution.png",
    ) -> None:
        """Plot class distribution bar chart."""
        classes = sorted(class_counts.keys())
        counts = [class_counts[c] for c in classes]

        fig, ax = plt.subplots(figsize=(max(12, len(classes) * 0.5), 6))

        bars = ax.bar(classes, counts, color="steelblue")

        ax.set_xlabel("Class")
        ax.set_ylabel("Count")
        ax.set_title(title)

        # Rotate labels if many classes
        if len(classes) > 20:
            plt.xticks(rotation=90, fontsize=8)
        else:
            plt.xticks(rotation=45, ha="right")

        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=150, bbox_inches="tight")
        plt.close()

        logger.info(f"Class distribution saved: {filename}")

    def plot_per_class_f1(
        self,
        per_class_report: dict,
        title: str = "Per-Class F1 Scores",
        filename: str = "per_class_f1.png",
    ) -> None:
        """Plot per-class F1 scores."""
        classes = []
        f1_scores = []

        for class_name, metrics in per_class_report.items():
            if isinstance(metrics, dict) and "f1-score" in metrics:
                classes.append(class_name)
                f1_scores.append(metrics["f1-score"])

        if not classes:
            return

        # Sort by F1 score
        sorted_indices = np.argsort(f1_scores)[::-1]
        classes = [classes[i] for i in sorted_indices]
        f1_scores = [f1_scores[i] for i in sorted_indices]

        fig, ax = plt.subplots(figsize=(max(12, len(classes) * 0.3), 6))

        colors = ["green" if f >= 0.8 else "orange" if f >= 0.6 else "red" for f in f1_scores]
        ax.barh(range(len(classes)), f1_scores, color=colors)

        ax.set_yticks(range(len(classes)))
        ax.set_yticklabels(classes)
        ax.set_xlabel("F1 Score")
        ax.set_title(title)
        ax.set_xlim(0, 1)

        # Add value labels
        for i, (cls, f1) in enumerate(zip(classes, f1_scores)):
            ax.text(f1 + 0.01, i, f"{f1:.3f}", va="center", fontsize=8)

        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=150, bbox_inches="tight")
        plt.close()

        logger.info(f"Per-class F1 saved: {filename}")

    def plot_prediction_examples(
        self,
        images: np.ndarray,
        true_labels: list[str],
        pred_labels: list[str],
        confidences: list[float],
        correct: bool = True,
        num_examples: int = 16,
        filename: str = "prediction_examples.png",
    ) -> None:
        """Plot example predictions (correct or incorrect)."""
        n = min(num_examples, len(images))
        if n == 0:
            return

        cols = min(4, n)
        rows = (n + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
        if rows == 1 and cols == 1:
            axes = np.array([[axes]])
        elif rows == 1:
            axes = axes.reshape(1, -1)
        elif cols == 1:
            axes = axes.reshape(-1, 1)

        for i in range(n):
            row, col = divmod(i, cols)
            ax = axes[row, col]

            # Display image
            img = images[i]
            if img.max() <= 1.0:
                img = (img * 255).astype(np.uint8)
            ax.imshow(img)

            # Title
            color = "green" if correct else "red"
            title = f"T: {true_labels[i]}\nP: {pred_labels[i]}\nC: {confidences[i]:.2f}"
            ax.set_title(title, color=color, fontsize=9)
            ax.axis("off")

        # Hide unused subplots
        for i in range(n, rows * cols):
            row, col = divmod(i, cols)
            axes[row, col].axis("off")

        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=150, bbox_inches="tight")
        plt.close()

        logger.info(f"Prediction examples saved: {filename}")
