"""Data validation module."""

import json
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image

from src.utils.config import load_config
from src.utils.logging import logger


def canonical_split_path(path: str) -> str:
    """Normalise separator and dot aliases without resolving filesystem paths."""
    return PurePosixPath(path.replace("\\", "/")).as_posix()


def split_overlap_counts(
    train_files: list[str], val_files: list[str], test_files: list[str]
) -> dict[str, int]:
    """Count each distinct overlapping image once in the total."""
    train_set, val_set, test_set = (
        {canonical_split_path(path) for path in files}
        for files in (train_files, val_files, test_files)
    )
    train_val_overlap = train_set & val_set
    train_test_overlap = train_set & test_set
    val_test_overlap = val_set & test_set
    return {
        "train_val_overlap": len(train_val_overlap),
        "train_test_overlap": len(train_test_overlap),
        "val_test_overlap": len(val_test_overlap),
        "total_overlap": len(train_val_overlap | train_test_overlap | val_test_overlap),
    }


class DataValidator:
    """Validate dataset quality and integrity."""

    SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp"}

    def __init__(self):
        self.config = load_config("data")
        self.paths_config = load_config("paths")
        self.metadata_dir = Path(self.paths_config["metadata_dir"])

    def validate_image(self, image_path: Path) -> tuple[bool, str]:
        """Validate a single image file."""
        try:
            if not image_path.exists():
                return False, "File does not exist"

            if image_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
                return False, f"Unsupported extension: {image_path.suffix}"

            # Try to open and verify
            with Image.open(image_path) as img:
                img.verify()

            return True, "Valid"

        except Exception as e:
            return False, f"Error: {str(e)}"

    def validate_directory(self, dir_path: Path, max_samples: int = 100) -> dict[str, Any]:
        """Validate images in a directory."""
        results = {
            "total_files": 0,
            "valid_images": 0,
            "invalid_images": 0,
            "errors": [],
        }

        if not dir_path.exists():
            results["errors"].append(f"Directory does not exist: {dir_path}")
            return results

        image_files = [
            f for f in dir_path.iterdir()
            if f.is_file() and f.suffix.lower() in self.SUPPORTED_EXTENSIONS
        ]
        results["total_files"] = len(image_files)

        for img_path in image_files[:max_samples]:
            is_valid, msg = self.validate_image(img_path)
            if is_valid:
                results["valid_images"] += 1
            else:
                results["invalid_images"] += 1
                results["errors"].append(f"{img_path.name}: {msg}")

        return results

    def validate_dataset_structure(self, data_dir: Path) -> dict[str, Any]:
        """Validate overall dataset structure."""
        results = {
            "exists": data_dir.exists(),
            "has_images": False,
            "num_classes": 0,
            "classes": [],
            "total_images": 0,
            "issues": [],
        }

        if not data_dir.exists():
            results["issues"].append(f"Data directory does not exist: {data_dir}")
            return results

        # Check for class directories
        class_dirs = [d for d in data_dir.iterdir() if d.is_dir()]
        results["num_classes"] = len(class_dirs)
        results["classes"] = sorted([d.name for d in class_dirs])

        # Count images per class
        class_counts = {}
        for class_dir in class_dirs:
            image_files = [
                f for f in class_dir.iterdir()
                if f.is_file() and f.suffix.lower() in self.SUPPORTED_EXTENSIONS
            ]
            class_counts[class_dir.name] = len(image_files)
            results["total_images"] += len(image_files)

        results["has_images"] = results["total_images"] > 0
        results["class_counts"] = class_counts

        # Check for empty classes
        empty_classes = [cls for cls, count in class_counts.items() if count == 0]
        if empty_classes:
            results["issues"].append(f"Empty classes: {empty_classes}")

        # Check for severe imbalance
        if class_counts:
            counts = list(class_counts.values())
            max_count = max(counts)
            min_count = min(counts)
            if min_count > 0 and max_count / min_count > 10:
                results["issues"].append(
                    f"Severe class imbalance: max={max_count}, min={min_count}, "
                    f"ratio={max_count/min_count:.1f}"
                )

        return results

    def check_split_integrity(
        self,
        train_files: list[str],
        val_files: list[str],
        test_files: list[str],
    ) -> dict[str, Any]:
        """Check for overlap between splits."""
        return split_overlap_counts(train_files, val_files, test_files)

    def generate_report(self, data_dir: Path, output_path: Path | None = None) -> str:
        """Generate a dataset validation report."""
        results = self.validate_dataset_structure(data_dir)

        lines = [
            "# Dataset Validation Report",
            "",
            f"**Data Directory:** `{data_dir}`",
            f"**Exists:** {results['exists']}",
            f"**Total Classes:** {results['num_classes']}",
            f"**Total Images:** {results['total_images']}",
            "",
        ]

        if results["issues"]:
            lines.append("## Issues Found")
            for issue in results["issues"]:
                lines.append(f"- {issue}")
            lines.append("")

        if results.get("class_counts"):
            lines.append("## Class Distribution")
            lines.append("| Class | Count |")
            lines.append("|-------|-------|")
            for cls, count in sorted(results["class_counts"].items()):
                lines.append(f"| {cls} | {count} |")
            lines.append("")

        report = "\n".join(lines)

        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(report)
            logger.info(f"Report saved to: {output_path}")

        return report
