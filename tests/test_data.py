"""Data-related tests."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.data.validate import DataValidator


class TestDataValidator:
    """Test DataValidator class."""

    def test_init(self):
        """Test initialization."""
        validator = DataValidator()
        assert validator is not None

    def test_supported_extensions(self):
        """Test supported extensions."""
        validator = DataValidator()
        assert ".jpg" in validator.SUPPORTED_EXTENSIONS
        assert ".png" in validator.SUPPORTED_EXTENSIONS
        assert ".jpeg" in validator.SUPPORTED_EXTENSIONS

    def test_validate_image_nonexistent(self, tmp_path):
        """Test validation of nonexistent image."""
        validator = DataValidator()
        is_valid, msg = validator.validate_image(tmp_path / "nonexistent.jpg")
        assert not is_valid
        assert "does not exist" in msg

    def test_validate_image_unsupported_extension(self, tmp_path):
        """Test validation of unsupported file type."""
        validator = DataValidator()
        unsupported_file = tmp_path / "test.xyz"
        unsupported_file.write_text("test")
        is_valid, msg = validator.validate_image(unsupported_file)
        assert not is_valid
        assert "Unsupported" in msg

    def test_validate_image_valid(self, tmp_path):
        """Test validation of valid image."""
        from PIL import Image

        validator = DataValidator()
        img_path = tmp_path / "test.jpg"
        img = Image.new("RGB", (100, 100), color="red")
        img.save(img_path)

        is_valid, msg = validator.validate_image(img_path)
        assert is_valid
        assert msg == "Valid"

    def test_validate_directory_nonexistent(self, tmp_path):
        """Test validation of nonexistent directory."""
        validator = DataValidator()
        results = validator.validate_directory(tmp_path / "nonexistent")
        assert results["total_files"] == 0

    def test_validate_dataset_structure_nonexistent(self, tmp_path):
        """Test validation of nonexistent dataset."""
        validator = DataValidator()
        results = validator.validate_dataset_structure(tmp_path / "nonexistent")
        assert not results["exists"]


class TestDatasetSplit:
    """Test dataset splitting."""

    def test_split_integrity(self):
        """Test split integrity checking."""
        from src.data.validate import DataValidator

        validator = DataValidator()

        train = ["a/1.jpg", "a/2.jpg", "b/1.jpg"]
        val = ["a/3.jpg", "c/1.jpg"]
        test = ["b/2.jpg", "c/2.jpg"]

        result = validator.check_split_integrity(train, val, test)

        # No overlap expected
        assert result["total_overlap"] == 0

    def test_split_with_overlap(self):
        """Test split with overlap detection."""
        from src.data.validate import DataValidator

        validator = DataValidator()

        train = ["a/1.jpg", "a/2.jpg"]
        val = ["a/2.jpg", "c/1.jpg"]  # a/2.jpg overlaps with train
        test = ["a/1.jpg", "c/2.jpg"]  # a/1.jpg overlaps with train

        result = validator.check_split_integrity(train, val, test)

        assert result["train_val_overlap"] == 1
        assert result["train_test_overlap"] == 1
        assert result["total_overlap"] == 2


class TestClassMapping:
    """Test class mapping functionality."""

    def test_load_class_mapping(self, tmp_path):
        """Test loading class mapping from JSON."""
        mapping = {
            "num_classes": 104,
            "classes": ["apple_pie", "baby_back_ribs", "bottles"],
            "class_to_idx": {"apple_pie": 0, "baby_back_ribs": 1, "bottles": 2},
        }

        mapping_path = tmp_path / "class_mapping.json"
        with open(mapping_path, "w") as f:
            json.dump(mapping, f)

        with open(mapping_path, "r") as f:
            loaded = json.load(f)

        assert loaded["num_classes"] == 104
        assert len(loaded["classes"]) == 3
        assert loaded["class_to_idx"]["bottles"] == 2
