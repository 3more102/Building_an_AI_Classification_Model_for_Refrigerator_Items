"""Smoke tests for end-to-end pipeline."""

import json
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from src.models.classifier import RefrigeratorClassifier
from src.utils.config import load_config


class TestSmoke:
    """Smoke tests to verify basic functionality."""

    def test_config_loading(self):
        """Test that configs can be loaded."""
        paths_config = load_config("paths")
        assert "project_root" in paths_config

        data_config = load_config("data")
        assert "dataset" in data_config

        model_config = load_config("model")
        assert "model" in model_config

    def test_model_creation_smoke(self):
        """Test model creation smoke test."""
        classifier = RefrigeratorClassifier(num_classes=10)
        model = classifier.build_model(input_shape=(224, 224, 3))

        assert model is not None
        assert model.output_shape == (None, 10)

    def test_model_compile_smoke(self):
        """Test model compilation smoke test."""
        classifier = RefrigeratorClassifier(num_classes=10)
        classifier.build_model(input_shape=(224, 224, 3))
        classifier.compile(optimizer="adam", learning_rate=0.001)

        assert classifier.model.optimizer is not None

    def test_model_predict_smoke(self):
        """Test model prediction smoke test."""
        classifier = RefrigeratorClassifier(num_classes=10)
        classifier.build_model(input_shape=(224, 224, 3))

        test_input = np.random.randn(1, 224, 224, 3).astype(np.float32)
        output = classifier.model.predict(test_input, verbose=0)

        assert output.shape == (1, 10)
        assert np.all(output >= 0)
        assert np.all(output <= 1)

    def test_seed_reproducibility(self):
        """Test that seeds produce reproducible results."""
        from src.utils.seed import set_seed

        set_seed(42)
        a = np.random.randn(5)

        set_seed(42)
        b = np.random.randn(5)

        np.testing.assert_array_equal(a, b)

    def test_project_structure(self):
        """Test project directory structure."""
        project_root = Path("E:\\Building_an_AI_Classification_Model_for_Refrigerator_Items")

        required_dirs = [
            "configs",
            "data",
            "src",
            "tests",
            "scripts",
            "models",
            "checkpoints",
            "logs",
            "outputs",
            "reports",
        ]

        for dir_name in required_dirs:
            dir_path = project_root / dir_name
            assert dir_path.exists(), f"Missing directory: {dir_name}"

    def test_config_files_exist(self):
        """Test that all config files exist."""
        configs_dir = Path("E:\\Building_an_AI_Classification_Model_for_Refrigerator_Items\\configs")

        required_configs = [
            "paths.yaml",
            "data.yaml",
            "model.yaml",
            "inference.yaml",
        ]

        for config_name in required_configs:
            config_path = configs_dir / config_name
            assert config_path.exists(), f"Missing config: {config_name}"
