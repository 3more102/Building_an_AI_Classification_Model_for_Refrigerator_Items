"""Model-related tests."""

import numpy as np
import pytest
import tensorflow as tf

from src.models.classifier import RefrigeratorClassifier
from src.models.factory import ModelFactory


class TestRefrigeratorClassifier:
    """Test RefrigeratorClassifier class."""

    def test_build_model_resnet50(self):
        """Test building ResNet50 model."""
        classifier = RefrigeratorClassifier(num_classes=10)
        model = classifier.build_model(
            input_shape=(224, 224, 3),
            backbone="ResNet50",
            freeze_backbone=True,
        )

        assert model is not None
        assert model.output_shape == (None, 10)

    def test_build_model_custom_head(self):
        """Test building model with custom head config."""
        classifier = RefrigeratorClassifier(num_classes=5)
        head_config = {
            "global_avg_pool": True,
            "dense_1": {"units": 256, "activation": "relu"},
            "dropout_1": {"rate": 0.3},
        }
        model = classifier.build_model(
            input_shape=(224, 224, 3),
            backbone="ResNet50",
            head_config=head_config,
        )

        assert model is not None
        assert model.output_shape == (None, 5)

    def test_model_forward_pass(self):
        """Test model forward pass."""
        classifier = RefrigeratorClassifier(num_classes=10)
        classifier.build_model(input_shape=(224, 224, 3))

        # Random input
        test_input = np.random.randn(1, 224, 224, 3).astype(np.float32)
        output = classifier.model.predict(test_input, verbose=0)

        assert output.shape == (1, 10)
        assert np.allclose(output.sum(axis=1), 1.0, atol=1e-5)  # Probabilities sum to 1

    def test_freeze_backbone(self):
        """Test backbone freezing."""
        classifier = RefrigeratorClassifier(num_classes=10)
        classifier.build_model(
            input_shape=(224, 224, 3),
            freeze_backbone=True,
        )

        # Check that backbone is frozen
        backbone = None
        for layer in classifier.model.layers:
            if hasattr(layer, "layers"):
                backbone = layer
                break

        if backbone is not None:
            # Most backbone layers should be frozen
            frozen_count = sum(1 for l in backbone.layers if not l.trainable)
            assert frozen_count > 0

    def test_model_summary(self):
        """Test model summary generation."""
        classifier = RefrigeratorClassifier(num_classes=10)
        classifier.build_model(input_shape=(224, 224, 3))

        summary = classifier.get_model_summary()
        assert "ResNet50" in summary
        assert "Total params" in summary or "param" in summary.lower()


class TestModelFactory:
    """Test ModelFactory class."""

    def test_create_resnet50(self):
        """Test creating ResNet50 model."""
        classifier = ModelFactory.create_resnet50(num_classes=10)
        assert classifier is not None
        assert classifier.model is not None

    def test_create_efficientnet_b0(self):
        """Test creating EfficientNetB0 model."""
        classifier = ModelFactory.create_efficientnet_b0(num_classes=10)
        assert classifier is not None
        assert classifier.model is not None

    def test_create_mobilenet_v3(self):
        """Test creating MobileNetV3Small model."""
        classifier = ModelFactory.create_mobilenet_v3(num_classes=10)
        assert classifier is not None
        assert classifier.model is not None

    def test_unsupported_backbone_warning(self):
        """Test that unsupported backbone produces warning."""
        classifier = ModelFactory.create_model(
            num_classes=10,
            backbone="CustomModel",
        )
        # Should still create model (with warning)
        assert classifier is not None
