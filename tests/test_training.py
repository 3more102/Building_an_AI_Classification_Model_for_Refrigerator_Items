"""Training-related tests."""

import numpy as np
import pytest
import tensorflow as tf

from src.models.classifier import RefrigeratorClassifier
from src.training.callbacks import TrainingCallbacks


class TestTrainingCallbacks:
    """Test training callbacks."""

    def test_get_callbacks(self):
        """Test callback creation."""
        callbacks_manager = TrainingCallbacks()
        callbacks = callbacks_manager.get_callbacks(stage="stage1", model_name="test")

        assert len(callbacks) > 0
        # Should have: EarlyStopping, ModelCheckpoint x2, ReduceLROnPlateau, CSVLogger, TensorBoard
        assert len(callbacks) >= 5

    def test_callback_types(self):
        """Test callback types are correct."""
        callbacks_manager = TrainingCallbacks()
        callbacks = callbacks_manager.get_callbacks(stage="stage1", model_name="test")

        callback_types = [type(c).__name__ for c in callbacks]
        assert "EarlyStopping" in callback_types
        assert "ModelCheckpoint" in callback_types
        assert "ReduceLROnPlateau" in callback_types
        assert "CSVLogger" in callback_types


class TestOneStepTraining:
    """Test one-step training to verify pipeline works."""

    def test_one_step_training(self):
        """Test model can complete one training step."""
        # Create small synthetic dataset
        num_samples = 16
        num_classes = 5
        images = np.random.randn(num_samples, 224, 224, 3).astype(np.float32)
        labels = np.random.randint(0, num_classes, size=(num_samples,))

        dataset = tf.data.Dataset.from_tensor_slices((images, labels))
        dataset = dataset.batch(4)

        # Build model
        classifier = RefrigeratorClassifier(num_classes=num_classes)
        classifier.build_model(input_shape=(224, 224, 3))
        classifier.compile(optimizer="adam", learning_rate=0.001)

        # Train one step
        history = classifier.model.fit(
            dataset,
            epochs=1,
            verbose=0,
        )

        assert history is not None
        assert "loss" in history.history
        assert "accuracy" in history.history

    def test_tiny_overfit(self):
        """Test model can overfit on tiny dataset."""
        # Create very small dataset (should be memorizable)
        num_samples = 8
        num_classes = 2
        images = np.random.randn(num_samples, 224, 224, 3).astype(np.float32)
        labels = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)

        dataset = tf.data.Dataset.from_tensor_slices((images, labels))
        dataset = dataset.batch(4)

        # Build model
        classifier = RefrigeratorClassifier(num_classes=num_classes)
        classifier.build_model(input_shape=(224, 224, 3), freeze_backbone=False)
        classifier.compile(optimizer="adam", learning_rate=0.001)

        # Train for several steps
        history = classifier.model.fit(
            dataset,
            epochs=5,
            verbose=0,
        )

        # Should achieve reasonable accuracy on this tiny set
        final_acc = history.history["accuracy"][-1]
        assert final_acc >= 0.5, f"Tiny overfit test failed: accuracy={final_acc}"
