"""Model factory for creating different model architectures."""

from typing import Any

import tensorflow as tf
from tensorflow import keras

from src.models.classifier import RefrigeratorClassifier
from src.utils.logging import logger


class ModelFactory:
    """Factory for creating classification models."""

    SUPPORTED_BACKBONES = [
        "ResNet50",
        "EfficientNetB0",
        "MobileNetV3Small",
        "MobileNetV3Large",
    ]

    @staticmethod
    def create_model(
        num_classes: int,
        backbone: str = "ResNet50",
        input_shape: tuple[int, int, int] = (224, 224, 3),
        weights: str = "imagenet",
        freeze_backbone: bool = True,
        config: dict[str, Any] | None = None,
    ) -> RefrigeratorClassifier:
        """Create a classification model."""
        if backbone not in ModelFactory.SUPPORTED_BACKBONES:
            logger.warning(
                f"Backbone '{backbone}' not in supported list: {ModelFactory.SUPPORTED_BACKBONES}. "
                "Attempting anyway."
            )

        classifier = RefrigeratorClassifier(num_classes=num_classes, config=config)
        classifier.build_model(
            input_shape=input_shape,
            backbone=backbone,
            weights=weights,
            freeze_backbone=freeze_backbone,
        )

        return classifier

    @staticmethod
    def create_resnet50(
        num_classes: int,
        input_shape: tuple[int, int, int] = (224, 224, 3),
        config: dict[str, Any] | None = None,
    ) -> RefrigeratorClassifier:
        """Create ResNet50 model (primary model)."""
        return ModelFactory.create_model(
            num_classes=num_classes,
            backbone="ResNet50",
            input_shape=input_shape,
            config=config,
        )

    @staticmethod
    def create_efficientnet_b0(
        num_classes: int,
        input_shape: tuple[int, int, int] = (224, 224, 3),
        config: dict[str, Any] | None = None,
    ) -> RefrigeratorClassifier:
        """Create EfficientNetB0 model."""
        return ModelFactory.create_model(
            num_classes=num_classes,
            backbone="EfficientNetB0",
            input_shape=input_shape,
            config=config,
        )

    @staticmethod
    def create_mobilenet_v3(
        num_classes: int,
        input_shape: tuple[int, int, int] = (224, 224, 3),
        config: dict[str, Any] | None = None,
    ) -> RefrigeratorClassifier:
        """Create MobileNetV3Small model."""
        return ModelFactory.create_model(
            num_classes=num_classes,
            backbone="MobileNetV3Small",
            input_shape=input_shape,
            config=config,
        )
