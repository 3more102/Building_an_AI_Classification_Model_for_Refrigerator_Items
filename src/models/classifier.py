"""Model classifier module."""

from typing import Any

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.utils.logging import logger


class RefrigeratorClassifier:
    """Image classification model for refrigerator items."""

    def __init__(self, num_classes: int, config: dict[str, Any] | None = None):
        self.num_classes = num_classes
        self.config = config or {}
        self.model = None
        self.backbone = None

    def build_resnet50_backbone(
        self,
        input_shape: tuple[int, int, int] = (224, 224, 3),
        weights: str = "imagenet",
    ) -> keras.Model:
        """Build ResNet50 backbone."""
        base_model = keras.applications.ResNet50(
            weights=weights,
            include_top=False,
            input_shape=input_shape,
        )
        self.backbone = base_model
        return base_model

    def build_model(
        self,
        input_shape: tuple[int, int, int] = (224, 224, 3),
        backbone: str = "ResNet50",
        weights: str = "imagenet",
        freeze_backbone: bool = True,
        head_config: dict[str, Any] | None = None,
    ) -> keras.Model:
        """Build complete classification model."""
        # Build backbone
        if backbone == "ResNet50":
            base_model = self.build_resnet50_backbone(input_shape, weights)
        else:
            # For other architectures
            model_class = getattr(keras.applications, backbone, None)
            if model_class is None:
                raise ValueError(f"Unknown backbone: {backbone}")
            base_model = model_class(
                weights=weights,
                include_top=False,
                input_shape=input_shape,
            )

        # Freeze backbone if requested
        if freeze_backbone:
            base_model.trainable = False
            logger.info(f"Frozen {backbone} backbone: {base_model.count_params()} parameters")

        # Build classification head
        head_config = head_config or self.config.get("classification_head", {})
        inputs = keras.Input(shape=input_shape, name="input_image")

        # Backbone
        x = base_model(inputs, training=False)

        # Global Average Pooling
        if head_config.get("global_avg_pool", True):
            x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
        else:
            x = layers.Flatten(name="flatten")(x)

        # Dense layers
        if "dense_1" in head_config:
            dense_1_config = head_config["dense_1"]
            x = layers.Dense(
                dense_1_config.get("units", 512),
                activation=dense_1_config.get("activation", "relu"),
                name="dense_1"
            )(x)

            if "dropout_1" in head_config:
                x = layers.Dropout(
                    head_config["dropout_1"].get("rate", 0.3),
                    name="dropout_1"
                )(x)

        if "dense_2" in head_config:
            dense_2_config = head_config["dense_2"]
            x = layers.Dense(
                dense_2_config.get("units", 256),
                activation=dense_2_config.get("activation", "relu"),
                name="dense_2"
            )(x)

            if "dropout_2" in head_config:
                x = layers.Dropout(
                    head_config["dropout_2"].get("rate", 0.2),
                    name="dropout_2"
                )(x)

        # Output layer
        outputs = layers.Dense(
            self.num_classes,
            activation="softmax",
            name="predictions"
        )(x)

        # Create model
        self.model = keras.Model(inputs=inputs, outputs=outputs, name=f"{backbone}_classifier")

        # Log model info
        total_params = self.model.count_params()
        trainable_params = sum(
            tf.size(v).numpy() for v in self.model.trainable_variables
        )
        logger.info(f"Model: {backbone}_classifier")
        logger.info(f"Total parameters: {total_params:,}")
        logger.info(f"Trainable parameters: {trainable_params:,}")
        logger.info(f"Frozen parameters: {total_params - trainable_params:,}")

        return self.model

    def compile(
        self,
        optimizer: str = "adam",
        learning_rate: float = 0.001,
        loss: str = "sparse_categorical_crossentropy",
        metrics: list[str] | None = None,
    ) -> None:
        """Compile the model."""
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")

        if isinstance(optimizer, str):
            if optimizer == "adam":
                opt = keras.optimizers.Adam(learning_rate=learning_rate)
            else:
                opt = optimizer
        else:
            opt = optimizer

        metrics = metrics or ["accuracy"]

        self.model.compile(
            optimizer=opt,
            loss=loss,
            metrics=metrics,
        )

        logger.info(f"Model compiled with {optimizer} (lr={learning_rate})")

    def unfreeze_backbone(self, from_layer: int = 143) -> None:
        """Unfreeze backbone layers for fine-tuning."""
        if self.model is None:
            raise ValueError("Model not built.")

        # Find the backbone layers
        backbone_found = False
        for layer in self.model.layers:
            if hasattr(layer, "layers"):  # This is the base model
                backbone_found = True
                layer.trainable = True

                # Freeze layers before from_layer
                for i, sublayer in enumerate(layer.layers):
                    if i < from_layer:
                        sublayer.trainable = False
                    else:
                        sublayer.trainable = True

                trainable_count = sum(
                    1 for l in layer.layers if l.trainable
                )
                frozen_count = sum(
                    1 for l in layer.layers if not l.trainable
                )
                logger.info(
                    f"Unfroze from layer {from_layer}: "
                    f"{trainable_count} trainable, {frozen_count} frozen"
                )
                break

        if not backbone_found:
            logger.warning("Could not find backbone to unfreeze")

    def get_model_summary(self) -> str:
        """Get model summary as string."""
        if self.model is None:
            return "Model not built."
        import io
        buffer = io.StringIO()
        self.model.summary(print_fn=lambda x: buffer.write(x + "\n"))
        return buffer.getvalue()
