"""Learning rate scheduler."""

import math

import tensorflow as tf
from tensorflow import keras

from src.utils.logging import logger


class WarmupCosineDecay(keras.callbacks.Callback):
    """Warmup cosine decay learning rate scheduler."""

    def __init__(
        self,
        initial_lr: float,
        warmup_steps: int,
        total_steps: int,
        min_lr: float = 0.0,
    ):
        super().__init__()
        self.initial_lr = initial_lr
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        self.current_step = 0

    def on_train_batch_begin(self, batch, logs=None):
        self.current_step += 1
        lr = self._compute_lr()
        self.model.optimizer.learning_rate.assign(lr)

    def _compute_lr(self):
        if self.current_step < self.warmup_steps:
            return self.initial_lr * (self.current_step / self.warmup_steps)
        else:
            progress = (self.current_step - self.warmup_steps) / (
                self.total_steps - self.warmup_steps
            )
            return self.min_lr + (self.initial_lr - self.min_lr) * 0.5 * (
                1 + math.cos(math.pi * progress)
            )


class ConstantScheduler(keras.callbacks.Callback):
    """Constant learning rate scheduler."""

    def __init__(self, lr: float):
        super().__init__()
        self.lr = lr

    def on_train_begin(self, logs=None):
        self.model.optimizer.learning_rate.assign(self.lr)
