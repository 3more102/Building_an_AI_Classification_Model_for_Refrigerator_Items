"""Seed handling for reproducibility."""

import os
import random

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Set all random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
        # For older TF versions
        try:
            tf.compat.v1.set_random_seed(seed)
        except AttributeError:
            pass
    except ImportError:
        pass

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
