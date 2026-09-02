"""Hardware detection and configuration."""

import os
import subprocess
from dataclasses import dataclass


@dataclass
class HardwareInfo:
    """Hardware information."""
    has_gpu: bool
    gpu_name: str | None
    gpu_memory: str | None
    cuda_available: bool
    device: str
    cpu_count: int


def detect_hardware() -> HardwareInfo:
    """Detect available hardware."""
    import tensorflow as tf

    has_gpu = False
    gpu_name = None
    gpu_memory = None
    cuda_available = False

    # Check TensorFlow GPU
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        has_gpu = True
        gpu_name = gpus[0].name if gpus else "Unknown GPU"
        cuda_available = True

    # Try nvidia-smi
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            parts = result.stdout.strip().split(", ")
            if len(parts) >= 2:
                gpu_name = parts[0]
                gpu_memory = parts[1]
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    device = "GPU" if has_gpu else "CPU"
    cpu_count = os.cpu_count() or 1

    return HardwareInfo(
        has_gpu=has_gpu,
        gpu_name=gpu_name,
        gpu_memory=gpu_memory,
        cuda_available=cuda_available,
        device=device,
        cpu_count=cpu_count
    )


def get_device() -> str:
    """Get the appropriate device string."""
    info = detect_hardware()
    return info.device


def configure_memory_growth() -> None:
    """Configure GPU memory growth if available."""
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except Exception:
        pass
