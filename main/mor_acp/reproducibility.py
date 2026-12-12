"""Shared deterministic seeding and audit metadata for ablation runs."""

from __future__ import annotations

import os
import platform
import random
from typing import Any

import numpy as np


def seed_everything(seed: int, deterministic_torch: bool = True) -> dict[str, Any]:
    """Seed Python, NumPy and PyTorch before model or calibration code runs."""

    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic_torch:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    audit: dict[str, Any] = {
        "seed": seed,
        "pythonhashseed": os.environ["PYTHONHASHSEED"],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "deterministic_torch_requested": bool(deterministic_torch),
    }
    try:
        import torch
    except ImportError:
        audit["torch_available"] = False
        return audit

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        if hasattr(torch, "use_deterministic_algorithms"):
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except TypeError:
                torch.use_deterministic_algorithms(True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    audit.update(
        {
            "torch_available": True,
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device_count": int(torch.cuda.device_count()),
        }
    )
    return audit
