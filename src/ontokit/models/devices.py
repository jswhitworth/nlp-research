"""Device and dtype selection for cpu, mps and cuda, plus seeding."""

from __future__ import annotations

import random

DEVICES = ("cpu", "mps", "cuda")
DTYPES = ("float32", "float16", "bfloat16", "float64")


def available_devices() -> dict[str, bool]:
    import torch

    return {"cpu": True, "mps": bool(torch.backends.mps.is_available()),
            "cuda": bool(torch.cuda.is_available())}


def resolve_device(device: str = "auto") -> str:
    """`auto` picks cuda, then mps, then cpu. An explicit device (`cpu`, `mps`, `cuda`,
    `cuda:1`) is checked for availability and returned unchanged."""
    available = available_devices()
    if device == "auto":
        return next(d for d in ("cuda", "mps", "cpu") if available[d])
    kind = device.split(":", 1)[0]
    if kind not in DEVICES:
        raise ValueError(f"unknown device {device!r}; expected auto, cpu, mps, cuda or cuda:<n>")
    if not available[kind]:
        raise RuntimeError(f"device {device!r} is not available on this machine "
                           f"(available: {[d for d, ok in available.items() if ok]})")
    return device


def device_kind(device: str) -> str:
    """`cuda:1` -> `cuda`. Cache keys use the kind: results can differ between backends
    but not between two GPUs of one backend's kind in a way we can name."""
    return device.split(":", 1)[0]


def resolve_dtype(dtype: str = "auto", device: str = "cpu") -> str:
    """`auto` is float32 on cpu and mps and bfloat16 on cuda (the dtype the default
    models are usually run in on GPU). Explicit names are validated."""
    if dtype == "auto":
        return "bfloat16" if device_kind(device) == "cuda" else "float32"
    if dtype not in DTYPES:
        raise ValueError(f"unknown dtype {dtype!r}; expected auto or one of {DTYPES}")
    if dtype == "float64" and device_kind(device) == "mps":
        raise ValueError("mps does not support float64")
    return dtype


def torch_dtype(dtype: str):
    import torch

    return getattr(torch, dtype)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch, and ask torch for deterministic algorithms (warning,
    not failing, where a backend has none)."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
