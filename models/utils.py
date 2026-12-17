"""Shared utilities for AutoGenRec-Evo: device detection, seeding, config I/O."""

from __future__ import annotations

import contextlib
import json
import os
import random
from pathlib import Path
from typing import Any, ContextManager, Dict

import numpy as np
import torch
import yaml


def get_cuda_amp_dtype(device: torch.device | int | None = None) -> torch.dtype | None:
    """Return torch.bfloat16 on native bf16-capable CUDA GPUs (sm_80+); otherwise None (FP32 fallback).

    Older GPUs such as Colab Tesla T4 (sm_75) lack native hardware bfloat16 tensor cores,
    yet PyTorch 2.x may report ``torch.cuda.is_bf16_supported() == True`` via slow software
    emulation. Requiring compute capability major >= 8 and ``including_emulation=False``
    explicitly excludes T4/Turing so training safely falls back to FP32 with zero NaN risk.
    """
    if not torch.cuda.is_available():
        return None

    get_cap = getattr(torch.cuda, "get_device_capability", None)
    if not callable(get_cap):
        return None
    major, _ = get_cap(device)
    if major < 8:
        return None

    is_bf16_ok = getattr(torch.cuda, "is_bf16_supported", None)
    if not callable(is_bf16_ok):
        return None
    try:
        supported = bool(is_bf16_ok(including_emulation=False))
    except TypeError:
        supported = bool(is_bf16_ok())
    if supported:
        return torch.bfloat16
    return None


def amp_autocast_context(device: torch.device) -> ContextManager[Any]:
    """Enable bfloat16 autocast on native bf16-capable CUDA GPUs (sm_80+); safely fall back to FP32 on T4/CPU/MPS."""
    if device.type == "cuda":
        amp_dtype = get_cuda_amp_dtype(device)
        if amp_dtype is not None:
            return torch.amp.autocast("cuda", dtype=amp_dtype)
    return contextlib.nullcontext()


def resolve_device(device_pref: str = "auto") -> torch.device:
    """Resolve compute device: auto prefers cuda -> mps -> cpu."""
    pref = (device_pref or "auto").lower()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(pref)


def set_seed(seed: int) -> None:
    """Set random seeds across python, numpy, and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected dict config in {path}, got {type(cfg)}")
    return cfg


def save_json(data: Any, path: str | Path) -> None:
    """Atomically write JSON with UTF-8 encoding."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, p)


def load_json(path: str | Path) -> Any:
    """Load JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
