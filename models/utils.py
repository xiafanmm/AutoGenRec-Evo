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


def get_cuda_amp_dtype() -> torch.dtype | None:
    """Return torch.bfloat16 on bf16-capable CUDA GPUs; otherwise None (FP32 fallback).

    Older GPUs such as Colab T4 (sm_75) do not support native bfloat16; returning None
    disables AMP autocast so training safely runs in FP32 with zero NaN risk.
    """
    if torch.cuda.is_available():
        is_bf16_ok = getattr(torch.cuda, "is_bf16_supported", None)
        if callable(is_bf16_ok) and is_bf16_ok():
            return torch.bfloat16
    return None


def amp_autocast_context(device: torch.device) -> ContextManager[Any]:
    """Enable bfloat16 autocast on bf16-capable CUDA GPUs; safely fall back to FP32 on T4/CPU/MPS."""
    if device.type == "cuda":
        amp_dtype = get_cuda_amp_dtype()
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
