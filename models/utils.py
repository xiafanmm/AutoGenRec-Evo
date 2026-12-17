"""Shared utilities for AutoGenRec-Evo: device detection, seeding, config I/O."""

from __future__ import annotations

import contextlib
import inspect
import json
import os
import random
from pathlib import Path
from typing import Any, ContextManager, Dict, Iterable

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


def supports_fused_adamw(device: torch.device | str | None = None) -> bool:
    """Return True when CUDA fused AdamW is safely supported on the target device."""
    dev = torch.device(device) if isinstance(device, str) else device
    if dev is None or dev.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        sig = inspect.signature(torch.optim.AdamW.__init__)
    except (TypeError, ValueError):
        return False
    return "fused" in sig.parameters


def configure_cuda_perf(
    device: torch.device | str | None = None,
    enable_tf32: bool = True,
    enable_cudnn_benchmark: bool = True,
) -> Dict[str, Any]:
    """Configure safe high-throughput CUDA flags (TF32, cuDNN benchmark) with CPU/MPS/T4/L4/A100 compatibility."""
    if device is None:
        dev = resolve_device("auto")
    elif isinstance(device, str):
        dev = resolve_device(device)
    else:
        dev = device

    tf32_active = False
    cudnn_bench_active = False
    amp_dtype = None

    if dev.type == "cuda" and torch.cuda.is_available():
        amp_dtype = get_cuda_amp_dtype(dev)
        if enable_tf32:
            if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
                torch.backends.cuda.matmul.allow_tf32 = True
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.allow_tf32 = True
            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("high")
            tf32_active = True
        if enable_cudnn_benchmark and hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = True
            cudnn_bench_active = True

    return {
        "device": str(dev),
        "tf32_enabled": tf32_active,
        "cudnn_benchmark": cudnn_bench_active,
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else None,
        "fused_adamw_supported": supports_fused_adamw(dev),
    }


def _all_params_cuda_floating(params: list[Any]) -> bool:
    found = False
    for item in params:
        if isinstance(item, dict) and "params" in item:
            for p in item["params"]:
                found = True
                if not isinstance(p, torch.Tensor) or p.device.type != "cuda" or not p.is_floating_point():
                    return False
        elif isinstance(item, torch.Tensor):
            found = True
            if item.device.type != "cuda" or not item.is_floating_point():
                return False
    return found


def build_adamw(
    params: Iterable[Any],
    lr: float,
    weight_decay: float = 0.01,
    device: torch.device | str | None = None,
    **kwargs: Any,
) -> torch.optim.AdamW:
    """Construct AdamW with CUDA fused=True when safely supported, falling back transparently otherwise."""
    param_list = list(params)
    dev = torch.device(device) if isinstance(device, str) else device
    if dev is None:
        for item in param_list:
            if isinstance(item, torch.Tensor):
                dev = item.device
                break
            if isinstance(item, dict) and item.get("params"):
                first_p = next(iter(item["params"]), None)
                if isinstance(first_p, torch.Tensor):
                    dev = first_p.device
                    break

    if "fused" not in kwargs and dev is not None and supports_fused_adamw(dev) and _all_params_cuda_floating(param_list):
        try:
            return torch.optim.AdamW(param_list, lr=lr, weight_decay=weight_decay, fused=True, **kwargs)
        except (RuntimeError, TypeError):
            pass
    return torch.optim.AdamW(param_list, lr=lr, weight_decay=weight_decay, **kwargs)


def build_dataloader_kwargs(
    device: torch.device | str,
    num_workers: int | None = None,
    prefetch_factor: int = 2,
    persistent_workers: bool = True,
    pin_memory: bool | None = None,
) -> Dict[str, Any]:
    """Build safe high-throughput DataLoader keyword arguments across CPU/MPS/CUDA."""
    dev = torch.device(device) if isinstance(device, str) else device
    use_cuda = dev.type == "cuda"
    if num_workers is None:
        nw = min(4, max(2, os.cpu_count() or 2)) if use_cuda else 0
    else:
        nw = max(0, int(num_workers))

    dl_kwargs: Dict[str, Any] = {
        "num_workers": nw,
        "pin_memory": bool(use_cuda if pin_memory is None else pin_memory),
    }
    if nw > 0:
        dl_kwargs["persistent_workers"] = bool(persistent_workers)
        dl_kwargs["prefetch_factor"] = max(1, int(prefetch_factor))
    return dl_kwargs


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
