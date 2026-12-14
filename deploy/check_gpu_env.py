#!/usr/bin/env python3
"""Pre-flight environment, GPU VRAM (>=22GB), dataset, and eval_locked integrity check."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _check_uv_env() -> Tuple[str, str]:
    uv_bin = shutil.which("uv")
    if not uv_bin:
        return "FAIL", "未找到 `uv` 命令，请先安装 uv 并执行 `uv sync`。"
    try:
        ver = subprocess.check_output([uv_bin, "--version"], text=True, timeout=10).strip()
    except Exception as exc:
        return "FAIL", f"无法执行 `uv --version`: {exc}"

    venv_active = os.environ.get("VIRTUAL_ENV") or (
        str(REPO_ROOT / ".venv") if (REPO_ROOT / ".venv").exists() else ""
    )
    missing_pkgs: List[str] = []
    for mod in ("torch", "numpy", "pandas", "sklearn", "yaml"):
        try:
            __import__(mod)
        except ImportError:
            missing_pkgs.append(mod)
    if missing_pkgs:
        return "FAIL", f"{ver} 已安装，但缺少依赖 {missing_pkgs}，请运行 `uv sync`。"
    return "PASS", f"{ver} | Python {sys.version.split()[0]} | venv={venv_active or 'system'}"


def _check_gpu(min_vram_gb: float, allow_cpu: bool) -> Tuple[str, str]:
    import torch

    if not torch.cuda.is_available():
        status = "WARN" if allow_cpu else "FAIL"
        return status, f"CUDA 不可用（torch={torch.__version__}, cuda={torch.version.cuda}）。"

    dev_count = torch.cuda.device_count()
    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / (1024**3)
    major, minor = torch.cuda.get_device_capability(0)
    cc_str = f"sm_{major}{minor}"
    bf16_ok = torch.cuda.is_bf16_supported()
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
    arch_list = torch.cuda.get_arch_list() if hasattr(torch.cuda, "get_arch_list") else []

    detail = (
        f"GPU[0]={props.name} ({cc_str}) | VRAM={total_gb:.2f} GB (要求 >= {min_vram_gb:.1f} GB) | "
        f"visible_gpus={dev_count} (CUDA_VISIBLE_DEVICES={cvd}) | "
        f"torch={torch.__version__} CUDA={torch.version.cuda} | bf16={bf16_ok}"
    )

    # Blackwell (RTX 50 系列, compute capability >= 12.0) 需 PyTorch cu128+ (sm_120)
    cu128_hint = (
        "请升级至支持 Blackwell sm_120 的 PyTorch cu128："
        "`uv pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128`"
    )
    if major >= 12 and not any(a in arch_list for a in ("sm_120", "compute_120", cc_str)):
        return "FAIL", f"检测到 Blackwell GPU ({cc_str})，当前 PyTorch arch_list={arch_list} 不含 sm_120；{cu128_hint} | {detail}"

    # 极小 CUDA tensor matmul 自检，拦截 kernel image 不兼容或驱动异常
    try:
        dtype = torch.bfloat16 if bf16_ok else torch.float32
        t = torch.randn((16, 16), device="cuda:0", dtype=dtype)
        _ = float((t @ t).sum().item())
        torch.cuda.synchronize()
    except Exception as exc:
        extra = f" {cu128_hint}" if major >= 12 else ""
        return "FAIL", f"CUDA matmul 自检失败（{exc}）。{extra} | {detail}"

    if total_gb < min_vram_gb:
        return "FAIL", f"显存不足：{detail}"
    if dev_count > 1:
        return "WARN", f"检测到多卡可见，请设置 CUDA_VISIBLE_DEVICES=0 以遵守单卡优先约束 | {detail}"
    return "PASS", detail


def _check_raw_data(raw_dir: Path) -> Tuple[str, str]:
    if not raw_dir.exists():
        return "FAIL", f"原始数据目录不存在：{raw_dir}（请放入 KuaiRand-Pure CSV 文件）。"

    from data.validate_kuairand import validate_kuairand_raw_dir

    ok, report = validate_kuairand_raw_dir(raw_dir)
    all_csvs = sorted(raw_dir.glob("*.csv"))
    total_mb = sum(f.stat().st_size for f in all_csvs if f.is_file()) / (1024**2)
    files = report.get("files", {})
    summary = (
        f"{raw_dir} | std={len(files.get('log_standard', []))}, "
        f"rand={len(files.get('log_random', []))}, "
        f"video_basic={len(files.get('video_features_basic', []))}, "
        f"user={len(files.get('user_features', []))} | total={total_mb:.1f} MB"
    )
    if not ok:
        err_msg = "; ".join(report.get("errors", []))
        return "FAIL", f"表头/防泄漏校验失败：{err_msg} | {summary}"
    warnings = report.get("warnings", [])
    if warnings:
        return "PASS", f"表头与防泄漏列校验通过 ({summary}) | 注意: {'; '.join(warnings)}"
    return "PASS", f"表头与防泄漏列校验通过 ({summary})"


def _check_eval_locked(anchor_ref: str) -> Tuple[str, str]:
    from agent_harness.roles import verify_external_git_anchor
    from eval_locked.verify_harness import verify_manifest

    ok_local, diffs_local = verify_manifest()
    ok_anchor, diffs_anchor = verify_external_git_anchor(anchor_ref=anchor_ref, cwd=REPO_ROOT)

    if not ok_local:
        return "FAIL", f"本地 eval_locked SHA256 校验失败：{diffs_local}"
    if not ok_anchor:
        return "FAIL", f"Git 锚点 ({anchor_ref}) 校验失败：{diffs_anchor}"
    return "PASS", f"本地 manifest.sha256.json 与 Git 锚点 `{anchor_ref}` 均校验通过。"


def _load_cfg(cfg_path: Path) -> Dict[str, Any]:
    if not cfg_path.exists():
        return {}
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    parser = argparse.ArgumentParser(description="AutoGenRec-Evo 单卡 24G 上卡前一键预检脚本")
    parser.add_argument("--config", type=str, default="configs/p1_kuairand_4090.yaml")
    parser.add_argument("--min-vram-gb", type=float, default=22.0)
    parser.add_argument("--allow-cpu", action="store_true", help="仅本地干跑调试时允许无 CUDA")
    args = parser.parse_args()

    cfg_path = REPO_ROOT / args.config
    cfg = _load_cfg(cfg_path)
    raw_dir = REPO_ROOT / cfg.get("paths", {}).get("raw_data_dir", "data/raw/KuaiRand-Pure")
    anchor_ref = str(cfg.get("harness", {}).get("git_anchor_ref", "v0.1-p0"))

    checks = [
        ("UV 环境与依赖", _check_uv_env()),
        ("GPU 与 24G 显存", _check_gpu(min_vram_gb=args.min_vram_gb, allow_cpu=args.allow_cpu)),
        ("KuaiRand-Pure 数据", _check_raw_data(raw_dir=raw_dir)),
        ("eval_locked 哈希", _check_eval_locked(anchor_ref=anchor_ref)),
    ]

    print("=" * 72)
    print(f"[check_gpu_env] AutoGenRec-Evo 单卡 24G 上线预检 (config={args.config})")
    print("=" * 72)
    failed = False
    for name, (status, detail) in checks:
        print(f"[{status:<4}] {name:<18} | {detail}")
        if status == "FAIL":
            failed = True
    print("=" * 72)

    if failed:
        print("[check_gpu_env] 预检未通过，已阻止启动（请先修复上述 FAIL 项）。")
        sys.exit(1)
    print("[check_gpu_env] 预检通过，可安全启动单卡 24G 训练与评测。")
    sys.exit(0)


if __name__ == "__main__":
    main()
