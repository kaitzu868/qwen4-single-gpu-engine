"""JIT Loader & Python Wrapper for Native CUDA C++ FP8 [128,128] MoE Decode Kernel."""

from __future__ import annotations

import os
from pathlib import Path

import torch

_CUDA_EXT = None
_CUDA_EXT_TRIED = False

# Optimal Blackwell SM120 variants (swept via scripts/bench_cuda_vs_triton_fp8.py)
DEFAULT_CUDA_GU_VARIANT = 1  # 4 warps x 2 rows = 8 rows/CTA (512 CTAs)
DEFAULT_CUDA_DN_VARIANT = 3  # 8 warps x 1 row = 8 rows/CTA (256 CTAs)


def load_cuda_fp8_ext(verbose: bool = False):
    """Lazily compiles & caches `qwen4_engine/kernels/csrc/fp8_moe_cuda.cu` via torch.utils.cpp_extension."""
    global _CUDA_EXT, _CUDA_EXT_TRIED
    if _CUDA_EXT_TRIED:
        return _CUDA_EXT
    _CUDA_EXT_TRIED = True
    if not torch.cuda.is_available() or os.environ.get("QWEN4_DISABLE_CUDA_EXT", "0") == "1":
        return None
    try:
        from torch.utils.cpp_extension import load

        src = Path(__file__).resolve().parent / "csrc" / "fp8_moe_cuda.cu"
        build_dir = Path(os.environ.get("QWEN4_CUDA_BUILD_DIR", "/tmp/qwen4_cuda_ext"))
        build_dir.mkdir(parents=True, exist_ok=True)
        _CUDA_EXT = load(
            name="qwen4_fp8_moe_cuda",
            sources=[str(src)],
            extra_cuda_cflags=[
                "-O3",
                "--use_fast_math",
                "-lineinfo",
            ],
            build_directory=str(build_dir),
            verbose=verbose,
        )
    except Exception as exc:
        print(f"[cuda_fp8_moe] Native CUDA C++ extension unavailable, falling back to Triton v4: {exc}", flush=True)
        _CUDA_EXT = None
    return _CUDA_EXT


def fused_fp8_moe_decode_cuda_mtok(
    x: torch.Tensor,
    gate_up_w_pool: torch.Tensor,
    gate_up_s_pool: torch.Tensor,
    down_w_pool: torch.Tensor,
    down_s_pool: torch.Tensor,
    slot_ids: torch.Tensor,
    routing_weights: torch.Tensor,
    inter_buf: torch.Tensor,
    partial_buf: torch.Tensor,
    out_buf: torch.Tensor,
    gu_variant: int = DEFAULT_CUDA_GU_VARIANT,
    dn_variant: int = DEFAULT_CUDA_DN_VARIANT,
) -> torch.Tensor | None:
    ext = load_cuda_fp8_ext()
    if ext is None:
        return None
    M = slot_ids.shape[0]
    rw_f32 = routing_weights if routing_weights.dtype == torch.float32 else routing_weights.to(torch.float32)
    ext.fused_fp8_moe_decode_cuda(
        x.contiguous(),
        gate_up_w_pool,
        gate_up_s_pool,
        down_w_pool,
        down_s_pool,
        slot_ids.contiguous(),
        rw_f32.contiguous(),
        inter_buf,
        partial_buf,
        out_buf,
        gu_variant,
        dn_variant,
    )
    return out_buf[:M]
