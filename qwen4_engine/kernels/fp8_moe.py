"""Custom Triton W8A16 Block-Scaled [128, 128] FP8 Linear & MoE Expert Kernels (v1 Optimized).

Optimizations for Qwen4-35B-A3B-FP8 on Blackwell SM120 (RTX 5090, 170 SMs, 1792 GB/s GDDR7):
- v0: Separate gate_up GEMV + PyTorch SwiGLU + serial-over-experts down_proj (64 CTAs) -> 94.9 us (265 GB/s)
- v1:
  1) `_fp8_fused_gate_up_swiglu_kernel`: computes BOTH gate and up projections per output tile
     while loading `x` ONCE, applies `SiLU(gate) * up` in FP32 registers, and writes `inter[top_k, 512]`
     directly — eliminating the separate SwiGLU kernel launch and halving `x` loads.
  2) `_fp8_down_expert_parallel_kernel`: parallelizes across BOTH output blocks AND active experts
     Grid = (N // BLOCK_N, top_k) -> 512-1024 CTAs saturating all 170 SMs of RTX 5090, with
     `tl.atomic_add` FP32 accumulation into a tiny 2048-element output buffer (or 2-stage reduce).
- Zero Python dynamic control flow, static buffer support -> 100% CUDA Graph safe for Stage 3!
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


def fp8_block_dequant_ref(
    weight_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size: tuple[int, int] = (128, 128),
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Exact reference matching transformers.integrations.finegrained_fp8._dequantize_fp8_weight."""
    bn, bk = block_size
    n, k = weight_fp8.shape[-2:]
    w = weight_fp8.to(dtype)
    s = scale_inv.to(dtype)
    s = s.repeat_interleave(bn, dim=-2)[..., :n, :]
    full, rem = divmod(k, bk)
    w_view = w[..., : full * bk].unflatten(-1, (full, bk))
    w_view.mul_(s[..., :full, None])
    if rem:
        w[..., full * bk :].mul_(s[..., full:])
    return w


@triton.jit
def _fp8_fused_gate_up_swiglu_kernel(
    x_ptr,             # [K=2048] BF16
    w_pool_ptr,        # [num_slots, 2*I=1024, K=2048] float8_e4m3fn
    s_pool_ptr,        # [num_slots, 2*I//128=8, K//128=16] float32
    slot_ids_ptr,      # [top_k] int32
    inter_ptr,         # [top_k, I=512] BF16
    I: tl.constexpr,
    K: tl.constexpr,
    stride_ws: tl.constexpr,
    stride_wn: tl.constexpr,
    stride_ss: tl.constexpr,
    stride_sn: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused Gate + Up FP8 block-scaled GEMV + SwiGLU activation in registers.
    Grid: (I // BLOCK_N, top_k) -> e.g. (32, 8) = 256 CTAs on 170 SMs.
    """
    pid_n = tl.program_id(0)
    pid_e = tl.program_id(1)

    slot = tl.load(slot_ids_ptr + pid_e).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_up = offs_n + I
    mask_n = offs_n < I

    scale_gate_n = offs_n // 128
    scale_up_n = offs_up // 128

    acc_gate = tl.zeros((BLOCK_N,), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_N,), dtype=tl.float32)

    w_base = w_pool_ptr + slot * stride_ws
    s_base = s_pool_ptr + slot * stride_ss

    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        x_val = tl.load(x_ptr + offs_k).to(tl.float32)
        k_blk = k_start // 128

        # Gate half (streaming weights -> evict_first preserves x in L2 cache!)
        wg_ptrs = w_base + offs_n[:, None] * stride_wn + offs_k[None, :]
        wg_val = tl.load(wg_ptrs, mask=mask_n[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        sg_val = tl.load(s_base + scale_gate_n * stride_sn + k_blk, mask=mask_n, other=1.0).to(tl.float32)
        acc_gate += tl.sum(wg_val * x_val[None, :], axis=1) * sg_val

        # Up half (reuses x_val in registers!)
        wu_ptrs = w_base + offs_up[:, None] * stride_wn + offs_k[None, :]
        wu_val = tl.load(wu_ptrs, mask=mask_n[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        su_val = tl.load(s_base + scale_up_n * stride_sn + k_blk, mask=mask_n, other=1.0).to(tl.float32)
        acc_up += tl.sum(wu_val * x_val[None, :], axis=1) * su_val

    # Fused SwiGLU in FP32 registers: silu(gate) * up
    silu_gate = acc_gate * tl.sigmoid(acc_gate)
    res = (silu_gate * acc_up).to(tl.bfloat16)
    tl.store(inter_ptr + pid_e * I + offs_n, res, mask=mask_n)


@triton.jit
def _fp8_down_expert_parallel_kernel(
    inter_ptr,         # [top_k, K=512] BF16
    w_pool_ptr,        # [num_slots, N=2048, K=512] float8_e4m3fn
    s_pool_ptr,        # [num_slots, N//128=16, K//128=4] float32
    slot_ids_ptr,      # [top_k] int32
    weights_ptr,       # [top_k] float32 routing weights
    partial_ptr,       # [top_k, N=2048] float32 (deterministic per-expert outputs, zero atomic contention!)
    N: tl.constexpr,
    K: tl.constexpr,
    stride_ws: tl.constexpr,
    stride_wn: tl.constexpr,
    stride_ss: tl.constexpr,
    stride_sn: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """2D Expert-Parallel down_proj weighted by routing_weight.
    Grid: (N // BLOCK_N, top_k) -> e.g. (64, 8) = 512 CTAs saturating all 170 SMs on RTX 5090!
    """
    pid_n = tl.program_id(0)
    pid_e = tl.program_id(1)

    slot = tl.load(slot_ids_ptr + pid_e).to(tl.int64)
    rw = tl.load(weights_ptr + pid_e).to(tl.float32)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    scale_n_idx = offs_n // 128

    w_base = w_pool_ptr + slot * stride_ws
    s_base = s_pool_ptr + slot * stride_ss
    x_base = inter_ptr + pid_e * K

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        x_val = tl.load(x_base + offs_k).to(tl.float32)
        w_ptrs = w_base + offs_n[:, None] * stride_wn + offs_k[None, :]
        w_val = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        k_blk = k_start // 128
        s_val = tl.load(s_base + scale_n_idx * stride_sn + k_blk, mask=mask_n, other=1.0).to(tl.float32)
        acc += tl.sum(w_val * x_val[None, :], axis=1) * s_val

    tl.store(partial_ptr + pid_e * N + offs_n, acc * rw, mask=mask_n)


@triton.jit
def _reduce_experts_f32_to_bf16_kernel(
    partial_ptr,       # [top_k, N] float32
    out_ptr,           # [N] BF16
    top_k: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for e in range(top_k):
        acc += tl.load(partial_ptr + e * N + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, acc.to(tl.bfloat16), mask=mask)


class FP8MoEWorkspace:
    """Pre-allocated static workspace buffers (zero dynamic allocation -> CUDA Graph safe!)."""

    def __init__(self, top_k: int = 8, inter_size: int = 512, hidden_size: int = 2048, device: str = "cuda"):
        self.inter_buf = torch.empty((top_k, inter_size), dtype=torch.bfloat16, device=device)
        self.partial_buf = torch.empty((top_k, hidden_size), dtype=torch.float32, device=device)
        self.out_buf = torch.empty((hidden_size,), dtype=torch.bfloat16, device=device)


_DEFAULT_WS: dict[tuple[str, int, int, int], FP8MoEWorkspace] = {}


def _get_ws(device: torch.device, top_k: int, inter_size: int, hidden_size: int) -> FP8MoEWorkspace:
    key = (str(device), top_k, inter_size, hidden_size)
    ws = _DEFAULT_WS.get(key)
    if ws is None:
        ws = FP8MoEWorkspace(top_k, inter_size, hidden_size, device=str(device))
        _DEFAULT_WS[key] = ws
    return ws


def fused_fp8_moe_decode_1tok(
    x: torch.Tensor,              # [2048] BF16
    gate_up_w_pool: torch.Tensor, # [num_slots, 1024, 2048] float8_e4m3fn
    gate_up_s_pool: torch.Tensor, # [num_slots, 8, 16] float32
    down_w_pool: torch.Tensor,    # [num_slots, 2048, 512] float8_e4m3fn
    down_s_pool: torch.Tensor,    # [num_slots, 16, 4] float32
    slot_ids: torch.Tensor,       # [top_k] int32
    routing_weights: torch.Tensor,# [top_k] float32 or bf16
    ws: FP8MoEWorkspace | None = None,
) -> torch.Tensor:
    """Executes all top_k=8 FP8 experts for 1 decode token using fused SwiGLU + 2D expert-parallel down_proj."""
    top_k = slot_ids.shape[0]
    half_n = gate_up_w_pool.shape[1] // 2
    k_gu = gate_up_w_pool.shape[2]
    n_dn, k_dn = down_w_pool.shape[1], down_w_pool.shape[2]

    if ws is None:
        ws = _get_ws(x.device, top_k, half_n, n_dn)

    # 1. Fused Gate + Up + SwiGLU (512 CTAs = ~3 full waves across 170 SMs on RTX 5090!)
    BLOCK_N_GU = 8
    _fp8_fused_gate_up_swiglu_kernel[(triton.cdiv(half_n, BLOCK_N_GU), top_k)](
        x,
        gate_up_w_pool,
        gate_up_s_pool,
        slot_ids,
        ws.inter_buf,
        I=half_n,
        K=k_gu,
        stride_ws=gate_up_w_pool.stride(0),
        stride_wn=gate_up_w_pool.stride(1),
        stride_ss=gate_up_s_pool.stride(0),
        stride_sn=gate_up_s_pool.stride(1),
        BLOCK_N=BLOCK_N_GU,
        BLOCK_K=128,
        num_warps=4,
        num_stages=2,
    )

    # 2. 2D Expert-Parallel down_proj (1024 CTAs = ~6 full waves across 170 SMs!)
    rw_f32 = routing_weights if routing_weights.dtype == torch.float32 else routing_weights.to(torch.float32)
    BLOCK_N_DN = 16
    _fp8_down_expert_parallel_kernel[(triton.cdiv(n_dn, BLOCK_N_DN), top_k)](
        ws.inter_buf,
        down_w_pool,
        down_s_pool,
        slot_ids,
        rw_f32,
        ws.partial_buf,
        N=n_dn,
        K=k_dn,
        stride_ws=down_w_pool.stride(0),
        stride_wn=down_w_pool.stride(1),
        stride_ss=down_s_pool.stride(0),
        stride_sn=down_s_pool.stride(1),
        BLOCK_N=BLOCK_N_DN,
        BLOCK_K=128,
        num_warps=4,
        num_stages=2,
    )

    # 3. Deterministic FP32 -> BF16 top-k reduction (16 CTAs, ~2 us)
    _reduce_experts_f32_to_bf16_kernel[(triton.cdiv(n_dn, 128),)](
        ws.partial_buf,
        ws.out_buf,
        top_k=top_k,
        N=n_dn,
        BLOCK_N=128,
        num_warps=4,
    )
    return ws.out_buf


def fp8_expert_prefill_gemm(
    x_tokens: torch.Tensor,       # [T, 2048] BF16
    gate_up_w: torch.Tensor,      # [1024, 2048] float8_e4m3fn
    gate_up_s: torch.Tensor,      # [8, 16] float32
    down_w: torch.Tensor,         # [2048, 512] float8_e4m3fn
    down_s: torch.Tensor,         # [16, 4] float32
    block_size: tuple[int, int] = (128, 128),
) -> torch.Tensor:
    """Exact block-dequantized prefill path for T > 1 tokens per expert."""
    w_gu = fp8_block_dequant_ref(gate_up_w, gate_up_s, block_size, torch.bfloat16)
    gu = torch.nn.functional.linear(x_tokens, w_gu)
    gate, up = gu.chunk(2, dim=-1)
    inter = (torch.nn.functional.silu(gate.float()) * up.float()).to(torch.bfloat16)
    w_dn = fp8_block_dequant_ref(down_w, down_s, block_size, torch.bfloat16)
    return torch.nn.functional.linear(inter, w_dn)
