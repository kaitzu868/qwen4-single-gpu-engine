"""Fused Triton Kernels for Qwen4-35B-A3B Hot Elementwise Paths (RMSNorm 1+w & 4-Stream Hyper-Connections).

Eliminates ~600+ tiny PyTorch elementwise/copy kernel launches per decode token inside CUDA Graphs:
- `triton_rmsnorm_1pw`: Fused (1 + weight)-centered RMSNorm supporting `group_size` (e.g., 4x2048 HC groups).
- `triton_hc_mix_mean`: Fused `sigmoid(mix_up) * normed` + 4-stream mean reduction `[..., 4*H] -> [..., H]`.
- `triton_hc_inject_add`: Fused `hyper_in + (block_out * (2 * sigmoid(inject_logits / 4)))` residual update.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    HAS_TRITON = False

    class _DummyTL:
        constexpr = object

    tl = _DummyTL()


def _triton_jit(fn):
    return triton.jit(fn) if HAS_TRITON else fn


@_triton_jit
def _rmsnorm_1pw_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    stride_xr,
    stride_or,
    N: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    g = row % NUM_GROUPS
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    x = tl.load(x_ptr + row * stride_xr + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + g * N + offs, mask=mask, other=0.0).to(tl.float32)

    mean_sq = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(mean_sq + eps)
    y = x * rstd * (1.0 + w)
    tl.store(out_ptr + row * stride_or + offs, y.to(tl.bfloat16), mask=mask)


def triton_rmsnorm_1pw(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    group_size: int | None = None,
) -> torch.Tensor:
    """Fused (1 + weight)-centered RMSNorm on CUDA BF16 tensors (100% CUDA Graph safe)."""
    orig_shape = x.shape
    D = orig_shape[-1]
    if group_size is None:
        N = D
        num_groups = 1
    else:
        N = group_size
        num_groups = D // group_size
    x2d = x.reshape(-1, N)
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    out = torch.empty_like(x2d)
    BLOCK_N = triton.next_power_of_2(N)
    num_warps = 8 if BLOCK_N >= 2048 else (4 if BLOCK_N >= 512 else 2)
    _rmsnorm_1pw_kernel[(x2d.shape[0],)](
        x2d,
        weight,
        out,
        x2d.stride(0),
        out.stride(0),
        N=N,
        NUM_GROUPS=num_groups,
        eps=eps,
        BLOCK_N=BLOCK_N,
        num_warps=num_warps,
    )
    return out.view(orig_shape)


@_triton_jit
def _hc_mix_mean_4stream_kernel(
    mix_logits_ptr,  # [M, 4*H] BF16
    normed_ptr,      # [M, 4*H] BF16
    out_ptr,         # [M, H] BF16
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fuses sigmoid(mix_logits) * normed and averages across 4 Hyper-Connection streams."""
    pid_h = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H

    base4 = pid_m * (4 * H)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for s in range(4):
        idx = base4 + s * H + offs
        m = tl.load(mix_logits_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        n = tl.load(normed_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sigmoid(m) * n
    tl.store(out_ptr + pid_m * H + offs, (acc * 0.25).to(tl.bfloat16), mask=mask)


def triton_hc_mix_mean_4stream(mix_logits: torch.Tensor, normed: torch.Tensor) -> torch.Tensor:
    """Computes (sigmoid(mix_logits) * normed).unflatten(-1, (4, H)).mean(dim=-2) in 1 kernel."""
    orig_prefix = mix_logits.shape[:-1]
    H = mix_logits.shape[-1] // 4
    ml2d = mix_logits.reshape(-1, 4 * H).contiguous()
    n2d = normed.reshape(-1, 4 * H).contiguous()
    M = ml2d.shape[0]
    out = torch.empty((M, H), dtype=mix_logits.dtype, device=mix_logits.device)
    BLOCK_H = 256
    _hc_mix_mean_4stream_kernel[(triton.cdiv(H, BLOCK_H), M)](
        ml2d, n2d, out, H=H, BLOCK_H=BLOCK_H, num_warps=4
    )
    return out.view(*orig_prefix, H)


@_triton_jit
def _hc_inject_add_4stream_kernel(
    hyper_in_ptr,    # [M, 4*H] BF16 (read & write in-place or out-of-place)
    block_out_ptr,   # [M, H] BF16
    inject_ptr,      # [M, 4] BF16 (already 2*sigmoid(logits/4))
    out_ptr,         # [M, 4*H] BF16
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H

    b_val = tl.load(block_out_ptr + pid_m * H + offs, mask=mask, other=0.0).to(tl.float32)
    base4 = pid_m * (4 * H)
    inj_base = pid_m * 4
    for s in range(4):
        inj = tl.load(inject_ptr + inj_base + s).to(tl.float32)
        h_in = tl.load(hyper_in_ptr + base4 + s * H + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + base4 + s * H + offs, (h_in + b_val * inj).to(tl.bfloat16), mask=mask)


def triton_hc_inject_add_4stream(
    hyper_in: torch.Tensor,
    block_out: torch.Tensor,
    inject: torch.Tensor,
    inplace: bool = False,
) -> torch.Tensor:
    """Fuses hyper_in + (block_out.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)."""
    orig_shape = hyper_in.shape
    H = block_out.shape[-1]
    h2d = hyper_in.reshape(-1, 4 * H)
    b2d = block_out.reshape(-1, H)
    i2d = inject.reshape(-1, 4)
    if not h2d.is_contiguous():
        h2d = h2d.contiguous()
    if not b2d.is_contiguous():
        b2d = b2d.contiguous()
    if not i2d.is_contiguous():
        i2d = i2d.contiguous()
    M = h2d.shape[0]
    out = h2d if inplace else torch.empty_like(h2d)
    BLOCK_H = 256
    _hc_inject_add_4stream_kernel[(triton.cdiv(H, BLOCK_H), M)](
        h2d, b2d, i2d, out, H=H, BLOCK_H=BLOCK_H, num_warps=4
    )
    return out.view(orig_shape)
