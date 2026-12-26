"""Core Qwen4-35B-A3B text decoder layers aligned bit-for-bit with transformers 5.27.0.

Includes:
- Qwen4RMSNorm (`1 + weight` centered) & Qwen4RMSNormGated
- Qwen4GatedResidual (4-stream Hyper-Connections)
- Qwen4RotaryEmbedding (M-RoPE with partial_rotary_factor=0.25)
- Qwen4PLELayer (Layer 1 N-gram projection + gated dilated conv1d, backed by PLEHostPrefetcher)
- Qwen4GatedDeltaNet (30 linear_attention layers with FLA Triton kernel / exact PyTorch fallback & snapshotable state)
- Qwen4SparseAttention (10 full_attention layers with QSA block-4 Indexer + output sigmoid gate + rollbackable KV)
- Qwen4MoELayer (shared expert + router + DynamicLRUExpertPool + custom Triton FP8 MoE decode kernel)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen4_engine.config import Qwen4TextConfig
from qwen4_engine.kernels.fp8_moe import fp8_expert_prefill_gemm, fused_fp8_moe_decode_1tok
from qwen4_engine.kernels.fused_ops import (
    triton_hc_inject_add_4stream,
    triton_hc_mix_mean_4stream,
    triton_rmsnorm_1pw,
)
from qwen4_engine.offload.expert_cache import DynamicLRUExpertPool
from qwen4_engine.offload.ple_prefetch import PLEHostPrefetcher

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdn
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule as _fla_recurrent_gdn

    HAS_FLA = True
except Exception:
    HAS_FLA = False


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


class Qwen4RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, group_size: int | None = None, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.group_size = group_size
        self.weight = nn.Parameter(torch.zeros(hidden_size, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype == torch.bfloat16:
            return triton_rmsnorm_1pw(x, self.weight, eps=self.eps, group_size=self.group_size)
        xf = x.float()
        if self.group_size is not None:
            xf = xf.reshape(*xf.shape[:-1], -1, self.group_size)
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.group_size is not None:
            out = out.flatten(-2)
        out = out * (1.0 + self.weight.float())
        return out.to(x.dtype)


class Qwen4RMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6, activation: str = "sigmoid"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16))
        self.eps = eps
        self.activation = activation

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        out = self.weight * xf.to(dtype)
        act_g = torch.sigmoid(gate.float()) if self.activation == "sigmoid" else F.silu(gate.float())
        return (out * act_g).to(dtype)


class Qwen4GatedResidual(nn.Module):
    """4-stream Hyper-Connection residual mixer/injector."""

    def __init__(self, cfg: Qwen4TextConfig, use_combine: bool = True):
        super().__init__()
        self.hc_count = cfg.hc_count
        self.hidden_size = cfg.hidden_size
        hc_dim = self.hc_count * self.hidden_size
        self.hc_norm = Qwen4RMSNorm(hc_dim, group_size=self.hidden_size, eps=cfg.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(hc_dim, cfg.hc_lowrank, bias=False, dtype=torch.bfloat16)
        self.input_mix_weight_up = nn.Linear(cfg.hc_lowrank, hc_dim, bias=False, dtype=torch.bfloat16)
        self.block_inject_weight = (
            nn.Linear(hc_dim, self.hc_count, bias=False, dtype=torch.bfloat16) if use_combine else None
        )

    def forward(self, hyper_input: torch.Tensor):
        normed = self.hc_norm(hyper_input)
        mix_low = F.silu(self.input_mix_weight_down(normed) * (1.0 / self.hc_count))
        mix_up = self.input_mix_weight_up(mix_low)
        if hyper_input.is_cuda and hyper_input.dtype == torch.bfloat16 and self.hc_count == 4:
            mixed = triton_hc_mix_mean_4stream(mix_up, normed)
        else:
            mix = torch.sigmoid(mix_up).unflatten(-1, (self.hc_count, self.hidden_size))
            mixed = (mix * normed.unflatten(-1, (self.hc_count, self.hidden_size))).mean(dim=-2)
        if self.block_inject_weight is None:
            return mixed
        inject = 2.0 * torch.sigmoid(self.block_inject_weight(normed) * (1.0 / self.hc_count))
        return mixed, hyper_input, inject


class Qwen4RotaryEmbedding(nn.Module):
    def __init__(self, cfg: Qwen4TextConfig, device: str = "cuda"):
        super().__init__()
        dim = int(cfg.head_dim * cfg.partial_rotary_factor)
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.mrope_section = cfg.mrope_section

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Text-only: all 3 M-RoPE axes share the same 1D position_ids -> recomposition is identity!
        freqs = position_ids[..., None].float() * self.inv_freq.to(x.device)
        cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).to(x.dtype)
        sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).to(x.dtype)
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
):
    cos_u = cos.unsqueeze(unsqueeze_dim)
    sin_u = sin.unsqueeze(unsqueeze_dim)
    rot_dim = cos_u.shape[-1]
    q_r, q_n = q[..., :rot_dim], q[..., rot_dim:]
    q_out = torch.cat([(q_r * cos_u) + (rotate_half(q_r) * sin_u), q_n], dim=-1)
    if k is None:
        return q_out
    k_r, k_n = k[..., :rot_dim], k[..., rot_dim:]
    k_out = torch.cat([(k_r * cos_u) + (rotate_half(k_r) * sin_u), k_n], dim=-1)
    return q_out, k_out


@dataclass
class EngineStepState:
    """Mutable per-request inference cache across all 40 layers (supports Stage 4 MTP snapshot/rollback)."""

    # GDN states: layer_idx -> (conv_state [B, 8192, 4], recurrent_state [B, 32, 128, 128] FP32)
    gdn_conv: dict[int, torch.Tensor]
    gdn_recurrent: dict[int, torch.Tensor]

    # QSA states: layer_idx -> (k_cache [B, 2, S, 256], v_cache [B, 2, S, 256], idx_k_groups, idx_tail)
    qsa_k: dict[int, torch.Tensor]
    qsa_v: dict[int, torch.Tensor]
    qsa_idx_k: dict[int, torch.Tensor]
    qsa_idx_tail: dict[int, torch.Tensor]

    # PLE state for layer 1
    ple_token_ctx_cpu: torch.Tensor | None = None
    ple_conv_state: torch.Tensor | None = None

    # Optional mid-step snapshot after pos 0 when verifying S=2 tokens in parallel (Stage 4 MTP!)
    capture_pos0_snap: bool = False
    pos0_gdn_conv: dict[int, torch.Tensor] | None = None
    pos0_gdn_rec: dict[int, torch.Tensor] | None = None
    pos0_ple_conv: torch.Tensor | None = None

    seq_len: int = 0

    @classmethod
    def create_empty(cls) -> "EngineStepState":
        return cls(gdn_conv={}, gdn_recurrent={}, qsa_k={}, qsa_v={}, qsa_idx_k={}, qsa_idx_tail={})


class Qwen4PLELayer(nn.Module):
    def __init__(self, cfg: Qwen4TextConfig):
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.hc_count = cfg.hc_count
        hc_dim = self.hidden_size * self.hc_count
        self.conv_kernel_size = cfg.ple_conv_kernel_size
        self.conv_dilation = cfg.ngram_size
        self.short_conv_state_len = (self.conv_kernel_size - 1) * self.conv_dilation  # 9
        self.key_proj = nn.Linear(cfg.ple_embed_dim, hc_dim, bias=False, dtype=torch.bfloat16)
        self.value_proj = nn.Linear(cfg.ple_embed_dim, self.hidden_size, bias=False, dtype=torch.bfloat16)
        self.norm_key = Qwen4RMSNorm(hc_dim, group_size=self.hidden_size, eps=cfg.rms_norm_eps)
        self.norm_query = Qwen4RMSNorm(hc_dim, group_size=self.hidden_size, eps=cfg.rms_norm_eps)
        self.norm_conv = Qwen4RMSNorm(hc_dim, group_size=self.hidden_size, eps=cfg.rms_norm_eps)
        self.conv1d = nn.Conv1d(
            hc_dim,
            hc_dim,
            kernel_size=self.conv_kernel_size,
            groups=hc_dim,
            dilation=self.conv_dilation,
            bias=False,
            dtype=torch.bfloat16,
        )

    def forward(self, hidden_states: torch.Tensor, ple_embeddings: torch.Tensor, state: EngineStepState) -> torch.Tensor:
        key_normed = self.norm_key(self.key_proj(ple_embeddings)).unflatten(-1, (self.hc_count, self.hidden_size))
        value = self.value_proj(ple_embeddings)
        query_normed = self.norm_query(hidden_states).unflatten(-1, (self.hc_count, self.hidden_size))
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_val = torch.sigmoid(gate) * value.unsqueeze(-2)
        gated_flat = gated_val.flatten(-2)
        gated_normed = self.norm_conv(gated_flat)

        # Causal dilated depthwise conv1d with retained tail state
        seq_len = gated_normed.shape[1]
        x_c = gated_normed.transpose(1, 2)  # [B, hc_dim, S]
        if state.ple_conv_state is not None:
            x_cat = torch.cat([state.ple_conv_state, x_c], dim=-1)
        else:
            x_cat = x_c
        # Save last `short_conv_state_len` tokens (left-padded with 0 if shorter)
        if state.capture_pos0_snap and seq_len == 2:
            x_cat_0 = x_cat[:, :, :-1]
            if x_cat_0.shape[-1] >= self.short_conv_state_len:
                state.pos0_ple_conv = x_cat_0[:, :, -self.short_conv_state_len :].contiguous()
            else:
                state.pos0_ple_conv = F.pad(x_cat_0, (self.short_conv_state_len - x_cat_0.shape[-1], 0)).contiguous()
        if x_cat.shape[-1] >= self.short_conv_state_len:
            state.ple_conv_state = x_cat[:, :, -self.short_conv_state_len :].contiguous()
        else:
            state.ple_conv_state = F.pad(x_cat, (self.short_conv_state_len - x_cat.shape[-1], 0)).contiguous()

        pad = (self.conv_kernel_size - 1) * self.conv_dilation
        w = self.conv1d.weight  # [hc_dim, 1, K]
        conv_out = F.conv1d(x_cat, w, padding=pad, groups=w.shape[0], dilation=self.conv_dilation)[:, :, : x_cat.shape[-1]]
        conv_out = F.silu(conv_out[:, :, -seq_len:]).transpose(1, 2)
        return gated_flat + conv_out


def _torch_recurrent_gdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    return_pos0_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Exact FP32 Gated DeltaNet recurrent rule matching transformers bit-for-bit."""
    dtype = q.dtype
    B, S, nkh, kd = k.shape
    nvh, vd = v.shape[-2:]
    if nkh != nvh:
        q = q.repeat_interleave(nvh // nkh, dim=2)
        k = k.repeat_interleave(nvh // nkh, dim=2)
    qf, kf, vf, bf, gf = [t.transpose(1, 2).float().contiguous() for t in (q, k, v, beta, g)]
    qf = l2norm(qf, dim=-1, eps=1e-6) / (kd**0.5)
    kf = l2norm(kf, dim=-1, eps=1e-6)
    state = (
        torch.zeros((B, nvh, kd, vd), dtype=torch.float32, device=q.device)
        if initial_state is None
        else initial_state.float().clone()
    )
    out = torch.empty_like(vf)
    pos0_state = None
    for t in range(S):
        qt, kt, vt = qf[:, :, t], kf[:, :, t], vf[:, :, t]
        state = state * gf[:, :, t].exp()[..., None, None]
        kv_mem = (state * kt.unsqueeze(-1)).sum(dim=-2)
        delta = (vt - kv_mem) * bf[:, :, t].unsqueeze(-1)
        state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, t] = (state * qt.unsqueeze(-1)).sum(dim=-2)
        if return_pos0_state and t == 0:
            pos0_state = state.clone()
    return out.transpose(1, 2).contiguous().to(dtype), state, pos0_state


class Qwen4GatedDeltaNet(nn.Module):
    def __init__(self, cfg: Qwen4TextConfig, layer_idx: int, use_fla: bool = True):
        super().__init__()
        self.layer_idx = layer_idx
        self.use_fla = use_fla and HAS_FLA
        self.num_k_heads = cfg.linear_num_key_heads
        self.num_v_heads = cfg.linear_num_value_heads
        self.head_k_dim = cfg.linear_key_head_dim
        self.head_v_dim = cfg.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv_k = cfg.linear_conv_kernel_dim

        self.in_proj_qkv = nn.Linear(cfg.hidden_size, self.conv_dim, bias=False, dtype=torch.bfloat16)
        self.in_proj_z = nn.Linear(cfg.hidden_size, self.value_dim, bias=False, dtype=torch.bfloat16)
        self.in_proj_b = nn.Linear(cfg.hidden_size, self.num_v_heads, bias=False, dtype=torch.bfloat16)
        self.in_proj_a = nn.Linear(cfg.hidden_size, self.num_v_heads, bias=False, dtype=torch.bfloat16)
        self.conv1d = nn.Conv1d(
            self.conv_dim, self.conv_dim, kernel_size=self.conv_k, groups=self.conv_dim, bias=False, dtype=torch.bfloat16
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads, dtype=torch.bfloat16))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads, dtype=torch.float32))
        self.norm = Qwen4RMSNormGated(self.head_v_dim, eps=cfg.rms_norm_eps, activation=cfg.output_gate_type)
        self.out_proj = nn.Linear(self.value_dim, cfg.hidden_size, bias=False, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor, state: EngineStepState) -> torch.Tensor:
        B, S, _ = x.shape
        qkv = self.in_proj_qkv(x).transpose(1, 2)  # [B, conv_dim, S]
        z = self.in_proj_z(x).view(B, S, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(x)
        a = self.in_proj_a(x)

        prev_conv = state.gdn_conv.get(self.layer_idx)
        w_conv = self.conv1d.weight  # [conv_dim, 1, K]
        if prev_conv is not None and S == 1:
            # Fast single-step conv update
            cat = torch.cat([prev_conv, qkv], dim=-1)  # [B, C, K+1] -> Wait: prev_conv stores K-1 or K tokens
            # Keep exact K tokens matching transformers causal_conv1d_update
            new_state = cat[:, :, -self.conv_k :]
            state.gdn_conv[self.layer_idx] = new_state.contiguous()
            qkv = F.silu(F.conv1d(new_state, w_conv, padding=0, groups=self.conv_dim))
        else:
            if prev_conv is not None:
                cat = torch.cat([prev_conv, qkv], dim=-1)
            else:
                cat = qkv
            if state.capture_pos0_snap and S == 2:
                cat0 = cat[:, :, :-1]
                state.pos0_gdn_conv[self.layer_idx] = (
                    cat0[:, :, -self.conv_k :].contiguous()
                    if cat0.shape[-1] >= self.conv_k
                    else F.pad(cat0, (self.conv_k - cat0.shape[-1], 0)).contiguous()
                )
            if cat.shape[-1] >= self.conv_k:
                state.gdn_conv[self.layer_idx] = cat[:, :, -self.conv_k :].contiguous()
            else:
                state.gdn_conv[self.layer_idx] = F.pad(cat, (self.conv_k - cat.shape[-1], 0)).contiguous()
            qkv_out = F.conv1d(cat, w_conv, padding=self.conv_k - 1, groups=self.conv_dim)[:, :, : cat.shape[-1]]
            qkv = F.silu(qkv_out[:, :, -S:])

        qkv = qkv.transpose(1, 2)
        q, k, v = torch.split(qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.view(B, S, self.num_k_heads, self.head_k_dim)
        k = k.view(B, S, self.num_k_heads, self.head_k_dim)
        v = v.view(B, S, self.num_v_heads, self.head_v_dim)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())

        rec_state = state.gdn_recurrent.get(self.layer_idx)
        if self.use_fla and not (state.capture_pos0_snap and S == 2):
            if S == 1 and rec_state is not None:
                out, new_rec = _fla_recurrent_gdn(
                    q, k, v, g=g, beta=beta, initial_state=rec_state, output_final_state=True, use_qk_l2norm_in_kernel=True
                )
            else:
                out, new_rec = _fla_chunk_gdn(
                    q, k, v, g=g, beta=beta, initial_state=rec_state, output_final_state=True, use_qk_l2norm_in_kernel=True
                )
        else:
            want_mid = state.capture_pos0_snap and S == 2
            out, new_rec, mid_rec = _torch_recurrent_gdn(
                q, k, v, g=g, beta=beta, initial_state=rec_state, return_pos0_state=want_mid
            )
            if want_mid and mid_rec is not None:
                state.pos0_gdn_rec[self.layer_idx] = mid_rec

        state.gdn_recurrent[self.layer_idx] = new_rec
        out = self.norm(out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim)).view(B, S, -1)
        return self.out_proj(out)


class Qwen4QSAIndexer(nn.Module):
    def __init__(self, cfg: Qwen4TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = cfg.indexer_n_heads
        self.kv_heads = cfg.indexer_kv_heads
        self.head_dim = cfg.indexer_head_dim
        self.budget = cfg.indexer_budget
        self.group_size = cfg.indexer_compress_ratio
        self.index_qk_proj = nn.Linear(
            cfg.hidden_size, (self.n_heads + self.kv_heads) * self.head_dim, bias=False, dtype=torch.bfloat16
        )
        self.q_layernorm = Qwen4RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_layernorm = Qwen4RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        pos_emb: tuple[torch.Tensor, torch.Tensor],
        state: EngineStepState,
        past_len: int,
    ) -> torch.Tensor:
        """Unpadded single-sequence / uniform-batch exact QSA indexer returning physical KV indices [B, S, K_sel]."""
        B, S, _ = hidden_states.shape
        cos, sin = pos_emb
        qk = self.index_qk_proj(hidden_states)
        q, k = torch.split(qk, [self.n_heads * self.head_dim, self.kv_heads * self.head_dim], dim=-1)
        q = self.q_layernorm(q.view(B, S, self.n_heads, self.head_dim))
        q = apply_rotary_pos_emb(q, None, cos, sin, unsqueeze_dim=2)
        k = k.view(B, S, self.head_dim)

        rope_dim = cos.shape[-1]
        cur_states = torch.cat([k, cos.expand(B, -1, -1), sin.expand(B, -1, -1)], dim=-1)
        prev_tail = state.qsa_idx_tail.get(self.layer_idx)
        prev_len_in_tail = past_len % self.group_size
        if prev_tail is not None and prev_len_in_tail > 0:
            window = torch.cat([prev_tail[:, :prev_len_in_tail], cur_states], dim=1)
        else:
            window = cur_states

        n_complete_new = window.shape[1] // self.group_size
        rem = window.shape[1] % self.group_size
        new_tail = window[:, n_complete_new * self.group_size :].clone() if rem > 0 else cur_states.new_empty(B, 0, cur_states.shape[-1])
        state.qsa_idx_tail[self.layer_idx] = new_tail

        prev_k = state.qsa_idx_k.get(self.layer_idx)
        if n_complete_new > 0:
            grps = window[:, : n_complete_new * self.group_size].view(B, n_complete_new, self.group_size, -1)
            k_g, cos_g, sin_g = grps.split([self.head_dim, rope_dim, rope_dim], dim=-1)
            k_comp = self.k_layernorm(k_g.float().mean(dim=2).to(k.dtype))
            k_comp = apply_rotary_pos_emb(
                k_comp.unsqueeze(2), None, cos_g[:, :, 0], sin_g[:, :, 0], unsqueeze_dim=2
            ).squeeze(2)
            all_k = torch.cat([prev_k, k_comp], dim=1) if prev_k is not None else k_comp
            state.qsa_idx_k[self.layer_idx] = all_k
        else:
            all_k = prev_k

        total_len = past_len + S
        # Short sequence optimization: if total_len <= budget, every causal token is attended!
        if all_k is None or total_len <= self.budget:
            return None  # caller uses standard causal attention (mathematically identical!)

        scores = torch.matmul(q.float(), all_k.transpose(-1, -2).float().unsqueeze(1))
        scores = scores.relu().sum(dim=-2) / math.sqrt(self.head_dim)  # [B, S, num_groups]

        query_counts = torch.arange(past_len + 1, total_len + 1, device=q.device).view(1, S, 1)
        complete_groups = query_counts // self.group_size
        cand_groups = torch.arange(all_k.shape[1], device=q.device).view(1, 1, -1)
        scores = scores.masked_fill(cand_groups >= complete_groups, float("-inf"))

        g_budget = min(self.budget // self.group_size, all_k.shape[1])
        top_vals, top_g = scores.topk(g_budget, dim=-1)
        top_g = top_g.masked_fill(top_vals == float("-inf"), -1)

        offs = torch.arange(self.group_size, device=q.device)
        idx = (top_g[..., None] * self.group_size + offs).flatten(-2).clamp_min(-1)
        tail_idx = complete_groups * self.group_size + offs[:-1]
        tail_idx = tail_idx.masked_fill(tail_idx >= query_counts, -1)
        return torch.cat([idx, tail_idx.expand(B, -1, -1)], dim=-1)


def build_sparse_qsa_mask(topk_idx: torch.Tensor, kv_len: int, dtype: torch.dtype) -> torch.Tensor:
    """Builds a [B, 1, S, kv_len] additive attention mask from sparse KV indices without index-0 collision.

    Invalid indices (< 0) are routed to a dedicated sentinel column at `kv_len` and sliced off so they
    can never race with or overwrite valid KV index 0 during scatter_.
    """
    B, S, _ = topk_idx.shape
    mask_ext = torch.full((B, 1, S, kv_len + 1), float("-inf"), dtype=dtype, device=topk_idx.device)
    valid = (topk_idx >= 0) & (topk_idx < kv_len)
    sentinel_idx = torch.where(valid, topk_idx, kv_len).unsqueeze(1)
    src = torch.where(valid.unsqueeze(1), 0.0, float("-inf")).to(dtype)
    mask_ext.scatter_(-1, sentinel_idx, src)
    return mask_ext[:, :, :, :kv_len].contiguous()


class Qwen4SparseAttention(nn.Module):
    def __init__(self, cfg: Qwen4TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.num_groups = self.num_heads // self.num_kv_heads
        self.head_dim = cfg.head_dim
        self.scaling = self.head_dim**-0.5

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim * 2, bias=False, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False, dtype=torch.bfloat16)
        self.q_norm = Qwen4RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = Qwen4RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.indexer = Qwen4QSAIndexer(cfg, layer_idx)

    def forward(
        self,
        x: torch.Tensor,
        pos_emb: tuple[torch.Tensor, torch.Tensor],
        state: EngineStepState,
        past_len: int,
    ) -> torch.Tensor:
        B, S, _ = x.shape
        q_raw, gate = torch.chunk(self.q_proj(x).view(B, S, self.num_heads, self.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(B, S, -1)
        q = self.q_norm(q_raw).transpose(1, 2)  # [B, H, S, D]
        k = self.k_norm(self.k_proj(x).view(B, S, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = pos_emb
        q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)

        if self.layer_idx in state.qsa_k:
            k_all = torch.cat([state.qsa_k[self.layer_idx], k], dim=2)
            v_all = torch.cat([state.qsa_v[self.layer_idx], v], dim=2)
        else:
            k_all, v_all = k, v
        state.qsa_k[self.layer_idx] = k_all
        state.qsa_v[self.layer_idx] = v_all

        topk_idx = self.indexer(x, pos_emb, state, past_len)
        kv_len = k_all.shape[2]

        if topk_idx is None:
            # All causal tokens fit within indexer_budget (<= 2048): exact zero-copy GQA SDPA!
            if S == 1:
                out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False, scale=self.scaling, enable_gqa=True)
            elif past_len == 0:
                out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True, scale=self.scaling, enable_gqa=True)
            else:
                q_pos = torch.arange(past_len, past_len + S, device=q.device).view(1, 1, S, 1)
                k_pos = torch.arange(0, kv_len, device=q.device).view(1, 1, 1, kv_len)
                cmask = torch.where(k_pos <= q_pos, 0.0, float("-inf")).to(q.dtype)
                out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=cmask, scale=self.scaling, enable_gqa=True)
        else:
            mask = build_sparse_qsa_mask(topk_idx, kv_len, q.dtype)
            out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask, scale=self.scaling, enable_gqa=True)

        out = out.transpose(1, 2).reshape(B, S, -1).contiguous()
        out = out * torch.sigmoid(gate)
        return self.o_proj(out)


class Qwen4MoELayer(nn.Module):
    def __init__(self, cfg: Qwen4TextConfig, layer_idx: int, expert_pool: DynamicLRUExpertPool):
        super().__init__()
        self.layer_idx = layer_idx
        self.top_k = cfg.num_experts_per_tok
        self.norm_topk_prob = cfg.norm_topk_prob
        self.block_size = cfg.fp8_block_size
        self.expert_pool = expert_pool

        self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False, dtype=torch.bfloat16)
        self.shared_gate_proj = nn.Linear(cfg.hidden_size, cfg.shared_expert_intermediate_size, bias=False, dtype=torch.bfloat16)
        self.shared_up_proj = nn.Linear(cfg.hidden_size, cfg.shared_expert_intermediate_size, bias=False, dtype=torch.bfloat16)
        self.shared_down_proj = nn.Linear(cfg.shared_expert_intermediate_size, cfg.hidden_size, bias=False, dtype=torch.bfloat16)
        self.shared_expert_gate = nn.Linear(cfg.hidden_size, 1, bias=False, dtype=torch.bfloat16)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        B, S, H = hidden_states.shape
        x = hidden_states.reshape(-1, H)
        num_tokens = x.shape[0]

        # Shared expert (always resident on GPU)
        shared_inter = F.silu(self.shared_gate_proj(x)) * self.shared_up_proj(x)
        shared_out = F.sigmoid(self.shared_expert_gate(x)) * self.shared_down_proj(shared_inter)

        # Router
        router_logits = self.gate(x)
        probs = F.softmax(router_logits.float(), dim=-1)
        topk_w, topk_idx = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        topk_w = topk_w.to(router_logits.dtype)

        if num_tokens <= 4:
            # Fast decode / MTP-verify path (S=1..4): fetch unique experts once, run custom Triton FP8 kernel per token!
            flat_eids = topk_idx.unique().tolist()
            slot_ids_unique = self.expert_pool.fetch_experts(self.layer_idx, flat_eids)
            eid_to_slot = dict(zip(flat_eids, slot_ids_unique.tolist()))
            routed_list = []
            for t_i in range(num_tokens):
                t_slots = torch.tensor(
                    [eid_to_slot[eid] for eid in topk_idx[t_i].tolist()], dtype=torch.int32, device=x.device
                )
                routed_list.append(
                    fused_fp8_moe_decode_1tok(
                        x[t_i],
                        self.expert_pool.gpu_gate_up_w,
                        self.expert_pool.gpu_gate_up_s,
                        self.expert_pool.gpu_down_w,
                        self.expert_pool.gpu_down_s,
                        t_slots,
                        topk_w[t_i],
                    ).clone()
                )
            routed_out = torch.stack(routed_list, dim=0)
        else:
            # Prefill / batched path: unique active experts -> LRU fetch -> per-expert FP8 GEMM
            routed_out = torch.zeros_like(x)
            flat_eids = topk_idx.unique().tolist()
            slot_ids = self.expert_pool.fetch_experts(self.layer_idx, flat_eids)
            eid_to_slot = dict(zip(flat_eids, slot_ids.tolist()))
            for eid in flat_eids:
                mask = topk_idx == eid
                tok_pos, k_pos = torch.where(mask)
                slot = eid_to_slot[eid]
                y_e = fp8_expert_prefill_gemm(
                    x[tok_pos],
                    self.expert_pool.gpu_gate_up_w[slot],
                    self.expert_pool.gpu_gate_up_s[slot],
                    self.expert_pool.gpu_down_w[slot],
                    self.expert_pool.gpu_down_s[slot],
                    block_size=self.block_size,
                )
                routed_out.index_add_(0, tok_pos, (y_e * topk_w[tok_pos, k_pos, None]).to(routed_out.dtype))

        return (routed_out + shared_out).view(B, S, H)
