"""Stage 3 & 4 Core: Segmented Per-Layer CUDA Graph Decode Runner + Single-Graph MTP Drafter.

V2 Optimizations:
- Zero-copy QSA GQA (`enable_gqa=True`) eliminating 320 MiB/tok D2D `repeat_interleave` copies across 10 QSA layers.
- Hoisted QSA causal mask & RoPE cos/sin computed ONCE in `embed_graph` / `embed2_graph` (reused by all 10 QSA layers).
- Fused Triton 1+w RMSNorm & 4-stream Hyper-Connection mix/inject kernels inside CUDA Graphs.
- Batched 2-token FP8 MoE kernel (`fused_fp8_moe_decode_mtok`) in 2-pos MTP verification (halving MoE launches/layer).
- True GPU-overlapped PLE prefetch in decode (kicked right after `seg_a_graphs[0].replay()` before sync).
- Pre-allocated Pinned staging buffers for 1-pos & 2-pos miss slot updates (zero CPU tensor allocations).
- `MTPGraphRunner`: captures native 1-layer Qwen4 MTP drafter (all 256 FP8 experts GPU-resident) into single
  unsegmented 1-tok (reject) & 2-tok (accept) CUDA Graphs (1.09-1.18 ms vs ~7 ms Eager!).
"""

from __future__ import annotations

import math
import time
import torch
import torch.nn.functional as F

from qwen4_engine.engine import Qwen4SingleGPUEngine
from qwen4_engine.kernels.fp8_moe import (
    FP8MoEWorkspace,
    fused_fp8_moe_decode_1tok,
    fused_fp8_moe_decode_mtok,
)
from qwen4_engine.kernels.fused_ops import triton_hc_inject_add_4stream
from qwen4_engine.layers.primitives import HAS_FLA, EngineStepState, apply_rotary_pos_emb, l2norm

if HAS_FLA:
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule as _fla_recurrent_gdn


class SegmentedCUDAGraphRunner:
    """Captures and replays per-layer (Segment A + Segment B) CUDA Graphs for batch=1 & 2-pos MTP verify."""

    def __init__(self, engine: Qwen4SingleGPUEngine, max_seq_len: int = 2048):
        self.engine = engine
        self.cfg = engine.cfg
        self.device = engine.device
        self.max_seq_len = max_seq_len
        self.L = self.cfg.num_hidden_layers
        self.H = self.cfg.hidden_size
        self.HC = self.cfg.hc_count
        self.K = self.cfg.num_experts_per_tok
        self.rot_dim = int(self.cfg.head_dim * self.cfg.partial_rotary_factor)

        # Static 1-pos activation & routing buffers (fixed GPU addresses for Graph capture!)
        self.static_tok_id = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.static_pos_id = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.static_hidden = torch.zeros((1, 1, self.HC * self.H), dtype=torch.bfloat16, device=self.device)
        self.static_ple_emb = torch.zeros((1, 1, self.cfg.ple_embed_dim), dtype=torch.bfloat16, device=self.device)
        self.static_mlp_in = torch.zeros((self.H,), dtype=torch.bfloat16, device=self.device)
        self.static_shared_out = torch.zeros((self.H,), dtype=torch.bfloat16, device=self.device)
        self.static_mlp_inject = torch.zeros((1, 1, self.HC), dtype=torch.bfloat16, device=self.device)
        self.static_topk_w = torch.zeros((self.K,), dtype=torch.float32, device=self.device)
        self.static_topk_idx = torch.zeros((self.K,), dtype=torch.int32, device=self.device)
        self.static_slot_ids = torch.zeros((self.K,), dtype=torch.int32, device=self.device)
        self.static_logits = torch.zeros((1, self.cfg.vocab_size), dtype=torch.bfloat16, device=self.device)
        self.static_next_tok = torch.zeros((1,), dtype=torch.long, device=self.device)

        # Hoisted per-step QSA mask & RoPE slices (computed ONCE in embed_graph, reused by all 10 QSA layers!)
        self.static_cos1 = torch.zeros((1, 1, self.rot_dim), dtype=torch.bfloat16, device=self.device)
        self.static_sin1 = torch.zeros((1, 1, self.rot_dim), dtype=torch.bfloat16, device=self.device)
        self.static_qsa_mask1 = torch.zeros((1, 1, 1, max_seq_len), dtype=torch.bfloat16, device=self.device)

        # Tiny 64-byte Pinned Host readback buffer (8 int32 slots + 8 int32 eids = 64 bytes/layer!)
        self.host_readback = torch.empty((2, self.K), dtype=torch.int32, pin_memory=True)
        self.gpu_readback = torch.empty((2, self.K), dtype=torch.int32, device=self.device)
        self.host_slot_push = torch.empty((self.K,), dtype=torch.int32, pin_memory=True)

        # Static GDN states (30 linear_attention layers)
        conv_dim = (
            self.cfg.linear_num_key_heads * self.cfg.linear_key_head_dim * 2
            + self.cfg.linear_num_value_heads * self.cfg.linear_value_head_dim
        )
        self.gdn_conv: dict[int, torch.Tensor] = {}
        self.gdn_rec: dict[int, torch.Tensor] = {}
        # Static QSA KV caches (10 full_attention layers)
        self.qsa_k: dict[int, torch.Tensor] = {}
        self.qsa_v: dict[int, torch.Tensor] = {}
        self.static_kv_arange = torch.arange(max_seq_len, device=self.device, dtype=torch.long).view(1, 1, 1, -1)

        for i in range(self.L):
            if self.cfg.layer_types[i] == "linear_attention":
                self.gdn_conv[i] = torch.zeros(
                    (1, conv_dim, self.cfg.linear_conv_kernel_dim), dtype=torch.bfloat16, device=self.device
                )
                self.gdn_rec[i] = torch.zeros(
                    (1, self.cfg.linear_num_value_heads, self.cfg.linear_key_head_dim, self.cfg.linear_value_head_dim),
                    dtype=torch.float32,
                    device=self.device,
                )
            else:
                self.qsa_k[i] = torch.zeros(
                    (1, self.cfg.num_key_value_heads, max_seq_len, self.cfg.head_dim),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                self.qsa_v[i] = torch.zeros(
                    (1, self.cfg.num_key_value_heads, max_seq_len, self.cfg.head_dim),
                    dtype=torch.bfloat16,
                    device=self.device,
                )

        # Static PLE conv state for layer 1
        ple_conv_len = (self.cfg.ple_conv_kernel_size - 1) * self.cfg.ngram_size
        self.static_ple_conv = torch.zeros((1, self.HC * self.H, ple_conv_len), dtype=torch.bfloat16, device=self.device)
        self.moe_ws = FP8MoEWorkspace(self.K, self.cfg.moe_intermediate_size, self.H, device=str(self.device), max_tokens=1)

        # Static buffers for 2-position MTP Segmented CUDA Graph verification (Stage 4!)
        self.static_tok2_ids = torch.zeros((1, 2), dtype=torch.long, device=self.device)
        self.static_pos2_ids = torch.zeros((1, 2), dtype=torch.long, device=self.device)
        self.static_h2 = torch.zeros((1, 2, self.HC * self.H), dtype=torch.bfloat16, device=self.device)
        self.static_ple2_emb = torch.zeros((1, 2, self.cfg.ple_embed_dim), dtype=torch.bfloat16, device=self.device)
        self.static_mlp2_in = torch.zeros((2, self.H), dtype=torch.bfloat16, device=self.device)
        self.static_shared2_out = torch.zeros((2, self.H), dtype=torch.bfloat16, device=self.device)
        self.static_mlp2_inject = torch.zeros((1, 2, self.HC), dtype=torch.bfloat16, device=self.device)
        self.static_topk2_w = torch.zeros((2, self.K), dtype=torch.float32, device=self.device)
        self.static_slot2_ids = torch.zeros((2, self.K), dtype=torch.int32, device=self.device)
        self.static_cos2 = torch.zeros((1, 2, self.rot_dim), dtype=torch.bfloat16, device=self.device)
        self.static_sin2 = torch.zeros((1, 2, self.rot_dim), dtype=torch.bfloat16, device=self.device)
        self.static_qsa_mask2 = torch.zeros((1, 1, 2, max_seq_len), dtype=torch.bfloat16, device=self.device)
        self.gpu_readback2 = torch.empty((4, self.K), dtype=torch.int32, device=self.device)
        self.host_readback2 = torch.empty((4, self.K), dtype=torch.int32, pin_memory=True)
        self.host_slot2_push = torch.empty((2, self.K), dtype=torch.int32, pin_memory=True)
        self.static_logits2 = torch.zeros((2, self.cfg.vocab_size), dtype=torch.bfloat16, device=self.device)
        self.static_next2_toks = torch.zeros((2,), dtype=torch.long, device=self.device)
        self.moe_ws2 = FP8MoEWorkspace(self.K, self.cfg.moe_intermediate_size, self.H, device=str(self.device), max_tokens=2)

        # Mid-step (post-pos0) static snapshot buffers for ZERO-ALLOCATION MTP rollback inside Graph!
        self.snap_gdn_conv: dict[int, torch.Tensor] = {i: torch.empty_like(b) for i, b in self.gdn_conv.items()}
        self.snap_gdn_rec: dict[int, torch.Tensor] = {i: torch.empty_like(b) for i, b in self.gdn_rec.items()}
        self.snap_ple_conv = torch.empty_like(self.static_ple_conv)

        # Precompute RoPE table for fast GPU index inside Graph
        cos_all, sin_all = self.engine.rotary_emb(
            self.static_hidden[:, :, : self.H],
            torch.arange(max_seq_len, device=self.device, dtype=torch.long).unsqueeze(0),
        )
        self.rope_cos = cos_all[0].contiguous()  # [max_seq_len, rot_dim]
        self.rope_sin = sin_all[0].contiguous()

        self.embed_graph: torch.cuda.CUDAGraph | None = None
        self.seg_a_graphs: list[torch.cuda.CUDAGraph] = []
        self.seg_b_graphs: list[torch.cuda.CUDAGraph] = []
        self.head_graph: torch.cuda.CUDAGraph | None = None
        self.embed2_graph: torch.cuda.CUDAGraph | None = None
        self.seg2_a_graphs: list[torch.cuda.CUDAGraph] = []
        self.seg2_b_graphs: list[torch.cuda.CUDAGraph] = []
        self.head2_graph: torch.cuda.CUDAGraph | None = None
        self._captured = False
        self._captured2 = False
        self.bytes_readback_per_layer = 2 * self.K * 4  # 64 bytes

    def _run_gdn_1tok_inplace(self, layer_idx: int, x: torch.Tensor) -> torch.Tensor:
        """Graph-safe 1-token GDN step updating self.gdn_conv[L] and self.gdn_rec[L] in-place."""
        mod = self.engine.layers[layer_idx].linear_attn
        qkv = mod.in_proj_qkv(x).transpose(1, 2)  # [1, conv_dim, 1]
        z = mod.in_proj_z(x).view(1, 1, mod.num_v_heads, mod.head_v_dim)
        b = mod.in_proj_b(x)
        a = mod.in_proj_a(x)

        conv_buf = self.gdn_conv[layer_idx]
        conv_cat = torch.cat([conv_buf[:, :, 1:], qkv], dim=-1)
        conv_buf.copy_(conv_cat)
        qkv_c = F.silu(F.conv1d(conv_buf, mod.conv1d.weight, padding=0, groups=mod.conv_dim)).transpose(1, 2)

        q, k, v = torch.split(qkv_c, [mod.key_dim, mod.key_dim, mod.value_dim], dim=-1)
        if mod.use_fla and HAS_FLA:
            q_g = q.view(1, 1, mod.num_k_heads, mod.head_k_dim)
            k_g = k.view(1, 1, mod.num_k_heads, mod.head_k_dim)
            v_g = v.view(1, 1, mod.num_v_heads, mod.head_v_dim)
            beta_g = b.sigmoid()
            g_g = -mod.A_log.float().exp() * F.softplus(a.float() + mod.dt_bias.float())
            out, new_rec = _fla_recurrent_gdn(
                q_g, k_g, v_g, g=g_g, beta=beta_g,
                initial_state=self.gdn_rec[layer_idx],
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            self.gdn_rec[layer_idx].copy_(new_rec)
            out = mod.norm(out.reshape(-1, mod.head_v_dim), z.reshape(-1, mod.head_v_dim)).view(1, 1, -1)
            return mod.out_proj(out)

        q = q.view(1, mod.num_k_heads, mod.head_k_dim).repeat_interleave(mod.num_v_heads // mod.num_k_heads, dim=1).float()
        k = k.view(1, mod.num_k_heads, mod.head_k_dim).repeat_interleave(mod.num_v_heads // mod.num_k_heads, dim=1).float()
        v = v.view(1, mod.num_v_heads, mod.head_v_dim).float()
        q = l2norm(q, dim=-1, eps=1e-6) / (mod.head_k_dim**0.5)
        k = l2norm(k, dim=-1, eps=1e-6)
        beta = b.sigmoid().view(1, mod.num_v_heads, 1).float()
        decay = (-mod.A_log.float().exp() * F.softplus(a.float() + mod.dt_bias.float())).exp().view(1, mod.num_v_heads, 1, 1)

        rec = self.gdn_rec[layer_idx]
        rec.mul_(decay)
        kv_mem = (rec * k.unsqueeze(-1)).sum(dim=-2)
        delta = (v - kv_mem) * beta
        rec.add_(k.unsqueeze(-1) * delta.unsqueeze(-2))
        out = (rec * q.unsqueeze(-1)).sum(dim=-2).to(x.dtype)
        out = mod.norm(out.reshape(-1, mod.head_v_dim), z.reshape(-1, mod.head_v_dim)).view(1, 1, -1)
        return mod.out_proj(out)

    def _run_qsa_1tok_inplace(self, layer_idx: int, x: torch.Tensor) -> torch.Tensor:
        """Graph-safe 1-token QSA step with zero-copy GQA (`enable_gqa=True`) and hoisted mask/RoPE."""
        mod = self.engine.layers[layer_idx].self_attn
        q_raw, gate = torch.chunk(mod.q_proj(x).view(1, 1, mod.num_heads, mod.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(1, 1, -1)
        q = mod.q_norm(q_raw).transpose(1, 2)  # [1, 16, 1, 256]
        k = mod.k_norm(mod.k_proj(x).view(1, 1, mod.num_kv_heads, mod.head_dim)).transpose(1, 2)  # [1, 2, 1, 256]
        v = mod.v_proj(x).view(1, 1, mod.num_kv_heads, mod.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, self.static_cos1, self.static_sin1, unsqueeze_dim=1)

        pos = self.static_pos_id[0, 0]
        idx_sc = pos.view(1, 1, 1, 1).expand(1, mod.num_kv_heads, 1, mod.head_dim)
        self.qsa_k[layer_idx].scatter_(2, idx_sc, k)
        self.qsa_v[layer_idx].scatter_(2, idx_sc, v)

        # Native zero-copy GQA (eliminates 32 MiB/layer = 320 MiB/tok repeat_interleave D2D copies!)
        out = F.scaled_dot_product_attention(
            q,
            self.qsa_k[layer_idx],
            self.qsa_v[layer_idx],
            attn_mask=self.static_qsa_mask1,
            scale=mod.scaling,
            enable_gqa=True,
        )
        out = out.transpose(1, 2).reshape(1, 1, -1) * torch.sigmoid(gate)
        return mod.o_proj(out)

    def _run_ple_1tok_inplace(self, layer_idx: int) -> None:
        ple = self.engine.layers[layer_idx].ple
        key_normed = ple.norm_key(ple.key_proj(self.static_ple_emb)).unflatten(-1, (ple.hc_count, ple.hidden_size))
        value = ple.value_proj(self.static_ple_emb)
        query_normed = ple.norm_query(self.static_hidden).unflatten(-1, (ple.hc_count, ple.hidden_size))
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(ple.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_flat = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
        gated_normed = ple.norm_conv(gated_flat)

        x_c = gated_normed.transpose(1, 2)
        x_cat = torch.cat([self.static_ple_conv, x_c], dim=-1)
        self.static_ple_conv.copy_(x_cat[:, :, -ple.short_conv_state_len :])
        w = ple.conv1d.weight
        conv_out = F.conv1d(x_cat, w, padding=0, groups=w.shape[0], dilation=ple.conv_dilation)
        self.static_hidden.add_(gated_flat + F.silu(conv_out).transpose(1, 2))

    def _embed_body_1tok(self):
        self.static_hidden.copy_(self.engine.embed_tokens(self.static_tok_id).repeat(1, 1, self.HC))
        pos = self.static_pos_id[0, 0]
        self.static_cos1.copy_(self.rope_cos.index_select(0, pos.view(1)).unsqueeze(0))
        self.static_sin1.copy_(self.rope_sin.index_select(0, pos.view(1)).unsqueeze(0))
        self.static_qsa_mask1.copy_(torch.where(self.static_kv_arange <= pos, 0.0, float("-inf")).to(torch.bfloat16))

    def _seg_a_body(self, layer_idx: int):
        layer = self.engine.layers[layer_idx]
        if layer.ple is not None:
            self._run_ple_1tok_inplace(layer_idx)

        mixed, _, inject = layer.attn_hyper_connection(self.static_hidden)
        if layer.layer_type == "linear_attention":
            attn_out = self._run_gdn_1tok_inplace(layer_idx, mixed)
        else:
            attn_out = self._run_qsa_1tok_inplace(layer_idx, mixed)
        triton_hc_inject_add_4stream(self.static_hidden, attn_out, inject, inplace=True)

        mixed_m, _, inject_m = layer.mlp_hyper_connection(self.static_hidden)
        self.static_mlp_in.copy_(mixed_m[0, 0])
        self.static_mlp_inject.copy_(inject_m)

        mlp = layer.mlp
        x = self.static_mlp_in.unsqueeze(0)
        sh_inter = F.silu(mlp.shared_gate_proj(x)) * mlp.shared_up_proj(x)
        self.static_shared_out.copy_((F.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_down_proj(sh_inter))[0])

        logits = mlp.gate(x)
        probs = F.softmax(logits.float(), dim=-1)
        topk_w, topk_idx = torch.topk(probs, self.K, dim=-1)
        if mlp.norm_topk_prob:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        self.static_topk_w.copy_(topk_w[0])
        eids_i32 = topk_idx[0].to(torch.int32)
        self.static_topk_idx.copy_(eids_i32)

        slots = self.engine.expert_pool.gpu_slot_table[layer_idx].index_select(0, topk_idx[0])
        self.static_slot_ids.copy_(slots)
        self.gpu_readback[0].copy_(slots)
        self.gpu_readback[1].copy_(eids_i32)
        self.host_readback.copy_(self.gpu_readback, non_blocking=True)

    def _seg_b_body(self, layer_idx: int):
        pool = self.engine.expert_pool
        routed = fused_fp8_moe_decode_1tok(
            self.static_mlp_in,
            pool.gpu_gate_up_w,
            pool.gpu_gate_up_s,
            pool.gpu_down_w,
            pool.gpu_down_s,
            self.static_slot_ids,
            self.static_topk_w,
            ws=self.moe_ws,
        )
        mlp_out = (routed + self.static_shared_out).view(1, 1, self.H)
        triton_hc_inject_add_4stream(self.static_hidden, mlp_out, self.static_mlp_inject, inplace=True)

    @torch.inference_mode()
    def capture(self):
        """Captures Embed + 40x(Segment A + Segment B) + Head CUDA Graphs."""
        if self._captured:
            return
        t0 = time.perf_counter()
        self.static_slot_ids.copy_(torch.arange(self.K, dtype=torch.int32, device=self.device))

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            self._embed_body_1tok()
            for i in range(self.L):
                self._seg_a_body(i)
                self.static_slot_ids.copy_(torch.arange(self.K, dtype=torch.int32, device=self.device))
                self._seg_b_body(i)
            mixed_f = self.engine.hyper_connection_mixer(self.static_hidden)
            self.static_logits.copy_(self.engine.lm_head(mixed_f)[:, 0, :])
            self.static_next_tok.copy_(self.static_logits[0].argmax().view(1))
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize()

        self.embed_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.embed_graph):
            self._embed_body_1tok()

        self.seg_a_graphs = []
        self.seg_b_graphs = []
        for i in range(self.L):
            ga = torch.cuda.CUDAGraph()
            with torch.cuda.graph(ga):
                self._seg_a_body(i)
            self.seg_a_graphs.append(ga)

            gb = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gb):
                self._seg_b_body(i)
            self.seg_b_graphs.append(gb)

        self.head_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.head_graph):
            mixed_f = self.engine.hyper_connection_mixer(self.static_hidden)
            self.static_logits.copy_(self.engine.lm_head(mixed_f)[:, 0, :])
            self.static_next_tok.copy_(self.static_logits[0].argmax().view(1))

        torch.cuda.synchronize()
        self._captured = True
        print(f"[graph_runner] Captured {2*self.L + 2} segmented CUDA Graphs in {time.perf_counter()-t0:.2f}s.", flush=True)

    @torch.inference_mode()
    def sync_from_prefill_state(self, state: EngineStepState):
        if not (0 <= state.seq_len < self.max_seq_len):
            raise ValueError(
                f"sync_from_prefill_state seq_len={state.seq_len} out of bounds for max_seq_len={self.max_seq_len}"
            )
        for i, buf in self.gdn_conv.items():
            buf.copy_(state.gdn_conv[i])
        for i, buf in self.gdn_rec.items():
            buf.copy_(state.gdn_recurrent[i])
        for i, k_buf in self.qsa_k.items():
            k_src = state.qsa_k[i]
            v_src = state.qsa_v[i]
            sl = k_src.shape[2]
            k_buf[:, :, :sl, :].copy_(k_src)
            self.qsa_v[i][:, :, :sl, :].copy_(v_src)
        if state.ple_conv_state is not None:
            self.static_ple_conv.copy_(state.ple_conv_state)

    @torch.inference_mode()
    def decode_step(self, token_id: int, pos: int, ple_ctx_cpu: torch.Tensor) -> tuple[int, torch.Tensor]:
        """Executes ONE full 40-layer decode step via Segmented CUDA Graphs + 64B hit/miss check."""
        assert self._captured, "Call capture() before decode_step()"
        if not (0 <= pos < self.max_seq_len):
            raise ValueError(
                f"decode_step pos={pos} out of bounds for CUDA Graph max_seq_len={self.max_seq_len}; "
                "fall back to eager engine or increase max_seq_len"
            )
        torch.cuda.nvtx.range_push("Graph_decode_step")
        tok_cpu = torch.tensor([[token_id]], dtype=torch.long)

        # Launch Embed + Layer 0 Seg A on GPU first, then run CPU PLE gather + copy_stream H2D concurrently!
        self.static_tok_id.fill_(token_id)
        self.static_pos_id.fill_(pos)
        self.embed_graph.replay()

        pool = self.engine.expert_pool
        cur_stream = torch.cuda.current_stream(self.device)
        new_ple_ctx = None

        for i in range(self.L):
            if i == 1:
                ple_emb = self.engine.ple_prefetcher.consume_prefetched()
                self.static_ple_emb.copy_(ple_emb)

            self.seg_a_graphs[i].replay()
            if i == 0:
                # Overlap CPU PLE gather + copy_stream H2D while GPU executes Layer 0 Segment A!
                new_ple_ctx = self.engine.ple_prefetcher.prefetch_async(tok_cpu, ple_ctx_cpu)
            cur_stream.synchronize()

            slots_list = self.host_readback[0].tolist()
            eids_list = self.host_readback[1].tolist()

            if -1 not in slots_list:
                for eid in eids_list:
                    pool._lru.move_to_end((i, eid))
                pool.hits += self.K
            else:
                updated_slots = pool.fetch_experts(i, eids_list)
                self.static_slot_ids.copy_(updated_slots)

            self.seg_b_graphs[i].replay()

        self.head_graph.replay()
        next_tok = int(self.static_next_tok.item())
        torch.cuda.nvtx.range_pop()
        return next_tok, new_ple_ctx

    # ==================== Stage 4: 2-Position MTP Segmented CUDA Graph + Exact Rollback ====================

    def _embed_body_2tok(self):
        self.static_h2.copy_(self.engine.embed_tokens(self.static_tok2_ids).repeat(1, 1, self.HC))
        pos2 = self.static_pos2_ids[0]
        self.static_cos2.copy_(self.rope_cos.index_select(0, pos2).unsqueeze(0))
        self.static_sin2.copy_(self.rope_sin.index_select(0, pos2).unsqueeze(0))
        self.static_qsa_mask2.copy_(
            torch.where(self.static_kv_arange <= pos2.view(1, 1, 2, 1), 0.0, float("-inf")).to(torch.bfloat16)
        )

    def _run_gdn_2tok_inplace_with_snap(self, layer_idx: int, x: torch.Tensor) -> torch.Tensor:
        mod = self.engine.layers[layer_idx].linear_attn
        qkv_all = mod.in_proj_qkv(x).transpose(1, 2)
        z_all = mod.in_proj_z(x).view(1, 2, mod.num_v_heads, mod.head_v_dim)
        b_all = mod.in_proj_b(x)
        a_all = mod.in_proj_a(x)

        outs = []
        conv_buf = self.gdn_conv[layer_idx]
        rec_buf = self.gdn_rec[layer_idx]
        for t in range(2):
            conv_cat = torch.cat([conv_buf[:, :, 1:], qkv_all[:, :, t : t + 1]], dim=-1)
            conv_buf.copy_(conv_cat)
            qkv_c = F.silu(F.conv1d(conv_buf, mod.conv1d.weight, padding=0, groups=mod.conv_dim)).transpose(1, 2)
            q, k, v = torch.split(qkv_c, [mod.key_dim, mod.key_dim, mod.value_dim], dim=-1)
            if mod.use_fla and HAS_FLA:
                q_g = q.view(1, 1, mod.num_k_heads, mod.head_k_dim)
                k_g = k.view(1, 1, mod.num_k_heads, mod.head_k_dim)
                v_g = v.view(1, 1, mod.num_v_heads, mod.head_v_dim)
                beta_g = b_all[:, t : t + 1, :].sigmoid()
                g_g = -mod.A_log.float().exp() * F.softplus(a_all[:, t : t + 1, :].float() + mod.dt_bias.float())
                out_t, new_rec = _fla_recurrent_gdn(
                    q_g, k_g, v_g, g=g_g, beta=beta_g,
                    initial_state=rec_buf, output_final_state=True, use_qk_l2norm_in_kernel=True,
                )
                rec_buf.copy_(new_rec)
            else:
                q_f = q.view(1, mod.num_k_heads, mod.head_k_dim).repeat_interleave(mod.num_v_heads // mod.num_k_heads, dim=1).float()
                k_f = k.view(1, mod.num_k_heads, mod.head_k_dim).repeat_interleave(mod.num_v_heads // mod.num_k_heads, dim=1).float()
                v_f = v.view(1, mod.num_v_heads, mod.head_v_dim).float()
                q_f = l2norm(q_f, dim=-1, eps=1e-6) / (mod.head_k_dim**0.5)
                k_f = l2norm(k_f, dim=-1, eps=1e-6)
                beta_f = b_all[:, t, :].sigmoid().view(1, mod.num_v_heads, 1).float()
                decay_f = (-mod.A_log.float().exp() * F.softplus(a_all[:, t, :].float() + mod.dt_bias.float())).exp().view(1, mod.num_v_heads, 1, 1)
                rec_buf.mul_(decay_f)
                kv_mem = (rec_buf * k_f.unsqueeze(-1)).sum(dim=-2)
                rec_buf.add_(k_f.unsqueeze(-1) * ((v_f - kv_mem) * beta_f).unsqueeze(-2))
                out_t = (rec_buf * q_f.unsqueeze(-1)).sum(dim=-2).to(x.dtype)
            if t == 0:
                self.snap_gdn_conv[layer_idx].copy_(conv_buf)
                self.snap_gdn_rec[layer_idx].copy_(rec_buf)
            outs.append(out_t.view(1, 1, mod.num_v_heads, mod.head_v_dim))

        out = torch.cat(outs, dim=1)
        out = mod.norm(out.reshape(-1, mod.head_v_dim), z_all.reshape(-1, mod.head_v_dim)).view(1, 2, -1)
        return mod.out_proj(out)

    def _run_qsa_2tok_inplace(self, layer_idx: int, x: torch.Tensor) -> torch.Tensor:
        mod = self.engine.layers[layer_idx].self_attn
        q_raw, gate = torch.chunk(mod.q_proj(x).view(1, 2, mod.num_heads, mod.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(1, 2, -1)
        q = mod.q_norm(q_raw).transpose(1, 2)
        k = mod.k_norm(mod.k_proj(x).view(1, 2, mod.num_kv_heads, mod.head_dim)).transpose(1, 2)
        v = mod.v_proj(x).view(1, 2, mod.num_kv_heads, mod.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, self.static_cos2, self.static_sin2, unsqueeze_dim=1)

        pos2 = self.static_pos2_ids[0]
        idx_sc = pos2.view(1, 1, 2, 1).expand(1, mod.num_kv_heads, 2, mod.head_dim)
        self.qsa_k[layer_idx].scatter_(2, idx_sc, k)
        self.qsa_v[layer_idx].scatter_(2, idx_sc, v)

        out = F.scaled_dot_product_attention(
            q,
            self.qsa_k[layer_idx],
            self.qsa_v[layer_idx],
            attn_mask=self.static_qsa_mask2,
            scale=mod.scaling,
            enable_gqa=True,
        )
        out = out.transpose(1, 2).reshape(1, 2, -1) * torch.sigmoid(gate)
        return mod.o_proj(out)

    def _run_ple_2tok_inplace_with_snap(self, layer_idx: int) -> None:
        ple = self.engine.layers[layer_idx].ple
        key_normed = ple.norm_key(ple.key_proj(self.static_ple2_emb)).unflatten(-1, (ple.hc_count, ple.hidden_size))
        value = ple.value_proj(self.static_ple2_emb)
        query_normed = ple.norm_query(self.static_h2).unflatten(-1, (ple.hc_count, ple.hidden_size))
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(ple.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_flat = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
        gated_normed = ple.norm_conv(gated_flat)

        x_c = gated_normed.transpose(1, 2)
        x_cat = torch.cat([self.static_ple_conv, x_c], dim=-1)
        self.snap_ple_conv.copy_(x_cat[:, :, :-1][:, :, -ple.short_conv_state_len :])
        self.static_ple_conv.copy_(x_cat[:, :, -ple.short_conv_state_len :])
        w = ple.conv1d.weight
        conv_out = F.conv1d(x_cat, w, padding=0, groups=w.shape[0], dilation=ple.conv_dilation)
        self.static_h2.add_(gated_flat + F.silu(conv_out).transpose(1, 2))

    def _seg2_a_body(self, layer_idx: int):
        layer = self.engine.layers[layer_idx]
        if layer.ple is not None:
            self._run_ple_2tok_inplace_with_snap(layer_idx)

        mixed, _, inject = layer.attn_hyper_connection(self.static_h2)
        if layer.layer_type == "linear_attention":
            attn_out = self._run_gdn_2tok_inplace_with_snap(layer_idx, mixed)
        else:
            attn_out = self._run_qsa_2tok_inplace(layer_idx, mixed)
        triton_hc_inject_add_4stream(self.static_h2, attn_out, inject, inplace=True)

        mixed_m, _, inject_m = layer.mlp_hyper_connection(self.static_h2)
        self.static_mlp2_in.copy_(mixed_m[0])
        self.static_mlp2_inject.copy_(inject_m)

        mlp = layer.mlp
        x = self.static_mlp2_in
        sh_inter = F.silu(mlp.shared_gate_proj(x)) * mlp.shared_up_proj(x)
        self.static_shared2_out.copy_(F.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_down_proj(sh_inter))

        logits = mlp.gate(x)
        probs = F.softmax(logits.float(), dim=-1)
        topk_w, topk_idx = torch.topk(probs, self.K, dim=-1)
        if mlp.norm_topk_prob:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        self.static_topk2_w.copy_(topk_w)
        eids_i32 = topk_idx.to(torch.int32)
        slots0 = self.engine.expert_pool.gpu_slot_table[layer_idx].index_select(0, topk_idx[0])
        slots1 = self.engine.expert_pool.gpu_slot_table[layer_idx].index_select(0, topk_idx[1])
        self.static_slot2_ids[0].copy_(slots0)
        self.static_slot2_ids[1].copy_(slots1)
        self.gpu_readback2[0].copy_(slots0)
        self.gpu_readback2[1].copy_(slots1)
        self.gpu_readback2[2].copy_(eids_i32[0])
        self.gpu_readback2[3].copy_(eids_i32[1])
        self.host_readback2.copy_(self.gpu_readback2, non_blocking=True)

    def _seg2_b_body(self, layer_idx: int):
        pool = self.engine.expert_pool
        routed = fused_fp8_moe_decode_mtok(
            self.static_mlp2_in,
            pool.gpu_gate_up_w,
            pool.gpu_gate_up_s,
            pool.gpu_down_w,
            pool.gpu_down_s,
            self.static_slot2_ids,
            self.static_topk2_w,
            ws=self.moe_ws2,
        )
        mlp_out = (routed + self.static_shared2_out).view(1, 2, self.H)
        triton_hc_inject_add_4stream(self.static_h2, mlp_out, self.static_mlp2_inject, inplace=True)

    @torch.inference_mode()
    def capture_2pos(self):
        if self._captured2:
            return
        t0 = time.perf_counter()
        self.static_slot2_ids[0].copy_(torch.arange(self.K, dtype=torch.int32, device=self.device))
        self.static_slot2_ids[1].copy_(torch.arange(self.K, dtype=torch.int32, device=self.device))
        self.static_pos2_ids[0, 0] = 0
        self.static_pos2_ids[0, 1] = 1

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            self._embed_body_2tok()
            for i in range(self.L):
                self._seg2_a_body(i)
                self.static_slot2_ids[0].copy_(torch.arange(self.K, dtype=torch.int32, device=self.device))
                self.static_slot2_ids[1].copy_(torch.arange(self.K, dtype=torch.int32, device=self.device))
                self._seg2_b_body(i)
            mixed_f = self.engine.hyper_connection_mixer(self.static_h2)
            logits2 = self.engine.lm_head(mixed_f)[0]
            self.static_logits2.copy_(logits2)
            self.static_next2_toks.copy_(logits2.argmax(dim=-1))
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize()

        self.embed2_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.embed2_graph):
            self._embed_body_2tok()

        self.seg2_a_graphs = []
        self.seg2_b_graphs = []
        for i in range(self.L):
            ga = torch.cuda.CUDAGraph()
            with torch.cuda.graph(ga):
                self._seg2_a_body(i)
            self.seg2_a_graphs.append(ga)
            gb = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gb):
                self._seg2_b_body(i)
            self.seg2_b_graphs.append(gb)

        self.head2_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.head2_graph):
            mixed_f = self.engine.hyper_connection_mixer(self.static_h2)
            logits2 = self.engine.lm_head(mixed_f)[0]
            self.static_logits2.copy_(logits2)
            self.static_next2_toks.copy_(logits2.argmax(dim=-1))

        torch.cuda.synchronize()
        self._captured2 = True
        print(f"[graph_runner] Captured {2*self.L + 2} 2-pos MTP verification CUDA Graphs in {time.perf_counter()-t0:.2f}s.", flush=True)

    @torch.inference_mode()
    def rollback_to_pos0(self):
        for i, buf in self.gdn_conv.items():
            buf.copy_(self.snap_gdn_conv[i])
        for i, buf in self.gdn_rec.items():
            buf.copy_(self.snap_gdn_rec[i])
        self.static_ple_conv.copy_(self.snap_ple_conv)

    @torch.inference_mode()
    def verify_2pos_step(
        self, tok0: int, tok1: int, pos0: int, ple_ctx_cpu: torch.Tensor
    ) -> tuple[int, int, torch.Tensor, torch.Tensor]:
        """Executes ONE 2-position target verification pass inside Segmented CUDA Graphs!
        Returns (v0, v1, static_h2 [1,2,8192] view, new_ple_ctx_after_2tok).
        """
        assert self._captured2, "Call capture_2pos() first"
        if not (0 <= pos0 and pos0 + 1 < self.max_seq_len):
            raise ValueError(
                f"verify_2pos_step pos0={pos0} (needs pos0+1={pos0 + 1}) out of bounds for CUDA Graph "
                f"max_seq_len={self.max_seq_len}; fall back to 1-pos decode or eager engine"
            )
        torch.cuda.nvtx.range_push("Graph_2pos_MTP_verify")
        tok2_cpu = torch.tensor([[tok0, tok1]], dtype=torch.long)

        self.static_tok2_ids[0, 0] = tok0
        self.static_tok2_ids[0, 1] = tok1
        self.static_pos2_ids[0, 0] = pos0
        self.static_pos2_ids[0, 1] = pos0 + 1
        self.embed2_graph.replay()

        pool = self.engine.expert_pool
        cur_stream = torch.cuda.current_stream(self.device)
        new_ple_ctx = None

        for i in range(self.L):
            if i == 1:
                self.static_ple2_emb.copy_(self.engine.ple_prefetcher.consume_prefetched())

            self.seg2_a_graphs[i].replay()
            if i == 0:
                new_ple_ctx = self.engine.ple_prefetcher.prefetch_async(tok2_cpu, ple_ctx_cpu)
            cur_stream.synchronize()

            s0 = self.host_readback2[0].tolist()
            s1 = self.host_readback2[1].tolist()
            e0 = self.host_readback2[2].tolist()
            e1 = self.host_readback2[3].tolist()

            if (-1 not in s0) and (-1 not in s1):
                for eid in e0:
                    pool._lru.move_to_end((i, eid))
                for eid in e1:
                    pool._lru.move_to_end((i, eid))
                pool.hits += 2 * self.K
            else:
                uniq = list(dict.fromkeys(e0 + e1))
                u_slots = pool.fetch_experts(i, uniq).tolist()
                mp = dict(zip(uniq, u_slots))
                for k_i, e in enumerate(e0):
                    self.host_slot2_push[0, k_i] = mp[e]
                for k_i, e in enumerate(e1):
                    self.host_slot2_push[1, k_i] = mp[e]
                self.static_slot2_ids.copy_(self.host_slot2_push, non_blocking=True)

            self.seg2_b_graphs[i].replay()

        self.head2_graph.replay()
        v0 = int(self.static_next2_toks[0].item())
        v1 = int(self.static_next2_toks[1].item())
        torch.cuda.nvtx.range_pop()
        return v0, v1, self.static_h2, new_ple_ctx


class MTPGraphRunner:
    """Single-Graph CUDA Runner for Native 1-Layer Qwen4 MTP Drafter (all 256 FP8 experts GPU-resident!).

    Eliminates ~6-7 ms/step Python Eager overhead on the MTP drafting path by capturing two unsegmented
    CUDA Graphs:
      - `graph_2tok`: ACCEPT path (advances MTP KV cache by 2 tokens and predicts next draft token)
      - `graph_1tok`: REJECT path (advances MTP KV cache by 1 token and predicts next draft token)
    """

    def __init__(self, drafter, max_seq_len: int = 2048):
        self.drafter = drafter
        self.engine = drafter.engine
        self.cfg = drafter.cfg
        self.device = drafter.device
        self.max_seq_len = max_seq_len
        self.H = self.cfg.hidden_size
        self.HC = self.cfg.hc_count
        self.K = self.cfg.num_experts_per_tok

        # Static MTP QSA KV cache (1 full_attention layer)
        self.kv_k = torch.zeros(
            (1, self.cfg.num_key_value_heads, max_seq_len, self.cfg.head_dim), dtype=torch.bfloat16, device=self.device
        )
        self.kv_v = torch.zeros(
            (1, self.cfg.num_key_value_heads, max_seq_len, self.cfg.head_dim), dtype=torch.bfloat16, device=self.device
        )
        self.static_kv_arange = torch.arange(max_seq_len, device=self.device, dtype=torch.long).view(1, 1, 1, -1)

        # Static inputs/outputs for S=1 (reject) and S=2 (accept)
        self.static_h1 = torch.zeros((1, 1, self.HC * self.H), dtype=torch.bfloat16, device=self.device)
        self.static_tok1 = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.static_pos1 = torch.zeros((1, 1), dtype=torch.long, device=self.device)

        self.static_h2 = torch.zeros((1, 2, self.HC * self.H), dtype=torch.bfloat16, device=self.device)
        self.static_tok2 = torch.zeros((1, 2), dtype=torch.long, device=self.device)
        self.static_pos2 = torch.zeros((1, 2), dtype=torch.long, device=self.device)

        self.static_draft_tok = torch.zeros((1,), dtype=torch.long, device=self.device)

        self.moe_ws1 = FP8MoEWorkspace(self.K, self.cfg.moe_intermediate_size, self.H, device=str(self.device), max_tokens=1)
        self.moe_ws2 = FP8MoEWorkspace(self.K, self.cfg.moe_intermediate_size, self.H, device=str(self.device), max_tokens=2)

        cos_all, sin_all = self.engine.rotary_emb(
            self.static_h1[:, :, : self.H],
            torch.arange(max_seq_len, device=self.device, dtype=torch.long).unsqueeze(0),
        )
        self.rope_cos = cos_all[0].contiguous()
        self.rope_sin = sin_all[0].contiguous()

        self.graph_1tok: torch.cuda.CUDAGraph | None = None
        self.graph_2tok: torch.cuda.CUDAGraph | None = None
        self.seq_len = 0
        self._captured = False

    def _mtp_body(self, h_in: torch.Tensor, tok_ids: torch.Tensor, pos_ids: torch.Tensor, S: int):
        d = self.drafter
        emb = self.engine.embed_tokens(tok_ids)
        emb_proj = d.fc_embedding(d.pre_fc_norm_embedding(emb))
        hid_norm = d.pre_fc_norm_hidden(h_in).unflatten(-1, (self.HC, self.H))
        hid_proj = d.fc_hidden(hid_norm)
        h4 = (hid_proj + emb_proj.unsqueeze(-2)).flatten(-2)

        layer0 = d.layer0
        mixed, _, inject = layer0.attn_hyper_connection(h4)

        # Static QSA with zero-copy GQA
        mod = layer0.self_attn
        q_raw, gate = torch.chunk(mod.q_proj(mixed).view(1, S, mod.num_heads, mod.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(1, S, -1)
        q = mod.q_norm(q_raw).transpose(1, 2)
        k = mod.k_norm(mod.k_proj(mixed).view(1, S, mod.num_kv_heads, mod.head_dim)).transpose(1, 2)
        v = mod.v_proj(mixed).view(1, S, mod.num_kv_heads, mod.head_dim).transpose(1, 2)

        pos_flat = pos_ids[0]
        cos = self.rope_cos.index_select(0, pos_flat).unsqueeze(0)
        sin = self.rope_sin.index_select(0, pos_flat).unsqueeze(0)
        q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)

        idx_sc = pos_flat.view(1, 1, S, 1).expand(1, mod.num_kv_heads, S, mod.head_dim)
        self.kv_k.scatter_(2, idx_sc, k)
        self.kv_v.scatter_(2, idx_sc, v)

        mask = torch.where(self.static_kv_arange <= pos_flat.view(1, 1, S, 1), 0.0, float("-inf")).to(q.dtype)
        attn_out = F.scaled_dot_product_attention(q, self.kv_k, self.kv_v, attn_mask=mask, scale=mod.scaling, enable_gqa=True)
        attn_out = mod.o_proj(attn_out.transpose(1, 2).reshape(1, S, -1) * torch.sigmoid(gate))
        h4 = triton_hc_inject_add_4stream(h4, attn_out, inject, inplace=False)

        mixed_m, _, inject_m = layer0.mlp_hyper_connection(h4)
        mlp = layer0.mlp
        x = mixed_m[0]  # [S, H]
        sh_inter = F.silu(mlp.shared_gate_proj(x)) * mlp.shared_up_proj(x)
        shared_out = F.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_down_proj(sh_inter)

        probs = F.softmax(mlp.gate(x).float(), dim=-1)
        topk_w, topk_idx = torch.topk(probs, self.K, dim=-1)  # [S, K]
        if mlp.norm_topk_prob:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

        # All 256 MTP experts are 100% resident on GPU -> direct O(1) slot lookup, ZERO CPU sync!
        pool = d.mtp_pool
        slots = pool.gpu_slot_table[0].index_select(0, topk_idx.reshape(-1)).view(S, self.K)
        ws = self.moe_ws1 if S == 1 else self.moe_ws2
        routed = fused_fp8_moe_decode_mtok(
            x, pool.gpu_gate_up_w, pool.gpu_gate_up_s, pool.gpu_down_w, pool.gpu_down_s, slots, topk_w, ws=ws
        )
        mlp_out = (routed + shared_out).view(1, S, self.H)
        h4 = triton_hc_inject_add_4stream(h4, mlp_out, inject_m, inplace=False)

        out_h = d.hyper_connection_mixer(h4[:, -1:, :])
        logits = self.engine.lm_head(out_h)[:, 0, :]
        self.static_draft_tok.copy_(logits[0].argmax().view(1))

    @torch.inference_mode()
    def capture(self):
        if self._captured:
            return
        t0 = time.perf_counter()
        self.static_pos1[0, 0] = 0
        self.static_pos2[0, 0] = 0
        self.static_pos2[0, 1] = 1

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            self._mtp_body(self.static_h1, self.static_tok1, self.static_pos1, S=1)
            self._mtp_body(self.static_h2, self.static_tok2, self.static_pos2, S=2)
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize()

        self.graph_1tok = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_1tok):
            self._mtp_body(self.static_h1, self.static_tok1, self.static_pos1, S=1)

        self.graph_2tok = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph_2tok):
            self._mtp_body(self.static_h2, self.static_tok2, self.static_pos2, S=2)

        torch.cuda.synchronize()
        self._captured = True
        print(f"[mtp_graph] Captured 1-tok & 2-tok single-graph MTP drafter in {time.perf_counter()-t0:.2f}s.", flush=True)

    @torch.inference_mode()
    def sync_from_prefill_state(self, m_state: EngineStepState):
        sl = m_state.seq_len
        if not (0 <= sl < self.max_seq_len):
            raise ValueError(
                f"MTPGraphRunner.sync_from_prefill_state seq_len={sl} out of bounds for max_seq_len={self.max_seq_len}"
            )
        self.kv_k[:, :, :sl, :].copy_(m_state.qsa_k[0])
        self.kv_v[:, :, :sl, :].copy_(m_state.qsa_v[0])
        self.seq_len = sl

    @torch.inference_mode()
    def draft_1tok(self, h4_1: torch.Tensor, tok_id: int) -> int:
        assert self._captured, "Call capture() before draft_1tok()"
        if not (0 <= self.seq_len < self.max_seq_len):
            raise ValueError(
                f"MTPGraphRunner.draft_1tok seq_len={self.seq_len} out of bounds for max_seq_len={self.max_seq_len}"
            )
        torch.cuda.nvtx.range_push("MTP_graph_draft_1tok")
        self.static_h1.copy_(h4_1)
        self.static_tok1.fill_(tok_id)
        self.static_pos1.fill_(self.seq_len)
        self.seq_len += 1
        self.graph_1tok.replay()
        res = int(self.static_draft_tok.item())
        torch.cuda.nvtx.range_pop()
        return res

    @torch.inference_mode()
    def draft_2tok(self, h4_2: torch.Tensor, tok0: int, tok1: int) -> int:
        assert self._captured, "Call capture() before draft_2tok()"
        if not (0 <= self.seq_len and self.seq_len + 1 < self.max_seq_len):
            raise ValueError(
                f"MTPGraphRunner.draft_2tok seq_len={self.seq_len} (needs +1={self.seq_len + 1}) "
                f"out of bounds for max_seq_len={self.max_seq_len}"
            )
        torch.cuda.nvtx.range_push("MTP_graph_draft_2tok")
        self.static_h2.copy_(h4_2)
        self.static_tok2[0, 0] = tok0
        self.static_tok2[0, 1] = tok1
        self.static_pos2[0, 0] = self.seq_len
        self.static_pos2[0, 1] = self.seq_len + 1
        self.seq_len += 2
        self.graph_2tok.replay()
        res = int(self.static_draft_tok.item())
        torch.cuda.nvtx.range_pop()
        return res
