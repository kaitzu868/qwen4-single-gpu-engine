"""Stage 3 Core: Segmented Per-Layer CUDA Graph Decode Runner.

Design:
- Allocates static GPU buffers for hidden_states, GDN conv/recurrent states, and
  fixed-capacity QSA KV cache (`max_seq_len`), plus a 64-byte Pinned Host readback
  buffer per layer (`8 x int32` slot_ids + `8 x int32` expert_ids).
- Splits each decoder layer `L` into TWO CUDA Graphs:
    1) `seg_a[L]` (Pre-Router): Attn HyperConn -> GDN/QSA -> Inject -> MLP HyperConn
       -> Shared Expert -> Router TopK -> GPU Slot-Table Lookup (`gpu_slot_table[L, topk_idx]`)
       -> async D2H copy of ONLY 64 bytes (`slot_ids` + `topk_idx`) to Pinned Host!
    2) Host Hit/Miss Check:
       - If all 8 slots >= 0 (HIT): O(1) LRU touch on CPU, ZERO H2D weight transfer!
       - If any slot == -1 (MISS): O(1) LRU eviction + batched async Pinned H2D refill on
         `expert_pool.copy_stream`, write updated 8 `slot_ids` into static GPU slot buffer.
    3) `seg_b[L]` (Post-Router): Custom Blackwell Triton `fused_fp8_moe_decode_1tok` (34.8 us cold!)
       + Shared Expert Add + MLP HyperConn Inject!
- Even on expert misses, BOTH Segment A and Segment B execute inside CUDA Graphs!
"""

from __future__ import annotations

import math
import time
import torch
import torch.nn.functional as F

from qwen4_engine.engine import Qwen4SingleGPUEngine
from qwen4_engine.kernels.fp8_moe import FP8MoEWorkspace, fused_fp8_moe_decode_1tok
from qwen4_engine.layers.primitives import HAS_FLA, EngineStepState, apply_rotary_pos_emb, l2norm

if HAS_FLA:
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule as _fla_recurrent_gdn


class SegmentedCUDAGraphRunner:
    """Captures and replays per-layer (Segment A + Segment B) CUDA Graphs for batch=1 decode."""

    def __init__(self, engine: Qwen4SingleGPUEngine, max_seq_len: int = 2048):
        self.engine = engine
        self.cfg = engine.cfg
        self.device = engine.device
        self.max_seq_len = max_seq_len
        self.L = self.cfg.num_hidden_layers
        self.H = self.cfg.hidden_size
        self.HC = self.cfg.hc_count
        self.K = self.cfg.num_experts_per_tok

        # Static activation & routing buffers (fixed GPU addresses for Graph capture!)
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
        # Static QSA KV caches (10 full_attention layers, <= max_seq_len -> exact dense causal within 2048 budget)
        self.qsa_k: dict[int, torch.Tensor] = {}
        self.qsa_v: dict[int, torch.Tensor] = {}
        self.qsa_mask = torch.full((1, 1, 1, max_seq_len), float("-inf"), dtype=torch.bfloat16, device=self.device)
        self.static_kv_arange = torch.arange(max_seq_len, device=self.device, dtype=torch.long).view(1, 1, 1, -1)

        for i in range(self.L):
            if self.cfg.layer_types[i] == "linear_attention":
                self.gdn_conv[i] = torch.zeros((1, conv_dim, self.cfg.linear_conv_kernel_dim), dtype=torch.bfloat16, device=self.device)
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
        self.moe_ws = FP8MoEWorkspace(self.K, self.cfg.moe_intermediate_size, self.H, device=str(self.device))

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
        self.gpu_readback2 = torch.empty((4, self.K), dtype=torch.int32, device=self.device)  # [slots0, slots1, eids0, eids1]
        self.host_readback2 = torch.empty((4, self.K), dtype=torch.int32, pin_memory=True)
        self.static_next2_toks = torch.zeros((2,), dtype=torch.long, device=self.device)
        self.moe_ws2_0 = FP8MoEWorkspace(self.K, self.cfg.moe_intermediate_size, self.H, device=str(self.device))
        self.moe_ws2_1 = FP8MoEWorkspace(self.K, self.cfg.moe_intermediate_size, self.H, device=str(self.device))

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

        # Shift static conv buffer left by 1 and write new token at index -1 (zero alloc!)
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
        """Graph-safe 1-token QSA step writing into static KV buffer at static_pos_id."""
        mod = self.engine.layers[layer_idx].self_attn
        q_raw, gate = torch.chunk(mod.q_proj(x).view(1, 1, mod.num_heads, mod.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(1, 1, -1)
        q = mod.q_norm(q_raw).transpose(1, 2)  # [1, 16, 1, 256]
        k = mod.k_norm(mod.k_proj(x).view(1, 1, mod.num_kv_heads, mod.head_dim)).transpose(1, 2)  # [1, 2, 1, 256]
        v = mod.v_proj(x).view(1, 1, mod.num_kv_heads, mod.head_dim).transpose(1, 2)

        pos = self.static_pos_id[0, 0]
        cos = self.rope_cos.index_select(0, pos.view(1)).unsqueeze(0)  # [1, 1, rot_dim]
        sin = self.rope_sin.index_select(0, pos.view(1)).unsqueeze(0)
        q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)

        # Scatter K/V into static KV cache at `pos` (100% Graph-safe!)
        idx_sc = pos.view(1, 1, 1, 1).expand(1, mod.num_kv_heads, 1, mod.head_dim)
        self.qsa_k[layer_idx].scatter_(2, idx_sc, k)
        self.qsa_v[layer_idx].scatter_(2, idx_sc, v)

        # Causal mask for valid tokens <= pos (within max_seq_len <= 2048 indexer_budget -> exact!)
        mask = torch.where(self.static_kv_arange <= pos, 0.0, float("-inf")).to(q.dtype)
        k_exp = self.qsa_k[layer_idx].repeat_interleave(mod.num_groups, dim=1)
        v_exp = self.qsa_v[layer_idx].repeat_interleave(mod.num_groups, dim=1)
        out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask, scale=mod.scaling)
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

        x_c = gated_normed.transpose(1, 2)  # [1, hc_dim, 1]
        x_cat = torch.cat([self.static_ple_conv, x_c], dim=-1)  # [1, hc_dim, 10]
        self.static_ple_conv.copy_(x_cat[:, :, -ple.short_conv_state_len :])
        w = ple.conv1d.weight
        # x_cat has exact receptive field length (kernel_size-1)*dilation + 1 = 10 -> padding=0 gives exact causal output [1, hc_dim, 1]!
        conv_out = F.conv1d(x_cat, w, padding=0, groups=w.shape[0], dilation=ple.conv_dilation)
        self.static_hidden.add_(gated_flat + F.silu(conv_out).transpose(1, 2))

    def _seg_a_body(self, layer_idx: int):
        layer = self.engine.layers[layer_idx]
        if layer.ple is not None:
            self._run_ple_1tok_inplace(layer_idx)

        mixed, hyper_in, inject = layer.attn_hyper_connection(self.static_hidden)
        if layer.layer_type == "linear_attention":
            attn_out = self._run_gdn_1tok_inplace(layer_idx, mixed)
        else:
            attn_out = self._run_qsa_1tok_inplace(layer_idx, mixed)
        self.static_hidden.copy_(hyper_in + (attn_out.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2))

        mixed_m, _, inject_m = layer.mlp_hyper_connection(self.static_hidden)
        self.static_mlp_in.copy_(mixed_m[0, 0])
        self.static_mlp_inject.copy_(inject_m)

        # Shared expert + Router + GPU Slot-Table Lookup (all inside Segment A Graph!)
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

        # GPU-side O(1) lookup into dynamic slot table: returns slot_id or -1 on miss!
        slots = self.engine.expert_pool.gpu_slot_table[layer_idx].index_select(0, topk_idx[0])
        self.static_slot_ids.copy_(slots)
        self.gpu_readback[0].copy_(slots)
        self.gpu_readback[1].copy_(eids_i32)
        # Async D2H copy of ONLY 64 bytes!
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
        self.static_hidden.add_((mlp_out.unsqueeze(-2) * self.static_mlp_inject.unsqueeze(-1)).flatten(-2))

    @torch.inference_mode()
    def capture(self):
        """Captures Embed + 40x(Segment A + Segment B) + Head CUDA Graphs (~3-5s one-time cost)."""
        if self._captured:
            return
        t0 = time.perf_counter()
        # Ensure slot_ids holds valid slots [0..7] during capture warmup
        self.static_slot_ids.copy_(torch.arange(self.K, dtype=torch.int32, device=self.device))

        # Warmup on side stream before capture
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            self.static_hidden.copy_(self.engine.embed_tokens(self.static_tok_id).repeat(1, 1, self.HC))
            for i in range(self.L):
                self._seg_a_body(i)
                self.static_slot_ids.copy_(torch.arange(self.K, dtype=torch.int32, device=self.device))
                self._seg_b_body(i)
            mixed_f = self.engine.hyper_connection_mixer(self.static_hidden)
            self.static_logits.copy_(self.engine.lm_head(mixed_f)[:, 0, :])
            self.static_next_tok.copy_(self.static_logits[0].argmax().view(1))
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize()

        # Capture Embed Graph
        self.embed_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.embed_graph):
            self.static_hidden.copy_(self.engine.embed_tokens(self.static_tok_id).repeat(1, 1, self.HC))

        # Capture 40 x (Segment A, Segment B)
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

        # Capture Final Head + Greedy Argmax Graph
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
        """Copies prefill KV/GDN/PLE states into the Graph runner's static buffers."""
        assert state.seq_len < self.max_seq_len, f"seq_len {state.seq_len} >= max_seq_len {self.max_seq_len}"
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
        torch.cuda.nvtx.range_push("Graph_decode_step")
        tok_cpu = torch.tensor([[token_id]], dtype=torch.long)

        # 1. Launch Async PLE Prefetch BEFORE Layer 0 Graph!
        new_ple_ctx = self.engine.ple_prefetcher.prefetch_async(tok_cpu, ple_ctx_cpu)

        # 2. Embed Graph
        self.static_tok_id.fill_(token_id)
        self.static_pos_id.fill_(pos)
        self.embed_graph.replay()

        pool = self.engine.expert_pool
        cur_stream = torch.cuda.current_stream(self.device)

        for i in range(self.L):
            if i == 1:
                # Consume prefetched PLE into static GPU buffer (zero CPU stall!)
                ple_emb = self.engine.ple_prefetcher.consume_prefetched()
                self.static_ple_emb.copy_(ple_emb)

            # Replay Segment A Graph (ends with 64-byte async D2H of slots + eids)
            self.seg_a_graphs[i].replay()
            cur_stream.synchronize()

            slots_list = self.host_readback[0].tolist()
            eids_list = self.host_readback[1].tolist()

            # Fast path: check if any expert missed (-1)
            if -1 not in slots_list:
                # 100% HIT: O(1) LRU touch, ZERO H2D copy!
                for eid in eids_list:
                    pool._lru.move_to_end((i, eid))
                pool.hits += self.K
            else:
                # Fetch missing experts asynchronously via pool, push updated 8 slot_ids (32 B!)
                updated_slots = pool.fetch_experts(i, eids_list)
                self.static_slot_ids.copy_(updated_slots)

            # Replay Segment B Graph (Blackwell SM120 FP8 MoE + Inject)
            self.seg_b_graphs[i].replay()

        self.head_graph.replay()
        next_tok = int(self.static_next_tok.item())
        torch.cuda.nvtx.range_pop()
        return next_tok, new_ple_ctx

    # ==================== Stage 4: 2-Position MTP Segmented CUDA Graph + Exact Rollback ====================

    def _run_gdn_2tok_inplace_with_snap(self, layer_idx: int, x: torch.Tensor) -> torch.Tensor:
        """Runs 2 sequential GDN steps in-place inside Graph, snapshotting exact post-pos0 state into snap_gdn_*!"""
        mod = self.engine.layers[layer_idx].linear_attn
        qkv_all = mod.in_proj_qkv(x).transpose(1, 2)  # [1, conv_dim, 2]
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
        q = mod.q_norm(q_raw).transpose(1, 2)  # [1, 16, 2, 256]
        k = mod.k_norm(mod.k_proj(x).view(1, 2, mod.num_kv_heads, mod.head_dim)).transpose(1, 2)
        v = mod.v_proj(x).view(1, 2, mod.num_kv_heads, mod.head_dim).transpose(1, 2)

        pos2 = self.static_pos2_ids[0]  # [2]
        cos = self.rope_cos.index_select(0, pos2).unsqueeze(0)  # [1, 2, rot_dim]
        sin = self.rope_sin.index_select(0, pos2).unsqueeze(0)
        q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)

        idx_sc = pos2.view(1, 1, 2, 1).expand(1, mod.num_kv_heads, 2, mod.head_dim)
        self.qsa_k[layer_idx].scatter_(2, idx_sc, k)
        self.qsa_v[layer_idx].scatter_(2, idx_sc, v)

        # Exact 2-position causal mask: query j attends to k_idx <= pos2[j]!
        mask = torch.where(self.static_kv_arange <= pos2.view(1, 1, 2, 1), 0.0, float("-inf")).to(q.dtype)
        k_exp = self.qsa_k[layer_idx].repeat_interleave(mod.num_groups, dim=1)
        v_exp = self.qsa_v[layer_idx].repeat_interleave(mod.num_groups, dim=1)
        out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask, scale=mod.scaling)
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

        x_c = gated_normed.transpose(1, 2)  # [1, hc_dim, 2]
        x_cat = torch.cat([self.static_ple_conv, x_c], dim=-1)  # [1, hc_dim, 11]
        self.snap_ple_conv.copy_(x_cat[:, :, :-1][:, :, -ple.short_conv_state_len :])
        self.static_ple_conv.copy_(x_cat[:, :, -ple.short_conv_state_len :])
        w = ple.conv1d.weight
        conv_out = F.conv1d(x_cat, w, padding=0, groups=w.shape[0], dilation=ple.conv_dilation)  # [1, hc_dim, 2]
        self.static_h2.add_(gated_flat + F.silu(conv_out).transpose(1, 2))

    def _seg2_a_body(self, layer_idx: int):
        layer = self.engine.layers[layer_idx]
        if layer.ple is not None:
            self._run_ple_2tok_inplace_with_snap(layer_idx)

        mixed, hyper_in, inject = layer.attn_hyper_connection(self.static_h2)
        if layer.layer_type == "linear_attention":
            attn_out = self._run_gdn_2tok_inplace_with_snap(layer_idx, mixed)
        else:
            attn_out = self._run_qsa_2tok_inplace(layer_idx, mixed)
        self.static_h2.copy_(hyper_in + (attn_out.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2))

        mixed_m, _, inject_m = layer.mlp_hyper_connection(self.static_h2)
        self.static_mlp2_in.copy_(mixed_m[0])
        self.static_mlp2_inject.copy_(inject_m)

        mlp = layer.mlp
        x = self.static_mlp2_in  # [2, 2048]
        sh_inter = F.silu(mlp.shared_gate_proj(x)) * mlp.shared_up_proj(x)
        self.static_shared2_out.copy_(F.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_down_proj(sh_inter))

        logits = mlp.gate(x)
        probs = F.softmax(logits.float(), dim=-1)
        topk_w, topk_idx = torch.topk(probs, self.K, dim=-1)  # [2, 8]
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
        r0 = fused_fp8_moe_decode_1tok(
            self.static_mlp2_in[0], pool.gpu_gate_up_w, pool.gpu_gate_up_s,
            pool.gpu_down_w, pool.gpu_down_s, self.static_slot2_ids[0], self.static_topk2_w[0], ws=self.moe_ws2_0
        )
        r1 = fused_fp8_moe_decode_1tok(
            self.static_mlp2_in[1], pool.gpu_gate_up_w, pool.gpu_gate_up_s,
            pool.gpu_down_w, pool.gpu_down_s, self.static_slot2_ids[1], self.static_topk2_w[1], ws=self.moe_ws2_1
        )
        routed = torch.stack([r0, r1], dim=0)
        mlp_out = (routed + self.static_shared2_out).view(1, 2, self.H)
        self.static_h2.add_((mlp_out.unsqueeze(-2) * self.static_mlp2_inject.unsqueeze(-1)).flatten(-2))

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
            self.static_h2.copy_(self.engine.embed_tokens(self.static_tok2_ids).repeat(1, 1, self.HC))
            for i in range(self.L):
                self._seg2_a_body(i)
                self.static_slot2_ids[0].copy_(torch.arange(self.K, dtype=torch.int32, device=self.device))
                self.static_slot2_ids[1].copy_(torch.arange(self.K, dtype=torch.int32, device=self.device))
                self._seg2_b_body(i)
            mixed_f = self.engine.hyper_connection_mixer(self.static_h2)
            logits2 = self.engine.lm_head(mixed_f)[0]  # [2, vocab]
            self.static_next2_toks.copy_(logits2.argmax(dim=-1))
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize()

        self.embed2_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.embed2_graph):
            self.static_h2.copy_(self.engine.embed_tokens(self.static_tok2_ids).repeat(1, 1, self.HC))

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
            self.static_next2_toks.copy_(logits2.argmax(dim=-1))

        torch.cuda.synchronize()
        self._captured2 = True
        print(f"[graph_runner] Captured {2*self.L + 2} 2-pos MTP verification CUDA Graphs in {time.perf_counter()-t0:.2f}s.", flush=True)

    @torch.inference_mode()
    def rollback_to_pos0(self):
        """Restores GDN conv/recurrent & PLE conv states to exact post-pos0 snapshot on MTP reject! (QSA needs no copy: pos simply advances +1!)"""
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
        Returns (v0, v1, static_h2_clone [1,2,8192], new_ple_ctx_after_2tok).
        """
        assert self._captured2, "Call capture_2pos() first"
        torch.cuda.nvtx.range_push("Graph_2pos_MTP_verify")
        tok2_cpu = torch.tensor([[tok0, tok1]], dtype=torch.long)
        new_ple_ctx = self.engine.ple_prefetcher.prefetch_async(tok2_cpu, ple_ctx_cpu)

        self.static_tok2_ids[0, 0] = tok0
        self.static_tok2_ids[0, 1] = tok1
        self.static_pos2_ids[0, 0] = pos0
        self.static_pos2_ids[0, 1] = pos0 + 1
        self.embed2_graph.replay()

        pool = self.engine.expert_pool
        cur_stream = torch.cuda.current_stream(self.device)

        for i in range(self.L):
            if i == 1:
                self.static_ple2_emb.copy_(self.engine.ple_prefetcher.consume_prefetched())

            self.seg2_a_graphs[i].replay()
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
                self.static_slot2_ids[0].copy_(torch.tensor([mp[e] for e in e0], dtype=torch.int32), non_blocking=True)
                self.static_slot2_ids[1].copy_(torch.tensor([mp[e] for e in e1], dtype=torch.int32), non_blocking=True)

            self.seg2_b_graphs[i].replay()

        self.head2_graph.replay()
        v0 = int(self.static_next2_toks[0].item())
        v1 = int(self.static_next2_toks[1].item())
        torch.cuda.nvtx.range_pop()
        return v0, v1, self.static_h2.clone(), new_ple_ctx
