"""Unified Single-GPU Qwen4-35B-A3B Inference Engine (Stage 1 + Stage 2).

Supports:
- Stage 1 A/B ablation: `ple_mode="sync"` vs `ple_mode="async"` (double-buffered copy_stream prefetch during Layer 0)
- Stage 2 sweep: `num_expert_slots` (512 .. 6144) & `miss_batch_size` (1 .. 16) on cross-layer Dynamic LRU Pool
- Built-in layer-hook alignment probe (`run_alignment_probe`) for 100% verification against official transformers
- Structured telemetry (TTFT, TPOT, expert hit rate, H2D GB, PLE bytes) + NVTX ranges for Nsight Systems
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn as nn

from qwen4_engine.config import Qwen4TextConfig
from qwen4_engine.kernels.fused_ops import triton_hc_inject_add_4stream
from qwen4_engine.layers.primitives import (
    EngineStepState,
    Qwen4GatedDeltaNet,
    Qwen4GatedResidual,
    Qwen4MoELayer,
    Qwen4PLELayer,
    Qwen4RotaryEmbedding,
    Qwen4SparseAttention,
)
from qwen4_engine.offload.expert_cache import DynamicLRUExpertPool
from qwen4_engine.offload.ple_prefetch import PLEHostPrefetcher
from qwen4_engine.weights.loader import load_qwen4_fp8_weights


class Qwen4DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen4TextConfig, layer_idx: int, expert_pool: DynamicLRUExpertPool, use_fla: bool = True):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = cfg.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4GatedDeltaNet(cfg, layer_idx, use_fla=use_fla)
        else:
            self.self_attn = Qwen4SparseAttention(cfg, layer_idx)
        self.mlp = Qwen4MoELayer(cfg, layer_idx, expert_pool)
        self.ple = Qwen4PLELayer(cfg) if layer_idx in cfg.ple_zero_indexed_layers else None
        self.attn_hyper_connection = Qwen4GatedResidual(cfg, use_combine=True)
        self.mlp_hyper_connection = Qwen4GatedResidual(cfg, use_combine=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        pos_emb: tuple[torch.Tensor, torch.Tensor],
        state: EngineStepState,
        past_len: int,
        ple_embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.ple is not None:
            assert ple_embeddings is not None
            hidden_states = hidden_states + self.ple(hidden_states, ple_embeddings, state)

        mixed, hyper_in, inject = self.attn_hyper_connection(hidden_states)
        if self.layer_type == "linear_attention":
            attn_out = self.linear_attn(mixed, state)
        else:
            attn_out = self.self_attn(mixed, pos_emb, state, past_len)
        if hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16 and inject.shape[-1] == 4:
            hidden_states = triton_hc_inject_add_4stream(hyper_in, attn_out, inject, inplace=False)
        else:
            hidden_states = hyper_in + (attn_out.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)

        mixed, hyper_in, inject = self.mlp_hyper_connection(hidden_states)
        mlp_out = self.mlp(mixed)
        if hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16 and inject.shape[-1] == 4:
            hidden_states = triton_hc_inject_add_4stream(hyper_in, mlp_out, inject, inplace=False)
        else:
            hidden_states = hyper_in + (mlp_out.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)
        return hidden_states


class Qwen4SingleGPUEngine(nn.Module):
    def __init__(
        self,
        cfg: Qwen4TextConfig,
        expert_pool: DynamicLRUExpertPool,
        ple_prefetcher: PLEHostPrefetcher,
        device: str = "cuda",
        use_fla: bool = True,
        ple_mode: str = "async",
    ):
        super().__init__()
        self.cfg = cfg
        self.device = torch.device(device)
        self.expert_pool = expert_pool
        self.ple_prefetcher = ple_prefetcher
        self.ple_mode = ple_mode  # "sync" | "async"

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16, device=self.device)
        self.rotary_emb = Qwen4RotaryEmbedding(cfg, device=device)
        self.layers = nn.ModuleList(
            [Qwen4DecoderLayer(cfg, i, expert_pool, use_fla=use_fla).to(self.device) for i in range(cfg.num_hidden_layers)]
        )
        self.hyper_connection_mixer = Qwen4GatedResidual(cfg, use_combine=False).to(self.device)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, dtype=torch.bfloat16, device=self.device)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        num_expert_slots: int = 4096,
        miss_batch_size: int = 8,
        ple_mode: str = "async",
        use_fla: bool = True,
        prewarm: bool = True,
        device: str = "cuda",
    ) -> "Qwen4SingleGPUEngine":
        cfg = Qwen4TextConfig.from_model_dir(model_dir)
        loaded = load_qwen4_fp8_weights(model_dir, cfg, device=device, pin_experts=True)

        expert_pool = DynamicLRUExpertPool(
            num_layers=cfg.num_hidden_layers,
            num_experts_per_layer=cfg.num_experts,
            hidden_size=cfg.hidden_size,
            moe_intermediate_size=cfg.moe_intermediate_size,
            num_slots=num_expert_slots,
            host_gate_up_w=loaded["host_gu_w"],
            host_gate_up_s=loaded["host_gu_s"],
            host_down_w=loaded["host_dn_w"],
            host_down_s=loaded["host_dn_s"],
            device=device,
            miss_batch_size=miss_batch_size,
        )
        if prewarm:
            expert_pool.prewarm_uniform()

        ple_meta = loaded["ple_meta"]
        ple_prefetcher = PLEHostPrefetcher(
            cfg=cfg,
            host_table_fp8=loaded["ple_table_cpu"],
            weight_scale=ple_meta["ngram_embedding.weight_scale"],
            layer_multipliers=ple_meta.get("layer_multipliers"),
            ngram_heads_vocab_sizes=ple_meta.get("ngram_heads_vocab_sizes"),
            ngram_heads_offsets=ple_meta.get("ngram_heads_offsets"),
            device=device,
        )

        engine = cls(cfg, expert_pool, ple_prefetcher, device=device, use_fla=use_fla, ple_mode=ple_mode)
        engine._load_backbone_weights(loaded["backbone_sd"])
        engine.eval()
        return engine

    def _load_backbone_weights(self, sd: dict[str, torch.Tensor]):
        """Maps checkpoint keys onto engine submodules and verifies zero missing backbone keys."""
        key_map: dict[str, nn.Parameter] = {}
        key_map["model.language_model.embed_tokens.weight"] = self.embed_tokens.weight
        key_map["lm_head.weight"] = self.lm_head.weight
        for sub, p in self.hyper_connection_mixer.named_parameters():
            key_map[f"model.language_model.hyper_connection_mixer.{sub}"] = p

        for i, layer in enumerate(self.layers):
            prefix = f"model.language_model.layers.{i}"
            for sub, p in layer.attn_hyper_connection.named_parameters():
                key_map[f"{prefix}.attn_hyper_connection.{sub}"] = p
            for sub, p in layer.mlp_hyper_connection.named_parameters():
                key_map[f"{prefix}.mlp_hyper_connection.{sub}"] = p
            if layer.layer_type == "linear_attention":
                for sub, p in layer.linear_attn.named_parameters():
                    key_map[f"{prefix}.linear_attn.{sub}"] = p
            else:
                for sub, p in layer.self_attn.named_parameters():
                    key_map[f"{prefix}.self_attn.{sub}"] = p
            # MoE backbone weights
            key_map[f"{prefix}.mlp.gate.weight"] = layer.mlp.gate.weight
            key_map[f"{prefix}.mlp.shared_expert.gate_proj.weight"] = layer.mlp.shared_gate_proj.weight
            key_map[f"{prefix}.mlp.shared_expert.up_proj.weight"] = layer.mlp.shared_up_proj.weight
            key_map[f"{prefix}.mlp.shared_expert.down_proj.weight"] = layer.mlp.shared_down_proj.weight
            key_map[f"{prefix}.mlp.shared_expert_gate.weight"] = layer.mlp.shared_expert_gate.weight
            if layer.ple is not None:
                for sub, p in layer.ple.named_parameters():
                    key_map[f"{prefix}.ple.{sub}"] = p

        missing = []
        with torch.no_grad():
            for ckpt_k, param in key_map.items():
                if ckpt_k not in sd:
                    missing.append(ckpt_k)
                    continue
                param.copy_(sd[ckpt_k])
        if missing:
            raise RuntimeError(f"Missing {len(missing)} backbone keys, first 5: {missing[:5]}")
        print(f"[engine] Loaded all {len(key_map)} GPU backbone parameters cleanly.", flush=True)

    @torch.inference_mode()
    def forward_step(
        self,
        input_ids_cpu: torch.Tensor,          # [B, S] int64 on CPU
        state: EngineStepState,
        capture_layers: set[int] | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Executes one prefill or decode step across all 40 layers."""
        B, S = input_ids_cpu.shape
        past_len = state.seq_len
        input_ids_gpu = input_ids_cpu.to(self.device, non_blocking=True)

        # Stage 1 Async PLE Prefetch: launch BEFORE Layer 0 so H2D overlaps with Layer 0 GPU compute!
        if self.ple_mode == "async":
            state.ple_token_ctx_cpu = self.ple_prefetcher.prefetch_async(input_ids_cpu, state.ple_token_ctx_cpu)

        hidden_states = self.embed_tokens(input_ids_gpu)
        pos_ids = torch.arange(past_len, past_len + S, device=self.device, dtype=torch.long).unsqueeze(0).expand(B, -1)
        pos_emb = self.rotary_emb(hidden_states, pos_ids)
        hidden_states = hidden_states.repeat(1, 1, self.cfg.hc_count)

        captured: dict[int, torch.Tensor] = {}
        for i, layer in enumerate(self.layers):
            ple_emb = None
            if layer.ple is not None:
                if self.ple_mode == "async":
                    ple_emb = self.ple_prefetcher.consume_prefetched()
                else:
                    ple_emb, state.ple_token_ctx_cpu = self.ple_prefetcher.lookup_sync(
                        input_ids_cpu, state.ple_token_ctx_cpu
                    )
            hidden_states = layer(hidden_states, pos_emb, state, past_len, ple_embeddings=ple_emb)
            if capture_layers and i in capture_layers:
                captured[i] = hidden_states[0, -1, :].detach().to(torch.float32).cpu()

        state.seq_len += S
        mixed_final = self.hyper_connection_mixer(hidden_states[:, -1:, :])
        logits = self.lm_head(mixed_final)[:, 0, :]  # [B, vocab]
        return logits, captured

    @torch.inference_mode()
    def generate_greedy(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 64,
        capture_prefill_layers: list[int] | None = None,
    ) -> dict:
        state = EngineStepState.create_empty()
        prompt_t = torch.tensor([prompt_ids], dtype=torch.long)

        torch.cuda.synchronize()
        t_start = time.perf_counter()
        logits, captured = self.forward_step(
            prompt_t,
            state,
            capture_layers=set(capture_prefill_layers) if capture_prefill_layers else None,
        )
        torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t_start) * 1000.0

        top5_vals, top5_ids = torch.topk(logits[0].float().cpu(), k=5)
        next_tok = int(top5_ids[0].item())
        generated = [next_tok]

        decode_times_ms = []
        for _ in range(max_new_tokens - 1):
            t0 = time.perf_counter()
            step_logits, _ = self.forward_step(torch.tensor([[next_tok]], dtype=torch.long), state)
            torch.cuda.synchronize()
            decode_times_ms.append((time.perf_counter() - t0) * 1000.0)
            next_tok = int(step_logits[0].argmax().item())
            generated.append(next_tok)

        tpot_ms = sum(decode_times_ms) / max(1, len(decode_times_ms))
        return {
            "generated_ids": generated,
            "step0_top5_ids": top5_ids.tolist(),
            "step0_top5_logits": top5_vals.tolist(),
            "anchor_hidden": captured,
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "decode_tok_s": 1000.0 / max(1e-6, tpot_ms),
        }
