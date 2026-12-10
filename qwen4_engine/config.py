"""Typed configuration loader for Qwen4-35B-A3B (text decoder + PLE + MoE + MTP)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Qwen4TextConfig:
    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    layer_types: list[str] = field(default_factory=list)
    full_attention_interval: int = 4
    rms_norm_eps: float = 1e-6
    bos_token_id: int = 248044
    eos_token_id: int = 248044

    # Hyper-Connections
    hc_count: int = 4
    hc_lowrank: int = 256

    # Gated DeltaNet (linear_attention)
    linear_conv_kernel_dim: int = 4
    linear_num_key_heads: int = 16
    linear_key_head_dim: int = 128
    linear_num_value_heads: int = 32
    linear_value_head_dim: int = 128
    output_gate_type: str = "sigmoid"

    # Qwen Sparse Attention (full_attention + Indexer)
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10000000.0
    mrope_section: list[int] = field(default_factory=lambda: [11, 11, 10])
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128

    # MoE
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = True

    # PLE (Per-Layer N-gram Embedding)
    ple_layer_ids: list[int] = field(default_factory=lambda: [2])
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10000000
    make_ngram_vocab_size_divisible_by: int = 512
    split_ngram_parts: int = 128
    seed: int = 42

    # FP8 quantization
    fp8_block_size: tuple[int, int] = (128, 128)

    # MTP
    mtp_num_hidden_layers: int = 1

    @property
    def ple_zero_indexed_layers(self) -> set[int]:
        return {lid - 1 for lid in self.ple_layer_ids}

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> "Qwen4TextConfig":
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        tc = raw.get("text_config", raw)
        qcfg = raw.get("quantization_config", {})
        rope = tc.get("rope_parameters", {})
        eos = tc.get("eos_token_id", 248044)
        if isinstance(eos, list):
            eos = eos[0]
        bs = qcfg.get("weight_block_size", [128, 128])
        return cls(
            vocab_size=tc["vocab_size"],
            hidden_size=tc["hidden_size"],
            num_hidden_layers=tc["num_hidden_layers"],
            layer_types=list(tc["layer_types"]),
            full_attention_interval=tc.get("full_attention_interval", 4),
            rms_norm_eps=tc.get("rms_norm_eps", 1e-6),
            bos_token_id=tc.get("bos_token_id", 248044),
            eos_token_id=eos,
            hc_count=tc.get("hc_count", 4),
            hc_lowrank=tc.get("hc_lowrank", 256),
            linear_conv_kernel_dim=tc.get("linear_conv_kernel_dim", 4),
            linear_num_key_heads=tc.get("linear_num_key_heads", 16),
            linear_key_head_dim=tc.get("linear_key_head_dim", 128),
            linear_num_value_heads=tc.get("linear_num_value_heads", 32),
            linear_value_head_dim=tc.get("linear_value_head_dim", 128),
            output_gate_type=tc.get("output_gate_type", "sigmoid"),
            num_attention_heads=tc.get("num_attention_heads", 16),
            num_key_value_heads=tc.get("num_key_value_heads", 2),
            head_dim=tc.get("head_dim", 256),
            partial_rotary_factor=rope.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)),
            rope_theta=float(rope.get("rope_theta", 10000000.0)),
            mrope_section=list(rope.get("mrope_section", [11, 11, 10])),
            indexer_budget=tc.get("indexer_budget", 2048),
            indexer_compress_ratio=tc.get("indexer_compress_ratio", 4),
            indexer_n_heads=tc.get("indexer_n_heads", 4),
            indexer_kv_heads=tc.get("indexer_kv_heads", 1),
            indexer_head_dim=tc.get("indexer_head_dim", 128),
            num_experts=tc.get("num_experts", 256),
            num_experts_per_tok=tc.get("num_experts_per_tok", 8),
            moe_intermediate_size=tc.get("moe_intermediate_size", 512),
            shared_expert_intermediate_size=tc.get("shared_expert_intermediate_size", 512),
            norm_topk_prob=tc.get("norm_topk_prob", True),
            ple_layer_ids=list(tc.get("ple_layer_ids", [2])),
            ple_embed_dim=tc.get("ple_embed_dim", 2048),
            ple_conv_kernel_size=tc.get("ple_conv_kernel_size", 4),
            ngram_size=tc.get("ngram_size", 3),
            heads_per_ngram=tc.get("heads_per_ngram", 8),
            ngram_vocab_size_base=tc.get("ngram_vocab_size_base", 10000000),
            make_ngram_vocab_size_divisible_by=tc.get("make_ngram_vocab_size_divisible_by", 512),
            split_ngram_parts=tc.get("split_ngram_parts", 128),
            seed=tc.get("seed", 42),
            fp8_block_size=(int(bs[0]), int(bs[1])),
            mtp_num_hidden_layers=tc.get("mtp_num_hidden_layers", 1),
        )
