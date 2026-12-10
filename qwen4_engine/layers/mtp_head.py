"""Stage 4 Core: Native Qwen4 1-Layer MTP Speculative Drafter + GDN/QSA/PLE Exact State Rollback.

Exact Qwen4-35B-A3B-FP8 MTP weights verified from model.safetensors.index.json:
- `mtp.pre_fc_norm_embedding.weight`, `mtp.pre_fc_norm_hidden.weight` (RMSNorm 1+w)
- `mtp.fc_embedding.weight` ([2048, 2048]), `mtp.fc_hidden.weight` ([2048, 2048]) -> fused sum -> repeat 4x HC
- `mtp.layers.0` (1 full_attention QSA layer + 256 FP8 experts + shared expert + 4-stream HC)
- `mtp.hyper_connection_mixer` -> shared `lm_head` -> draft token `t_draft`!

2-Position Target Verification + Exact Rollback:
- Snapshot state right after token 0 (`t_n`) before advancing token 1 (`t_draft`) in target model.
- If target_argmax(pos 0) == t_draft (ACCEPT): keep post-2-token state, emit [t_draft, target_argmax(pos 1)]!
- If target_argmax(pos 0) != t_draft (REJECT): rollback GDN conv/recurrent, QSA KV/indexer, and PLE conv/ctx
  to post-`t_n` snapshot, emit [target_argmax(pos 0)] -> 100% BIT-EXACT Greedy match with non-speculative!
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open

from qwen4_engine.config import Qwen4TextConfig
from qwen4_engine.engine import Qwen4DecoderLayer, Qwen4SingleGPUEngine
from qwen4_engine.layers.primitives import EngineStepState, Qwen4GatedResidual, Qwen4RMSNorm
from qwen4_engine.offload.expert_cache import DynamicLRUExpertPool


@dataclass
class StateSnapshot:
    gdn_conv: dict[int, torch.Tensor]
    gdn_recurrent: dict[int, torch.Tensor]
    qsa_seq_len: int
    qsa_idx_k_lens: dict[int, int]
    qsa_idx_tail: dict[int, torch.Tensor]
    ple_token_ctx_cpu: torch.Tensor | None
    ple_conv_state: torch.Tensor | None
    seq_len: int


@torch.inference_mode()
def snapshot_state(state: EngineStepState) -> StateSnapshot:
    """Lightweight state snapshot (~62 MiB GPU copy for 30 GDN states; QSA is O(1) length pointer!)."""
    return StateSnapshot(
        gdn_conv={k: v.clone() for k, v in state.gdn_conv.items()},
        gdn_recurrent={k: v.clone() for k, v in state.gdn_recurrent.items()},
        qsa_seq_len=state.seq_len,
        qsa_idx_k_lens={k: v.shape[1] for k, v in state.qsa_idx_k.items()},
        qsa_idx_tail={k: v.clone() for k, v in state.qsa_idx_tail.items()},
        ple_token_ctx_cpu=state.ple_token_ctx_cpu.clone() if state.ple_token_ctx_cpu is not None else None,
        ple_conv_state=state.ple_conv_state.clone() if state.ple_conv_state is not None else None,
        seq_len=state.seq_len,
    )


@torch.inference_mode()
def restore_state(state: EngineStepState, snap: StateSnapshot):
    """Exact rollback of GDN recurrent/conv, QSA KV/indexer, and PLE states upon MTP draft rejection."""
    for k, v in snap.gdn_conv.items():
        state.gdn_conv[k].copy_(v)
    for k, v in snap.gdn_recurrent.items():
        state.gdn_recurrent[k].copy_(v)
    # O(1) QSA KV cache slice rollback!
    for k in list(state.qsa_k.keys()):
        state.qsa_k[k] = state.qsa_k[k][:, :, : snap.qsa_seq_len, :]
        state.qsa_v[k] = state.qsa_v[k][:, :, : snap.qsa_seq_len, :]
    for k, old_len in snap.qsa_idx_k_lens.items():
        if k in state.qsa_idx_k:
            state.qsa_idx_k[k] = state.qsa_idx_k[k][:, :old_len, :]
    for k, v in snap.qsa_idx_tail.items():
        state.qsa_idx_tail[k] = v.clone()
    state.ple_token_ctx_cpu = snap.ple_token_ctx_cpu.clone() if snap.ple_token_ctx_cpu is not None else None
    state.ple_conv_state = snap.ple_conv_state.clone() if snap.ple_conv_state is not None else None
    state.seq_len = snap.seq_len


_MTP_EXP_RE = re.compile(r"^mtp\.layers\.0\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$")


class Qwen4MTPDrafter(nn.Module):
    """Native 1-layer Qwen4 MTP module with all 256 FP8 experts resident on GPU (~0.85 GiB)."""

    def __init__(self, cfg: Qwen4TextConfig, engine: Qwen4SingleGPUEngine, mtp_pool: DynamicLRUExpertPool):
        super().__init__()
        self.cfg = cfg
        self.engine = engine
        self.device = engine.device

        # Construct a 1-layer full_attention config for mtp.layers.0
        mtp_cfg = Qwen4TextConfig(**{**cfg.__dict__, "num_hidden_layers": 1, "layer_types": ["full_attention"], "ple_layer_ids": []})
        self.pre_fc_norm_embedding = Qwen4RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(self.device)
        self.pre_fc_norm_hidden = Qwen4RMSNorm(
            cfg.hc_count * cfg.hidden_size, group_size=cfg.hidden_size, eps=cfg.rms_norm_eps
        ).to(self.device)
        self.fc_embedding = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False, dtype=torch.bfloat16, device=self.device)
        self.fc_hidden = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False, dtype=torch.bfloat16, device=self.device)
        self.layer0 = Qwen4DecoderLayer(mtp_cfg, 0, mtp_pool, use_fla=False).to(self.device)
        self.hyper_connection_mixer = Qwen4GatedResidual(cfg, use_combine=False).to(self.device)
        self.mtp_pool = mtp_pool

    @classmethod
    def from_pretrained(cls, model_dir: str | Path, engine: Qwen4SingleGPUEngine) -> "Qwen4MTPDrafter":
        t0 = time.perf_counter()
        model_dir = Path(model_dir)
        cfg = engine.cfg
        H, I, E = cfg.hidden_size, cfg.moe_intermediate_size, cfg.num_experts

        idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        wmap = idx["weight_map"]
        shard_to_keys: dict[str, list[str]] = {}
        for k, shard in wmap.items():
            if k.startswith("mtp."):
                shard_to_keys.setdefault(shard, []).append(k)

        host_gu_w = torch.empty((1, E, 2 * I, H), dtype=torch.float8_e4m3fn, pin_memory=True)
        host_gu_s = torch.empty((1, E, (2 * I) // 128, H // 128), dtype=torch.float32, pin_memory=True)
        host_dn_w = torch.empty((1, E, H, I), dtype=torch.float8_e4m3fn, pin_memory=True)
        host_dn_s = torch.empty((1, E, H // 128, I // 128), dtype=torch.float32, pin_memory=True)
        sd: dict[str, torch.Tensor] = {}

        for shard, keys in sorted(shard_to_keys.items()):
            with safe_open(str(model_dir / shard), framework="pt", device="cpu") as f:
                for k in keys:
                    m = _MTP_EXP_RE.match(k)
                    if m:
                        eid, proj, kind = int(m.group(1)), m.group(2), m.group(3)
                        t = f.get_tensor(k)
                        if proj == "gate_proj":
                            (host_gu_w[0, eid, :I] if kind == "weight" else host_gu_s[0, eid, : I // 128]).copy_(
                                t if kind == "weight" else t.float()
                            )
                        elif proj == "up_proj":
                            (host_gu_w[0, eid, I:] if kind == "weight" else host_gu_s[0, eid, I // 128 :]).copy_(
                                t if kind == "weight" else t.float()
                            )
                        else:
                            (host_dn_w[0, eid] if kind == "weight" else host_dn_s[0, eid]).copy_(
                                t if kind == "weight" else t.float()
                            )
                    else:
                        sd[k] = f.get_tensor(k).to(device=engine.device, dtype=torch.bfloat16)

        # Keep all 256 MTP FP8 experts resident on GPU (~0.75 GiB -> 100% hit rate, zero offload overhead!)
        mtp_pool = DynamicLRUExpertPool(
            1, E, H, I, num_slots=E, host_gate_up_w=host_gu_w, host_gate_up_s=host_gu_s,
            host_down_w=host_dn_w, host_down_s=host_dn_s, device=str(engine.device)
        )
        mtp_pool.prewarm_uniform()

        drafter = cls(cfg, engine, mtp_pool)
        drafter._load_weights(sd)
        drafter.eval()
        print(f"[mtp] Loaded native 1-layer MTP drafter (256 GPU-resident FP8 experts) in {time.perf_counter()-t0:.2f}s.", flush=True)
        return drafter

    def _load_weights(self, sd: dict[str, torch.Tensor]):
        key_map: dict[str, nn.Parameter] = {
            "mtp.pre_fc_norm_embedding.weight": self.pre_fc_norm_embedding.weight,
            "mtp.pre_fc_norm_hidden.weight": self.pre_fc_norm_hidden.weight,
            "mtp.fc_embedding.weight": self.fc_embedding.weight,
            "mtp.fc_hidden.weight": self.fc_hidden.weight,
        }
        for sub, p in self.hyper_connection_mixer.named_parameters():
            key_map[f"mtp.hyper_connection_mixer.{sub}"] = p
        for sub, p in self.layer0.attn_hyper_connection.named_parameters():
            key_map[f"mtp.layers.0.attn_hyper_connection.{sub}"] = p
        for sub, p in self.layer0.mlp_hyper_connection.named_parameters():
            key_map[f"mtp.layers.0.mlp_hyper_connection.{sub}"] = p
        for sub, p in self.layer0.self_attn.named_parameters():
            key_map[f"mtp.layers.0.self_attn.{sub}"] = p
        key_map["mtp.layers.0.mlp.gate.weight"] = self.layer0.mlp.gate.weight
        key_map["mtp.layers.0.mlp.shared_expert.gate_proj.weight"] = self.layer0.mlp.shared_gate_proj.weight
        key_map["mtp.layers.0.mlp.shared_expert.up_proj.weight"] = self.layer0.mlp.shared_up_proj.weight
        key_map["mtp.layers.0.mlp.shared_expert.down_proj.weight"] = self.layer0.mlp.shared_down_proj.weight
        key_map["mtp.layers.0.mlp.shared_expert_gate.weight"] = self.layer0.mlp.shared_expert_gate.weight

        missing = [k for k in key_map if k not in sd]
        if missing:
            raise RuntimeError(f"Missing {len(missing)} MTP keys: {missing[:5]}")
        with torch.no_grad():
            for k, p in key_map.items():
                p.copy_(sd[k])

    @torch.inference_mode()
    def draft_step(
        self,
        last_hidden_hc: torch.Tensor,  # [1, S, hc_count * H = 8192] BF16 (Layer 39 4-stream HC output BEFORE mixer!)
        next_tok_ids: torch.Tensor,    # [1, S] int64 on GPU
        mtp_state: EngineStepState,
    ) -> int:
        past_len = mtp_state.seq_len
        S = next_tok_ids.shape[1]
        emb = self.engine.embed_tokens(next_tok_ids)  # [1, S, 2048]
        emb_proj = self.fc_embedding(self.pre_fc_norm_embedding(emb))  # [1, S, 2048]
        hid_norm = self.pre_fc_norm_hidden(last_hidden_hc).unflatten(-1, (self.cfg.hc_count, self.cfg.hidden_size))
        hid_proj = self.fc_hidden(hid_norm)  # [1, S, 4, 2048]
        h4 = (hid_proj + emb_proj.unsqueeze(-2)).flatten(-2)  # [1, S, 8192]
        pos_ids = torch.arange(past_len, past_len + S, device=self.device, dtype=torch.long).unsqueeze(0)
        pos_emb = self.engine.rotary_emb(emb, pos_ids)
        h4 = self.layer0(h4, pos_emb, mtp_state, past_len, ple_embeddings=None)
        mtp_state.seq_len += S
        out_h = self.hyper_connection_mixer(h4[:, -1:, :])
        logits = self.engine.lm_head(out_h)[:, 0, :]
        return int(logits[0].argmax().item())
