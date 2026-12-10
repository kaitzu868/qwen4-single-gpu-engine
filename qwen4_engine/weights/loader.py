"""Fast Parallel Safetensors Loader for Qwen4-35B-A3B-FP8.

- Skips all `model.visual.*` tensors (zero wasted RAM/VRAM).
- Loads 128-shard FP8 PLE table (`shard_0..127.weight`) directly into a contiguous CPU FP8 buffer (~17.9 GiB).
- Repacks all 40x256 routed FP8 experts (`gate_proj` + `up_proj` -> `gate_up_proj`, plus `down_proj` & block scales)
  into contiguous Pinned Host RAM buffers (~30.0 GiB) for 56 GB/s PCIe 5.0 DMA transfer.
- Loads all BF16 backbone parameters directly onto GPU (~5.5 GiB).
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

from qwen4_engine.config import Qwen4TextConfig


_EXPERT_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$")
_PLE_SHARD_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")


def load_qwen4_fp8_weights(
    model_dir: str | Path,
    cfg: Qwen4TextConfig,
    device: str = "cuda",
    pin_experts: bool = True,
) -> dict:
    """Loads & repacks Qwen4-35B-A3B-FP8 weights from safetensors shards."""
    t0 = time.perf_counter()
    model_dir = Path(model_dir)
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap: dict[str, str] = idx["weight_map"]

    # Group keys by shard to open each safetensors file exactly once
    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    for key, shard in wmap.items():
        if key.startswith("model.visual."):
            continue
        if key.startswith("mtp."):
            continue  # MTP weights loaded separately in Stage 4
        shard_to_keys[shard].append(key)

    L = cfg.num_hidden_layers
    E = cfg.num_experts
    H = cfg.hidden_size
    I = cfg.moe_intermediate_size

    # Preallocate contiguous Pinned Host RAM for all 40x256 FP8 experts (~30.0 GiB)
    print(f"[loader] Allocating Host Expert Bank ({L}x{E}, pin_memory={pin_experts}) ...", flush=True)
    host_gu_w = torch.empty((L, E, 2 * I, H), dtype=torch.float8_e4m3fn, pin_memory=pin_experts)
    host_gu_s = torch.empty((L, E, (2 * I) // 128, H // 128), dtype=torch.float32, pin_memory=pin_experts)
    host_dn_w = torch.empty((L, E, H, I), dtype=torch.float8_e4m3fn, pin_memory=pin_experts)
    host_dn_s = torch.empty((L, E, H // 128, I // 128), dtype=torch.float32, pin_memory=pin_experts)

    # Pre-allocated contiguous PLE table (allocated lazily on first PLE shard to avoid 2x torch.cat peak RAM!)
    ple_table_cpu: torch.Tensor | None = None
    ple_shard_rows: int = 0
    ple_meta: dict[str, torch.Tensor] = {}
    backbone_sd: dict[str, torch.Tensor] = {}

    total_shards = len(shard_to_keys)
    for si, (shard_name, keys) in enumerate(sorted(shard_to_keys.items()), 1):
        shard_path = model_dir / shard_name
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in keys:
                m_exp = _EXPERT_RE.match(k)
                if m_exp:
                    lid = int(m_exp.group(1))
                    eid = int(m_exp.group(2))
                    proj = m_exp.group(3)
                    kind = m_exp.group(4)
                    t = f.get_tensor(k)
                    if proj == "gate_proj":
                        if kind == "weight":
                            host_gu_w[lid, eid, :I].copy_(t)
                        else:
                            host_gu_s[lid, eid, : I // 128].copy_(t.float())
                    elif proj == "up_proj":
                        if kind == "weight":
                            host_gu_w[lid, eid, I:].copy_(t)
                        else:
                            host_gu_s[lid, eid, I // 128 :].copy_(t.float())
                    else:  # down_proj
                        if kind == "weight":
                            host_dn_w[lid, eid].copy_(t)
                        else:
                            host_dn_s[lid, eid].copy_(t.float())
                    continue

                m_ple = _PLE_SHARD_RE.match(k)
                if m_ple:
                    shard_idx = int(m_ple.group(2))
                    t = f.get_tensor(k)
                    if ple_table_cpu is None:
                        ple_shard_rows = t.shape[0]
                        ple_table_cpu = torch.empty(
                            (cfg.split_ngram_parts * ple_shard_rows, t.shape[1]),
                            dtype=t.dtype,
                            device="cpu",
                        )
                    start_r = shard_idx * ple_shard_rows
                    ple_table_cpu[start_r : start_r + t.shape[0]].copy_(t)
                    continue

                if ".ple.ple_embedding." in k:
                    short = k.split(".ple.ple_embedding.", 1)[1]
                    ple_meta[short] = f.get_tensor(k)
                    continue

                # Regular BF16/FP32 backbone parameter -> move straight to GPU
                t = f.get_tensor(k)
                if k.endswith(".A_log"):
                    backbone_sd[k] = t.to(device=device, dtype=torch.float32)
                else:
                    backbone_sd[k] = t.to(device=device, dtype=torch.bfloat16)

        if si % 8 == 0 or si == total_shards:
            print(f"[loader] Processed {si}/{total_shards} shards ({time.perf_counter() - t0:.1f}s)", flush=True)

    assert ple_table_cpu is not None, "No PLE shards found!"

    elapsed = time.perf_counter() - t0
    print(
        f"[loader] Done in {elapsed:.1f}s | PLE table: {tuple(ple_table_cpu.shape)} ({ple_table_cpu.numel()/(1024**3):.2f} GiB CPU) "
        f"| Backbone tensors: {len(backbone_sd)}",
        flush=True,
    )
    return {
        "backbone_sd": backbone_sd,
        "ple_table_cpu": ple_table_cpu,
        "ple_meta": ple_meta,
        "host_gu_w": host_gu_w,
        "host_gu_s": host_gu_s,
        "host_dn_w": host_dn_w,
        "host_dn_s": host_dn_s,
    }
