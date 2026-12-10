#!/usr/bin/env python3
"""Day-0 Qwen4 Checkpoint Inspector (Zero Weight Loading):
Reads `config.json` and `safetensors` headers (without loading tensors into RAM/VRAM)
to classify every parameter into:
  - backbone        (常驻 GPU: embed/lm_head/GDN/QSA/shared_expert/norms/router)
  - moe_experts     (Stage 2 动态 LRU 专家槽池 + Host Pinned 备份)
  - ple_engram      (Stage 1 20.5B PLE Host Pinned + 异步预取)
  - mtp             (Stage 4 原生 MTP 投机解码模块)
  - vision_skip     (多模态视觉编码器，纯文本引擎跳过加载)
  - other           (未匹配张量，便于排查命名差异)

Usage:
    python scripts/inspect_qwen4_ckpt.py --model-dir /root/autodl-tmp/Qwen4-35B-A3B-FP8
"""

import argparse
import json
import struct
from collections import defaultdict
from pathlib import Path

DTYPE_BYTES = {
    "F64": 8,
    "I64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}


def read_safetensors_header(path: Path) -> dict:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header_bytes = f.read(header_len)
    return json.loads(header_bytes.decode("utf-8"))


def classify_tensor(name: str) -> str:
    low = name.lower()
    if any(k in low for k in ("visual", "vision_tower", "vision_model", "merger")):
        return "vision_skip"
    if any(k in low for k in ("mtp", "multi_token", "nextn")):
        return "mtp"
    if any(k in low for k in ("ple", "engram", "ngram", "per_layer_embed")):
        return "ple_engram"
    # Shared expert stays on GPU backbone; routed experts go to moe_experts
    if "shared_expert" in low:
        return "backbone"
    if any(k in low for k in (".experts.", "block_sparse_moe.experts", "mlp.experts")):
        return "moe_experts"
    if any(
        k in low
        for k in (
            "embed_tokens",
            "lm_head",
            "self_attn",
            "linear_attn",
            "deltanet",
            "qsa",
            "indexer",
            "norm",
            "gate",
            "router",
            "mlp.",
        )
    ):
        return "backbone"
    return "other"


def main():
    parser = argparse.ArgumentParser(description="Inspect Qwen4 checkpoint memory budget from safetensors headers.")
    parser.add_argument("--model-dir", type=Path, required=True, help="Local directory of Qwen4 checkpoint")
    parser.add_argument("--vram-gb", type=float, default=24.0, help="Target GPU VRAM in GiB (e.g., 16 or 24)")
    parser.add_argument("--host-ram-gb", type=float, default=128.0, help="Target Host RAM in GiB")
    args = parser.parse_args()

    model_dir = args.model_dir
    cfg_path = model_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        text_cfg = cfg.get("text_config", cfg)
        print("=== Model Config Summary ===")
        for key in (
            "model_type",
            "architectures",
            "num_hidden_layers",
            "hidden_size",
            "num_attention_heads",
            "num_key_value_heads",
            "num_experts",
            "num_experts_per_tok",
            "vocab_size",
            "quantization_config",
        ):
            val = text_cfg.get(key, cfg.get(key))
            if val is not None:
                print(f"  {key}: {val}")
    else:
        print(f"[WARN] config.json not found in {model_dir}")

    st_files = sorted(model_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    cat_bytes = defaultdict(int)
    cat_count = defaultdict(int)
    cat_dtypes = defaultdict(lambda: defaultdict(int))
    sample_names = defaultdict(list)

    for st_file in st_files:
        header = read_safetensors_header(st_file)
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dtype = meta["dtype"]
            offsets = meta["data_offsets"]
            nbytes = offsets[1] - offsets[0]
            cat = classify_tensor(name)
            cat_bytes[cat] += nbytes
            cat_count[cat] += 1
            cat_dtypes[cat][dtype] += nbytes
            if len(sample_names[cat]) < 3:
                sample_names[cat].append(f"{name} {meta['shape']} ({dtype})")

    print("\n=== Exact Memory Breakdown (GiB) ===")
    print(f"{'Category':<14} | {'Tensors':>8} | {'Size (GiB)':>10} | {'Dtype Split'}")
    print("-" * 82)
    total_text_bytes = 0
    for cat in ("backbone", "moe_experts", "ple_engram", "mtp", "vision_skip", "other"):
        b = cat_bytes[cat]
        if cat != "vision_skip":
            total_text_bytes += b
        dtype_str = ", ".join(
            f"{dt}:{sz / (1024**3):.2f}G"
            for dt, sz in sorted(cat_dtypes[cat].items(), key=lambda kv: -kv[1])
        )
        print(f"{cat:<14} | {cat_count[cat]:>8} | {b / (1024**3):>10.2f} | {dtype_str}")

    print("-" * 82)
    print(f"Total Text Engine Footprint (excl. vision_skip): {total_text_bytes / (1024**3):.2f} GiB")

    backbone_gb = cat_bytes["backbone"] / (1024**3)
    mtp_gb = cat_bytes["mtp"] / (1024**3)
    moe_gb = cat_bytes["moe_experts"] / (1024**3)
    ple_gb = cat_bytes["ple_engram"] / (1024**3)

    gpu_fixed = backbone_gb + mtp_gb + 3.0  # +3.0 GiB reserve for GDN/QSA state + activations + Graph
    gpu_expert_pool = args.vram_gb - gpu_fixed
    host_pinned_need = ple_gb + moe_gb

    print("\n=== Single-GPU Placement Estimate ===")
    print(f"  GPU Fixed (backbone + mtp + ~3G state/act) : {gpu_fixed:.2f} GiB / {args.vram_gb:.1f} GiB")
    print(f"  GPU Remaining for Dynamic LRU Expert Pool  : {gpu_expert_pool:.2f} GiB")
    if moe_gb > 0:
        cache_ratio = max(0.0, min(1.0, gpu_expert_pool / moe_gb))
        print(f"  Max Resident Expert Fraction on GPU        : {cache_ratio * 100:.1f}% of {moe_gb:.2f} GiB")
    print(f"  Host Pinned RAM Needed (PLE + MoE copies)  : {host_pinned_need:.2f} GiB / {args.host_ram_gb:.1f} GiB")

    if gpu_expert_pool < 4.0:
        print("  [WARN] GPU remaining pool < 4 GiB — consider INT4 (GPTQ/AWQ) weights for experts.")
    if host_pinned_need > args.host_ram_gb * 0.75:
        print("  [WARN] Host Pinned RAM > 75% of total RAM — rent >= 128 GiB RAM instance!")

    if cat_count["other"] > 0:
        print("\n[CHECK] Sample tensors in 'other' (update classify_tensor() rules if needed):")
        for s in sample_names["other"]:
            print("  -", s)
    print("\n=== Sample Classified Tensor Names ===")
    for cat in ("backbone", "moe_experts", "ple_engram", "mtp"):
        if sample_names[cat]:
            print(f"  [{cat}]")
            for s in sample_names[cat]:
                print(f"    {s}")


if __name__ == "__main__":
    main()
