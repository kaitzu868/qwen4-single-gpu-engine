# Qwen4-35B-A3B Single-GPU Inference Engine (RTX 5090 / Blackwell SM120)

A from-scratch, single-GPU inference engine for **Qwen4-35B-A3B-FP8** (55.19 GiB text footprint / 57B total parameters, 40-layer hybrid **30× Gated DeltaNet + 10× Qwen Sparse Attention + 4-stream Hyper-Connections + 256 FP8 Routed Experts + 19.07 GiB PLE N-gram Table + Native 1-Layer MTP**), achieving **78.60 tok/s (12.72 ms/tok, 5.18× vs Eager)** on a single **RTX 5090 32GB** via Host Offload, custom Blackwell Triton FP8 MoE kernels, Segmented CUDA Graphs, and 2-position MTP speculative decoding with zero-allocation state rollback.

---

## Key Measured Highlights (RTX 5090 32GB · PCIe 5.0 x16 · CUDA 12.8 · Triton 3.9.0)

| Optimization Stage | Metric | Result | Notes & Evidence |
|---|---|---|---|
| **PCIe 5.0 Hardware Baseline** | Pinned H2D / DMA Overlap | **56.06 GB/s** / **96.9%** | `scripts/bench_pcie_h2d.py` (`8192²` GEMM + 64 MB Copy) |
| **Blackwell Triton FP8 MoE Kernel** | 8 Active Experts (24 MiB, 128 MB L2 Flush) | **34.8 μs (40.66×)** / **722.8 GB/s** | Fused Gate+Up+SwiGLU + 2D Expert-Parallel Down (`cos=0.999982`); `nsys` median **19.13 μs/layer** |
| **Stage 1: 19.07 GiB PLE Host Offload** | GPU VRAM / Async Consume | **0 GiB VRAM** / **70.7 μs** | 128-shard FP8 table in Host RAM; zero-copy `uint8` gather + Pinned double-buffered copy stream (100% Bit-Exact) |
| **Stage 2: Dynamic LRU Expert Pool** | 1,024 → 6,144 GPU Slots | Hit **51.4% → 89.2%** | Weight H2D **25.11 → 5.57 GB (-77.8%)** across 40 layers × 256 experts (30.01 GiB total) |
| **Stage 3: Segmented CUDA Graphs** | 82 Graphs (64 B/layer D2H) | **65.85 → 14.97 ms/tok** | **66.81 tok/s (4.40× vs Eager)**; `nsys` D2H median **352 ns (0.3% MemOps)** |
| **Stage 4: Native MTP + 2-Pos Graph** | 2-Pos Verify + GDN/QSA/PLE Rollback | **12.72 ms/tok (78.60 tok/s)** | **80.8% accept rate**, target forwards **48 → 27 (-43.8%)**, **5.18× vs Eager** / **1.18× vs Graph** |

> Full raw measurements, `nsys stats` extracts, and methodology notes are checked into [`docs/benchmarks/`](docs/benchmarks/):
> - [`docs/benchmarks/FINAL_BENCHMARK_REPORT.md`](docs/benchmarks/FINAL_BENCHMARK_REPORT.md)
> - [`docs/benchmarks/qwen4_stage1_to_4_results.json`](docs/benchmarks/qwen4_stage1_to_4_results.json)
> - [`docs/benchmarks/qwen4_5090_nsys_stats.txt`](docs/benchmarks/qwen4_5090_nsys_stats.txt)

---

## Architecture & Memory Budget (`Qwen/Qwen4-35B-A3B-FP8`)

Inspected directly from all 33 safetensors headers via `scripts/inspect_qwen4_ckpt.py`:

| Component | Tensors | Size (GiB) | Precision & Placement |
|---|---:|---:|---|
| Non-expert Backbone (GDN / QSA / Shared Expert / 4-stream HC / Embed / LM Head) | 885 | **5.23** | BF16, GPU-resident |
| 256 Routed Experts (40 layers × 256 × 3.00 MiB) | 61,440 | **30.01** | FP8 `[128,128]` block-scaled, Host Pinned bank + cross-layer GPU Dynamic LRU Pool |
| PLE / Engram Table (128 shards × `[1250028, 128]`) | 138 | **19.11** | FP8 scalar scale, Host RAM + dedicated `copy_stream` async prefetch during Layer 0 |
| Native 1-Layer MTP Drafter (QSA + 256 FP8 Experts) | 1,565 | **0.85** | GPU-resident (100% hit rate) |
| Vision Tower (skipped for text-only inference) | 333 | ~~0.83~~ | Not loaded |
| **Total Text Engine Footprint** | **64,028** | **55.19** | Fits 32 GiB VRAM + 90 GiB Host RAM |

---

## Repository Structure

```text
qwen4-single-gpu-engine/
├── qwen4_engine/
│   ├── config.py                    # Typed Qwen4TextConfig parser from config.json
│   ├── engine.py                    # Unified 40-layer Qwen4SingleGPUEngine (Eager + telemetry)
│   ├── kernels/
│   │   └── fp8_moe.py               # Blackwell SM120 Triton FP8 [128,128] fused Gate+Up+SwiGLU & 2D Expert-Parallel Down
│   ├── offload/
│   │   ├── ple_prefetch.py          # 19.07 GiB PLE Host Offload + double-buffered async H2D prefetcher
│   │   └── expert_cache.py          # Cross-layer Dynamic LRU GPU expert slot pool + async batched refill
│   ├── layers/
│   │   ├── primitives.py            # Exact GDN (FLA + PyTorch), QSA + Indexer, 4-stream HC, PLE, MoE layers
│   │   └── mtp_head.py              # Native 1-layer 4-stream HC MTP drafter + GDN/QSA/PLE state rollback
│   ├── runtime/
│   │   └── graph_runner.py          # 82-graph Segmented CUDA Graph runner (1-pos decode & 2-pos MTP verify)
│   └── weights/
│       └── loader.py                # Zero-peak-copy parallel safetensors loader (skips visual.*)
├── scripts/
│   ├── bench_pcie_h2d.py            # Day-0 PCIe H2D bandwidth & compute/copy overlap benchmark
│   ├── inspect_qwen4_ckpt.py        # Zero-load safetensors memory budget inspector
│   ├── verify_alignment.py          # Golden reference dump & layer-by-layer alignment harness
│   ├── run_qwen4_suite.py           # End-to-end Stage 1–4 benchmark suite
│   └── run_nsys_captures.sh         # Nsight Systems profile + stats extraction script
├── tests/
│   ├── test_kernels_and_offload.py  # Triton FP8 MoE (128 MB L2 flush), PLE bit-exact, LRU DMA unit tests
│   └── test_full_pipeline_synthetic.py # 4-layer full pipeline + Graph parity + bit-exact rollback test
└── docs/
    ├── stage1_blueprint.md
    └── benchmarks/
        ├── FINAL_BENCHMARK_REPORT.md
        ├── qwen4_stage1_to_4_results.json
        ├── qwen4_nsys_run.json
        └── qwen4_5090_nsys_stats.txt
```

---

## Quick Start & Reproduction

```bash
# 1. Install dependencies (Blackwell SM120 requires CUDA 12.8+ and Triton >= 3.7.1)
pip install -r requirements.txt

# 2. Verify host PCIe H2D bandwidth & compute/copy async overlap
python scripts/bench_pcie_h2d.py --gemm-dim 8192 --overlap-mb 64

# 3. Run unit tests (Blackwell Triton FP8 MoE L2-cold roofline, PLE bit-exact, LRU DMA, Graph + Rollback)
python tests/test_kernels_and_offload.py
python tests/test_full_pipeline_synthetic.py

# 4. Inspect real checkpoint memory budget (zero weight loading)
python scripts/inspect_qwen4_ckpt.py --model-dir /path/to/Qwen4-35B-A3B-FP8 --vram-gb 31.36 --host-ram-gb 90

# 5. Run full Stage 1–4 reproducible benchmark suite
python scripts/run_qwen4_suite.py \
  --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --out-json docs/benchmarks/qwen4_stage1_to_4_results.json \
  --slots 1024 2048 4096 6144 \
  --gen-tokens 48
```

---

## License

MIT License. Model weights belong to Alibaba Qwen Team (`Qwen/Qwen4-35B-A3B-FP8`, Apache 2.0).
