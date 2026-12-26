# Qwen4-35B-A3B Single-GPU Inference Engine (RTX 5090 / Blackwell SM120)

<p align="center">
  <a href="README.md">简体中文</a> | <b>English</b>
</p>

A from-scratch, single-GPU inference engine for **Qwen4-35B-A3B-FP8** (55.19 GiB text footprint / 57B total parameters, 40-layer hybrid **30× Gated DeltaNet + 10× Qwen Sparse Attention + 4-stream Hyper-Connections + 256 FP8 Routed Experts + 19.07 GiB PLE N-gram Table + Native 1-Layer MTP**), achieving **93.05 tok/s cross-domain P50** and **112.86 tok/s warm peak (8.86 ms/tok, 6.58× vs Eager; 91.40 tok/s without MTP)** on a single **RTX 5090 32GB** via Host Offload, a **native CUDA C++ (`fp8_moe_cuda.cu` + `pybind11`) 2-kernel fused FP8 MoE engine (`1,293.8 GB/s` true cold GDDR7 VRAM = 81.9% measured hardware streaming ceiling, 79.24× vs PyTorch)**, fused Triton RMSNorm/HC kernels, zero-copy GQA Segmented CUDA Graphs, and Single-Graph MTP speculative decoding with zero-allocation state rollback.

![Qwen4-35B-A3B Single-GPU Heterogeneous Architecture](docs/charts/fig1_system_architecture.png)

---

## Key Measured Highlights (RTX 5090 32GB · PCIe 5.0 x16 · CUDA 12.8 · Triton 3.9.0)

| Optimization Stage | Metric | Result (V3 / V3.1) | Notes & Evidence |
|---|---|---|---|
| **Hardware Baselines** | PCIe 5.0 H2D & GDDR7 Streaming Read | **56.06 GB/s (96.9% overlap)** & **1,579.5 GB/s** | `scripts/bench_pcie_h2d.py` & `probe_gddr7_read_bw` (256 MB) |
| **Native CUDA C++ FP8 MoE (`fp8_moe_cuda.cu`)** | 192 MiB True Cold GDDR7 & 2-Tok MTP | **19.46 μs (79.24×)** & **1,293.8 GB/s** | **72.2% spec peak / 81.9% HW streaming ceiling**; zero-SMEM, `L1::evict_first`, 2-kernel fused `down+reduce`; 2-Tok **32.77 μs (+25% vs Triton v4)**; `cos=0.999983`, `max_err_vs_triton=0.0` |
| **Triton FP8 MoE v4 Fallback (`fp8_moe.py`)** | 192 MiB True Cold GDDR7 | **19.97 μs (77.21×)** & **1,260.6 GB/s** | Dual-block `BK=256` + scalar `[128,128]` scale (70.3% peak) |
| **Fused Triton RMSNorm & 4-Stream HC** | `nsys` Median per Launch | **0.90–1.25 μs** | `_rmsnorm_1pw` (1.22 μs), `_hc_mix_mean` (0.90 μs), `_hc_inject_add` (1.25 μs) |
| **Stage 1: 19.07 GiB PLE Host Offload** | Resident VRAM & Async Consume | **0 GiB VRAM** & **88.5 μs** | 128-shard FP8 table in Host RAM; zero-copy `uint8` gather + double-buffered copy stream (48-tok Bit-Exact) |
| **Stage 2: Dynamic LRU Expert Pool** | 1,024 → 6,144 GPU Slots (True O(1)) | Hit **53.1% → 89.3%** | Weight H2D **24.22 → 5.53 GB (-77.2%)** across 40 layers × 256 experts (30.01 GiB total) |
| **Stage 3: Segmented CUDA Graphs (V3)** | 82 Graphs + Zero-Copy QSA (`enable_gqa`) | **58.31 → 10.94 ms/tok** | **91.40 tok/s (5.33× vs V3 Eager)**; eliminates 320 MiB/tok D2D copy; 64 B/layer D2H (352 ns) |
| **Stage 4: Single-Graph MTP + Native CUDA C++** | Unsegmented MTP Graph + 2-Pos Verify | **8.86 ms/tok (112.86 tok/s)** | Warm steady-state ceiling (48 tok, **80.8% accept rate**, forwards **48 → 27**); `MTPGraphRunner` **1.03–1.18 ms**, **6.58× vs Eager** |
| **V3.1 Multi-Domain & Cache Validation** | 5 Domains × 4 Cache Modes + 128–1536 Ladder + 2049 QSA | **93.05 tok/s** cross-domain MTP P50 | Cold P50 **73.11 tok/s** (94.1% hit), Uniform **75.67**, Cross-domain **87.53–96.71** (97.3% hit), Warm up to **106.84**; `len=2049` QSA finite; GPU Graph rollback **`max_err=0.0`** |

> Full raw measurements, V1→V3.1 ablations, 40-layer bisect log, and `nsys stats` extracts are checked into [`docs/benchmarks/`](docs/benchmarks/):
> - [`docs/benchmarks/FINAL_BENCHMARK_REPORT.md`](docs/benchmarks/FINAL_BENCHMARK_REPORT.md)
> - [`docs/benchmarks/cuda_vs_triton_fp8_results.json`](docs/benchmarks/cuda_vs_triton_fp8_results.json)
> - [`docs/benchmarks/qwen4_stage1_to_4_results.json`](docs/benchmarks/qwen4_stage1_to_4_results.json)
> - [`docs/benchmarks/v3_1_validation_results.json`](docs/benchmarks/v3_1_validation_results.json)
> - [`docs/benchmarks/v3_1_en_layer_bisect.txt`](docs/benchmarks/v3_1_en_layer_bisect.txt)
> - [`docs/benchmarks/qwen4_5090_nsys_stats.txt`](docs/benchmarks/qwen4_5090_nsys_stats.txt)

---

## Visual Benchmarks & Profiling Highlights

### 1. Multi-Domain Cold, Uniform, Cross-Domain, and Warm Cache Throughput
![Cache Regimes and Cross-Domain Stream](docs/charts/fig2_cache_modes_and_cross_domain.png)

### 2. 40-Layer Bisect: Fine-Grained MoE Batch-Invariance Routing Butterfly Effect (Layer 16)
![40-Layer MoE Routing Bisect](docs/charts/fig3_layer16_moe_routing_bisect.png)

### 3. Single-Token Critical-Path Breakdown & Context Length Scaling (128–1536 + 2049 Sparse QSA)
![Critical-Path Breakdown and Context Scaling](docs/charts/fig4_breakdown_and_context_ladder.png)

### 4. RTX 5090 Nsight Systems Nanosecond CUDA Graph Execution Timeline
![Nsight Systems GPU Timeline](docs/charts/fig5_nsys_gpu_timeline.png)

---

## Repository Structure

```text
qwen4-single-gpu-engine/
├── README.md                           # Simplified Chinese README (default)
├── README_EN.md                        # English README
├── qwen4_engine/
│   ├── config.py                       # Typed Qwen4TextConfig parser from config.json
│   ├── engine.py                       # Unified 40-layer Qwen4SingleGPUEngine (Eager + telemetry)
│   ├── kernels/
│   │   ├── csrc/fp8_moe_cuda.cu        # Native CUDA C++ SM120 2-kernel fused FP8 MoE (1,293.8 GB/s cold, L1::evict_first)
│   │   ├── cuda_fp8_moe.py             # pybind11 JIT loader & Python wrapper for fp8_moe_cuda.cu
│   │   ├── fp8_moe.py                  # Auto-dispatched FP8 MoE API (CUDA C++ primary + Triton v4 BK=256 fallback)
│   │   └── fused_ops.py                # Fused Triton 1+w RMSNorm & 4-stream Hyper-Connection mix/inject kernels
│   ├── offload/
│   │   ├── ple_prefetch.py             # 19.07 GiB PLE Host Offload + double-buffered async H2D prefetcher
│   │   └── expert_cache.py             # Cross-layer Dynamic LRU GPU expert slot pool (true O(1) eviction + clear_cache)
│   ├── layers/
│   │   ├── primitives.py               # GDN (FLA + PyTorch), QSA (`enable_gqa=True` + sentinel sparse mask), HC, PLE, MoE
│   │   └── mtp_head.py                 # Native 1-layer 4-stream HC MTP drafter + GDN/QSA/PLE state rollback
│   ├── runtime/
│   │   └── graph_runner.py             # 82-graph Segmented CUDA Graph runner (1-pos & 2-pos) + Single-Graph MTPGraphRunner
│   └── weights/
│       └── loader.py                   # Zero-peak-copy parallel safetensors loader (skips visual.*)
├── scripts/
│   ├── bench_pcie_h2d.py               # Day-0 PCIe H2D bandwidth & compute/copy overlap benchmark
│   ├── inspect_qwen4_ckpt.py           # Zero-load safetensors memory budget inspector
│   ├── bench_cuda_vs_triton_fp8.py     # Head-to-head PyTorch vs Triton v4 vs Native CUDA C++ (192 MiB cold GDDR7 + HW probe)
│   ├── tune_fp8_moe.py                 # 128 MB L2 Flush Blackwell SM120 Triton FP8 tile autotuner
│   ├── profile_fp8_ncu.py              # Minimal L2-cold Nsight Compute driver
│   ├── verify_alignment.py             # Golden reference dump & strict layer-by-layer alignment harness
│   ├── run_qwen4_suite.py              # End-to-end Stage 1–4 benchmark suite
│   ├── run_v3_1_validation.py          # Resumable V3.1 validation suite (MTP diag, cold/warm cache, 128–1536 ladder, >2048 QSA)
│   ├── bisect_mtp_layers.py            # Layer-by-layer 1-pos vs 2-pos hidden-state & MoE routing bisect tool
│   ├── generate_v3_1_charts.py         # Reproducible matplotlib figure generator from raw V3.1 JSON & bisect logs
│   └── run_nsys_captures.sh            # Nsight Systems profile + stats extraction script
├── tests/
│   ├── test_v3_1_correctness.py        # CPU-runnable QSA 2047/2048/2049 mask, verify_alignment, and Graph bounds unit tests
│   ├── test_kernels_and_offload.py     # FP8 MoE (128 MB L2 flush), PLE bit-exact, LRU DMA unit tests
│   └── test_full_pipeline_synthetic.py # 4-layer full pipeline + Graph parity + real 2-pos MTP Graph rollback tests
└── docs/
    ├── stage1_blueprint.md
    ├── charts/                         # Architecture, V3.1 cache/context/breakdown, Layer 16 bisect & nsys figures
    └── benchmarks/
        ├── FINAL_BENCHMARK_REPORT.md
        ├── cuda_vs_triton_fp8_results.json
        ├── qwen4_stage1_to_4_results.json
        ├── v3_1_validation_results.json
        ├── v3_1_en_layer_bisect.txt
        ├── fp8_moe_v3_tune.json
        ├── qwen4_nsys_run.json
        └── qwen4_5090_nsys_stats.txt
```

---

## Quick Start & Reproduction

```bash
# 1. Install dependencies (Blackwell SM120 requires CUDA 12.8+, Triton >= 3.7.1, and ninja for CUDA C++ JIT)
pip install -r requirements.txt

# 2. Head-to-head PyTorch vs Triton v4 vs Native CUDA C++ FP8 MoE benchmark (192 MiB true cold GDDR7)
python scripts/bench_cuda_vs_triton_fp8.py

# 3. Run CPU correctness unit tests (works with `python` or `pytest`) & GPU full-pipeline synthetic tests
python tests/test_v3_1_correctness.py
python tests/test_kernels_and_offload.py
python tests/test_full_pipeline_synthetic.py

# 4. Run full Stage 1–4 reproducible benchmark suite on Qwen4-35B-A3B-FP8
python scripts/run_qwen4_suite.py \
  --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --out-json docs/benchmarks/qwen4_stage1_to_4_results.json \
  --slots 1024 2048 4096 6144 \
  --gen-tokens 48

# 5. Run resumable V3.1 validation suite (synthetic GPU rollback + MTP diagnosis + cold/warm cache + context ladder + >2048 QSA)
python scripts/run_v3_1_validation.py \
  --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --out-json docs/benchmarks/v3_1_validation_results.json \
  --with-breakdown \
  --resume
```

---

## License

MIT License. Model weights belong to Alibaba Qwen Team (`Qwen/Qwen4-35B-A3B-FP8`, Apache 2.0).
