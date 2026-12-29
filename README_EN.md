# Qwen4-35B-A3B Single-GPU Inference Engine

<p align="center">
  <a href="README.md">简体中文</a> | <b>English</b>
</p>

A from-scratch heterogeneous single-GPU inference engine for **Qwen4-35B-A3B-FP8** (55.19 GiB text footprint, 40-layer hybrid Gated DeltaNet and Qwen Sparse Attention architecture). It runs on a single **RTX 5090 32 GB** via tiered host offloading, a native CUDA C++ FP8 MoE kernel, 82-segment CUDA Graphs, and Single-Graph native MTP speculative decoding.

![Qwen4-35B-A3B Single-GPU Heterogeneous Architecture](docs/charts/fig1_system_architecture_en.png)

---

## Key Measured Highlights

Environment: RTX 5090 32 GB (Blackwell SM120, PCIe 5.0 x16), CUDA 12.8, PyTorch 2.8, Triton 3.9, single-request `batch=1`, 6,144-slot cross-layer Dynamic LRU expert pool.

| Dimension | Measured Result | Scope & Evidence |
|---|---|---|
| **Tiered Memory & Offload** | 55.19 GiB model on 31.36 GiB VRAM | 19.07 GiB PLE table in Host RAM (0 resident VRAM, 88.5 μs async consume); 30.01 GiB experts pinned, -77.2% H2D |
| **Native CUDA C++ FP8 MoE** | 19.46 μs, 1,293.8 GB/s (79.24×) | 192 MiB true cold GDDR7 (81.9% of 1,579.5 GB/s measured ceiling); 2-tok 32.77 μs, `max_err_vs_triton=0.0` |
| **Segmented CUDA Graph** | 10.94 ms/tok (91.40 tok/s) | 82 graphs + 64 B/layer D2H (352 ns) + zero-copy GQA + fused Triton RMSNorm/HC (5.33× vs V3 Eager) |
| **Single-Graph MTP & Real Cache** | 93.05 tok/s cross-domain P50; 112.86 tok/s warm peak | 5-domain 128-tok runs: cold 73.11, uniform 75.67, 7-req cross-domain 87.53–96.71, warm up to 106.84 tok/s |
| **Correctness & Boundaries** | Synthetic Graph rollback `max_err=0.0`; `len=2049` finite | 6 real 128-tok prompts show divergence triggered by MoE routing flips from Layer 16; positioned as approximate greedy acceleration |

---

## Repository Layout

| Directory | Description |
|---|---|
| `qwen4_engine/` | Core engine: native CUDA C++ & Triton kernels (`kernels/`), PLE & Dynamic LRU offload (`offload/`), hybrid attention & MTP layers (`layers/`), 82-segment Graph & Single-Graph MTP runtime (`runtime/`), parallel safetensors loader (`weights/`) |
| `scripts/` | Hardware bandwidth probes, Stage 1–4 suite, resumable V3.1 validation suite, 40-layer bisect tool, chart generator, and `nsys` capture scripts |
| `tests/` | CPU-runnable V3.1 boundary & alignment tests, GPU kernel tests, and 4-layer full-pipeline synthetic Graph rollback regression tests |
| `docs/` | Architecture blueprint, full benchmark & profiling report, visual figures, and raw JSON/log artifacts |

---

## Quick Start

```bash
# 1. Install dependencies (Blackwell SM120 requires CUDA 12.8+, Triton >= 3.7.1, and ninja for CUDA C++ JIT)
pip install -r requirements.txt

# 2. Run zero-GPU artifact verification, CPU unit tests, and GPU synthetic rollback regression
python scripts/check_results.py
python tests/test_v3_1_correctness.py
python tests/test_full_pipeline_synthetic.py

# 3. Run resumable V3.1 validation suite (rollback + MTP diagnosis + cold/warm cache + context ladder + 2049 QSA)
python scripts/run_v3_1_validation.py \
  --model-dir /path/to/Qwen4-35B-A3B-FP8 \
  --out-json docs/benchmarks/v3_1_validation_results.json \
  --with-breakdown \
  --resume
```

---

## Documentation & Traceable Artifacts

- **Full Benchmark & Profiling Report (Chinese, with cache curves, Layer 16 bisect plot, critical-path breakdown, and `nsys` timeline)**: [`docs/benchmarks/FINAL_BENCHMARK_REPORT.md`](docs/benchmarks/FINAL_BENCHMARK_REPORT.md)
- **System Architecture (Chinese)**: [`docs/architecture.md`](docs/architecture.md)
- **Raw Traceable Logs & JSON**:
  - V3.1 multi-domain cache, context ladder, and breakdown: [`docs/benchmarks/v3_1_validation_results.json`](docs/benchmarks/v3_1_validation_results.json)
  - Real 35B 40-layer bisect log: [`docs/benchmarks/v3_1_en_layer_bisect.txt`](docs/benchmarks/v3_1_en_layer_bisect.txt)
  - FP8 MoE true cold GDDR7 comparison: [`docs/benchmarks/cuda_vs_triton_fp8_results.json`](docs/benchmarks/cuda_vs_triton_fp8_results.json)
  - Stage 1–4 ablations & `nsys` stats: [`docs/benchmarks/qwen4_stage1_to_4_results.json`](docs/benchmarks/qwen4_stage1_to_4_results.json) · [`docs/benchmarks/qwen4_5090_nsys_stats.txt`](docs/benchmarks/qwen4_5090_nsys_stats.txt)

---

## License

MIT License. Model weights belong to Alibaba Qwen Team (`Qwen/Qwen4-35B-A3B-FP8`, Apache 2.0).
