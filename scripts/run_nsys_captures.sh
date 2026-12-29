#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/path/to/Qwen4-35B-A3B-FP8}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/docs/benchmarks}"
mkdir -p "$OUT_DIR"

echo "=== Capturing Nsight Systems trace: Stage 1-3 Qwen4-35B-A3B-FP8 (Segmented Graph + PLE Async + LRU) ==="
nsys profile \
  --trace=cuda,nvtx,osrt \
  --cuda-memory-usage=true \
  --force-overwrite=true \
  -o "$OUT_DIR/qwen4_5090_profile" \
  python "$REPO_ROOT/scripts/run_qwen4_suite.py" \
    --model-dir "$MODEL_DIR" \
    --out-json "$OUT_DIR/qwen4_nsys_run.json" \
    --slots 4096 \
    --gen-tokens 16

echo "=== Extracting nsys stats (GPU Kernels + Memcpy H2D/D2H) ==="
nsys stats --force-export=true --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,nvtx_sum \
  "$OUT_DIR/qwen4_5090_profile.nsys-rep" > "$OUT_DIR/qwen4_5090_nsys_stats.txt"
head -n 60 "$OUT_DIR/qwen4_5090_nsys_stats.txt"
