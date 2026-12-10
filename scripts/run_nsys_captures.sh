#!/usr/bin/env bash
set -e
export PATH=/root/miniconda3/bin:/usr/local/cuda/bin:/opt/nvidia/nsight-compute/2025.1.1/host/target-linux-x64:$PATH

OUT_DIR=/root/autodl-tmp/qwen4-engine/docs/benchmarks
mkdir -p "$OUT_DIR"

echo "=== Capturing Nsight Systems trace: Stage 1-3 Qwen4-35B-A3B-FP8 (Segmented Graph + PLE Async + LRU) ==="
nsys profile \
  --trace=cuda,nvtx,osrt \
  --cuda-memory-usage=true \
  --force-overwrite=true \
  -o "$OUT_DIR/qwen4_5090_profile" \
  python /root/autodl-tmp/qwen4-engine/scripts/run_qwen4_suite.py \
    --model-dir /root/autodl-tmp/Qwen4-35B-A3B-FP8 \
    --out-json "$OUT_DIR/qwen4_nsys_run.json" \
    --slots 4096 \
    --gen-tokens 16

echo "=== Extracting nsys stats (GPU Kernels + Memcpy H2D/D2H) ==="
nsys stats --force-export=true --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,nvtx_sum \
  "$OUT_DIR/qwen4_5090_profile.nsys-rep" > "$OUT_DIR/qwen4_5090_nsys_stats.txt"
head -n 60 "$OUT_DIR/qwen4_5090_nsys_stats.txt"
