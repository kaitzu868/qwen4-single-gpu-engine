#!/usr/bin/env python3
"""PCIe H2D Bandwidth & Compute/Copy DMA Overlap Benchmark:
1. Benchmarks Pageable vs Pinned Host-to-Device (H2D) PCIe bandwidth across
   PLE-sized chunks (16 KB - 256 KB) and MoE-expert-sized chunks (1 MB - 32 MB).
2. Verifies true asynchronous DMA overlap between a compute stream (BF16 GEMM)
   and a dedicated copy stream (Pinned H2D).

Usage:
    python scripts/bench_pcie_h2d.py
    python scripts/bench_pcie_h2d.py --iters 100 --overlap-mb 8
"""

import argparse
import sys
import torch


def bench_h2d_bandwidth(num_bytes: int, pinned: bool, iters: int, warmup: int = 10) -> tuple[float, float]:
    """Returns (median_ms, effective_gbps)."""
    numel = max(1, num_bytes // 2)  # uint16 / fp16 elements
    cpu_tensor = torch.empty(numel, dtype=torch.bfloat16, pin_memory=pinned)
    gpu_tensor = torch.empty(numel, dtype=torch.bfloat16, device="cuda")

    stream = torch.cuda.Stream()
    times_ms = []

    with torch.cuda.stream(stream):
        for i in range(warmup + iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            gpu_tensor.copy_(cpu_tensor, non_blocking=pinned)
            end.record(stream)
            end.synchronize()
            if i >= warmup:
                times_ms.append(start.elapsed_time(end))

    times_ms.sort()
    median_ms = times_ms[len(times_ms) // 2]
    gbps = (num_bytes / 1e9) / (median_ms / 1e3)
    return median_ms, gbps


def bench_stream_overlap(copy_mb: int, gemm_dim: int, iters: int = 50) -> dict:
    """Measures sequential vs overlapped execution of BF16 GEMM + Pinned H2D copy."""
    num_bytes = copy_mb * 1024 * 1024
    cpu_buf = torch.empty(num_bytes // 2, dtype=torch.bfloat16, pin_memory=True)
    gpu_buf = torch.empty(num_bytes // 2, dtype=torch.bfloat16, device="cuda")

    a = torch.randn(gemm_dim, gemm_dim, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(gemm_dim, gemm_dim, dtype=torch.bfloat16, device="cuda")

    compute_stream = torch.cuda.Stream()
    copy_stream = torch.cuda.Stream()

    import time

    def measure(fn) -> float:
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / iters

    def only_compute():
        with torch.cuda.stream(compute_stream):
            _ = a @ b

    def only_copy():
        with torch.cuda.stream(copy_stream):
            gpu_buf.copy_(cpu_buf, non_blocking=True)

    def overlapped():
        with torch.cuda.stream(compute_stream):
            _ = a @ b
        with torch.cuda.stream(copy_stream):
            gpu_buf.copy_(cpu_buf, non_blocking=True)

    t_comp = measure(only_compute)
    t_copy = measure(only_copy)
    t_both = measure(overlapped)

    ideal_overlap = max(t_comp, t_copy)
    serial_sum = t_comp + t_copy
    # Overlap efficiency: 100% means t_both == max(t_comp, t_copy); 0% means t_both == t_comp + t_copy
    denom = max(1e-6, serial_sum - ideal_overlap)
    overlap_pct = max(0.0, min(100.0, 100.0 * (serial_sum - t_both) / denom))

    return {
        "compute_ms": t_comp,
        "copy_ms": t_copy,
        "overlapped_ms": t_both,
        "serial_ms": serial_sum,
        "overlap_pct": overlap_pct,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark PCIe H2D bandwidth & Compute/Copy overlap.")
    parser.add_argument("--iters", type=int, default=60, help="Measured iterations per size")
    parser.add_argument("--overlap-mb", type=int, default=8, help="H2D chunk size (MB) for overlap test")
    parser.add_argument("--gemm-dim", type=int, default=3072, help="Square BF16 GEMM dim for overlap test")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("[ERROR] CUDA is not available on this machine.", file=sys.stderr)
        sys.exit(1)

    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} | SM {props.major}.{props.minor} | VRAM: {props.total_memory / (1024**3):.2f} GiB")
    print("-" * 82)
    print(f"{'Chunk':>10} | {'Role':>14} | {'Pageable (ms / GB/s)':>22} | {'Pinned (ms / GB/s)':>22}")
    print("-" * 82)

    sizes = [
        (16 * 1024, "PLE (decode)"),
        (64 * 1024, "PLE (batch)"),
        (256 * 1024, "PLE (prefill)"),
        (1 * 1024 * 1024, "1 Expert INT4"),
        (4 * 1024 * 1024, "4 Experts"),
        (16 * 1024 * 1024, "16 Experts"),
        (32 * 1024 * 1024, "Bulk Copy"),
    ]

    peak_pinned_gbps = 0.0
    for nbytes, role in sizes:
        label = f"{nbytes // 1024} KB" if nbytes < 1024 * 1024 else f"{nbytes // (1024**2)} MB"
        p_ms, p_bw = bench_h2d_bandwidth(nbytes, pinned=False, iters=args.iters)
        pin_ms, pin_bw = bench_h2d_bandwidth(nbytes, pinned=True, iters=args.iters)
        peak_pinned_gbps = max(peak_pinned_gbps, pin_bw)
        print(f"{label:>10} | {role:>14} | {p_ms:7.3f} ms / {p_bw:6.2f} GB/s | {pin_ms:7.3f} ms / {pin_bw:6.2f} GB/s")

    print("-" * 82)
    ov = bench_stream_overlap(copy_mb=args.overlap_mb, gemm_dim=args.gemm_dim)
    print(
        f"Async Overlap Test (BF16 GEMM {args.gemm_dim}^2 + {args.overlap_mb} MB Pinned H2D):\n"
        f"  Compute only : {ov['compute_ms']:.3f} ms\n"
        f"  Copy only    : {ov['copy_ms']:.3f} ms\n"
        f"  Serial sum   : {ov['serial_ms']:.3f} ms\n"
        f"  Overlapped   : {ov['overlapped_ms']:.3f} ms  (Overlap Efficiency: {ov['overlap_pct']:.1f}%)"
    )

    print("-" * 82)
    if peak_pinned_gbps >= 20.0 and ov["overlap_pct"] >= 70.0:
        print(f"[PASS] Machine looks great for Offload! Peak Pinned H2D = {peak_pinned_gbps:.2f} GB/s.")
    else:
        print(
            f"[WARN] Peak Pinned H2D = {peak_pinned_gbps:.2f} GB/s, Overlap = {ov['overlap_pct']:.1f}%.\n"
            "       Recommend switching instance (target PCIe 4.0 x16 >= 20 GB/s & overlap >= 70%)."
        )


if __name__ == "__main__":
    main()
