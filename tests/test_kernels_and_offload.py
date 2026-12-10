#!/usr/bin/env python3
"""GPU Unit Tests & Micro-Benchmarks on RTX 5090 (runs BEFORE weights finish downloading!):
1. Verifies custom Triton Blackwell SM120 FP8 [128,128] MoE decode kernel accuracy & speedup vs PyTorch BF16 dequant+matmul.
2. Verifies PLEHostPrefetcher sync vs async bit-exact numerical identity.
3. Verifies DynamicLRUExpertPool hit/miss/eviction correctness & PCIe 5.0 refill latency.
"""

import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen4_engine.config import Qwen4TextConfig
from qwen4_engine.kernels.fp8_moe import fp8_block_dequant_ref, fused_fp8_moe_decode_1tok
from qwen4_engine.offload.expert_cache import DynamicLRUExpertPool
from qwen4_engine.offload.ple_prefetch import PLEHostPrefetcher


def test_fp8_moe_triton_kernel():
    print("=== Test 1: Blackwell SM120 Triton FP8 [128,128] MoE Decode Kernel ===")
    torch.manual_seed(42)
    num_slots, top_k = 32, 8
    H, I = 2048, 512

    x = torch.randn(H, dtype=torch.bfloat16, device="cuda") * 0.5
    gu_w = (torch.randn(num_slots, 2 * I, H, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    gu_s = torch.rand(num_slots, (2 * I) // 128, H // 128, dtype=torch.float32, device="cuda") * 0.1 + 0.01
    dn_w = (torch.randn(num_slots, H, I, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    dn_s = torch.rand(num_slots, H // 128, I // 128, dtype=torch.float32, device="cuda") * 0.1 + 0.01

    slot_ids = torch.tensor([0, 3, 7, 11, 15, 19, 23, 29], dtype=torch.int32, device="cuda")
    rw = F.softmax(torch.randn(top_k, device="cuda"), dim=0).to(torch.float32)

    # Exact PyTorch reference
    ref_out = torch.zeros(H, dtype=torch.float32, device="cuda")
    for e in range(top_k):
        s = int(slot_ids[e].item())
        w_gu = fp8_block_dequant_ref(gu_w[s], gu_s[s], (128, 128), torch.bfloat16)
        gu = F.linear(x, w_gu)
        gate, up = gu.chunk(2, dim=-1)
        inter = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
        w_dn = fp8_block_dequant_ref(dn_w[s], dn_s[s], (128, 128), torch.bfloat16)
        y_e = F.linear(inter, w_dn)
        ref_out += y_e.float() * rw[e]
    ref_out = ref_out.to(torch.bfloat16)

    # Custom Triton kernel
    tri_out = fused_fp8_moe_decode_1tok(x, gu_w, gu_s, dn_w, dn_s, slot_ids, rw)

    cos = F.cosine_similarity(ref_out.float().unsqueeze(0), tri_out.float().unsqueeze(0)).item()
    max_err = (ref_out.float() - tri_out.float()).abs().max().item()
    print(f"  Accuracy: cosine={cos:.6f}, max_abs_err={max_err:.5f}")
    assert cos > 0.9999, f"Cosine too low: {cos}"

    # Benchmark Triton vs PyTorch dequant+linear baseline
    iters = 200
    for _ in range(20):
        fused_fp8_moe_decode_1tok(x, gu_w, gu_s, dn_w, dn_s, slot_ids, rw)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fused_fp8_moe_decode_1tok(x, gu_w, gu_s, dn_w, dn_s, slot_ids, rw)
    torch.cuda.synchronize()
    tri_us = (time.perf_counter() - t0) * 1e6 / iters

    def py_baseline():
        acc = torch.zeros(H, dtype=torch.bfloat16, device="cuda")
        for e in range(top_k):
            s = int(slot_ids[e].item())
            w_gu = fp8_block_dequant_ref(gu_w[s], gu_s[s], (128, 128), torch.bfloat16)
            gu = F.linear(x, w_gu)
            g, u = gu.chunk(2, dim=-1)
            inter = (F.silu(g.float()) * u.float()).to(torch.bfloat16)
            w_dn = fp8_block_dequant_ref(dn_w[s], dn_s[s], (128, 128), torch.bfloat16)
            acc += F.linear(inter, w_dn) * rw[e].to(torch.bfloat16)
        return acc

    for _ in range(10):
        py_baseline()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        py_baseline()
    torch.cuda.synchronize()
    py_us = (time.perf_counter() - t0) * 1e6 / iters

    # CUDA Graph latency (L2-hot vs TRUE L2-cold HBM using 128 MB L2 flush!)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fused_fp8_moe_decode_1tok(x, gu_w, gu_s, dn_w, dn_s, slot_ids, rw)
    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.cuda.synchronize()
    graph_hot_us = (time.perf_counter() - t0) * 1e6 / iters

    # True L2-cold HBM measurement: flush 128 MB (> 96 MB RTX 5090 L2) before each timed Graph replay
    l2_flush = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
    cold_times_us = []
    for _ in range(50):
        l2_flush.zero_()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        g.replay()
        ev1.record()
        ev1.synchronize()
        cold_times_us.append(ev0.elapsed_time(ev1) * 1000.0)
    cold_times_us.sort()
    graph_cold_us = cold_times_us[len(cold_times_us) // 2]

    # Effective HBM bandwidth: 8 experts * 3.0 MiB = 24 MiB = 25.166 MB
    bytes_read = 8 * 3 * 1024 * 1024
    eff_eager_gbps = (bytes_read / 1e9) / (tri_us / 1e6)
    eff_cold_gbps = (bytes_read / 1e9) / (graph_cold_us / 1e6)
    eff_hot_gbps = (bytes_read / 1e9) / (graph_hot_us / 1e6)
    print(f"  Latency (8 active FP8 experts, 24 MiB weights):")
    print(f"    PyTorch BF16 dequant+mm    : {py_us:7.1f} us")
    print(f"    Triton FP8 v2 (Eager)      : {tri_us:7.1f} us ({py_us/tri_us:5.2f}x, {eff_eager_gbps:6.1f} GB/s)")
    print(f"    Triton FP8 v2 (Graph Cold) : {graph_cold_us:7.1f} us ({py_us/graph_cold_us:5.2f}x, {eff_cold_gbps:6.1f} GB/s, {100*eff_cold_gbps/1792:.1f}% of 5090 GDDR7 peak)")
    print(f"    Triton FP8 v2 (Graph L2)   : {graph_hot_us:7.1f} us (L2-resident upper bound, {eff_hot_gbps:6.1f} GB/s)")


def test_ple_sync_vs_async():
    print("\n=== Test 2: PLEHostPrefetcher Sync vs Async Bit-Exact Match ===")
    cfg = Qwen4TextConfig(ngram_vocab_size_base=1024, make_ngram_vocab_size_divisible_by=512)
    # Build small synthetic FP8 table matching padded_vocab_size
    dummy = PLEHostPrefetcher(
        cfg=cfg,
        host_table_fp8=torch.zeros((1, 128), dtype=torch.float8_e4m3fn),
        weight_scale=torch.tensor([0.125], dtype=torch.bfloat16),
    )
    total_v = int(dummy.head_offsets[-1].item() + dummy.head_vocab_sizes[-1].item())
    table = (torch.randn(total_v, 128) * 0.5).to(torch.float8_e4m3fn)
    ple = PLEHostPrefetcher(cfg=cfg, host_table_fp8=table, weight_scale=torch.tensor([0.125], dtype=torch.bfloat16))

    prompt = torch.tensor([[101, 202, 303, 404, 505]], dtype=torch.long)
    out_sync_p, ctx_s = ple.lookup_sync(prompt, None)
    ctx_a = ple.prefetch_async(prompt, None)
    out_async_p = ple.consume_prefetched()
    assert torch.equal(out_sync_p, out_async_p), "Prefill PLE mismatch!"
    assert torch.equal(ctx_s, ctx_a), "PLE context mismatch!"

    step1 = torch.tensor([[606]], dtype=torch.long)
    out_sync_d, _ = ple.lookup_sync(step1, ctx_s)
    _ = ple.prefetch_async(step1, ctx_a)
    out_async_d = ple.consume_prefetched()
    assert torch.equal(out_sync_d, out_async_d), "Decode PLE mismatch!"
    print("  [PASS] Prefill & Decode PLE sync vs async outputs are 100% BIT-EXACT!")


def test_lru_expert_pool():
    print("\n=== Test 3: DynamicLRUExpertPool Hit/Miss/Eviction & PCIe 5.0 Refill ===")
    L, E, H, I = 4, 32, 2048, 512
    host_gu_w = torch.randint(-5, 5, (L, E, 2 * I, H), dtype=torch.int8).view(torch.float8_e4m3fn).pin_memory()
    host_gu_s = torch.ones((L, E, (2 * I) // 128, H // 128), dtype=torch.float32, pin_memory=True)
    host_dn_w = torch.randint(-5, 5, (L, E, H, I), dtype=torch.int8).view(torch.float8_e4m3fn).pin_memory()
    host_dn_s = torch.ones((L, E, H // 128, I // 128), dtype=torch.float32, pin_memory=True)

    pool = DynamicLRUExpertPool(L, E, H, I, num_slots=16, host_gate_up_w=host_gu_w, host_gate_up_s=host_gu_s, host_down_w=host_dn_w, host_down_s=host_dn_s, miss_batch_size=8)
    # 8 misses (cold)
    t0 = time.perf_counter()
    slots1 = pool.fetch_experts(0, [0, 1, 2, 3, 4, 5, 6, 7])
    torch.cuda.synchronize()
    cold_ms = (time.perf_counter() - t0) * 1000.0
    assert pool.misses == 8 and pool.hits == 0

    # Verify exact bytes copied to GPU slot
    s0 = int(slots1[0].item())
    assert torch.equal(pool.gpu_gate_up_w[s0].cpu().view(torch.int8), host_gu_w[0, 0].view(torch.int8))

    # 8 hits (warm)
    t0 = time.perf_counter()
    slots2 = pool.fetch_experts(0, [0, 1, 2, 3, 4, 5, 6, 7])
    torch.cuda.synchronize()
    warm_ms = (time.perf_counter() - t0) * 1000.0
    assert pool.hits == 8 and torch.equal(slots1, slots2)

    # Trigger evictions across another layer
    pool.fetch_experts(1, [0, 1, 2, 3, 4, 5, 6, 7])
    pool.fetch_experts(2, [0, 1, 2, 3, 4, 5, 6, 7])
    assert pool.evictions == 8
    print(f"  [PASS] LRU eviction & byte-exact DMA verified | 8-miss cold={cold_ms:.3f} ms (24 MiB) | 8-hit warm={warm_ms:.3f} ms")
    print(f"  Pool stats: {pool.stats()}")


if __name__ == "__main__":
    test_fp8_moe_triton_kernel()
    test_ple_sync_vs_async()
    test_lru_expert_pool()
    print("\nALL 3 GPU UNIT TESTS PASSED!")
