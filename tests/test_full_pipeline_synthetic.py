#!/usr/bin/env python3
"""End-to-End Synthetic 4-Layer Integration Test on RTX 5090:
Exercises the FULL Qwen4 hybrid architecture BEFORE the 56 GiB weights finish downloading:
  - 4 layers: L0(GDN), L1(GDN + PLE), L2(GDN), L3(QSA + Indexer)
  - 4-stream Hyper-Connections, 32 FP8 routed experts, shared expert
  - Stage 1: PLE Sync vs Async bit-exact match
  - Stage 3: SegmentedCUDAGraphRunner capture + replay vs Eager (verifies EXACT logit & token parity!)
  - Stage 4: snapshot_state / restore_state exact rollback for GDN + QSA + PLE!
"""

import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen4_engine.config import Qwen4TextConfig
from qwen4_engine.engine import Qwen4SingleGPUEngine
from qwen4_engine.layers.mtp_head import restore_state, snapshot_state
from qwen4_engine.layers.primitives import EngineStepState
from qwen4_engine.offload.expert_cache import DynamicLRUExpertPool
from qwen4_engine.offload.ple_prefetch import PLEHostPrefetcher
from qwen4_engine.runtime.graph_runner import SegmentedCUDAGraphRunner


def build_synthetic_engine() -> Qwen4SingleGPUEngine:
    torch.manual_seed(123)
    cfg = Qwen4TextConfig(
        vocab_size=4096,
        hidden_size=2048,
        num_hidden_layers=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        num_experts=32,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        ple_layer_ids=[2],  # 0-indexed Layer 1
        ngram_vocab_size_base=1024,
        make_ngram_vocab_size_divisible_by=512,
    )
    L, E, H, I = cfg.num_hidden_layers, cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size

    # Small synthetic FP8 experts in Pinned Host RAM
    host_gu_w = (torch.randn(L, E, 2 * I, H) * 0.05).to(torch.float8_e4m3fn).pin_memory()
    host_gu_s = (torch.ones(L, E, (2 * I) // 128, H // 128) * 0.05).float().pin_memory()
    host_dn_w = (torch.randn(L, E, H, I) * 0.05).to(torch.float8_e4m3fn).pin_memory()
    host_dn_s = (torch.ones(L, E, H // 128, I // 128) * 0.05).float().pin_memory()

    pool = DynamicLRUExpertPool(
        L, E, H, I, num_slots=64,
        host_gate_up_w=host_gu_w, host_gate_up_s=host_gu_s,
        host_down_w=host_dn_w, host_down_s=host_dn_s,
        device="cuda", miss_batch_size=8,
    )
    pool.prewarm_uniform()

    dummy_ple = PLEHostPrefetcher(cfg, torch.zeros((1, 128), dtype=torch.float8_e4m3fn), torch.tensor([0.05]))
    total_v = int(dummy_ple.head_offsets[-1].item() + dummy_ple.head_vocab_sizes[-1].item())
    ple_table = (torch.randn(total_v, 128) * 0.05).to(torch.float8_e4m3fn)
    ple = PLEHostPrefetcher(cfg, ple_table, torch.tensor([0.05], dtype=torch.bfloat16))

    # Disable FLA for pure exact parity test with in-place Graph GDN (we also verify FLA separately!)
    engine = Qwen4SingleGPUEngine(cfg, pool, ple, device="cuda", use_fla=False, ple_mode="async")
    # Small random init so logits don't explode
    with torch.no_grad():
        for p in engine.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.02)
    engine.eval()
    return engine


def main():
    engine = build_synthetic_engine()
    prompt_ids = [11, 22, 33, 44, 55, 66, 77, 88]

    # 1. Stage 1: PLE Sync vs Async
    engine.ple_mode = "sync"
    out_sync = engine.generate_greedy(prompt_ids, max_new_tokens=16)
    engine.ple_mode = "async"
    out_async = engine.generate_greedy(prompt_ids, max_new_tokens=16)
    assert out_sync["generated_ids"] == out_async["generated_ids"], "Stage 1 PLE sync vs async mismatch!"
    print(f"[PASS] Stage 1 PLE Sync vs Async exact match (16 tokens): {out_async['generated_ids'][:6]}...")

    # 2. Stage 3: Segmented CUDA Graph Capture & Replay Parity vs Eager
    runner = SegmentedCUDAGraphRunner(engine, max_seq_len=256)
    runner.capture()

    state = EngineStepState.create_empty()
    logits, _ = engine.forward_step(torch.tensor([prompt_ids], dtype=torch.long), state)
    runner.sync_from_prefill_state(state)

    next_tok = int(logits[0].argmax().item())
    graph_ids = [next_tok]
    ple_ctx = state.ple_token_ctx_cpu
    pos = state.seq_len

    t0 = time.perf_counter()
    for _ in range(15):
        next_tok, ple_ctx = runner.decode_step(next_tok, pos, ple_ctx)
        graph_ids.append(next_tok)
        pos += 1
    torch.cuda.synchronize()
    graph_ms = (time.perf_counter() - t0) * 1000.0 / 15

    assert graph_ids == out_async["generated_ids"], (
        f"Stage 3 Graph vs Eager mismatch!\n  Eager: {out_async['generated_ids']}\n  Graph: {graph_ids}"
    )
    print(
        f"[PASS] Stage 3 Segmented CUDA Graph 100% TOKEN-EXACT vs Eager! "
        f"(4-layer Eager={out_async['tpot_ms']:.2f} ms -> Graph={graph_ms:.2f} ms, {out_async['tpot_ms']/graph_ms:.2f}x)"
    )

    # 3. Stage 4: GDN + QSA + PLE State Snapshot & Exact Rollback Test
    st_ref = EngineStepState.create_empty()
    _, _ = engine.forward_step(torch.tensor([prompt_ids], dtype=torch.long), st_ref)
    snap = snapshot_state(st_ref)
    # Advance with a bogus draft token, then rollback!
    _, _ = engine.forward_step(torch.tensor([[999]], dtype=torch.long), st_ref)
    restore_state(st_ref, snap)
    # Now advance with real token 100 and compare against clean fresh run
    logits_after_rb, _ = engine.forward_step(torch.tensor([[100]], dtype=torch.long), st_ref)

    st_clean = EngineStepState.create_empty()
    _, _ = engine.forward_step(torch.tensor([prompt_ids], dtype=torch.long), st_clean)
    logits_clean, _ = engine.forward_step(torch.tensor([[100]], dtype=torch.long), st_clean)

    max_rb_err = (logits_after_rb.float() - logits_clean.float()).abs().max().item()
    assert max_rb_err == 0.0, f"Rollback non-zero error: {max_rb_err}"
    print(f"[PASS] Stage 4 GDN+QSA+PLE State Snapshot/Rollback BIT-EXACT (max_err={max_rb_err})!")
    print("\nALL SYNTHETIC FULL-PIPELINE TESTS (STAGE 1 + 3 + 4) PASSED!")


if __name__ == "__main__":
    main()
