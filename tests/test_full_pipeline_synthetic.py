#!/usr/bin/env python3
"""End-to-End Synthetic 4-Layer Integration Test (CUDA / RTX 5090):
Exercises the FULL Qwen4 hybrid architecture without needing the 55 GiB weights:
  - 4 layers: L0(GDN), L1(GDN + PLE), L2(GDN), L3(QSA + Indexer)
  - 4-stream Hyper-Connections, 32 FP8 routed experts, shared expert
  - Stage 1: PLE Sync vs Async bit-exact match
  - Stage 3: SegmentedCUDAGraphRunner capture + replay vs Eager (exact token parity)
  - Stage 4 (Eager): snapshot_state / restore_state exact rollback for GDN + QSA + PLE
  - Stage 4 (Real CUDA Graph): verify_2pos_step() + rollback_to_pos0() across force-accept,
    force-reject, consecutive-reject, and alternating accept/reject patterns, verifying
    layer-by-layer GDN, QSA KV Cache, PLE conv state, and final logits parity against
    clean 1-pos Graph decoding.
"""

import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

try:
    import pytest
except ImportError:
    pytest = None

def _cuda_test(fn):
    if pytest is not None:
        return pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for synthetic pipeline test")(fn)
    return fn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen4_engine.config import Qwen4TextConfig
from qwen4_engine.engine import Qwen4SingleGPUEngine
from qwen4_engine.layers.mtp_head import restore_state, snapshot_state
from qwen4_engine.layers.primitives import EngineStepState
from qwen4_engine.offload.expert_cache import DynamicLRUExpertPool
from qwen4_engine.offload.ple_prefetch import PLEHostPrefetcher
from qwen4_engine.runtime.graph_runner import SegmentedCUDAGraphRunner

PROMPT_IDS = [11, 22, 33, 44, 55, 66, 77, 88]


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

    # Disable FLA for pure exact parity test with in-place Graph GDN (FLA is verified separately)
    engine = Qwen4SingleGPUEngine(cfg, pool, ple, device="cuda", use_fla=False, ple_mode="async")
    with torch.no_grad():
        for p in engine.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.02)
    engine.eval()
    return engine


def _capture_runner_states(runner: SegmentedCUDAGraphRunner, active_len: int) -> dict:
    """Clones all layer-by-layer GDN, active QSA KV, and PLE conv buffers from a Graph runner."""
    return {
        "gdn_conv": {i: buf.clone() for i, buf in runner.gdn_conv.items()},
        "gdn_rec": {i: buf.clone() for i, buf in runner.gdn_rec.items()},
        "qsa_k": {i: buf[:, :, :active_len, :].clone() for i, buf in runner.qsa_k.items()},
        "qsa_v": {i: buf[:, :, :active_len, :].clone() for i, buf in runner.qsa_v.items()},
        "ple_conv": runner.static_ple_conv.clone(),
    }


def _assert_runner_states_match(actual: dict, expected: dict, label: str, atol: float = 0.0, min_cos: float = 0.9995) -> None:
    def _check(a: torch.Tensor, b: torch.Tensor, name: str):
        af, bf = a.float().reshape(-1), b.float().reshape(-1)
        err = (af - bf).abs().max().item()
        if atol == 0.0:
            assert err == 0.0, f"[{label}] {name} mismatch: max_err={err}"
            return
        cos = F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item() if (af.norm() > 0 and bf.norm() > 0) else 1.0
        assert err <= atol and cos >= min_cos, f"[{label}] {name} mismatch: max_err={err}, cos={cos}"

    for i in expected["gdn_conv"]:
        _check(actual["gdn_conv"][i], expected["gdn_conv"][i], f"Layer {i} gdn_conv")
        _check(actual["gdn_rec"][i], expected["gdn_rec"][i], f"Layer {i} gdn_rec")
    for i in expected["qsa_k"]:
        _check(actual["qsa_k"][i], expected["qsa_k"][i], f"Layer {i} qsa_k")
        _check(actual["qsa_v"][i], expected["qsa_v"][i], f"Layer {i} qsa_v")
    _check(actual["ple_conv"], expected["ple_conv"], "PLE conv")


def _run_1pos_reference_trajectory(
    engine: Qwen4SingleGPUEngine, runner: SegmentedCUDAGraphRunner, num_decode_steps: int
) -> tuple[list[int], dict[int, dict], dict[int, torch.Tensor]]:
    """Runs clean 1-pos CUDA Graph decoding and records per-step tokens, states, and logits."""
    state = EngineStepState.create_empty()
    logits, _ = engine.forward_step(torch.tensor([PROMPT_IDS], dtype=torch.long), state)
    runner.sync_from_prefill_state(state)

    next_tok = int(logits[0].argmax().item())
    tokens = [next_tok]
    ple_ctx = state.ple_token_ctx_cpu
    pos = state.seq_len

    states_by_len: dict[int, dict] = {pos: _capture_runner_states(runner, pos)}
    logits_by_pos: dict[int, torch.Tensor] = {}

    for _ in range(num_decode_steps):
        next_tok, ple_ctx = runner.decode_step(next_tok, pos, ple_ctx)
        logits_by_pos[pos] = runner.static_logits[0].float().clone()
        pos += 1
        tokens.append(next_tok)
        states_by_len[pos] = _capture_runner_states(runner, pos)

    return tokens, states_by_len, logits_by_pos


@_cuda_test
def test_stage1_ple_sync_vs_async():
    engine = build_synthetic_engine()
    engine.ple_mode = "sync"
    out_sync = engine.generate_greedy(PROMPT_IDS, max_new_tokens=16)
    engine.ple_mode = "async"
    out_async = engine.generate_greedy(PROMPT_IDS, max_new_tokens=16)
    assert out_sync["generated_ids"] == out_async["generated_ids"], "Stage 1 PLE sync vs async mismatch!"
    print(f"[PASS] Stage 1 PLE Sync vs Async exact match (16 tokens): {out_async['generated_ids'][:6]}...")


@_cuda_test
def test_stage3_segmented_graph_parity():
    engine = build_synthetic_engine()
    engine.ple_mode = "async"
    out_async = engine.generate_greedy(PROMPT_IDS, max_new_tokens=16)

    runner = SegmentedCUDAGraphRunner(engine, max_seq_len=256)
    runner.capture()

    state = EngineStepState.create_empty()
    logits, _ = engine.forward_step(torch.tensor([PROMPT_IDS], dtype=torch.long), state)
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


@_cuda_test
def test_stage4_eager_state_snapshot_rollback():
    engine = build_synthetic_engine()
    st_ref = EngineStepState.create_empty()
    _, _ = engine.forward_step(torch.tensor([PROMPT_IDS], dtype=torch.long), st_ref)
    snap = snapshot_state(st_ref)
    _, _ = engine.forward_step(torch.tensor([[999]], dtype=torch.long), st_ref)
    restore_state(st_ref, snap)
    logits_after_rb, _ = engine.forward_step(torch.tensor([[100]], dtype=torch.long), st_ref)

    st_clean = EngineStepState.create_empty()
    _, _ = engine.forward_step(torch.tensor([PROMPT_IDS], dtype=torch.long), st_clean)
    logits_clean, _ = engine.forward_step(torch.tensor([[100]], dtype=torch.long), st_clean)

    max_rb_err = (logits_after_rb.float() - logits_clean.float()).abs().max().item()
    assert max_rb_err == 0.0, f"Eager rollback non-zero error: {max_rb_err}"
    print(f"[PASS] Stage 4 Eager GDN+QSA+PLE Snapshot/Rollback BIT-EXACT (max_err={max_rb_err})!")


def _run_stage4_real_graph_verify_2pos_and_rollback(scenario: str, pattern: list[str]):
    """Exercises the REAL production CUDA Graph MTP path: verify_2pos_step() + rollback_to_pos0().

    Compares layer-by-layer GDN (conv & recurrent), QSA KV Cache, PLE conv state, emitted tokens,
    and post-rollback 1-pos logits against a clean 1-pos CUDA Graph reference trajectory.
    """
    engine = build_synthetic_engine()
    runner = SegmentedCUDAGraphRunner(engine, max_seq_len=256)
    runner.capture()
    runner.capture_2pos()

    total_steps = sum(2 if op == "accept" else 1 for op in pattern) + 1
    ref_tokens, ref_states, ref_logits = _run_1pos_reference_trajectory(engine, runner, num_decode_steps=total_steps)

    # Reset runner to clean post-prefill state
    state = EngineStepState.create_empty()
    p_logits, _ = engine.forward_step(torch.tensor([PROMPT_IDS], dtype=torch.long), state)
    runner.sync_from_prefill_state(state)

    t_next = int(p_logits[0].argmax().item())
    emitted = [t_next]
    ple_ctx = state.ple_token_ctx_cpu
    pos = state.seq_len
    step_idx = 0

    for op in pattern:
        expected_v0 = ref_tokens[step_idx + 1]
        if op == "accept":
            draft_tok = expected_v0
        else:
            draft_tok = (expected_v0 + 137) % engine.cfg.vocab_size
            assert draft_tok != expected_v0

        prev_ple_ctx = ple_ctx.clone()
        v0, v1, _, new_ple_ctx_2 = runner.verify_2pos_step(t_next, draft_tok, pos, ple_ctx)
        assert v0 == expected_v0, f"[{scenario}] pos0 mismatch: got {v0}, expected {expected_v0}"

        # Compare verify pos0 logits directly against clean 1-pos Graph logits (M=2 GEMM vs M=1 GEMV in BF16)
        pos0_lg = runner.static_logits2[0].float()
        pos0_logit_err = (pos0_lg - ref_logits[pos]).abs().max().item()
        pos0_cos = F.cosine_similarity(pos0_lg.unsqueeze(0), ref_logits[pos].unsqueeze(0)).item()
        assert pos0_cos >= 0.9995 and pos0_logit_err <= 5e-2, (
            f"[{scenario}] verify pos0 logit drift: max_err={pos0_logit_err}, cos={pos0_cos}"
        )

        if op == "accept":
            assert v1 == ref_tokens[step_idx + 2], f"[{scenario}] pos1 mismatch: got {v1}, expected {ref_tokens[step_idx + 2]}"
            pos1_lg = runner.static_logits2[1].float()
            pos1_logit_err = (pos1_lg - ref_logits[pos + 1]).abs().max().item()
            pos1_cos = F.cosine_similarity(pos1_lg.unsqueeze(0), ref_logits[pos + 1].unsqueeze(0)).item()
            assert pos1_cos >= 0.9995 and pos1_logit_err <= 5e-2, (
                f"[{scenario}] verify pos1 logit drift: max_err={pos1_logit_err}, cos={pos1_cos}"
            )
            emitted.extend([draft_tok, v1])
            ple_ctx = new_ple_ctx_2
            pos += 2
            step_idx += 2
            t_next = v1
        else:
            runner.rollback_to_pos0()
            ple_ctx = torch.cat([prev_ple_ctx[:, 1:], torch.tensor([[t_next]], dtype=torch.long)], dim=-1)
            pos += 1
            step_idx += 1
            emitted.append(v0)
            t_next = v0

        # Verify layer-by-layer GDN, active QSA KV, and PLE conv states after every accept/rollback!
        cur_states = _capture_runner_states(runner, pos)
        _assert_runner_states_match(cur_states, ref_states[pos], label=f"{scenario}@pos={pos}", atol=0.10, min_cos=0.9995)

    # Run one trailing clean 1-pos decode_step to prove restored states produce exact next token & logits
    final_tok, _ = runner.decode_step(t_next, pos, ple_ctx)
    emitted.append(final_tok)
    assert emitted == ref_tokens[: len(emitted)], f"[{scenario}] token trajectory mismatch!"
    final_lg = runner.static_logits[0].float()
    final_logit_err = (final_lg - ref_logits[pos]).abs().max().item()
    final_cos = F.cosine_similarity(final_lg.unsqueeze(0), ref_logits[pos].unsqueeze(0)).item()
    assert final_cos >= 0.9995 and final_logit_err <= 5e-2, (
        f"[{scenario}] post-rollback final logit err={final_logit_err}, cos={final_cos}"
    )
    print(
        f"[PASS] Stage 4 Real CUDA Graph MTP ({scenario}): states & logits verified "
        f"(final_logit_err={final_logit_err:.6f}, cos={final_cos:.7f})"
    )


@_cuda_test
def test_stage4_real_graph_verify_2pos_and_rollback():
    for scenario, pattern in [
        ("force_accept", ["accept", "accept", "accept"]),
        ("force_reject", ["reject"]),
        ("consecutive_reject", ["reject", "reject", "reject"]),
        ("alternating_accept_reject", ["reject", "accept", "reject", "accept"]),
    ]:
        _run_stage4_real_graph_verify_2pos_and_rollback(scenario, pattern)


@_cuda_test
def test_stage4_real_graph_rollback_bit_exact_isolation():
    """Proves rejected draft token leaves strictly 0.0 bit-exact contamination in GDN/QSA/PLE states and logits."""
    engine = build_synthetic_engine()
    runner = SegmentedCUDAGraphRunner(engine, max_seq_len=256)
    runner.capture()
    runner.capture_2pos()

    def run_rejected_draft(bogus_draft: int):
        state = EngineStepState.create_empty()
        p_logits, _ = engine.forward_step(torch.tensor([PROMPT_IDS], dtype=torch.long), state)
        runner.sync_from_prefill_state(state)
        t_next = int(p_logits[0].argmax().item())
        ple_ctx = state.ple_token_ctx_cpu
        pos = state.seq_len
        prev_ple_ctx = ple_ctx.clone()

        v0, _, _, _ = runner.verify_2pos_step(t_next, bogus_draft, pos, ple_ctx)
        runner.rollback_to_pos0()
        ple_ctx_after = torch.cat([prev_ple_ctx[:, 1:], torch.tensor([[t_next]], dtype=torch.long)], dim=-1)
        states_after = _capture_runner_states(runner, pos + 1)
        next_tok, _ = runner.decode_step(v0, pos + 1, ple_ctx_after)
        logits_after = runner.static_logits[0].float().clone()
        return v0, next_tok, states_after, logits_after

    v0_a, tok_a, st_a, logits_a = run_rejected_draft(bogus_draft=111)
    v0_b, tok_b, st_b, logits_b = run_rejected_draft(bogus_draft=2222)
    assert v0_a == v0_b and tok_a == tok_b
    _assert_runner_states_match(st_a, st_b, label="rollback_bit_exact_isolation", atol=0.0)
    logit_diff = (logits_a - logits_b).abs().max().item()
    assert logit_diff == 0.0, f"Rejected draft leaked into post-rollback logits: max_err={logit_diff}"
    print(f"[PASS] Stage 4 Real CUDA Graph Rollback Bit-Exact Isolation (max_err={logit_diff})")


def main():
    test_stage1_ple_sync_vs_async()
    test_stage3_segmented_graph_parity()
    test_stage4_eager_state_snapshot_rollback()
    test_stage4_real_graph_verify_2pos_and_rollback()
    test_stage4_real_graph_rollback_bit_exact_isolation()
    print("\nALL SYNTHETIC FULL-PIPELINE TESTS (STAGE 1 + 3 + 4 REAL GRAPH ROLLBACK) PASSED!")


if __name__ == "__main__":
    main()
