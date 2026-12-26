#!/usr/bin/env python3
"""V3.1 CPU-runnable correctness regression tests (works with both `pytest` and standalone `python`):
  1. QSA sparse attention mask sentinel-column fix (no index-0 scatter collision at 2047/2048/2049).
  2. `scripts/verify_alignment.py` strict failure checks (empty/short candidates, missing anchor layers).
  3. `SegmentedCUDAGraphRunner` & `MTPGraphRunner` explicit sequence-length bounds protection.
"""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from qwen4_engine.config import Qwen4TextConfig
from qwen4_engine.layers.primitives import (
    EngineStepState,
    Qwen4QSAIndexer,
    Qwen4RotaryEmbedding,
    Qwen4SparseAttention,
    build_sparse_qsa_mask,
)
from qwen4_engine.offload.expert_cache import DynamicLRUExpertPool
from qwen4_engine.runtime.graph_runner import MTPGraphRunner, SegmentedCUDAGraphRunner
import run_v3_1_validation
import verify_alignment


def _assert_raises_value_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError as exc:
        assert "out of bounds" in str(exc), f"Unexpected ValueError message: {exc}"
        return
    raise AssertionError(f"Expected ValueError('...out of bounds...') from {fn.__name__}")


def _reference_sparse_mask(topk_idx: torch.Tensor, kv_len: int, dtype: torch.dtype) -> torch.Tensor:
    B, S, K = topk_idx.shape
    ref = torch.full((B, 1, S, kv_len), float("-inf"), dtype=dtype)
    for b in range(B):
        for s in range(S):
            for k in range(K):
                idx = int(topk_idx[b, s, k].item())
                if 0 <= idx < kv_len:
                    ref[b, 0, s, idx] = 0.0
    return ref


def test_qsa_sparse_mask_no_index0_collision():
    """Invalid -1 slots must never overwrite valid KV index 0 (which previously caused NaN rows)."""
    kv_len = 2049
    topk_idx = torch.full((1, 3, 16), -1, dtype=torch.long)
    # Row 0: valid index 0 followed by many -1s (exact failure mode of clamp_min(0) scatter_)
    topk_idx[0, 0, 0] = 0
    # Row 1: -1s before and after valid index 0 and 5
    topk_idx[0, 1, 3] = 0
    topk_idx[0, 1, 7] = 5
    # Row 2: valid boundary index kv_len - 1 alongside 0 and -1
    topk_idx[0, 2, 0] = 0
    topk_idx[0, 2, 1] = kv_len - 1

    mask = build_sparse_qsa_mask(topk_idx, kv_len=kv_len, dtype=torch.float32)
    ref = _reference_sparse_mask(topk_idx, kv_len=kv_len, dtype=torch.float32)

    assert mask.shape == (1, 1, 3, kv_len)
    assert torch.equal(mask, ref)
    assert mask[0, 0, 0, 0].item() == 0.0
    assert mask[0, 0, 1, 0].item() == 0.0
    assert mask[0, 0, 1, 5].item() == 0.0
    assert mask[0, 0, 2, 0].item() == 0.0
    assert mask[0, 0, 2, kv_len - 1].item() == 0.0

    # Softmax over every row must be finite (no all -inf row -> NaN)
    probs = torch.softmax(mask, dim=-1)
    assert torch.isfinite(probs).all()


def _check_qsa_indexer_boundary(seq_len: int):
    torch.manual_seed(7)
    cfg = Qwen4TextConfig(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        partial_rotary_factor=0.25,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
    )
    rotary = Qwen4RotaryEmbedding(cfg, device="cpu")
    indexer = Qwen4QSAIndexer(cfg, layer_idx=3)
    state = EngineStepState.create_empty()

    x = torch.randn(1, seq_len, cfg.hidden_size, dtype=torch.bfloat16) * 0.1
    pos_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    pos_emb = rotary(x, pos_ids)

    topk_idx = indexer(x, pos_emb, state, past_len=0)
    if seq_len <= 2048:
        assert topk_idx is None
    else:
        assert topk_idx is not None
        # Confirm length 2049 actually exercises both valid 0 and invalid -1 on query 0
        row0 = topk_idx[0, 0]
        assert (row0 == 0).any() and (row0 == -1).any()

        mask = build_sparse_qsa_mask(topk_idx, kv_len=seq_len, dtype=torch.bfloat16)
        assert mask.shape == (1, 1, seq_len, seq_len)

        # Every query position must attend to at least 1 valid causal KV position (never all -inf)
        attended_counts = (mask == 0.0).sum(dim=-1)
        assert (attended_counts >= 1).all()
        # Query 0 must attend to KV 0 and nothing beyond 0
        assert mask[0, 0, 0, 0].item() == 0.0
        assert (mask[0, 0, 0, 1:] == float("-inf")).all()
        # Strict causality across all 2049 positions
        q_pos = torch.arange(seq_len).view(1, 1, seq_len, 1)
        k_pos = torch.arange(seq_len).view(1, 1, 1, seq_len)
        future_mask = k_pos > q_pos
        assert (mask[future_mask] == float("-inf")).all()


def test_qsa_indexer_and_mask_boundaries_2047_2048_2049():
    """Verify QSA indexer + sparse mask behavior across exact 2047 / 2048 / 2049 boundary lengths."""
    for seq_len in (2047, 2048, 2049):
        _check_qsa_indexer_boundary(seq_len)


def test_qsa_sparse_attention_forward_no_nan_over_budget():
    """Run full Qwen4SparseAttention forward past indexer_budget on CPU (prefill + incremental decode)."""
    torch.manual_seed(11)
    cfg = Qwen4TextConfig(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        partial_rotary_factor=0.25,
        indexer_budget=64,
        indexer_compress_ratio=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
    )
    rotary = Qwen4RotaryEmbedding(cfg, device="cpu")
    attn = Qwen4SparseAttention(cfg, layer_idx=0)
    state = EngineStepState.create_empty()

    # Prefill 65 tokens (> budget=64) -> triggers sparse mask path directly
    x_pre = torch.randn(1, 65, cfg.hidden_size, dtype=torch.bfloat16) * 0.05
    pos_pre = torch.arange(65, dtype=torch.long).unsqueeze(0)
    out_pre = attn(x_pre, rotary(x_pre, pos_pre), state, past_len=0)
    assert out_pre.shape == (1, 65, cfg.hidden_size)
    assert torch.isfinite(out_pre).all()

    # Incremental decode at pos=65 (total kv_len=66 > budget=64)
    x_dec = torch.randn(1, 1, cfg.hidden_size, dtype=torch.bfloat16) * 0.05
    pos_dec = torch.tensor([[65]], dtype=torch.long)
    out_dec = attn(x_dec, rotary(x_dec, pos_dec), state, past_len=65)
    assert out_dec.shape == (1, 1, cfg.hidden_size)
    assert torch.isfinite(out_dec).all()


def _make_alignment_record(prompt_idx: int, tokens: list[int], anchors: dict[int, torch.Tensor]) -> dict:
    return {
        "prompt_idx": prompt_idx,
        "generated_ids": list(tokens),
        "step0_top5_ids": [tokens[0], 1, 2, 3, 4] if tokens else [],
        "step0_top5_logits": [10.0, 9.0, 8.0, 7.0, 6.0] if tokens else [],
        "anchor_hidden": {k: v.clone() for k, v in anchors.items()},
    }


def test_verify_alignment_rejects_false_passes():
    h0 = torch.tensor([1.0, 2.0, 3.0, 4.0])
    h3 = torch.tensor([4.0, 3.0, 2.0, 1.0])
    ref_recs = [
        _make_alignment_record(0, [10, 20, 30], {0: h0, 3: h3}),
        _make_alignment_record(1, [40, 50, 60], {0: h0, 3: h3}),
    ]
    ref_payload = {"anchor_layers": [0, 3], "records": ref_recs}

    # 1. Exact match passes
    assert verify_alignment.compare_records(ref_payload, ref_recs, cos_thresh=0.9995, require_exact_tokens=True) is True

    # 2. Empty candidate list must FAIL (previously false-passed via zip)
    assert verify_alignment.compare_records(ref_payload, [], cos_thresh=0.9995, require_exact_tokens=True) is False

    # 3. Shorter candidate list must FAIL (previously false-passed via zip truncation)
    assert verify_alignment.compare_records(ref_payload, ref_recs[:1], cos_thresh=0.9995, require_exact_tokens=True) is False

    # 4. Missing all anchor layers must FAIL (previously skipped via continue)
    cand_no_anchors = [
        _make_alignment_record(0, [10, 20, 30], {}),
        _make_alignment_record(1, [40, 50, 60], {}),
    ]
    assert verify_alignment.compare_records(ref_payload, cand_no_anchors, cos_thresh=0.9995, require_exact_tokens=True) is False

    # 5. Missing a single required anchor layer must FAIL
    cand_partial_anchors = [
        _make_alignment_record(0, [10, 20, 30], {0: h0}),
        _make_alignment_record(1, [40, 50, 60], {0: h0, 3: h3}),
    ]
    assert verify_alignment.compare_records(ref_payload, cand_partial_anchors, cos_thresh=0.9995, require_exact_tokens=True) is False

    # 6. Mismatched prompt_idx must FAIL
    cand_wrong_idx = [
        _make_alignment_record(1, [10, 20, 30], {0: h0, 3: h3}),
        _make_alignment_record(0, [40, 50, 60], {0: h0, 3: h3}),
    ]
    assert verify_alignment.compare_records(ref_payload, cand_wrong_idx, cos_thresh=0.9995, require_exact_tokens=True) is False


def test_graph_runner_sequence_bounds_checks():
    """Verify decode_step, verify_2pos_step, and MTPGraphRunner reject out-of-bounds positions cleanly."""
    dummy_runner = SegmentedCUDAGraphRunner.__new__(SegmentedCUDAGraphRunner)
    dummy_runner.max_seq_len = 16
    dummy_runner._captured = True
    dummy_runner._captured2 = True

    dummy_ple_ctx = torch.zeros((1, 2), dtype=torch.long)

    # sync_from_prefill_state bounds
    bad_state = EngineStepState.create_empty()
    bad_state.seq_len = 16
    _assert_raises_value_error(dummy_runner.sync_from_prefill_state, bad_state)

    # 1-pos decode_step bounds: pos < 0 or pos >= max_seq_len
    _assert_raises_value_error(dummy_runner.decode_step, 1, -1, dummy_ple_ctx)
    _assert_raises_value_error(dummy_runner.decode_step, 1, 16, dummy_ple_ctx)

    # 2-pos verify_2pos_step bounds: pos0 + 1 >= max_seq_len (pos0 == 15 needs slot 16!)
    _assert_raises_value_error(dummy_runner.verify_2pos_step, 1, 2, -1, dummy_ple_ctx)
    _assert_raises_value_error(dummy_runner.verify_2pos_step, 1, 2, 15, dummy_ple_ctx)
    _assert_raises_value_error(dummy_runner.verify_2pos_step, 1, 2, 16, dummy_ple_ctx)

    # MTPGraphRunner bounds
    dummy_mtp = MTPGraphRunner.__new__(MTPGraphRunner)
    dummy_mtp.max_seq_len = 16
    dummy_mtp._captured = True

    dummy_mtp.seq_len = 16
    _assert_raises_value_error(dummy_mtp.draft_1tok, torch.zeros((1, 1, 8)), 1)
    assert dummy_mtp.seq_len == 16  # must not mutate seq_len on failed bounds check

    dummy_mtp.seq_len = 15
    _assert_raises_value_error(dummy_mtp.draft_2tok, torch.zeros((1, 2, 8)), 1, 2)
    assert dummy_mtp.seq_len == 15  # must not mutate seq_len on failed bounds check

    _assert_raises_value_error(dummy_mtp.sync_from_prefill_state, bad_state)


def test_lru_clear_cache_and_validation_script_helpers():
    """Verify DynamicLRUExpertPool.clear_cache() in-place reset and run_v3_1_validation helpers on CPU."""
    import tempfile
    from collections import OrderedDict

    # 1. Test clear_cache() preserves tensor identity while resetting LRU state & gpu_slot_table
    dummy_pool = DynamicLRUExpertPool.__new__(DynamicLRUExpertPool)
    dummy_pool.num_slots = 4
    dummy_pool._lru = OrderedDict({(0, 1): 0, (1, 2): 1})
    dummy_pool._free_slots = [3, 2]
    dummy_pool.gpu_slot_table = torch.tensor([[0, -1, -1], [-1, -1, 1]], dtype=torch.int32)
    orig_data_ptr = dummy_pool.gpu_slot_table.data_ptr()
    dummy_pool.hits = 10
    dummy_pool.misses = 2
    dummy_pool.evictions = 1
    dummy_pool.h2d_bytes = 12345
    dummy_pool.refill_batches = 2

    dummy_pool.clear_cache(reset_telemetry=True)
    assert dummy_pool.gpu_slot_table.data_ptr() == orig_data_ptr
    assert len(dummy_pool._lru) == 0
    assert dummy_pool._free_slots == [3, 2, 1, 0]
    assert (dummy_pool.gpu_slot_table == -1).all()
    assert dummy_pool.hits == 0 and dummy_pool.misses == 0 and dummy_pool.h2d_bytes == 0

    # 2. Test validation script CLI parsing, exact-length prompt builder, and atomic JSON checkpointing
    args = run_v3_1_validation.parse_args(["--model-dir", "/tmp/model", "--resume", "--with-breakdown"])
    assert args.resume is True and args.with_breakdown is True and args.slots == 6144

    class _DummyTokenizer:
        def __call__(self, text, add_special_tokens=True):
            toks = [abs(hash(w)) % 10000 + 10 for w in text.split()]
            if add_special_tokens:
                toks = [1] + toks
            return {"input_ids": toks}

    for target_len in (128, 512, 1024, 1536, 2049):
        ids = run_v3_1_validation.build_exact_length_prompt_ids(_DummyTokenizer(), target_len)
        assert len(ids) == target_len

    summary = run_v3_1_validation.summarize_values([10.0, 20.0, 30.0])
    assert summary == {"mean": 20.0, "p50": 20.0, "min": 10.0, "max": 30.0}

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ckpt.json"
        run_v3_1_validation.atomic_write_json(p, {"metadata": {"k": 1}, "stages": {"synthetic": {"all_passed": True}}})
        loaded = run_v3_1_validation.load_checkpoint(p)
        assert loaded["stages"]["synthetic"]["all_passed"] is True


def main():
    tests = [
        test_qsa_sparse_mask_no_index0_collision,
        test_qsa_indexer_and_mask_boundaries_2047_2048_2049,
        test_qsa_sparse_attention_forward_no_nan_over_budget,
        test_verify_alignment_rejects_false_passes,
        test_graph_runner_sequence_bounds_checks,
        test_lru_clear_cache_and_validation_script_helpers,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nALL {len(tests)} V3.1 CPU CORRECTNESS TESTS PASSED!")


if __name__ == "__main__":
    main()
