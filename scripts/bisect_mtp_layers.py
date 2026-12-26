#!/usr/bin/env python3
"""Layer-by-layer 1-pos vs 2-pos (pos0) hidden-state & MoE top-8 routing bisect tool.

Used to diagnose first-step numerical divergence between `SegmentedCUDAGraphRunner.decode_step()`
(M=1 GEMV) and `SegmentedCUDAGraphRunner.verify_2pos_step()` (M=2 GEMM) BEFORE any MTP rollback.

Usage:
    python scripts/bisect_mtp_layers.py \
      --model-dir /root/autodl-tmp/Qwen4-35B-A3B-FP8 \
      --prompt-key en
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qwen4_engine.engine import Qwen4SingleGPUEngine
from qwen4_engine.layers.mtp_head import Qwen4MTPDrafter
from qwen4_engine.layers.primitives import EngineStepState
from qwen4_engine.runtime.graph_runner import SegmentedCUDAGraphRunner
from scripts.run_v3_1_validation import DOMAIN_PROMPTS, ORIG_V3_PROMPT, target_prefill_with_h4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bisect 1-pos vs 2-pos pos0 hidden state and MoE routing layer-by-layer")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompt-key", choices=["orig_v3", *DOMAIN_PROMPTS.keys()], default="en")
    parser.add_argument("--slots", type=int, default=6144)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--print-all-layers", action="store_true", help="Print every layer 0..39 regardless of error")
    return parser.parse_args()


@torch.inference_mode()
def main() -> int:
    args = parse_args()
    from transformers import AutoTokenizer

    prompts = {"orig_v3": ORIG_V3_PROMPT, **DOMAIN_PROMPTS}
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    engine = Qwen4SingleGPUEngine.from_pretrained(
        args.model_dir, num_expert_slots=args.slots, miss_batch_size=8, ple_mode="async", prewarm=True
    )
    runner = SegmentedCUDAGraphRunner(engine, max_seq_len=args.max_seq_len)
    drafter = Qwen4MTPDrafter.from_pretrained(args.model_dir, engine)
    runner.capture()
    runner.capture_2pos()

    prompt_ids = tok(prompts[args.prompt_key], return_tensors="pt")["input_ids"][0].tolist()

    # 1. Run prefill once and freeze the exact post-prefill state for both arms
    st = EngineStepState.create_empty()
    p_logits, p_h4 = target_prefill_with_h4(engine, prompt_ids, st)
    t_next = int(p_logits[0].argmax().item())
    m_st = EngineStepState.create_empty()
    draft_tok = drafter.draft_step(
        p_h4, torch.tensor([prompt_ids[1:] + [t_next]], dtype=torch.long, device=engine.device), m_st
    )
    pos = st.seq_len
    ple_ctx = st.ple_token_ctx_cpu.clone()
    print(f"Prompt key={args.prompt_key}, len={pos}, t_next={t_next}, draft_tok={draft_tok}", flush=True)

    # 2. Trace 1-pos decode_step layer-by-layer
    runner.sync_from_prefill_state(st)
    tok_cpu = torch.tensor([[t_next]], dtype=torch.long)
    runner.static_tok_id.fill_(t_next)
    runner.static_pos_id.fill_(pos)
    runner.embed_graph.replay()
    cur_stream = torch.cuda.current_stream(engine.device)
    pool = engine.expert_pool

    h1_layers: dict[int, torch.Tensor] = {}
    e1_layers: dict[int, list[int]] = {}
    ple1_emb: torch.Tensor | None = None
    for i in range(runner.L):
        if i == 1:
            pe = engine.ple_prefetcher.consume_prefetched()
            ple1_emb = pe[0, 0].float().cpu().clone()
            runner.static_ple_emb.copy_(pe)
        runner.seg_a_graphs[i].replay()
        if i == 0:
            engine.ple_prefetcher.prefetch_async(tok_cpu, ple_ctx)
        cur_stream.synchronize()
        sl = runner.host_readback[0].tolist()
        el = runner.host_readback[1].tolist()
        e1_layers[i] = el
        if -1 not in sl:
            for e in el:
                pool._lru.move_to_end((i, e))
        else:
            runner.static_slot_ids.copy_(pool.fetch_experts(i, el))
        runner.seg_b_graphs[i].replay()
        cur_stream.synchronize()
        h1_layers[i] = runner.static_hidden[0, 0].float().cpu().clone()
    runner.head_graph.replay()
    cur_stream.synchronize()
    lg1 = runner.static_logits[0].float().cpu().clone()

    # 3. Trace 2-pos verify_2pos_step layer-by-layer from the EXACT SAME post-prefill state
    runner.sync_from_prefill_state(st)
    tok2_cpu = torch.tensor([[t_next, draft_tok]], dtype=torch.long)
    runner.static_tok2_ids[0, 0] = t_next
    runner.static_tok2_ids[0, 1] = draft_tok
    runner.static_pos2_ids[0, 0] = pos
    runner.static_pos2_ids[0, 1] = pos + 1
    runner.embed2_graph.replay()

    print("Layer | h_cos     | h_max_err | eids_same | e1_only -> e2_only", flush=True)
    for i in range(runner.L):
        if i == 1:
            pe2 = engine.ple_prefetcher.consume_prefetched()
            ple2_emb = pe2[0, 0].float().cpu().clone()
            print(f"PLE pos0 diff: max_err={(ple1_emb - ple2_emb).abs().max().item():.6f}", flush=True)
            runner.static_ple2_emb.copy_(pe2)
        runner.seg2_a_graphs[i].replay()
        if i == 0:
            engine.ple_prefetcher.prefetch_async(tok2_cpu, ple_ctx)
        cur_stream.synchronize()
        s0 = runner.host_readback2[0].tolist()
        s1 = runner.host_readback2[1].tolist()
        e0 = runner.host_readback2[2].tolist()
        e1 = runner.host_readback2[3].tolist()
        if (-1 not in s0) and (-1 not in s1):
            for e in e0:
                pool._lru.move_to_end((i, e))
            for e in e1:
                pool._lru.move_to_end((i, e))
        else:
            uniq = list(dict.fromkeys(e0 + e1))
            u_slots = pool.fetch_experts(i, uniq).tolist()
            mp = dict(zip(uniq, u_slots))
            for k_i, e in enumerate(e0):
                runner.host_slot2_push[0, k_i] = mp[e]
            for k_i, e in enumerate(e1):
                runner.host_slot2_push[1, k_i] = mp[e]
            runner.static_slot2_ids.copy_(runner.host_slot2_push, non_blocking=True)
        runner.seg2_b_graphs[i].replay()
        cur_stream.synchronize()
        h2 = runner.static_h2[0, 0].float().cpu().clone()
        h1 = h1_layers[i]
        cos = F.cosine_similarity(h1.unsqueeze(0), h2.unsqueeze(0)).item()
        merr = (h1 - h2).abs().max().item()
        same_order = e1_layers[i] == e0
        if args.print_all_layers or (not same_order) or merr > 0.05 or i in (0, 1, 2, 3, 19, 39):
            print(
                f"L{i:02d}   | {cos:.7f} | {merr:9.5f} | {str(same_order):9s} | "
                f"{set(e1_layers[i]) - set(e0)} -> {set(e0) - set(e1_layers[i])}",
                flush=True,
            )

    runner.head2_graph.replay()
    cur_stream.synchronize()
    lg2 = runner.static_logits2[0].float().cpu().clone()
    print(
        f"FINAL logits: cos={F.cosine_similarity(lg1.unsqueeze(0), lg2.unsqueeze(0)).item():.7f}, "
        f"max_err={(lg1 - lg2).abs().max().item():.5f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
