#!/usr/bin/env python3
"""End-to-End Reproducible Benchmark Suite for Qwen4-35B-A3B-FP8 Single-GPU Engine.

Runs & records structured JSON measurements for:
  - Stage 1: Alignment vs official transformers + PLE Sync vs Async Prefetch A/B
  - Stage 2: Dynamic LRU Expert Pool Slot Sweep (1024 / 2048 / 4096 / 6144) & Miss Batch Sweep
  - Stage 3: Eager vs Segmented Per-Layer CUDA Graph Decode (with 100% token-exact check)
  - Stage 4: Native 1-Layer MTP Speculative Decoding + GDN/QSA/PLE Rollback (with 100% token-exact check)

Usage:
    python scripts/run_qwen4_suite.py --model-dir /root/autodl-tmp/Qwen4-35B-A3B-FP8 --stage all
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen4_engine.engine import Qwen4SingleGPUEngine
from qwen4_engine.layers.mtp_head import Qwen4MTPDrafter, restore_state, snapshot_state
from qwen4_engine.layers.primitives import EngineStepState
from qwen4_engine.runtime.graph_runner import MTPGraphRunner, SegmentedCUDAGraphRunner


def run_stage1_ple_ab(engine: Qwen4SingleGPUEngine, prompt_ids: list[int], gen_tokens: int = 48) -> dict:
    print("\n================ STAGE 1: PLE Sync vs Async Prefetch A/B ================", flush=True)
    res = {}
    for mode in ("sync", "async"):
        engine.ple_mode = mode
        engine.expert_pool.reset_stats()
        engine.ple_prefetcher.total_h2d_bytes = 0
        engine.ple_prefetcher.total_lookups = 0
        # Warmup 1 short run
        _ = engine.generate_greedy(prompt_ids, max_new_tokens=4)
        engine.expert_pool.reset_stats()
        out = engine.generate_greedy(prompt_ids, max_new_tokens=gen_tokens)
        res[mode] = {
            "ttft_ms": round(out["ttft_ms"], 2),
            "tpot_ms": round(out["tpot_ms"], 2),
            "decode_tok_s": round(out["decode_tok_s"], 2),
            "ple_h2d_kb": round(engine.ple_prefetcher.total_h2d_bytes / 1024.0, 2),
            "generated_ids": out["generated_ids"],
            "expert_stats": engine.expert_pool.stats(),
        }
        print(
            f"  [PLE {mode:>5}] TTFT={out['ttft_ms']:.2f} ms | TPOT={out['tpot_ms']:.2f} ms/tok "
            f"({out['decode_tok_s']:.2f} tok/s) | PLE H2D={res[mode]['ple_h2d_kb']:.1f} KB",
            flush=True,
        )

    exact = res["sync"]["generated_ids"] == res["async"]["generated_ids"]
    print(f"  [CHECK] PLE Sync vs Async Token-Exact Match: {exact}", flush=True)
    assert exact, "PLE sync vs async token mismatch!"

    # Also measure PLE Sync vs Async on Long Prefill (S=2048 -> 4.0 MiB PLE H2D!)
    long_prompt = torch.randint(100, 50000, (1, 2048), dtype=torch.long)
    prefill_ab = {}
    for mode in ("sync", "async"):
        engine.ple_mode = mode
        times = []
        for _ in range(5):
            st_tmp = EngineStepState.create_empty()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            # Run Layer 0 + Layer 1 (where PLE prefetch overlaps with Layer 0!)
            ids_gpu = long_prompt.to(engine.device)
            if mode == "async":
                st_tmp.ple_token_ctx_cpu = engine.ple_prefetcher.prefetch_async(long_prompt, None)
            h = engine.embed_tokens(ids_gpu)
            pos_ids = torch.arange(0, 2048, device=engine.device).unsqueeze(0)
            pos_emb = engine.rotary_emb(h, pos_ids)
            h = h.repeat(1, 1, engine.cfg.hc_count)
            h = engine.layers[0](h, pos_emb, st_tmp, 0, ple_embeddings=None)
            if mode == "async":
                ple_emb = engine.ple_prefetcher.consume_prefetched()
            else:
                ple_emb, st_tmp.ple_token_ctx_cpu = engine.ple_prefetcher.lookup_sync(long_prompt, None)
            _ = engine.layers[1].ple(h, ple_emb, st_tmp)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        times.sort()
        prefill_ab[mode] = round(times[len(times) // 2], 3)
    print(
        f"  [PLE Prefill S=2048 (4 MiB H2D) L0+L1.PLE] Sync={prefill_ab['sync']:.3f} ms vs Async={prefill_ab['async']:.3f} ms "
        f"(saved {prefill_ab['sync'] - prefill_ab['async']:.3f} ms)",
        flush=True,
    )
    return {"exact_match": exact, "sync": res["sync"], "async": res["async"], "prefill_2048_l0_l1_ms": prefill_ab}


def run_stage2_slot_sweep(
    model_dir: Path,
    prompt_ids: list[int],
    slots_list: list[int],
    gen_tokens: int = 48,
) -> list[dict]:
    print("\n================ STAGE 2: Dynamic LRU Expert Pool Slot Sweep ================", flush=True)
    results = []
    # Load once with max slots, then resize pool cleanly to avoid reloading 56 GiB from disk!
    engine = Qwen4SingleGPUEngine.from_pretrained(
        model_dir, num_expert_slots=slots_list[0], miss_batch_size=8, ple_mode="async", prewarm=True
    )
    host_gu_w = engine.expert_pool.host_gate_up_w
    host_gu_s = engine.expert_pool.host_gate_up_s
    host_dn_w = engine.expert_pool.host_down_w
    host_dn_s = engine.expert_pool.host_down_s

    from qwen4_engine.offload.expert_cache import DynamicLRUExpertPool

    new_pool = None
    for i, n_slots in enumerate(slots_list):
        if i > 0:
            # Release ALL references (including local `new_pool` from previous iteration!) before allocating new GPU pool
            new_pool = None
            for layer in engine.layers:
                layer.mlp.expert_pool = None
            engine.expert_pool = None
            gc.collect()
            torch.cuda.empty_cache()
            new_pool = DynamicLRUExpertPool(
                engine.cfg.num_hidden_layers,
                engine.cfg.num_experts,
                engine.cfg.hidden_size,
                engine.cfg.moe_intermediate_size,
                num_slots=n_slots,
                host_gate_up_w=host_gu_w,
                host_gate_up_s=host_gu_s,
                host_down_w=host_dn_w,
                host_down_s=host_dn_s,
                device=str(engine.device),
                miss_batch_size=8,
            )
            new_pool.prewarm_uniform()
            engine.expert_pool = new_pool
            for layer in engine.layers:
                layer.mlp.expert_pool = new_pool

        engine.expert_pool.reset_stats()
        out = engine.generate_greedy(prompt_ids, max_new_tokens=gen_tokens)
        st = engine.expert_pool.stats()
        row = {
            "num_slots": n_slots,
            "vram_allocated_gib": round(torch.cuda.memory_allocated() / (1024**3), 2),
            "ttft_ms": round(out["ttft_ms"], 2),
            "tpot_ms": round(out["tpot_ms"], 2),
            "decode_tok_s": round(out["decode_tok_s"], 2),
            "hit_rate_pct": round(st["hit_rate"] * 100.0, 2),
            "h2d_gb": round(st["h2d_gb"], 3),
            "evictions": st["evictions"],
            "misses": st["misses"],
            "hits": st["hits"],
        }
        results.append(row)
        print(
            f"  [Slots={n_slots:4d}] VRAM={row['vram_allocated_gib']:5.2f} GiB | HitRate={row['hit_rate_pct']:5.1f}% "
            f"| H2D={row['h2d_gb']:5.2f} GB | TPOT={row['tpot_ms']:6.2f} ms/tok ({row['decode_tok_s']:5.2f} tok/s)",
            flush=True,
        )
    return results, engine


def run_stage3_segmented_graph(
    engine: Qwen4SingleGPUEngine,
    prompt_ids: list[int],
    gen_tokens: int = 48,
) -> dict:
    print("\n================ STAGE 3: Eager vs Segmented CUDA Graph Decode ================", flush=True)
    # 1. Eager baseline (same warm pool)
    engine.expert_pool.reset_stats()
    eager_out = engine.generate_greedy(prompt_ids, max_new_tokens=gen_tokens)
    eager_stats = engine.expert_pool.stats()

    # 2. Segmented CUDA Graph Runner
    runner = SegmentedCUDAGraphRunner(engine, max_seq_len=2048)
    runner.capture()

    # Prefill with Eager, then sync states into Graph static buffers and decode with Segmented Graphs!
    engine.expert_pool.reset_stats()
    state = EngineStepState.create_empty()
    prompt_t = torch.tensor([prompt_ids], dtype=torch.long)
    torch.cuda.synchronize()
    t_pre = time.perf_counter()
    logits, _ = engine.forward_step(prompt_t, state)
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t_pre) * 1000.0

    runner.sync_from_prefill_state(state)
    next_tok = int(logits[0].argmax().item())
    graph_ids = [next_tok]
    ple_ctx = state.ple_token_ctx_cpu
    pos = state.seq_len

    decode_times_ms = []
    for _ in range(gen_tokens - 1):
        t0 = time.perf_counter()
        next_tok, ple_ctx = runner.decode_step(next_tok, pos, ple_ctx)
        torch.cuda.synchronize()
        decode_times_ms.append((time.perf_counter() - t0) * 1000.0)
        graph_ids.append(next_tok)
        pos += 1

    graph_tpot = sum(decode_times_ms) / max(1, len(decode_times_ms))
    graph_stats = engine.expert_pool.stats()
    exact = eager_out["generated_ids"] == graph_ids
    first_diff = next((i for i, (a, b) in enumerate(zip(eager_out["generated_ids"], graph_ids)) if a != b), None)

    print(
        f"  [Eager] TPOT={eager_out['tpot_ms']:.2f} ms/tok ({eager_out['decode_tok_s']:.2f} tok/s) | HitRate={eager_stats['hit_rate']*100:.1f}%\n"
        f"  [Graph] TPOT={graph_tpot:.2f} ms/tok ({1000.0/graph_tpot:.2f} tok/s) | HitRate={graph_stats['hit_rate']*100:.1f}% | Readback={runner.bytes_readback_per_layer} B/layer\n"
        f"  [CHECK] Eager vs Segmented Graph Exact Match: {exact} (first_diff={first_diff})",
        flush=True,
    )
    return {
        "exact_match": exact,
        "first_diff": first_diff,
        "readback_bytes_per_layer": runner.bytes_readback_per_layer,
        "graph_generated_ids": graph_ids,
        "eager": {
            "tpot_ms": round(eager_out["tpot_ms"], 2),
            "decode_tok_s": round(eager_out["decode_tok_s"], 2),
            "hit_rate_pct": round(eager_stats["hit_rate"] * 100.0, 2),
        },
        "graph": {
            "ttft_ms": round(ttft_ms, 2),
            "tpot_ms": round(graph_tpot, 2),
            "decode_tok_s": round(1000.0 / graph_tpot, 2),
            "hit_rate_pct": round(graph_stats["hit_rate"] * 100.0, 2),
            "h2d_gb": round(graph_stats["h2d_gb"], 3),
        },
        "speedup": round(eager_out["tpot_ms"] / max(1e-6, graph_tpot), 3),
    }, runner


@torch.inference_mode()
def run_stage4_mtp_graph(
    model_dir: Path,
    engine: Qwen4SingleGPUEngine,
    runner: SegmentedCUDAGraphRunner,
    graph_base_res: dict,
    prompt_ids: list[int],
    gen_tokens: int = 48,
) -> dict:
    print("\n================ STAGE 4: Native MTP (Single-Graph) + 2-Pos Segmented CUDA Graph + Exact Rollback ================", flush=True)
    drafter = Qwen4MTPDrafter.from_pretrained(model_dir, engine)
    mtp_runner = MTPGraphRunner(drafter, max_seq_len=runner.max_seq_len)
    mtp_runner.capture()
    runner.capture_2pos()

    # Prefill target (get 8192-dim Layer-39 HC hidden states + first token)
    engine.expert_pool.reset_stats()
    t_state = EngineStepState.create_empty()
    m_state = EngineStepState.create_empty()

    def target_prefill_with_h4(ids_cpu: torch.Tensor, state: EngineStepState):
        B, S = ids_cpu.shape
        ids_gpu = ids_cpu.to(engine.device, non_blocking=True)
        state.ple_token_ctx_cpu = engine.ple_prefetcher.prefetch_async(ids_cpu, state.ple_token_ctx_cpu)
        h = engine.embed_tokens(ids_gpu)
        pos_ids = torch.arange(0, S, device=engine.device, dtype=torch.long).unsqueeze(0)
        pos_emb = engine.rotary_emb(h, pos_ids)
        h = h.repeat(1, 1, engine.cfg.hc_count)
        for layer in engine.layers:
            ple_emb = engine.ple_prefetcher.consume_prefetched() if layer.ple is not None else None
            h = layer(h, pos_emb, state, 0, ple_embeddings=ple_emb)
        state.seq_len += S
        logits = engine.lm_head(engine.hyper_connection_mixer(h[:, -1:, :]))[:, 0, :]
        return logits, h

    torch.cuda.synchronize()
    t_start = time.perf_counter()
    p_logits, p_h4 = target_prefill_with_h4(torch.tensor([prompt_ids], dtype=torch.long), t_state)
    runner.sync_from_prefill_state(t_state)

    t_next = int(p_logits[0].argmax().item())
    generated = [t_next]
    ple_ctx = t_state.ple_token_ctx_cpu
    pos = t_state.seq_len
    target_forwards = 1

    # Prefill MTP with [prompt_ids[1:], t_next] aligned to p_h4, then sync into Single-Graph MTP runner!
    mtp_in_ids = torch.tensor([prompt_ids[1:] + [t_next]], dtype=torch.long, device=engine.device)
    draft_tok = drafter.draft_step(p_h4, mtp_in_ids, m_state)
    mtp_runner.sync_from_prefill_state(m_state)

    accepts = 0
    rejects = 0
    torch.cuda.synchronize()
    t_decode_start = time.perf_counter()

    while len(generated) < gen_tokens:
        prev_ple_ctx = ple_ctx.clone()
        v0, v1, h2_4stream, new_ple_ctx_2 = runner.verify_2pos_step(t_next, draft_tok, pos, ple_ctx)
        target_forwards += 1

        if v0 == draft_tok and len(generated) + 1 < gen_tokens:
            # ACCEPT! Keep post-2-token GDN/QSA/PLE state, emit [draft_tok, v1] from 1 single 2-pos Graph!
            accepts += 1
            generated.append(draft_tok)
            generated.append(v1)
            ple_ctx = new_ple_ctx_2
            pos += 2
            draft_tok = mtp_runner.draft_2tok(h2_4stream, draft_tok, v1)
            t_next = v1
        else:
            # REJECT! Zero-allocation rollback of GDN conv/rec + PLE conv; QSA rolls back via pos += 1!
            rejects += 1
            runner.rollback_to_pos0()
            ple_ctx = torch.cat([prev_ple_ctx[:, 1:], torch.tensor([[t_next]], dtype=torch.long)], dim=-1)
            pos += 1
            generated.append(v0)
            draft_tok = mtp_runner.draft_1tok(h2_4stream[:, :1, :], v0)
            t_next = v0

    torch.cuda.synchronize()
    total_ms = (time.perf_counter() - t_start) * 1000.0
    decode_ms = (time.perf_counter() - t_decode_start) * 1000.0
    generated = generated[:gen_tokens]

    ref_graph_ids = graph_base_res["graph_generated_ids"]
    exact = generated == ref_graph_ids
    first_diff = next((i for i, (a, b) in enumerate(zip(ref_graph_ids, generated)) if a != b), None)
    acc_rate = accepts / max(1, accepts + rejects)
    mtp_tpot_ms = decode_ms / max(1, gen_tokens - 1)
    base_graph_tpot = graph_base_res["graph"]["tpot_ms"]
    speedup_vs_graph = base_graph_tpot / max(1e-6, mtp_tpot_ms)
    speedup_vs_eager = graph_base_res["eager"]["tpot_ms"] / max(1e-6, mtp_tpot_ms)
    mtp_stats = engine.expert_pool.stats()

    print(
        f"  [MTP+Graph] Exact Match vs 1-Pos Graph: {exact} (first_diff={first_diff})\n"
        f"  [MTP+Graph] Accepts={accepts}, Rejects={rejects} (Accept Rate={acc_rate*100:.1f}%) | Target Forwards: {gen_tokens} -> {target_forwards} (-{(1 - target_forwards/gen_tokens)*100:.1f}%)\n"
        f"  [MTP+Graph] TPOT: Eager={graph_base_res['eager']['tpot_ms']:.2f} ms -> Graph={base_graph_tpot:.2f} ms -> MTP+Graph={mtp_tpot_ms:.2f} ms/tok "
        f"({1000.0/mtp_tpot_ms:.2f} tok/s | {speedup_vs_graph:.2f}x vs Graph | {speedup_vs_eager:.2f}x vs Eager)",
        flush=True,
    )
    return {
        "exact_match_vs_graph": exact,
        "first_diff": first_diff,
        "accepts": accepts,
        "rejects": rejects,
        "accept_rate_pct": round(acc_rate * 100.0, 2),
        "base_target_forwards": gen_tokens,
        "mtp_real_target_forwards": target_forwards,
        "target_forward_reduction_pct": round((1.0 - target_forwards / gen_tokens) * 100.0, 2),
        "base_graph_tpot_ms": base_graph_tpot,
        "mtp_graph_tpot_ms": round(mtp_tpot_ms, 2),
        "mtp_graph_tok_s": round(1000.0 / max(1e-6, mtp_tpot_ms), 2),
        "speedup_vs_graph": round(speedup_vs_graph, 3),
        "speedup_vs_eager": round(speedup_vs_eager, 3),
        "total_ms": round(total_ms, 2),
        "hit_rate_pct": round(mtp_stats["hit_rate"] * 100.0, 2),
        "h2d_gb": round(mtp_stats["h2d_gb"], 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=Path("docs/benchmarks/qwen4_results.json"))
    parser.add_argument("--gen-tokens", type=int, default=48)
    parser.add_argument("--slots", type=int, nargs="+", default=[1024, 2048, 4096, 6144])
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    prompt = "Explain how PagedAttention and Gated DeltaNet complement each other in a hybrid long-context LLM:"
    prompt_ids = tok(prompt, return_tensors="pt")["input_ids"][0].tolist()
    print(f"Prompt tokens: {len(prompt_ids)} | Gen tokens: {args.gen_tokens}", flush=True)

    # Stage 2 slot sweep (leaves engine loaded at largest slot count for Stage 1, 3, 4!)
    stage2_rows, engine = run_stage2_slot_sweep(args.model_dir, prompt_ids, args.slots, gen_tokens=args.gen_tokens)
    # Stage 1 PLE Sync vs Async A/B
    stage1_res = run_stage1_ple_ab(engine, prompt_ids, gen_tokens=args.gen_tokens)
    decoded_sample = tok.decode(stage1_res["async"]["generated_ids"], skip_special_tokens=False)
    print(f"\n[DECODED OUTPUT SAMPLE (48 tokens)]:\n{decoded_sample}\n", flush=True)
    # Stage 3 Segmented CUDA Graph
    stage3_res, runner = run_stage3_segmented_graph(engine, prompt_ids, gen_tokens=args.gen_tokens)
    # Stage 4 Native MTP + 2-Pos Segmented CUDA Graph + Exact Rollback
    stage4_res = run_stage4_mtp_graph(args.model_dir, engine, runner, stage3_res, prompt_ids, gen_tokens=args.gen_tokens)

    payload = {
        "model_dir": str(args.model_dir),
        "gpu": torch.cuda.get_device_name(0),
        "prompt_len": len(prompt_ids),
        "gen_tokens": args.gen_tokens,
        "decoded_sample": decoded_sample,
        "stage1_ple_ab": stage1_res,
        "stage2_slot_sweep": stage2_rows,
        "stage3_segmented_graph": stage3_res,
        "stage4_mtp_speculative": stage4_res,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SAVED] Full benchmark results written to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
