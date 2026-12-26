#!/usr/bin/env python3
"""V3.1 Resumable Turnkey Validation & Benchmark Suite for Qwen4-35B-A3B-FP8 (Single RTX 5090).

Designed to complete all P0 correctness & real-world performance validation in a SINGLE rented
RTX 5090 session (2-3h budget) with atomic per-stage JSON checkpointing (`--resume`).

Stages (executed in priority order):
  1. `synthetic`      : CPU V3.1 unit tests + real-GPU 4-layer synthetic Graph MTP rollback (4 modes + 0.0 isolation).
  2. `mtp_diag`       : Original V3 prompt `first_diff: 1` root-cause diagnosis + 5-domain MTP vs 1-pos Graph alignment
                        with Top-5 logits, Top1-Top2 margin, and `max_abs_err` / cosine similarity at pos0.
  3. `cache_modes`    : 5-domain (zh/en/code/math/qa) benchmark across 4 cache regimes:
                        `cold_empty`, `uniform_prewarm`, `cross_domain_stream`, and `warm_repeat`,
                        explicitly separating Prefill vs Decode hit rates and H2D transfer volume.
  4. `context_ladder` : Prompt length sweep (128 / 512 / 1024 / 1536) x 128 output tokens (TTFT, TPOT, peak VRAM).
  5. `qsa_over_2048`  : Real 35B Eager forward at length 2049 (+4 decode steps) verifying V3.1 QSA sentinel mask (no NaN).
  6. `breakdown`      : Optional (`--with-breakdown`) single-token critical-path & per-module CUDA Event timing breakdown.

Example usage on RTX 5090:
    python scripts/run_v3_1_validation.py \
      --model-dir /root/autodl-tmp/Qwen4-35B-A3B-FP8 \
      --out-json docs/benchmarks/v3_1_validation_results.json \
      --resume
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qwen4_engine.engine import Qwen4SingleGPUEngine
from qwen4_engine.layers.mtp_head import Qwen4MTPDrafter
from qwen4_engine.layers.primitives import EngineStepState
from qwen4_engine.runtime.graph_runner import MTPGraphRunner, SegmentedCUDAGraphRunner

ALL_STAGES = ["synthetic", "mtp_diag", "cache_modes", "context_ladder", "qsa_over_2048", "breakdown"]

ORIG_V3_PROMPT = (
    "Explain how PagedAttention and Gated DeltaNet complement each other in a hybrid long-context LLM:"
)

DOMAIN_PROMPTS: dict[str, str] = {
    "zh": "请简明清晰地解释为什么大模型在 Decode 阶段通常受限于显存带宽，而 Prefill 阶段更容易受限于计算算力：",
    "en": "Describe how CUDA Graphs reduce host launch overhead during autoregressive LLM decoding and why dynamic MoE routing complicates full-model capture:",
    "code": "Write a clean, production-grade Python class implementing a thread-safe O(1) LRU cache with capacity eviction and hit-rate telemetry:\n```python\n",
    "math": "Solve step by step and double-check the final answer: A GPU has 1,579.5 GB/s sustained read bandwidth. If each decode step reads 5.63 GB of active weights plus 102 MB over a 56 GB/s PCIe link without overlap, what is the lower-bound latency in milliseconds?",
    "qa": "Compare Tensor Parallelism (TP), Pipeline Parallelism (PP), and Expert Parallelism (EP) for serving sparse MoE models on PCIe-connected GPUs without NVLink:",
}

CROSS_DOMAIN_EXTRA: dict[str, str] = {
    "zh2": "在单张 32 GB 显存的 GPU 上部署超过 50 GB 的 MoE 模型时，主机内存分级卸载需要重点解决哪些系统瓶颈？",
    "en2": "Explain why speculative decoding with a lightweight draft model remains mathematically lossless under greedy decoding and what states must be rolled back on rejection:",
}

CONTEXT_SEED_PARAGRAPHS = [
    "Modern large language model inference separates prefill and decode phases because their hardware bottlenecks differ fundamentally. ",
    "During prefill, processing many prompt tokens in parallel achieves high arithmetic intensity and saturates Tensor Cores. ",
    "During decode, generating one token per sequence requires streaming billions of weight bytes from device memory for minimal compute. ",
    "Hybrid architectures combine linear recurrent layers such as Gated DeltaNet with periodic sparse full-attention layers to bound KV cache growth. ",
    "When sparse Mixture-of-Experts models exceed single-GPU VRAM, an O(1) cross-layer LRU pool backed by pinned host RAM preserves locality. ",
]


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def load_checkpoint(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"metadata": {}, "stages": {}}


def collect_environment_metadata(args: argparse.Namespace) -> dict[str, Any]:
    def _run_short(cmd: list[str]) -> str:
        try:
            out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=5)
            return out.strip()
        except Exception:
            return "unknown"

    triton_ver = "not_installed"
    try:
        import triton

        triton_ver = getattr(triton, "__version__", "unknown")
    except Exception:
        pass

    host_ram_gib = None
    try:
        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
            host_ram_gib = round(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / (1024**3), 2)
    except Exception:
        pass

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gib = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0
    )
    pcie_info = _run_short(
        ["nvidia-smi", "--query-gpu=pcie.link.gen.current,pcie.link.width.current,driver_version", "--format=csv,noheader"]
    )

    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_commit": _run_short(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"]),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
        "triton_version": triton_ver,
        "gpu_name": gpu_name,
        "vram_gib": vram_gib,
        "pcie_and_driver": pcie_info,
        "host_ram_gib": host_ram_gib,
        "model_dir": str(args.model_dir),
        "num_slots": args.slots,
        "max_seq_len": args.max_seq_len,
    }


def build_exact_length_prompt_ids(tokenizer, target_len: int) -> list[int]:
    """Constructs a coherent multi-paragraph prompt trimmed to an exact token count."""
    header = "Read the following systems engineering notes and summarize the key single-GPU MoE bottlenecks:\n"
    footer = "\nSummary:"
    header_ids = tokenizer(header, add_special_tokens=True)["input_ids"]
    footer_ids = tokenizer(footer, add_special_tokens=False)["input_ids"]
    body_budget = max(1, target_len - len(header_ids) - len(footer_ids))

    body_text = "".join(CONTEXT_SEED_PARAGRAPHS)
    body_ids: list[int] = []
    chunk_ids = tokenizer(body_text, add_special_tokens=False)["input_ids"]
    while len(body_ids) < body_budget:
        body_ids.extend(chunk_ids)

    prompt_ids = (header_ids + body_ids[:body_budget] + footer_ids)[:target_len]
    assert len(prompt_ids) == target_len, f"Expected {target_len} tokens, got {len(prompt_ids)}"
    return prompt_ids


def summarize_values(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "min": 0.0, "max": 0.0}
    sv = sorted(values)
    return {
        "mean": round(statistics.mean(sv), 3),
        "p50": round(statistics.median(sv), 3),
        "min": round(sv[0], 3),
        "max": round(sv[-1], 3),
    }


def _pool_stats_snapshot(pool) -> dict[str, Any]:
    st = pool.stats()
    return {
        "hit_rate_pct": round(st["hit_rate"] * 100.0, 2),
        "hits": st["hits"],
        "misses": st["misses"],
        "evictions": st["evictions"],
        "h2d_gb": round(st["h2d_gb"], 4),
        "resident_count": st["resident_count"],
    }


@torch.inference_mode()
def target_prefill_with_h4(engine: Qwen4SingleGPUEngine, prompt_ids: list[int], state: EngineStepState):
    """Target prefill returning (step0_logits [1, V], layer39_h4 [1, S, 4*H])."""
    ids_cpu = torch.tensor([prompt_ids], dtype=torch.long)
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


@torch.inference_mode()
def run_1pos_graph_once(
    engine: Qwen4SingleGPUEngine,
    runner: SegmentedCUDAGraphRunner,
    prompt_ids: list[int],
    gen_tokens: int,
    record_logits_steps: int = 0,
) -> dict[str, Any]:
    """Runs 1-pos Segmented CUDA Graph with cleanly separated Prefill and Decode stats."""
    torch.cuda.reset_peak_memory_stats(engine.device)
    engine.expert_pool.reset_stats()
    state = EngineStepState.create_empty()

    torch.cuda.synchronize()
    t_pre = time.perf_counter()
    p_logits, _ = engine.forward_step(torch.tensor([prompt_ids], dtype=torch.long), state)
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t_pre) * 1000.0
    prefill_stats = _pool_stats_snapshot(engine.expert_pool)

    runner.sync_from_prefill_state(state)
    next_tok = int(p_logits[0].argmax().item())
    generated = [next_tok]
    ple_ctx = state.ple_token_ctx_cpu
    pos = state.seq_len

    engine.expert_pool.reset_stats()
    step_logits_meta: dict[int, dict[str, Any]] = {}
    step_logits_tensors: dict[int, torch.Tensor] = {}

    torch.cuda.synchronize()
    t_dec = time.perf_counter()
    for step in range(gen_tokens - 1):
        next_tok, ple_ctx = runner.decode_step(next_tok, pos, ple_ctx)
        if step < record_logits_steps:
            lg = runner.static_logits[0].float().detach().cpu()
            top5_v, top5_i = torch.topk(lg, k=5)
            step_logits_meta[step + 1] = {
                "top5_ids": top5_i.tolist(),
                "top5_logits": [round(float(v), 5) for v in top5_v.tolist()],
                "top1_top2_margin": round(float(top5_v[0] - top5_v[1]), 5),
            }
            step_logits_tensors[step + 1] = lg
        generated.append(next_tok)
        pos += 1
    torch.cuda.synchronize()
    decode_ms = (time.perf_counter() - t_dec) * 1000.0
    decode_stats = _pool_stats_snapshot(engine.expert_pool)

    tpot_ms = decode_ms / max(1, gen_tokens - 1)
    peak_vram_gib = round(torch.cuda.max_memory_allocated(engine.device) / (1024**3), 2)
    return {
        "prompt_len": len(prompt_ids),
        "gen_tokens": gen_tokens,
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms": round(tpot_ms, 2),
        "decode_tok_s": round(1000.0 / max(1e-6, tpot_ms), 2),
        "peak_vram_gib": peak_vram_gib,
        "prefill_cache": prefill_stats,
        "decode_cache": decode_stats,
        "generated_ids": generated,
        "step_logits_meta": step_logits_meta,
        "_step_logits_tensors": step_logits_tensors,
    }


@torch.inference_mode()
def run_mtp_graph_once(
    engine: Qwen4SingleGPUEngine,
    runner: SegmentedCUDAGraphRunner,
    drafter: Qwen4MTPDrafter,
    mtp_runner: MTPGraphRunner,
    prompt_ids: list[int],
    gen_tokens: int,
    record_step1_logits: bool = False,
) -> dict[str, Any]:
    """Runs Single-Graph MTP + 2-Pos Verify Segmented CUDA Graph with separated Prefill & Decode stats."""
    torch.cuda.reset_peak_memory_stats(engine.device)
    engine.expert_pool.reset_stats()
    t_state = EngineStepState.create_empty()
    m_state = EngineStepState.create_empty()

    torch.cuda.synchronize()
    t_pre = time.perf_counter()
    p_logits, p_h4 = target_prefill_with_h4(engine, prompt_ids, t_state)
    runner.sync_from_prefill_state(t_state)
    t_next = int(p_logits[0].argmax().item())
    mtp_in_ids = torch.tensor([prompt_ids[1:] + [t_next]], dtype=torch.long, device=engine.device)
    draft_tok = drafter.draft_step(p_h4, mtp_in_ids, m_state)
    mtp_runner.sync_from_prefill_state(m_state)
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t_pre) * 1000.0
    prefill_stats = _pool_stats_snapshot(engine.expert_pool)

    generated = [t_next]
    ple_ctx = t_state.ple_token_ctx_cpu
    pos = t_state.seq_len
    target_forwards = 1
    accepts = 0
    rejects = 0
    reject_history_by_gen_idx: list[int] = [0]
    first_verify_diag: dict[str, Any] = {}
    first_verify_logits_cpu: torch.Tensor | None = None

    engine.expert_pool.reset_stats()
    torch.cuda.synchronize()
    t_dec = time.perf_counter()

    while len(generated) < gen_tokens:
        if pos + 1 >= runner.max_seq_len:
            # Safe fallback to 1-pos decode right at max_seq_len - 1 boundary
            v0, ple_ctx = runner.decode_step(t_next, pos, ple_ctx)
            target_forwards += 1
            generated.append(v0)
            reject_history_by_gen_idx.append(rejects)
            pos += 1
            t_next = v0
            continue

        prev_ple_ctx = ple_ctx.clone()
        is_first_verify = target_forwards == 1
        v0, v1, h2_4stream, new_ple_ctx_2 = runner.verify_2pos_step(t_next, draft_tok, pos, ple_ctx)
        target_forwards += 1

        if is_first_verify and record_step1_logits:
            lg0 = runner.static_logits2[0].float().detach().cpu()
            top5_v, top5_i = torch.topk(lg0, k=5)
            first_verify_logits_cpu = lg0
            first_verify_diag = {
                "draft_tok_at_step1": draft_tok,
                "verify_v0": v0,
                "verify_v1": v1,
                "top5_ids": top5_i.tolist(),
                "top5_logits": [round(float(v), 5) for v in top5_v.tolist()],
                "top1_top2_margin": round(float(top5_v[0] - top5_v[1]), 5),
                "accepted_at_step1": bool(v0 == draft_tok),
            }

        if v0 == draft_tok:
            accepts += 1
            generated.append(draft_tok)
            reject_history_by_gen_idx.append(rejects)
            if len(generated) < gen_tokens:
                generated.append(v1)
                reject_history_by_gen_idx.append(rejects)
            ple_ctx = new_ple_ctx_2
            pos += 2
            if len(generated) < gen_tokens and mtp_runner.seq_len + 1 < mtp_runner.max_seq_len:
                draft_tok = mtp_runner.draft_2tok(h2_4stream, draft_tok, v1)
            t_next = v1
        else:
            rejects += 1
            runner.rollback_to_pos0()
            ple_ctx = torch.cat([prev_ple_ctx[:, 1:], torch.tensor([[t_next]], dtype=torch.long)], dim=-1)
            pos += 1
            generated.append(v0)
            reject_history_by_gen_idx.append(rejects)
            if len(generated) < gen_tokens and mtp_runner.seq_len < mtp_runner.max_seq_len:
                draft_tok = mtp_runner.draft_1tok(h2_4stream[:, :1, :], v0)
            t_next = v0

    torch.cuda.synchronize()
    decode_ms = (time.perf_counter() - t_dec) * 1000.0
    decode_stats = _pool_stats_snapshot(engine.expert_pool)
    generated = generated[:gen_tokens]

    tpot_ms = decode_ms / max(1, gen_tokens - 1)
    peak_vram_gib = round(torch.cuda.max_memory_allocated(engine.device) / (1024**3), 2)
    return {
        "prompt_len": len(prompt_ids),
        "gen_tokens": gen_tokens,
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms": round(tpot_ms, 2),
        "decode_tok_s": round(1000.0 / max(1e-6, tpot_ms), 2),
        "peak_vram_gib": peak_vram_gib,
        "accepts": accepts,
        "rejects": rejects,
        "accept_rate_pct": round(100.0 * accepts / max(1, accepts + rejects), 2),
        "target_forwards": target_forwards,
        "target_forward_reduction_pct": round((1.0 - target_forwards / max(1, gen_tokens)) * 100.0, 2),
        "prefill_cache": prefill_stats,
        "decode_cache": decode_stats,
        "generated_ids": generated,
        "reject_history_by_gen_idx": reject_history_by_gen_idx[:gen_tokens],
        "first_verify_diag": first_verify_diag,
        "_first_verify_logits_cpu": first_verify_logits_cpu,
    }


def stage_synthetic() -> dict[str, Any]:
    print("\n================ STAGE 0: Synthetic CPU + Real-GPU Graph Rollback Tests ================", flush=True)
    out: dict[str, Any] = {}
    for name, rel_path in [
        ("v3_1_cpu_correctness", "tests/test_v3_1_correctness.py"),
        ("full_pipeline_synthetic_gpu", "tests/test_full_pipeline_synthetic.py"),
    ]:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(ROOT / rel_path)],
            capture_output=True,
            text=True,
        )
        elapsed_s = round(time.perf_counter() - t0, 2)
        out[name] = {
            "passed": proc.returncode == 0,
            "returncode": proc.returncode,
            "elapsed_s": elapsed_s,
            "stdout_tail": proc.stdout.splitlines()[-20:],
            "stderr_tail": proc.stderr.splitlines()[-15:],
        }
        status = "PASS" if proc.returncode == 0 else "FAIL"
        print(f"  [{status}] {name} ({elapsed_s}s)", flush=True)
        if proc.returncode != 0:
            print(proc.stdout[-1200:], flush=True)
            print(proc.stderr[-1200:], flush=True)
    out["all_passed"] = all(v["passed"] for v in out.values())
    return out


def stage_mtp_diag(
    engine: Qwen4SingleGPUEngine,
    runner: SegmentedCUDAGraphRunner,
    drafter: Qwen4MTPDrafter,
    mtp_runner: MTPGraphRunner,
    tokenizer,
    gen_tokens: int,
) -> dict[str, Any]:
    print(f"\n================ STAGE 1: MTP Divergence Diagnosis & 5-Domain Alignment (gen={gen_tokens}) ================", flush=True)
    prompts = {"orig_v3": ORIG_V3_PROMPT, **DOMAIN_PROMPTS}
    records: dict[str, Any] = {}

    for key, text in prompts.items():
        prompt_ids = tokenizer(text, return_tensors="pt")["input_ids"][0].tolist()
        # Run on warm/consistent pool so both arms see identical expert state
        g_res = run_1pos_graph_once(engine, runner, prompt_ids, gen_tokens=gen_tokens, record_logits_steps=4)
        m_res = run_mtp_graph_once(engine, runner, drafter, mtp_runner, prompt_ids, gen_tokens=gen_tokens, record_step1_logits=True)

        g_ids = g_res["generated_ids"]
        m_ids = m_res["generated_ids"]
        first_diff = next((i for i, (a, b) in enumerate(zip(g_ids, m_ids)) if a != b), None)
        exact = g_ids == m_ids

        # Direct step-1 logit comparison between 1-pos decode_step and 2-pos verify_2pos_step pos0
        lg_1pos = g_res["_step_logits_tensors"].get(1)
        lg_2pos = m_res["_first_verify_logits_cpu"]
        step1_cmp: dict[str, Any] = {}
        if lg_1pos is not None and lg_2pos is not None:
            diff = (lg_1pos - lg_2pos).abs()
            cos = F.cosine_similarity(lg_1pos.unsqueeze(0), lg_2pos.unsqueeze(0)).item()
            step1_cmp = {
                "max_abs_err": round(float(diff.max().item()), 6),
                "mean_abs_err": round(float(diff.mean().item()), 6),
                "cos_sim": round(float(cos), 7),
                "graph_step1": g_res["step_logits_meta"].get(1, {}),
                "mtp_step1": m_res["first_verify_diag"],
            }

        rejects_before_diff = None
        diff_context = None
        if first_diff is not None:
            rejects_before_diff = m_res["reject_history_by_gen_idx"][first_diff]
            lo = max(0, first_diff - 2)
            hi = min(len(g_ids), first_diff + 6)
            diff_context = {
                "graph_tokens": g_ids[lo:hi],
                "mtp_tokens": m_ids[lo:hi],
                "graph_text": tokenizer.decode(g_ids[lo:hi], skip_special_tokens=False),
                "mtp_text": tokenizer.decode(m_ids[lo:hi], skip_special_tokens=False),
            }

        rec = {
            "prompt_len": len(prompt_ids),
            "gen_tokens": gen_tokens,
            "exact_match_graph_vs_mtp": exact,
            "first_diff": first_diff,
            "exact_prefix_tokens": gen_tokens if first_diff is None else first_diff,
            "rejects_before_first_diff": rejects_before_diff,
            "step1_logit_comparison": step1_cmp,
            "diff_context": diff_context,
            "graph_tpot_ms": g_res["tpot_ms"],
            "mtp_tpot_ms": m_res["tpot_ms"],
            "mtp_accept_rate_pct": m_res["accept_rate_pct"],
            "mtp_accepts": m_res["accepts"],
            "mtp_rejects": m_res["rejects"],
        }
        records[key] = rec
        print(
            f"  [{key:>7}] exact={exact!s:<5} first_diff={str(first_diff):<4} "
            f"step1_max_err={step1_cmp.get('max_abs_err', -1):.5f} cos={step1_cmp.get('cos_sim', -1):.7f} "
            f"g_margin={step1_cmp.get('graph_step1', {}).get('top1_top2_margin', -1):.4f} "
            f"accept={m_res['accept_rate_pct']:.1f}% ({m_res['decode_tok_s']:.1f} tok/s)",
            flush=True,
        )

    n_exact = sum(1 for r in records.values() if r["exact_match_graph_vs_mtp"])
    return {
        "summary": {
            "total_prompts": len(records),
            "exact_match_count": n_exact,
            "mean_accept_rate_pct": round(statistics.mean(r["mtp_accept_rate_pct"] for r in records.values()), 2),
        },
        "prompts": records,
    }


def stage_cache_modes(
    engine: Qwen4SingleGPUEngine,
    runner: SegmentedCUDAGraphRunner,
    drafter: Qwen4MTPDrafter,
    mtp_runner: MTPGraphRunner,
    tokenizer,
    gen_tokens: int,
) -> dict[str, Any]:
    print(f"\n================ STAGE 2: 5-Domain Cold / Uniform / Cross-Domain / Warm Cache Modes (gen={gen_tokens}) ================", flush=True)
    tokenized = {k: tokenizer(v, return_tensors="pt")["input_ids"][0].tolist() for k, v in DOMAIN_PROMPTS.items()}
    tokenized_extra = {k: tokenizer(v, return_tensors="pt")["input_ids"][0].tolist() for k, v in CROSS_DOMAIN_EXTRA.items()}

    def _strip_private(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if not k.startswith("_") and k not in ("generated_ids", "step_logits_meta", "reject_history_by_gen_idx")}

    regimes: dict[str, Any] = {}

    # 1. True cold start (0 experts resident before every prompt)
    cold_rows = {}
    for k, pids in tokenized.items():
        engine.expert_pool.clear_cache()
        g = run_1pos_graph_once(engine, runner, pids, gen_tokens=gen_tokens)
        engine.expert_pool.clear_cache()
        m = run_mtp_graph_once(engine, runner, drafter, mtp_runner, pids, gen_tokens=gen_tokens)
        cold_rows[k] = {"graph": _strip_private(g), "mtp": _strip_private(m)}
        print(
            f"  [cold_empty      | {k:>4}] Graph={g['decode_tok_s']:6.2f} tok/s (dec_hit={g['decode_cache']['hit_rate_pct']:5.1f}%, H2D={g['decode_cache']['h2d_gb']:.2f}G) | "
            f"MTP={m['decode_tok_s']:6.2f} tok/s (dec_hit={m['decode_cache']['hit_rate_pct']:5.1f}%, acc={m['accept_rate_pct']:.1f}%)",
            flush=True,
        )
    regimes["cold_empty"] = cold_rows

    # 2. Uniform prewarm before every prompt
    uniform_rows = {}
    for k, pids in tokenized.items():
        engine.expert_pool.clear_cache()
        engine.expert_pool.prewarm_uniform()
        g = run_1pos_graph_once(engine, runner, pids, gen_tokens=gen_tokens)
        engine.expert_pool.clear_cache()
        engine.expert_pool.prewarm_uniform()
        m = run_mtp_graph_once(engine, runner, drafter, mtp_runner, pids, gen_tokens=gen_tokens)
        uniform_rows[k] = {"graph": _strip_private(g), "mtp": _strip_private(m)}
        print(
            f"  [uniform_prewarm | {k:>4}] Graph={g['decode_tok_s']:6.2f} tok/s (dec_hit={g['decode_cache']['hit_rate_pct']:5.1f}%, H2D={g['decode_cache']['h2d_gb']:.2f}G) | "
            f"MTP={m['decode_tok_s']:6.2f} tok/s (dec_hit={m['decode_cache']['hit_rate_pct']:5.1f}%, acc={m['accept_rate_pct']:.1f}%)",
            flush=True,
        )
    regimes["uniform_prewarm"] = uniform_rows

    # 3. Cross-domain continuous stream (uniform prewarm ONCE, then 7 diverse requests without reset)
    stream_seq = [(k, tokenized[k]) for k in ("zh", "en", "code", "math", "qa")] + [
        ("zh2", tokenized_extra["zh2"]),
        ("en2", tokenized_extra["en2"]),
    ]
    cross_graph = {}
    engine.expert_pool.clear_cache()
    engine.expert_pool.prewarm_uniform()
    for k, pids in stream_seq:
        g = run_1pos_graph_once(engine, runner, pids, gen_tokens=gen_tokens)
        cross_graph[k] = _strip_private(g)

    cross_mtp = {}
    engine.expert_pool.clear_cache()
    engine.expert_pool.prewarm_uniform()
    for k, pids in stream_seq:
        m = run_mtp_graph_once(engine, runner, drafter, mtp_runner, pids, gen_tokens=gen_tokens)
        cross_mtp[k] = _strip_private(m)
        g = cross_graph[k]
        print(
            f"  [cross_domain    | {k:>4}] Graph={g['decode_tok_s']:6.2f} tok/s (dec_hit={g['decode_cache']['hit_rate_pct']:5.1f}%, H2D={g['decode_cache']['h2d_gb']:.2f}G) | "
            f"MTP={m['decode_tok_s']:6.2f} tok/s (dec_hit={m['decode_cache']['hit_rate_pct']:5.1f}%, acc={m['accept_rate_pct']:.1f}%)",
            flush=True,
        )
    regimes["cross_domain_stream"] = {k: {"graph": cross_graph[k], "mtp": cross_mtp[k]} for k, _ in stream_seq}

    # 4. Warm same-prompt repeat (upper bound)
    warm_rows = {}
    for k, pids in tokenized.items():
        # Warm once on this prompt, then time the repeat
        _ = run_1pos_graph_once(engine, runner, pids, gen_tokens=gen_tokens)
        g = run_1pos_graph_once(engine, runner, pids, gen_tokens=gen_tokens)
        m = run_mtp_graph_once(engine, runner, drafter, mtp_runner, pids, gen_tokens=gen_tokens)
        warm_rows[k] = {"graph": _strip_private(g), "mtp": _strip_private(m)}
        print(
            f"  [warm_repeat     | {k:>4}] Graph={g['decode_tok_s']:6.2f} tok/s (dec_hit={g['decode_cache']['hit_rate_pct']:5.1f}%, H2D={g['decode_cache']['h2d_gb']:.2f}G) | "
            f"MTP={m['decode_tok_s']:6.2f} tok/s (dec_hit={m['decode_cache']['hit_rate_pct']:5.1f}%, acc={m['accept_rate_pct']:.1f}%)",
            flush=True,
        )
    regimes["warm_repeat"] = warm_rows

    summary = {}
    for rname, rows in regimes.items():
        summary[rname] = {
            "graph_tok_s": summarize_values([r["graph"]["decode_tok_s"] for r in rows.values()]),
            "graph_tpot_ms": summarize_values([r["graph"]["tpot_ms"] for r in rows.values()]),
            "graph_decode_hit_pct": summarize_values([r["graph"]["decode_cache"]["hit_rate_pct"] for r in rows.values()]),
            "mtp_tok_s": summarize_values([r["mtp"]["decode_tok_s"] for r in rows.values()]),
            "mtp_tpot_ms": summarize_values([r["mtp"]["tpot_ms"] for r in rows.values()]),
            "mtp_decode_hit_pct": summarize_values([r["mtp"]["decode_cache"]["hit_rate_pct"] for r in rows.values()]),
            "mtp_accept_rate_pct": summarize_values([r["mtp"]["accept_rate_pct"] for r in rows.values()]),
        }

    return {"summary": summary, "regimes": regimes}


def stage_context_ladder(
    engine: Qwen4SingleGPUEngine,
    runner: SegmentedCUDAGraphRunner,
    drafter: Qwen4MTPDrafter,
    mtp_runner: MTPGraphRunner,
    tokenizer,
    lengths: list[int],
    gen_tokens: int,
    include_eager: bool,
) -> dict[str, Any]:
    print(f"\n================ STAGE 3: Context Length Ladder {lengths} (gen={gen_tokens}) ================", flush=True)
    rows = []
    for plen in lengths:
        if plen + gen_tokens >= runner.max_seq_len:
            print(f"  [SKIP] prompt_len={plen} + gen={gen_tokens} >= max_seq_len={runner.max_seq_len}", flush=True)
            continue
        pids = build_exact_length_prompt_ids(tokenizer, plen)

        eager_rec = None
        if include_eager:
            engine.expert_pool.clear_cache()
            engine.expert_pool.prewarm_uniform()
            torch.cuda.reset_peak_memory_stats(engine.device)
            e_out = engine.generate_greedy(pids, max_new_tokens=gen_tokens)
            eager_rec = {
                "ttft_ms": round(e_out["ttft_ms"], 2),
                "tpot_ms": round(e_out["tpot_ms"], 2),
                "decode_tok_s": round(e_out["decode_tok_s"], 2),
                "peak_vram_gib": round(torch.cuda.max_memory_allocated(engine.device) / (1024**3), 2),
            }

        engine.expert_pool.clear_cache()
        engine.expert_pool.prewarm_uniform()
        g = run_1pos_graph_once(engine, runner, pids, gen_tokens=gen_tokens)

        engine.expert_pool.clear_cache()
        engine.expert_pool.prewarm_uniform()
        m = run_mtp_graph_once(engine, runner, drafter, mtp_runner, pids, gen_tokens=gen_tokens)

        row = {
            "prompt_len": plen,
            "gen_tokens": gen_tokens,
            "eager": eager_rec,
            "graph": {k: v for k, v in g.items() if not k.startswith("_") and k not in ("generated_ids", "step_logits_meta")},
            "mtp": {k: v for k, v in m.items() if not k.startswith("_") and k not in ("generated_ids", "reject_history_by_gen_idx")},
        }
        rows.append(row)
        e_str = f"Eager={eager_rec['decode_tok_s']:5.2f} tok/s | " if eager_rec else ""
        print(
            f"  [P={plen:4d}, G={gen_tokens:3d}] {e_str}"
            f"Graph TTFT={g['ttft_ms']:7.1f} ms TPOT={g['tpot_ms']:5.2f} ms ({g['decode_tok_s']:6.2f} tok/s, VRAM={g['peak_vram_gib']:.2f}G) | "
            f"MTP TPOT={m['tpot_ms']:5.2f} ms ({m['decode_tok_s']:6.2f} tok/s, acc={m['accept_rate_pct']:.1f}%)",
            flush=True,
        )
    return {"rows": rows}


@torch.inference_mode()
def stage_qsa_over_2048(engine: Qwen4SingleGPUEngine, tokenizer, seq_len: int = 2049, decode_steps: int = 4) -> dict[str, Any]:
    print(f"\n================ STAGE 4: Real 35B Eager QSA Sparse Path Check (len={seq_len} > 2048) ================", flush=True)
    pids = build_exact_length_prompt_ids(tokenizer, seq_len)
    torch.cuda.reset_peak_memory_stats(engine.device)
    engine.expert_pool.reset_stats()
    state = EngineStepState.create_empty()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    logits, _ = engine.forward_step(torch.tensor([pids], dtype=torch.long), state)
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    prefill_finite = bool(torch.isfinite(logits).all().item())
    next_tok = int(logits[0].argmax().item())
    gen_ids = [next_tok]
    decode_finite_all = prefill_finite

    t1 = time.perf_counter()
    for _ in range(decode_steps):
        logits, _ = engine.forward_step(torch.tensor([[next_tok]], dtype=torch.long), state)
        decode_finite_all = decode_finite_all and bool(torch.isfinite(logits).all().item())
        next_tok = int(logits[0].argmax().item())
        gen_ids.append(next_tok)
    torch.cuda.synchronize()
    decode_ms = (time.perf_counter() - t1) * 1000.0
    tpot_ms = decode_ms / max(1, decode_steps)
    peak_vram_gib = round(torch.cuda.max_memory_allocated(engine.device) / (1024**3), 2)
    decoded_preview = tokenizer.decode(gen_ids, skip_special_tokens=False)

    res = {
        "prompt_len": seq_len,
        "decode_steps": decode_steps,
        "prefill_ms": round(prefill_ms, 2),
        "decode_tpot_ms": round(tpot_ms, 2),
        "prefill_logits_finite": prefill_finite,
        "all_logits_finite": decode_finite_all,
        "peak_vram_gib": peak_vram_gib,
        "generated_ids": gen_ids,
        "decoded_preview": decoded_preview,
    }
    print(
        f"  [QSA len={seq_len}] finite={decode_finite_all} | prefill={prefill_ms:.1f} ms | "
        f"eager_decode={tpot_ms:.2f} ms/tok | VRAM={peak_vram_gib:.2f} GiB | preview={decoded_preview!r}",
        flush=True,
    )
    assert decode_finite_all, f"Non-finite logits detected on QSA sparse path at len={seq_len}!"
    return res


@torch.inference_mode()
def stage_breakdown(
    engine: Qwen4SingleGPUEngine,
    runner: SegmentedCUDAGraphRunner,
    drafter: Qwen4MTPDrafter,
    mtp_runner: MTPGraphRunner,
    tokenizer,
    num_steps: int = 16,
) -> dict[str, Any]:
    """Measures warm 1-pos CUDA Graph critical-path phase breakdown (embed / seg_a / sync+lru / seg_b / head / mtp)."""
    print(f"\n================ STAGE 5 (Optional): Single-Token Critical-Path Breakdown ({num_steps} steps) ================", flush=True)
    pids = tokenizer(ORIG_V3_PROMPT, return_tensors="pt")["input_ids"][0].tolist()
    # Warm up pool on this prompt first and capture clean uninstrumented 1-pos baseline
    _ = run_1pos_graph_once(engine, runner, pids, gen_tokens=num_steps + 4)
    uninst = run_1pos_graph_once(engine, runner, pids, gen_tokens=num_steps + 4)

    state = EngineStepState.create_empty()
    p_logits, p_h4 = target_prefill_with_h4(engine, pids, state)
    runner.sync_from_prefill_state(state)
    next_tok = int(p_logits[0].argmax().item())
    ple_ctx = state.ple_token_ctx_cpu
    pos = state.seq_len

    pool = engine.expert_pool
    cur_stream = torch.cuda.current_stream(engine.device)
    totals = {"embed_ms": 0.0, "ple_consume_ms": 0.0, "seg_a_ms": 0.0, "sync_and_lru_ms": 0.0, "seg_b_ms": 0.0, "head_ms": 0.0}

    for _ in range(num_steps):
        tok_cpu = torch.tensor([[next_tok]], dtype=torch.long)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        runner.static_tok_id.fill_(next_tok)
        runner.static_pos_id.fill_(pos)
        runner.embed_graph.replay()
        torch.cuda.synchronize()
        totals["embed_ms"] += (time.perf_counter() - t0) * 1000.0

        new_ple_ctx = None
        for i in range(runner.L):
            if i == 1:
                tp = time.perf_counter()
                ple_emb = engine.ple_prefetcher.consume_prefetched()
                runner.static_ple_emb.copy_(ple_emb)
                torch.cuda.synchronize()
                totals["ple_consume_ms"] += (time.perf_counter() - tp) * 1000.0

            ev_a0 = torch.cuda.Event(enable_timing=True)
            ev_a1 = torch.cuda.Event(enable_timing=True)
            t_wall_a = time.perf_counter()
            ev_a0.record(cur_stream)
            runner.seg_a_graphs[i].replay()
            ev_a1.record(cur_stream)
            if i == 0:
                new_ple_ctx = engine.ple_prefetcher.prefetch_async(tok_cpu, ple_ctx)
            cur_stream.synchronize()
            t_after_sync = time.perf_counter()
            seg_a_gpu_ms = ev_a0.elapsed_time(ev_a1)
            totals["seg_a_ms"] += seg_a_gpu_ms

            t_lru0 = time.perf_counter()
            slots_list = runner.host_readback[0].tolist()
            eids_list = runner.host_readback[1].tolist()
            if -1 not in slots_list:
                for eid in eids_list:
                    pool._lru.move_to_end((i, eid))
                pool.hits += runner.K
            else:
                updated_slots = pool.fetch_experts(i, eids_list)
                runner.static_slot_ids.copy_(updated_slots)
            lru_and_sync_overhead_ms = max(0.0, (t_after_sync - t_wall_a) * 1000.0 - seg_a_gpu_ms) + (time.perf_counter() - t_lru0) * 1000.0
            totals["sync_and_lru_ms"] += lru_and_sync_overhead_ms

            ev_b0 = torch.cuda.Event(enable_timing=True)
            ev_b1 = torch.cuda.Event(enable_timing=True)
            ev_b0.record(cur_stream)
            runner.seg_b_graphs[i].replay()
            ev_b1.record(cur_stream)
            cur_stream.synchronize()
            totals["seg_b_ms"] += ev_b0.elapsed_time(ev_b1)

        th = time.perf_counter()
        runner.head_graph.replay()
        next_tok = int(runner.static_next_tok.item())
        totals["head_ms"] += (time.perf_counter() - th) * 1000.0
        ple_ctx = new_ple_ctx
        pos += 1

    # Also measure single-graph MTP 1-tok & 2-tok draft latency
    m_state = EngineStepState.create_empty()
    mtp_in_ids = torch.tensor([pids[1:] + [next_tok]], dtype=torch.long, device=engine.device)
    _ = drafter.draft_step(p_h4, mtp_in_ids, m_state)
    mtp_runner.sync_from_prefill_state(m_state)
    h1_dummy = p_h4[:, -1:, :].contiguous()
    torch.cuda.synchronize()
    tm = time.perf_counter()
    for _ in range(8):
        _ = mtp_runner.draft_1tok(h1_dummy, next_tok)
    torch.cuda.synchronize()
    mtp_draft_1tok_ms = (time.perf_counter() - tm) * 1000.0 / 8.0

    per_step = {k: round(v / num_steps, 3) for k, v in totals.items()}
    per_step["mtp_draft_1tok_ms"] = round(mtp_draft_1tok_ms, 3)
    per_step["sum_1pos_parts_ms"] = round(sum(v / num_steps for v in totals.values()), 3)
    per_step["uninstrumented_1pos_tpot_ms"] = uninst["tpot_ms"]
    print(f"  [Breakdown per 1-pos token (ms)]: {per_step}", flush=True)
    return {"num_steps": num_steps, "per_step_ms": per_step}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen4-35B-A3B V3.1 Resumable Validation & Benchmark Suite")
    parser.add_argument("--model-dir", type=Path, required=True, help="Path to Qwen4-35B-A3B-FP8 weights")
    parser.add_argument("--out-json", type=Path, default=Path("docs/benchmarks/v3_1_validation_results.json"))
    parser.add_argument("--slots", type=int, default=6144, help="GPU LRU expert slots (default 6144 for RTX 5090 32GB)")
    parser.add_argument("--max-seq-len", type=int, default=2048, help="Static max_seq_len for CUDA Graph buffers")
    parser.add_argument("--diag-gen-tokens", type=int, default=128, help="Output length for Stage 1 MTP alignment diagnosis")
    parser.add_argument("--cache-gen-tokens", type=int, default=128, help="Output length for Stage 2 cache-mode matrix")
    parser.add_argument("--context-lengths", type=int, nargs="+", default=[128, 512, 1024, 1536])
    parser.add_argument("--context-gen-tokens", type=int, default=128)
    parser.add_argument("--skip-eager-ladder", action="store_true", help="Skip Eager arm in context ladder to save time")
    parser.add_argument("--with-breakdown", action="store_true", help="Also run optional Stage 5 timing breakdown")
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=ALL_STAGES,
        default=None,
        help="Explicit subset of stages to run (defaults to synthetic, mtp_diag, cache_modes, context_ladder, qsa_over_2048)",
    )
    parser.add_argument("--resume", action="store_true", help="Skip stages already recorded in --out-json")
    parser.add_argument("--continue-on-error", action="store_true", help="Continue remaining stages even if synthetic fails")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    target_stages = list(args.stages) if args.stages else ["synthetic", "mtp_diag", "cache_modes", "context_ladder", "qsa_over_2048"]
    if args.with_breakdown and "breakdown" not in target_stages:
        target_stages.append("breakdown")

    payload = load_checkpoint(args.out_json) if args.resume else {"metadata": {}, "stages": {}}
    payload["metadata"] = collect_environment_metadata(args)
    atomic_write_json(args.out_json, payload)

    def _need(stage_name: str) -> bool:
        if stage_name not in target_stages:
            return False
        if args.resume and stage_name in payload["stages"]:
            print(f"[RESUME] Skipping already-completed stage '{stage_name}' in {args.out_json}", flush=True)
            return False
        return True

    # Stage 0 runs before loading the 55.2 GiB 35B model (so GPU VRAM is clean for 4-layer synthetic test!)
    if _need("synthetic"):
        syn_res = stage_synthetic()
        payload["stages"]["synthetic"] = syn_res
        atomic_write_json(args.out_json, payload)
        if not syn_res["all_passed"] and not args.continue_on_error:
            print("[ABORT] Synthetic tests failed; fix before spending GPU time on 35B benchmarks.", flush=True)
            return 1

    model_stages = [s for s in ("mtp_diag", "cache_modes", "context_ladder", "qsa_over_2048", "breakdown") if _need(s)]
    if not model_stages:
        print(f"\n[DONE] All requested stages already present in {args.out_json}", flush=True)
        return 0

    from transformers import AutoTokenizer

    print(f"\n[INIT] Loading tokenizer + 35B engine (slots={args.slots}) + MTP + CUDA Graphs ONCE...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    engine = Qwen4SingleGPUEngine.from_pretrained(
        args.model_dir, num_expert_slots=args.slots, miss_batch_size=8, ple_mode="async", prewarm=True
    )
    runner = SegmentedCUDAGraphRunner(engine, max_seq_len=args.max_seq_len)
    drafter = Qwen4MTPDrafter.from_pretrained(args.model_dir, engine)
    mtp_runner = MTPGraphRunner(drafter, max_seq_len=args.max_seq_len)
    runner.capture()
    runner.capture_2pos()
    mtp_runner.capture()

    if _need("mtp_diag"):
        payload["stages"]["mtp_diag"] = stage_mtp_diag(engine, runner, drafter, mtp_runner, tokenizer, args.diag_gen_tokens)
        atomic_write_json(args.out_json, payload)

    if _need("cache_modes"):
        payload["stages"]["cache_modes"] = stage_cache_modes(engine, runner, drafter, mtp_runner, tokenizer, args.cache_gen_tokens)
        atomic_write_json(args.out_json, payload)

    if _need("context_ladder"):
        payload["stages"]["context_ladder"] = stage_context_ladder(
            engine,
            runner,
            drafter,
            mtp_runner,
            tokenizer,
            lengths=args.context_lengths,
            gen_tokens=args.context_gen_tokens,
            include_eager=not args.skip_eager_ladder,
        )
        atomic_write_json(args.out_json, payload)

    if _need("qsa_over_2048"):
        payload["stages"]["qsa_over_2048"] = stage_qsa_over_2048(engine, tokenizer, seq_len=2049, decode_steps=4)
        atomic_write_json(args.out_json, payload)

    if _need("breakdown"):
        payload["stages"]["breakdown"] = stage_breakdown(engine, runner, drafter, mtp_runner, tokenizer, num_steps=16)
        atomic_write_json(args.out_json, payload)

    print(f"\n[ALL DONE] Validation results saved cleanly to {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
