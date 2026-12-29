#!/usr/bin/env python3
"""Zero-GPU artifact & documentation consistency verifier (Python stdlib only).

Checks that checked-in RTX 5090 benchmark JSON/logs, architecture/benchmark figures,
relative Markdown links, and headline metrics cited in README.md, README_EN.md,
and docs/benchmarks/FINAL_BENCHMARK_REPORT.md all agree.

Usage:
    python scripts/check_results.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "docs" / "benchmarks"
CHART_DIR = ROOT / "docs" / "charts"

REQUIRED_FILES = [
    "LICENSE",
    "README.md",
    "README_EN.md",
    "docs/architecture.md",
    "docs/benchmarks/FINAL_BENCHMARK_REPORT.md",
    "docs/benchmarks/cuda_vs_triton_fp8_results.json",
    "docs/benchmarks/qwen4_stage1_to_4_results.json",
    "docs/benchmarks/v3_1_validation_results.json",
    "docs/benchmarks/v3_1_en_layer_bisect.txt",
    "docs/benchmarks/qwen4_5090_nsys_stats.txt",
    "docs/charts/fig1_system_architecture.png",
    "docs/charts/fig1_system_architecture_en.png",
    "docs/charts/fig2_cache_modes_and_cross_domain.png",
    "docs/charts/fig3_layer16_moe_routing_bisect.png",
    "docs/charts/fig4_breakdown_and_context_ladder.png",
    "docs/charts/fig5_nsys_gpu_timeline.png",
]


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _check_relative_links(md_path: Path) -> int:
    text = md_path.read_text(encoding="utf-8")
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    checked = 0
    for target in link_re.findall(text):
        target = target.strip()
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        clean = target.split("#", 1)[0]
        if not clean:
            continue
        resolved = (md_path.parent / clean).resolve()
        _assert(resolved.exists(), f"Broken link in {md_path.relative_to(ROOT)}: {target}")
        checked += 1
    return checked


def main() -> int:
    for rel in REQUIRED_FILES:
        _assert((ROOT / rel).is_file(), f"Missing required artifact: {rel}")

    cuda_j = json.loads((BENCH_DIR / "cuda_vs_triton_fp8_results.json").read_text(encoding="utf-8"))
    s14_j = json.loads((BENCH_DIR / "qwen4_stage1_to_4_results.json").read_text(encoding="utf-8"))
    v31_j = json.loads((BENCH_DIR / "v3_1_validation_results.json").read_text(encoding="utf-8"))
    bisect_txt = (BENCH_DIR / "v3_1_en_layer_bisect.txt").read_text(encoding="utf-8")

    # 1. Native CUDA C++ FP8 MoE kernel numbers
    cc = cuda_j["cuda_cpp"]
    _assert(abs(cc["cold_192m_us"] - 19.46) < 1e-6, f"Unexpected cold_192m_us: {cc['cold_192m_us']}")
    _assert(abs(cc["cold_192m_gbps"] - 1293.8) < 1e-6, f"Unexpected cold_192m_gbps: {cc['cold_192m_gbps']}")
    _assert(abs(cc["pct_of_hw_streaming"] - 81.9) < 1e-6, f"Unexpected pct_of_hw_streaming: {cc['pct_of_hw_streaming']}")
    _assert(abs(cc["cold_2tok_us"] - 32.77) < 1e-6, f"Unexpected cold_2tok_us: {cc['cold_2tok_us']}")
    _assert(cc["max_abs_err_vs_triton"] == 0.0, f"Unexpected max_abs_err_vs_triton: {cc['max_abs_err_vs_triton']}")
    _assert(abs(cc["speedup_vs_pytorch"] - 79.24) < 1e-6, f"Unexpected speedup_vs_pytorch: {cc['speedup_vs_pytorch']}")

    # 2. Stage 1-4 V3 end-to-end ablations
    _assert(s14_j["stage1_ple_ab"]["exact_match"] is True, "Stage 1 PLE exact_match should be True")
    s2_6144 = [row for row in s14_j["stage2_slot_sweep"] if row["num_slots"] == 6144][0]
    _assert(abs(s2_6144["hit_rate_pct"] - 89.3) < 1e-6, f"Unexpected 6144-slot hit rate: {s2_6144['hit_rate_pct']}")
    _assert(abs(s14_j["stage3_segmented_graph"]["graph"]["tpot_ms"] - 10.94) < 1e-6, "Unexpected Stage 3 TPOT")
    _assert(abs(s14_j["stage3_segmented_graph"]["graph"]["decode_tok_s"] - 91.40) < 1e-6, "Unexpected Stage 3 tok/s")
    _assert(abs(s14_j["stage4_mtp_speculative"]["mtp_graph_tpot_ms"] - 8.86) < 1e-6, "Unexpected Stage 4 MTP TPOT")
    _assert(abs(s14_j["stage4_mtp_speculative"]["mtp_graph_tok_s"] - 112.86) < 1e-6, "Unexpected Stage 4 MTP tok/s")

    # 3. V3.1 validation suite
    stages = v31_j["stages"]
    _assert(stages["synthetic"]["all_passed"] is True, "V3.1 synthetic stage did not pass")
    _assert(stages["mtp_diag"]["summary"]["total_prompts"] == 6, "Expected 6 prompts in mtp_diag")
    _assert(stages["mtp_diag"]["summary"]["exact_match_count"] == 0, "Expected exact_match_count == 0")

    cm = stages["cache_modes"]["summary"]
    _assert(abs(cm["cold_empty"]["mtp_tok_s"]["p50"] - 73.11) < 1e-6, "Unexpected cold_empty MTP P50")
    _assert(abs(cm["uniform_prewarm"]["mtp_tok_s"]["p50"] - 75.67) < 1e-6, "Unexpected uniform_prewarm MTP P50")
    _assert(abs(cm["cross_domain_stream"]["mtp_tok_s"]["p50"] - 93.05) < 1e-6, "Unexpected cross_domain MTP P50")
    _assert(abs(cm["warm_repeat"]["mtp_tok_s"]["max"] - 106.84) < 1e-6, "Unexpected warm_repeat MTP max")

    qsa = stages["qsa_over_2048"]
    _assert(qsa["prompt_len"] == 2049 and qsa["all_logits_finite"] is True, "Unexpected QSA >2048 status")

    bd = stages["breakdown"]["per_step_ms"]
    _assert(abs(bd["seg_a_ms"] - 9.541) < 1e-6, "Unexpected breakdown seg_a_ms")
    _assert(abs(bd["sync_and_lru_ms"] - 1.038) < 1e-6, "Unexpected breakdown sync_and_lru_ms")

    # 4. 40-layer bisect log sanity
    _assert("L16" in bisect_txt and "212" in bisect_txt and "197" in bisect_txt, "Layer 16 flip missing in bisect log")

    # 5. Headline parity across README.md, README_EN.md, and benchmark report
    readme_tokens = ["19.46", "1,293.8", "81.9%", "91.40", "93.05", "112.86", "73.11", "75.67", "106.84", "2049"]
    for doc_rel in ["README.md", "README_EN.md", "docs/benchmarks/FINAL_BENCHMARK_REPORT.md"]:
        doc_path = ROOT / doc_rel
        content = doc_path.read_text(encoding="utf-8")
        for tok in readme_tokens:
            _assert(tok in content, f"Token '{tok}' missing from {doc_rel}")

    link_count = sum(
        _check_relative_links(ROOT / rel)
        for rel in ["README.md", "README_EN.md", "docs/architecture.md", "docs/benchmarks/FINAL_BENCHMARK_REPORT.md"]
    )

    print(
        f"OK: verified {len(REQUIRED_FILES)} artifacts, {link_count} relative links, "
        "and headline parity across CUDA/V3/V3.1 JSON logs and docs."
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1)
