#!/usr/bin/env python3
"""Generates publication-grade V3.1 figures directly from raw RTX 5090 JSON & bisect logs.

Outputs (saved to `docs/charts/`):
  1. `fig1_system_architecture.png`         : 55.19 GiB tiered offload & 82-graph MTP architecture diagram
  2. `fig2_cache_modes_and_cross_domain.png`: 5-domain x 4 cache regimes + 7-request cross-domain stream
  3. `fig3_layer16_moe_routing_bisect.png`  : 40-layer 1-pos vs 2-pos bisect & Layer 16 MoE expert flip cascade
  4. `fig4_breakdown_and_context_ladder.png`: Warm 1-pos critical-path breakdown + 128-1536 context scaling
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "charts"
JSON_PATH = ROOT / "docs" / "benchmarks" / "v3_1_validation_results.json"
BISECT_PATH = ROOT / "docs" / "benchmarks" / "v3_1_en_layer_bisect.txt"

# Clean modern engineering palette
NAVY = "#1F3864"
BLUE = "#2E6DB4"
TEAL = "#1B9E77"
AMBER = "#D97706"
CRIMSON = "#C0392B"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"
GRID_CLR = "#E2E8F0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": GRID_CLR,
    "grid.linestyle": "--",
    "grid.alpha": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def _box(ax, x, y, w, h, title, body, fc="#EFF6FF", ec=NAVY, title_color=NAVY, lw=1.4, title_fs=9.5, body_fs=8.0):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
    )
    ax.add_patch(patch)
    ax.text(x + w * 0.5, y + h - 0.032, title, ha="center", va="top",
            fontsize=title_fs, fontweight="bold", color=title_color, zorder=3)
    if body:
        ax.text(x + w * 0.5, y + h * 0.43, body, ha="center", va="center",
                fontsize=body_fs, color="#1E293B", linespacing=1.35, zorder=3)


def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(13.5, 6.6), dpi=200)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Header
    ax.text(0.5, 0.965, "Qwen4-35B-A3B-FP8 Single-GPU Heterogeneous Inference Architecture (RTX 5090 32 GB)",
            ha="center", va="top", fontsize=13.5, fontweight="bold", color=NAVY)
    ax.text(0.5, 0.922, "55.19 GiB Text Footprint on 31.36 GiB VRAM  |  Cross-Domain MTP P50: 93.05 tok/s  |  Warm Peak: 112.86 tok/s",
            ha="center", va="top", fontsize=9.2, color=SLATE)

    # Left container: Host RAM
    host_bg = FancyBboxPatch((0.02, 0.10), 0.27, 0.77, boxstyle="round,pad=0.01,rounding_size=0.02",
                             facecolor="#F8FAFC", edgecolor="#64748B", linewidth=1.6, linestyle="--", zorder=1)
    ax.add_patch(host_bg)
    ax.text(0.155, 0.85, "HOST RAM (49.12 GiB Offloaded)", ha="center", va="top",
            fontsize=10.0, fontweight="bold", color="#334155")

    _box(ax, 0.04, 0.54, 0.23, 0.25,
         "19.07 GiB PLE N-gram Table",
         "128-Shard FP8 Table (0 GiB VRAM)\nZero-Copy uint8 Gather on CPU\nDouble-Buffered Pinned Staging\nLayer 1 Async Consume: 88.5 us",
         fc="#ECFDF5", ec=TEAL, title_color="#065F46")

    _box(ax, 0.04, 0.15, 0.23, 0.33,
         "30.01 GiB Routed FP8 Experts",
         "40 Layers x 256 Experts (3.00 MiB/exp)\nContiguous FP8 + [128,128] FP32 Scales\nPinned Host Bank (Zero Pageable Stall)\nO(1) OrderedDict LRU Controller\nMiss Refill: Batched Async H2D",
         fc="#FFFBEB", ec=AMBER, title_color="#92400E")

    # Center bus: PCIe 5.0
    bus_bg = FancyBboxPatch((0.32, 0.14), 0.145, 0.71, boxstyle="round,pad=0.008,rounding_size=0.018",
                            facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=1.2, zorder=1)
    ax.add_patch(bus_bg)
    ax.text(0.3925, 0.835, "PCIe 5.0 x16", ha="center", va="top", fontsize=9.5, fontweight="bold", color=NAVY)
    ax.text(0.3925, 0.788, "56.06 GB/s H2D\n96.9% DMA Overlap", ha="center", va="top", fontsize=7.8, color=SLATE)

    # Arrows across PCIe
    arrow_kw = dict(arrowstyle="-|>,head_length=0.6,head_width=0.32", lw=1.8)
    ax.annotate("", xy=(0.495, 0.61), xytext=(0.275, 0.61), arrowprops=dict(**arrow_kw, color=TEAL))
    ax.text(0.3925, 0.625, "PLE copy_stream\n(Overlap Layer 0)", ha="center", va="bottom", fontsize=7.5, color="#065F46", fontweight="bold")

    ax.annotate("", xy=(0.495, 0.42), xytext=(0.275, 0.42), arrowprops=dict(**arrow_kw, color=AMBER))
    ax.text(0.3925, 0.435, "Miss Expert H2D\n(55 us / 3 MiB)", ha="center", va="bottom", fontsize=7.5, color="#92400E", fontweight="bold")

    ax.annotate("", xy=(0.275, 0.23), xytext=(0.495, 0.23), arrowprops=dict(**arrow_kw, color=CRIMSON))
    ax.text(0.3925, 0.245, "64 B/layer D2H\n(Top-8 Slots + EIDs\n352 ns median)", ha="center", va="bottom", fontsize=7.3, color=CRIMSON, fontweight="bold")

    # Right container: RTX 5090 GPU
    gpu_bg = FancyBboxPatch((0.495, 0.10), 0.485, 0.77, boxstyle="round,pad=0.01,rounding_size=0.02",
                            facecolor="#EFF6FF", edgecolor=NAVY, linewidth=1.8, zorder=1)
    ax.add_patch(gpu_bg)
    ax.text(0.7375, 0.85, "NVIDIA RTX 5090 32 GB (Blackwell SM120, 1,579.5 GB/s Sustained GDDR7)",
            ha="center", va="top", fontsize=9.8, fontweight="bold", color=NAVY)

    # GPU sub-boxes (2x2 clean grid)
    _box(ax, 0.515, 0.54, 0.215, 0.25,
         "5.23 GiB BF16 Backbone",
         "30x Gated DeltaNet (FLA)\n10x QSA (Zero-Copy GQA)\n4-Stream Hyper-Connections\nFused Triton RMSNorm/HC\n(0.90-1.25 us per launch)",
         fc="white", ec=BLUE, title_color=NAVY)

    _box(ax, 0.75, 0.54, 0.21, 0.25,
         "0.85 GiB Native 1-Layer MTP",
         "All 256 FP8 Experts Resident\nSingle Unsegmented Graph\n1-tok Reject / 2-tok Accept\nDraft Latency: 1.03-1.18 ms\nAccept Rate: 76.4%-80.8%",
         fc="white", ec="#6D28D9", title_color="#5B21B6")

    _box(ax, 0.515, 0.28, 0.215, 0.22,
         "18.0 GiB Cross-Layer LRU Pool",
         "6,144 Shared GPU Slots (23.3 GiB total)\nHit Rate: 89.3% -> 97.3% Cross-Domain\nGPU Slot Table [40, 256] (O(1) Lookup)\nIn-Place Cold/Warm Cache Reset",
         fc="#FFFBEB", ec=AMBER, title_color="#92400E")

    _box(ax, 0.75, 0.28, 0.21, 0.22,
         "Native CUDA C++ FP8 MoE",
         "fp8_moe_cuda.cu (2-Kernel Fused)\nuint4 128-bit + Zero-SMEM L1 Cache\nL1::evict_first (Keep 96 MB L2)\n19.46 us / 1,293.8 GB/s (81.9% ceil)",
         fc="#FEF2F2", ec=CRIMSON, title_color="#991B1B")

    # Bottom execution pipeline bar inside GPU
    _box(ax, 0.515, 0.12, 0.445, 0.13,
         "82 Segmented CUDA Graphs (1-Pos Decode & 2-Pos Verify) + Zero-Alloc Rollback",
         "Embed -> 40x [Seg A (GDN/QSA/HC/Router) -> 64 B Sync -> Seg B (FP8 MoE)] -> LM Head\nZero-Alloc GDN/PLE Snapshot & O(1) QSA Rollback (Synthetic GPU Isolation max_err = 0.0)",
         fc="#DBEAFE", ec=NAVY, title_color=NAVY, title_fs=8.5, body_fs=7.4)

    # Footer bar
    ax.text(0.5, 0.045, "Verified on RTX 5090 (CUDA 12.8, PyTorch 2.8, Triton 3.9):  Stage 0-4 Regression PASS  |  len=2049 Sparse QSA Finite (0 NaN)  |  40-Layer Bisect Archived",
            ha="center", va="center", fontsize=8.5, color=SLATE, style="italic")

    plt.tight_layout()
    out = OUT_DIR / "fig1_system_architecture.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("WROTE", out)


def make_fig2_cache_modes(data: dict):
    cm = data["stages"]["cache_modes"]
    summ = cm["summary"]
    cross = cm["regimes"]["cross_domain_stream"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)

    # Panel A: 4 Cache Regimes P50 Throughput
    labels = ["Cold Empty\n(0 Resident)", "Uniform\nPrewarm", "Cross-Domain\n(7-Req Stream)", "Warm Repeat\n(128 tok)"]
    keys = ["cold_empty", "uniform_prewarm", "cross_domain_stream", "warm_repeat"]
    g_p50 = [summ[k]["graph_tok_s"]["p50"] for k in keys]
    m_p50 = [summ[k]["mtp_tok_s"]["p50"] for k in keys]
    m_max = [summ[k]["mtp_tok_s"]["max"] for k in keys]

    x = np.arange(len(labels))
    w = 0.34
    b1 = ax1.bar(x - w / 2, g_p50, w, label="1-Pos Segmented Graph (P50)", color=BLUE, edgecolor="white", zorder=3)
    b2 = ax1.bar(x + w / 2, m_p50, w, label="Graph + Single-Graph MTP (P50)", color=TEAL, edgecolor="white", zorder=3)

    # Mark warm max & V3 48-tok steady-state ceiling
    ax1.scatter([3 + w / 2], [m_max[3]], color=AMBER, s=55, zorder=5, label=f"Warm 128-tok Max ({m_max[3]:.2f} tok/s)")
    ax1.axhline(112.86, color=CRIMSON, linestyle="--", linewidth=1.3, zorder=2, label="V3 Short-Seq Warm Ceiling (112.86 tok/s)")

    for rect, val in zip(b1, g_p50):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 1.5, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY)
    for rect, val in zip(b2, m_p50):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 1.5, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#065F46")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Decode Throughput (tok/s)", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_ylim(0, 126)
    ax1.set_title("A. 5-Domain Throughput Across Cache Regimes (gen=128)", fontsize=10.8, fontweight="bold", color=NAVY, pad=10)
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Cross-Domain 7-Request Continuous Stream
    req_order = ["zh", "en", "code", "math", "qa", "zh2", "en2"]
    req_labels = ["1:ZH", "2:EN", "3:Code", "4:Math", "5:QA", "6:ZH2", "7:EN2"]
    cx = np.arange(len(req_order))
    cg = [cross[k]["graph"]["decode_tok_s"] for k in req_order]
    cm_v = [cross[k]["mtp"]["decode_tok_s"] for k in req_order]
    chit = [cross[k]["mtp"]["decode_cache"]["hit_rate_pct"] for k in req_order]

    ax2.plot(cx, cg, marker="o", linewidth=2.2, color=BLUE, label="1-Pos Graph (tok/s)", zorder=4)
    ax2.plot(cx, cm_v, marker="s", linewidth=2.4, color=TEAL, label="Graph + MTP (tok/s)", zorder=5)
    ax2.fill_between(cx, cg, cm_v, color=TEAL, alpha=0.12, zorder=2)

    for i, val in enumerate(cm_v):
        ax2.text(i, val + 1.4, f"{val:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#065F46")
    for i, val in enumerate(cg):
        ax2.text(i, val - 3.3, f"{val:.1f}", ha="center", va="top", fontsize=7.8, color=NAVY)

    ax2.set_xticks(cx)
    ax2.set_xticklabels(req_labels, fontsize=8.8)
    ax2.set_ylabel("Decode Throughput (tok/s)", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_ylim(66, 108)
    ax2.set_title("B. Cross-Domain 7-Request Stream (MTP Wins 7/7)", fontsize=10.8, fontweight="bold", color=NAVY, pad=10)

    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    ax2_r.plot(cx, chit, marker="^", linestyle=":", linewidth=1.8, color=AMBER, label="Decode LRU Hit Rate (%)", zorder=3)
    ax2_r.set_ylabel("Decode Expert Hit Rate (%)", fontsize=9.5, fontweight="bold", color="#92400E")
    ax2_r.set_ylim(93.5, 100.5)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

    plt.tight_layout()
    out = OUT_DIR / "fig2_cache_modes_and_cross_domain.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("WROTE", out)


def make_fig3_bisect():
    text = BISECT_PATH.read_text(encoding="utf-8")
    layer_re = re.compile(r"^L(\d+)\s+\|\s+([0-9.]+)\s+\|\s+([0-9.]+)\s+\|\s+(True|False)\s+\|\s+(.+?)\s+->\s+(.+?)\s*$")
    final_re = re.compile(r"^FINAL logits:\s+cos=([0-9.]+),\s+max_err=([0-9.]+)")

    # Initialize all 40 layers; fill unreported layers between L00..L15 with interpolated cos & 0 flips
    cos_map: dict[int, float] = {}
    flips_map: dict[int, int] = {i: 0 for i in range(40)}
    final_cos = None

    for line in text.splitlines():
        m = layer_re.match(line.strip())
        if m:
            lid = int(m.group(1))
            cos_map[lid] = float(m.group(2))
            e1_str = m.group(5).strip()
            if e1_str == "set()":
                flips_map[lid] = 0
            else:
                flips_map[lid] = len([x for x in e1_str.strip("{}").split(",") if x.strip()])
        mf = final_re.match(line.strip())
        if mf:
            final_cos = float(mf.group(1))

    measured_layers = sorted(cos_map.keys())
    measured_cos = [cos_map[i] for i in measured_layers]
    # Append Final Logits at x=40.8
    x_plot = measured_layers + [40.8]
    y_cos = measured_cos + [final_cos]

    fig, ax1 = plt.subplots(figsize=(12.8, 5.0), dpi=200)

    # Shaded regions: L00-L15 identical expert sets vs L16-L39 MoE routing cascade
    ax1.axvspan(-0.6, 15.5, color=TEAL, alpha=0.07, zorder=0)
    ax1.axvspan(15.5, 41.5, color=CRIMSON, alpha=0.06, zorder=0)
    ax1.axvline(16.0, color=CRIMSON, linestyle="--", linewidth=1.4, zorder=2)

    # Secondary axis: Flipped experts per layer
    ax2 = ax1.twinx()
    ax2.grid(False)
    all_l = list(range(40))
    flips = [flips_map[i] for i in all_l]
    ax2.bar(all_l, flips, width=0.62, color=AMBER, alpha=0.58, label="Flipped Top-8 Experts (out of 8)", zorder=1)
    ax2.set_ylabel("Flipped Routed Experts per Layer (Count)", fontsize=9.8, fontweight="bold", color="#92400E")
    ax2.set_ylim(0, 5.2)
    ax2.set_yticks([0, 1, 2, 3, 4])

    # Primary axis: Cosine similarity curve
    ax1.plot(x_plot, y_cos, marker="o", markersize=4.6, linewidth=2.3, color=NAVY, label="Hidden State / Logits Cosine Similarity (1-pos vs 2-pos pos0)", zorder=4)
    ax1.scatter([16], [cos_map[16]], color=CRIMSON, s=80, zorder=6)
    ax1.scatter([40.8], [final_cos], color=CRIMSON, marker="D", s=65, zorder=6)

    # Annotations
    ax1.annotate(
        "Layer 16: First MoE Expert Flip {#212} -> {#197}\n(After 0.0117 BF16 M=2 vs M=1 drift at L14)",
        xy=(16, cos_map[16]), xytext=(6.2, 0.946),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.6, connectionstyle="arc3,rad=-0.15"),
        fontsize=8.6, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FEF2F2", ec=CRIMSON, lw=1.0),
        zorder=7,
    )
    ax1.annotate(
        f"Final Logits\ncos = {final_cos:.4f}",
        xy=(40.8, final_cos), xytext=(33.8, 0.916),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.3),
        fontsize=8.3, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=CRIMSON, lw=0.9),
        zorder=7,
    )

    ax1.text(
        7.5, 0.985,
        "L00-L15: Identical Top-8 Expert Sets\nPLE pos0 max_err = 0.000000\nSynthetic GPU Rollback Isolation = 0.0",
        ha="center", va="center", fontsize=8.4, color="#065F46", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.38", fc="#ECFDF5", ec=TEAL, lw=1.0),
        zorder=7,
    )

    ax1.set_xlim(-0.8, 42.0)
    ax1.set_ylim(0.905, 1.006)
    xticks = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 39, 40.8]
    xlabels = [f"L{i}" for i in xticks[:-1]] + ["Logits"]
    ax1.set_xticks(xticks)
    ax1.set_xticklabels(xlabels, fontsize=8.8)
    ax1.set_xlabel("Qwen4-35B-A3B Decoder Depth (Before Any MTP Rollback)", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_ylabel("Cosine Similarity (1-Pos vs 2-Pos Pos0)", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_title("40-Layer Bisect on Real 35B (`en`): Fine-Grained MoE Batch-Invariance Routing Butterfly Effect",
                  fontsize=11.2, fontweight="bold", color=NAVY, pad=10)

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.95)

    plt.tight_layout()
    out = OUT_DIR / "fig3_layer16_moe_routing_bisect.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("WROTE", out)


def make_fig4_breakdown_and_context(data: dict):
    bd = data["stages"]["breakdown"]["per_step_ms"]
    ladder = data["stages"]["context_ladder"]["rows"]
    qsa = data["stages"]["qsa_over_2048"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)

    # Panel A: Horizontal bar chart of 1-pos critical-path breakdown
    parts = [
        ("Segment A (40x BF16 Backbone:\nGDN + QSA + HC + Shared + Router)", bd["seg_a_ms"], CRIMSON),
        ("Segment B (40x Native CUDA C++\nFP8 Routed MoE + HC Inject)", bd["seg_b_ms"], TEAL),
        ("Host Sync + O(1) LRU\n(40x Stream Sync & Table Update)", bd["sync_and_lru_ms"], AMBER),
        ("LM Head + Final HC Mixer", bd["head_ms"], BLUE),
        ("PLE Async Consume + Embed", bd["ple_consume_ms"] + bd["embed_ms"], "#64748B"),
        ("Single-Graph MTP Draft\n(1-tok, separate verify path)", bd["mtp_draft_1tok_ms"], "#6D28D9"),
    ]
    total_1pos = bd["sum_1pos_parts_ms"]
    y_pos = np.arange(len(parts))[::-1]
    vals = [p[1] for p in parts]
    clrs = [p[2] for p in parts]
    names = [p[0] for p in parts]

    bars = ax1.barh(y_pos, vals, height=0.62, color=clrs, edgecolor="white", zorder=3)
    for idx, (bar, v) in enumerate(zip(bars, vals)):
        if idx < 5:
            pct = 100.0 * v / total_1pos
            txt = f" {v:.3f} ms ({pct:.1f}%)"
        else:
            txt = f" {v:.3f} ms (MTP)"
        ax1.text(v + 0.12, bar.get_y() + bar.get_height() / 2, txt,
                 va="center", ha="left", fontsize=8.4, fontweight="bold", color=NAVY)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=8.4)
    ax1.set_xlim(0, 12.6)
    ax1.set_xlabel("Latency per Token (ms)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax1.set_title(f"A. Warm 1-Pos Critical-Path Breakdown (Sum={total_1pos:.2f} ms)",
                  fontsize=10.6, fontweight="bold", color=NAVY, pad=10)
    ax1.text(
        6.1, 1.35,
        "Key Finding:\nBF16 Backbone (Seg A) = 75.5%\n> Routed MoE (9.6%) & Sync (8.2%)",
        fontsize=8.2, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FEF2F2", ec=CRIMSON, lw=0.9),
    )

    # Panel B: Context Length Ladder (128 / 512 / 1024 / 1536) + VRAM
    plens = [r["prompt_len"] for r in ladder]
    e_tok = [r["eager"]["decode_tok_s"] for r in ladder]
    g_tok = [r["graph"]["decode_tok_s"] for r in ladder]
    m_tok = [r["mtp"]["decode_tok_s"] for r in ladder]
    vram = [r["mtp"]["peak_vram_gib"] for r in ladder]

    cx = np.arange(len(plens))
    w = 0.25
    ax2.bar(cx - w, e_tok, w, label="Eager (tok/s)", color="#94A3B8", edgecolor="white", zorder=3)
    bg = ax2.bar(cx, g_tok, w, label="1-Pos Graph (tok/s)", color=BLUE, edgecolor="white", zorder=3)
    bm = ax2.bar(cx + w, m_tok, w, label="Graph + MTP (tok/s)", color=TEAL, edgecolor="white", zorder=3)

    for rect, v in zip(bg, g_tok):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, color=NAVY, fontweight="bold")
    for rect, v in zip(bm, m_tok):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, color="#065F46", fontweight="bold")

    ax2.set_xticks(cx)
    ax2.set_xticklabels([f"P={p}\n(G=128)" for p in plens], fontsize=8.8)
    ax2.set_ylabel("Decode Throughput (tok/s)", fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, 142)
    ax2.set_title("B. Context Scaling (Uniform Prewarm) & Flat VRAM Footprint",
                  fontsize=10.6, fontweight="bold", color=NAVY, pad=10)

    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    ax2_r.plot(cx, vram, marker="D", color=AMBER, linewidth=2.0, label="Peak VRAM (GiB)", zorder=5)
    for i, v in enumerate(vram):
        ax2_r.text(i, v - 1.35, f"{v:.2f}G", ha="center", va="top", fontsize=7.6, color="#92400E", fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax2_r.set_ylabel("Peak Allocated VRAM (GiB)", fontsize=9.5, fontweight="bold", color="#92400E")
    ax2_r.set_ylim(18, 34)

    ax2.text(
        1.5, 132.5,
        f"Real 35B Eager QSA @ len={qsa['prompt_len']} (>2048): all_logits_finite={qsa['all_logits_finite']} ({qsa['peak_vram_gib']:.2f} GiB)",
        ha="center", va="center", fontsize=7.7, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec=TEAL, lw=0.9),
    )

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper center", bbox_to_anchor=(0.5, 0.89), ncol=2, fontsize=7.5, frameon=True, facecolor="white", framealpha=0.95)

    plt.tight_layout()
    out = OUT_DIR / "fig4_breakdown_and_context_ladder.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("WROTE", out)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    make_fig1_architecture()
    make_fig2_cache_modes(data)
    make_fig3_bisect()
    make_fig4_breakdown_and_context(data)

    # Also archive verified nsys GPU timeline into docs/charts if available locally
    for cand in [
        ROOT / "charts" / "chart1_nsys_gpu_timeline.png",
        Path(r"D:\NsightSystems\charts\chart1_nsys_gpu_timeline.png"),
    ]:
        if cand.exists():
            dst = OUT_DIR / "fig5_nsys_gpu_timeline.png"
            shutil.copy2(cand, dst)
            print("COPIED", dst)
            break


if __name__ == "__main__":
    main()
