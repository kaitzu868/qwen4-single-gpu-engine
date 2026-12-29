#!/usr/bin/env python3
"""从 RTX 5090 真实 V3.1 JSON 与 40 层二分日志自动生成全套中文高清展示图。

输出目录 `docs/charts/`：
  1. `fig1_system_architecture.png`         ：55.19 GiB 单卡异构显存分层与 82 段 CUDA Graph 架构图
  2. `fig2_cache_modes_and_cross_domain.png`：5 领域 4 档缓存态吞吐与跨领域 7 请求爬坡图
  3. `fig3_layer16_moe_routing_bisect.png`  ：40 层逐层余弦与 Layer 16 MoE 路由翻转蝴蝶效应图
  4. `fig4_breakdown_and_context_ladder.png`：热态 1-Pos 耗时拆解与 128-1536 上下文扩展图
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

NAVY = "#1F3864"
BLUE = "#2E6DB4"
TEAL = "#1B9E77"
AMBER = "#D97706"
CRIMSON = "#C0392B"
SLATE = "#475569"
GRID_CLR = "#E2E8F0"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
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
    ax.text(x + w * 0.5, y + h - 0.028, title, ha="center", va="top",
            fontsize=title_fs, fontweight="bold", color=title_color, zorder=3)
    if body:
        ax.text(x + w * 0.5, y + h * 0.42, body, ha="center", va="center",
                fontsize=body_fs, color="#1E293B", linespacing=1.4, zorder=3)


def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(13.6, 6.7), dpi=200)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 标题
    ax.text(0.5, 0.968, "Qwen4-35B-A3B-FP8 单卡异构推理引擎架构全景（RTX 5090 32 GB）",
            ha="center", va="top", fontsize=14.0, fontweight="bold", color=NAVY)
    ax.text(0.5, 0.922, "31.36 GiB 显存承载 55.19 GiB 纯文本权重  |  跨领域连续请求 MTP 中位 93.05 tok/s  |  热缓存稳态峰值 112.86 tok/s",
            ha="center", va="top", fontsize=9.2, color=SLATE)

    # 左侧：主机内存
    host_bg = FancyBboxPatch((0.02, 0.10), 0.27, 0.77, boxstyle="round,pad=0.01,rounding_size=0.02",
                             facecolor="#F8FAFC", edgecolor="#64748B", linewidth=1.6, linestyle="--", zorder=1)
    ax.add_patch(host_bg)
    ax.text(0.155, 0.855, "主机内存 Host RAM（卸载 49.12 GiB）", ha="center", va="top",
            fontsize=9.8, fontweight="bold", color="#334155")

    _box(ax, 0.04, 0.54, 0.23, 0.25,
         "19.07 GiB PLE 词表",
         "128 分片 FP8 词表（0 常驻显存）\nCPU 侧零拷贝 uint8 索引读取\n双缓冲锁页暂存区异步预取\n第 1 层异步消费中位：88.5 μs",
         fc="#ECFDF5", ec=TEAL, title_color="#065F46")

    _box(ax, 0.04, 0.15, 0.23, 0.33,
         "30.01 GiB 路由 FP8 专家库",
         "40 层 × 256 专家（单专家 3.00 MiB）\n连续 FP8 权重与 [128,128] FP32 缩放因子\n全量锁页内存（规避 Pageable 阻塞）\nO(1) OrderedDict 动态 LRU 管理\n缺失补载：分批异步 H2D",
         fc="#FFFBEB", ec=AMBER, title_color="#92400E")

    # 中间：PCIe 5.0 总线
    bus_bg = FancyBboxPatch((0.32, 0.14), 0.145, 0.71, boxstyle="round,pad=0.008,rounding_size=0.018",
                            facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=1.2, zorder=1)
    ax.add_patch(bus_bg)
    ax.text(0.3925, 0.835, "PCIe 5.0 x16", ha="center", va="top", fontsize=9.6, fontweight="bold", color=NAVY)
    ax.text(0.3925, 0.788, "H2D 实测 56.06 GB/s\n计算拷贝重叠 96.9%", ha="center", va="top", fontsize=7.8, color=SLATE)

    arrow_kw = dict(arrowstyle="-|>,head_length=0.6,head_width=0.32", lw=1.8)
    ax.annotate("", xy=(0.495, 0.61), xytext=(0.275, 0.61), arrowprops=dict(**arrow_kw, color=TEAL))
    ax.text(0.3925, 0.625, "PLE 独立复制流\n（与第 0 层重叠）", ha="center", va="bottom", fontsize=7.6, color="#065F46", fontweight="bold")

    ax.annotate("", xy=(0.495, 0.42), xytext=(0.275, 0.42), arrowprops=dict(**arrow_kw, color=AMBER))
    ax.text(0.3925, 0.435, "缺失专家异步 H2D\n（约 55 μs / 3 MiB）", ha="center", va="bottom", fontsize=7.6, color="#92400E", fontweight="bold")

    ax.annotate("", xy=(0.275, 0.23), xytext=(0.495, 0.23), arrowprops=dict(**arrow_kw, color=CRIMSON))
    ax.text(0.3925, 0.245, "每层 64 B 回传 D2H\n（Top-8 槽位与编号\n中位 352 ns）", ha="center", va="bottom", fontsize=7.4, color=CRIMSON, fontweight="bold")

    # 右侧：RTX 5090 显存
    gpu_bg = FancyBboxPatch((0.495, 0.10), 0.485, 0.77, boxstyle="round,pad=0.01,rounding_size=0.02",
                            facecolor="#EFF6FF", edgecolor=NAVY, linewidth=1.8, zorder=1)
    ax.add_patch(gpu_bg)
    ax.text(0.7375, 0.855, "RTX 5090 32 GB 显存（Blackwell SM120，GDDR7 实测流式上限 1,579.5 GB/s）",
            ha="center", va="top", fontsize=9.6, fontweight="bold", color=NAVY)

    _box(ax, 0.515, 0.54, 0.215, 0.25,
         "5.23 GiB BF16 主干常驻",
         "30 层 Gated DeltaNet（FLA）\n10 层 QSA 稀疏注意力（零拷贝 GQA）\n4 路超连接 Hyper-Connections\nTriton 融合 RMSNorm 与 HC\n（单次启动 0.90–1.25 μs）",
         fc="white", ec=BLUE, title_color=NAVY)

    _box(ax, 0.75, 0.54, 0.21, 0.25,
         "0.85 GiB 原生 1 层 MTP",
         "256 个 FP8 专家全部常驻显存\n单张无分段 CUDA Graph 捕获\n1-tok 拒绝 / 2-tok 接受双图\n单图草稿耗时：1.03–1.18 ms\n跨领域接受率：76.4%–80.8%",
         fc="white", ec="#6D28D9", title_color="#5B21B6")

    _box(ax, 0.515, 0.28, 0.215, 0.22,
         "18.0 GiB 跨层共享 LRU 槽池",
         "6,144 槽动态共享（显存总占 23.3 GiB）\n命中率：首次 89.3% -> 跨领域 97.3%\nGPU 槽表 [40, 256] 支持 O(1) 查槽\n支持原地冷清空与均匀预热",
         fc="#FFFBEB", ec=AMBER, title_color="#92400E")

    _box(ax, 0.75, 0.28, 0.21, 0.22,
         "原生 CUDA C++ FP8 MoE 核",
         "fp8_moe_cuda.cu（双核融合无归约核）\nuint4 128-bit 访存 + 零共享内存走 L1\nL1::evict_first 保留 96 MB L2 复用\n冷访存 19.46 μs / 1,293.8 GB/s（81.9%）",
         fc="#FEF2F2", ec=CRIMSON, title_color="#991B1B")

    _box(ax, 0.515, 0.12, 0.445, 0.13,
         "82 段 CUDA Graph（单位置解码与双位置验证）+ 零分配状态回滚",
         "Embed -> 40 × [Segment A（主干与路由）-> 64 B 查槽 -> Segment B（FP8 MoE）] -> LM Head\nGDN 与 PLE 零分配快照回滚 + QSA O(1) 指针回退（真机合成隔离测试 max_err = 0.0）",
         fc="#DBEAFE", ec=NAVY, title_color=NAVY, title_fs=8.8, body_fs=7.6)

    ax.text(0.5, 0.045, "RTX 5090 真机验证（CUDA 12.8、PyTorch 2.8、Triton 3.9）：Stage 0–4 全通过  |  2049 长度稀疏 QSA 无 NaN  |  40 层二分日志已归档",
            ha="center", va="center", fontsize=8.5, color=SLATE)

    plt.tight_layout()
    out = OUT_DIR / "fig1_system_architecture.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("WROTE", out)


def make_fig1_architecture_en():
    fig, ax = plt.subplots(figsize=(13.6, 6.7), dpi=200)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.968, "Qwen4-35B-A3B-FP8 Single-GPU Heterogeneous Inference Engine (RTX 5090 32 GB)",
            ha="center", va="top", fontsize=13.5, fontweight="bold", color=NAVY)
    ax.text(0.5, 0.922, "55.19 GiB text weights on 31.36 GiB VRAM  |  Cross-domain MTP P50: 93.05 tok/s  |  Warm steady peak: 112.86 tok/s",
            ha="center", va="top", fontsize=9.0, color=SLATE)

    host_bg = FancyBboxPatch((0.02, 0.10), 0.27, 0.77, boxstyle="round,pad=0.01,rounding_size=0.02",
                             facecolor="#F8FAFC", edgecolor="#64748B", linewidth=1.6, linestyle="--", zorder=1)
    ax.add_patch(host_bg)
    ax.text(0.155, 0.855, "Host RAM (49.12 GiB Offloaded)", ha="center", va="top",
            fontsize=9.6, fontweight="bold", color="#334155")

    _box(ax, 0.04, 0.54, 0.23, 0.25,
         "19.07 GiB PLE Table",
         "128-shard FP8 table (0 resident VRAM)\nZero-copy uint8 CPU gather\nPinned double-buffered async prefetch\nLayer 1 async consume P50: 88.5 us",
         fc="#ECFDF5", ec=TEAL, title_color="#065F46", body_fs=7.8)

    _box(ax, 0.04, 0.15, 0.23, 0.33,
         "30.01 GiB Routed FP8 Experts",
         "40 layers x 256 experts (3.00 MiB each)\nContiguous FP8 + [128,128] FP32 scales\nFully pinned host memory (non-blocking)\nO(1) OrderedDict dynamic LRU pool\nBatched async H2D miss refill",
         fc="#FFFBEB", ec=AMBER, title_color="#92400E", body_fs=7.7)

    bus_bg = FancyBboxPatch((0.32, 0.14), 0.145, 0.71, boxstyle="round,pad=0.008,rounding_size=0.018",
                            facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=1.2, zorder=1)
    ax.add_patch(bus_bg)
    ax.text(0.3925, 0.835, "PCIe 5.0 x16", ha="center", va="top", fontsize=9.5, fontweight="bold", color=NAVY)
    ax.text(0.3925, 0.788, "56.06 GB/s H2D\n96.9% DMA overlap", ha="center", va="top", fontsize=7.8, color=SLATE)

    arrow_kw = dict(arrowstyle="-|>,head_length=0.6,head_width=0.32", lw=1.8)
    ax.annotate("", xy=(0.495, 0.61), xytext=(0.275, 0.61), arrowprops=dict(**arrow_kw, color=TEAL))
    ax.text(0.3925, 0.625, "PLE Copy Stream\n(overlaps Layer 0)", ha="center", va="bottom", fontsize=7.5, color="#065F46", fontweight="bold")

    ax.annotate("", xy=(0.495, 0.42), xytext=(0.275, 0.42), arrowprops=dict(**arrow_kw, color=AMBER))
    ax.text(0.3925, 0.435, "Async Expert Refill\n(~55 us / 3 MiB)", ha="center", va="bottom", fontsize=7.5, color="#92400E", fontweight="bold")

    ax.annotate("", xy=(0.275, 0.23), xytext=(0.495, 0.23), arrowprops=dict(**arrow_kw, color=CRIMSON))
    ax.text(0.3925, 0.245, "64 B/layer D2H\n(Top-8 slots & IDs\n352 ns P50)", ha="center", va="bottom", fontsize=7.3, color=CRIMSON, fontweight="bold")

    gpu_bg = FancyBboxPatch((0.495, 0.10), 0.485, 0.77, boxstyle="round,pad=0.01,rounding_size=0.02",
                            facecolor="#EFF6FF", edgecolor=NAVY, linewidth=1.8, zorder=1)
    ax.add_patch(gpu_bg)
    ax.text(0.7375, 0.855, "RTX 5090 32 GB VRAM (Blackwell SM120, 1,579.5 GB/s measured GDDR7 streaming ceiling)",
            ha="center", va="top", fontsize=9.2, fontweight="bold", color=NAVY)

    _box(ax, 0.515, 0.54, 0.215, 0.25,
         "5.23 GiB BF16 Backbone",
         "30x Gated DeltaNet (FLA)\n10x QSA Sparse Attn (zero-copy GQA)\n4-Stream Hyper-Connections\nFused Triton RMSNorm & HC\n(0.90-1.25 us per launch)",
         fc="white", ec=BLUE, title_color=NAVY, body_fs=7.7)

    _box(ax, 0.75, 0.54, 0.21, 0.25,
         "0.85 GiB Native 1-Layer MTP",
         "All 256 FP8 experts resident in VRAM\nSingle unsegmented CUDA Graph\n1-tok reject / 2-tok accept graphs\nSingle-graph draft: 1.03-1.18 ms\nCross-domain accept: 76.4%-80.8%",
         fc="white", ec="#6D28D9", title_color="#5B21B6", body_fs=7.6)

    _box(ax, 0.515, 0.28, 0.215, 0.22,
         "18.0 GiB Cross-Layer LRU Pool",
         "6,144 shared slots (23.3 GiB total)\nHit rate: 89.3% -> 97.3% cross-domain\n[40, 256] GPU table for O(1) lookup\nIn-place cold clear & uniform prewarm",
         fc="#FFFBEB", ec=AMBER, title_color="#92400E", body_fs=7.5)

    _box(ax, 0.75, 0.28, 0.21, 0.22,
         "Native CUDA C++ FP8 MoE",
         "fp8_moe_cuda.cu (2-kernel fused)\nuint4 128-bit loads + 0-SMEM L1 path\nL1::evict_first preserves 96 MB L2\nCold 19.46 us / 1,293.8 GB/s (81.9%)",
         fc="#FEF2F2", ec=CRIMSON, title_color="#991B1B", body_fs=7.5)

    _box(ax, 0.515, 0.12, 0.445, 0.13,
         "82-Segment CUDA Graphs (1-Pos Decode & 2-Pos Verify) + Zero-Alloc Rollback",
         "Embed -> 40 x [Segment A (Backbone & Router) -> 64 B Lookup -> Segment B (FP8 MoE)] -> LM Head\nZero-alloc GDN & PLE snapshot rollback + O(1) QSA pointer rollback (synthetic isolation max_err = 0.0)",
         fc="#DBEAFE", ec=NAVY, title_color=NAVY, title_fs=8.5, body_fs=7.4)

    ax.text(0.5, 0.045, "Verified on RTX 5090 (CUDA 12.8, PyTorch 2.8, Triton 3.9): Stages 0-4 PASS  |  len=2049 QSA finite  |  40-layer bisect archived",
            ha="center", va="center", fontsize=8.3, color=SLATE)

    plt.tight_layout()
    out = OUT_DIR / "fig1_system_architecture_en.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("WROTE", out)


def make_fig2_cache_modes(data: dict):
    cm = data["stages"]["cache_modes"]
    summ = cm["summary"]
    cross = cm["regimes"]["cross_domain_stream"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.3), dpi=200)

    # 左图：4 档缓存态 P50 吞吐
    labels = ["完全冷池\n（0 槽常驻）", "均匀预热\n（默认启动）", "跨领域连续流\n（7 条请求）", "同 Prompt 热复现\n（128 token）"]
    keys = ["cold_empty", "uniform_prewarm", "cross_domain_stream", "warm_repeat"]
    g_p50 = [summ[k]["graph_tok_s"]["p50"] for k in keys]
    m_p50 = [summ[k]["mtp_tok_s"]["p50"] for k in keys]
    m_max = [summ[k]["mtp_tok_s"]["max"] for k in keys]

    x = np.arange(len(labels))
    w = 0.34
    b1 = ax1.bar(x - w / 2, g_p50, w, label="单位置分段 Graph（P50）", color=BLUE, edgecolor="white", zorder=3)
    b2 = ax1.bar(x + w / 2, m_p50, w, label="分段 Graph + 单图 MTP（P50）", color=TEAL, edgecolor="white", zorder=3)

    ax1.scatter([3 + w / 2], [m_max[3]], color=AMBER, s=58, zorder=5, label=f"128 token 热态最高（{m_max[3]:.2f} tok/s）")
    ax1.axhline(112.86, color=CRIMSON, linestyle="--", linewidth=1.3, zorder=2, label="V3 短序列热池峰值（112.86 tok/s）")

    for rect, val in zip(b1, g_p50):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 1.5, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY)
    for rect, val in zip(b2, m_p50):
        lbl = f"{val:.2f}" if abs(val - 93.05) < 0.05 else f"{val:.1f}"
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 1.5, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#065F46")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("解码吞吐（tok/s）", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_ylim(0, 128)
    ax1.set_title("A. 5 领域在 4 种缓存态下的实测吞吐对比（生成 128 token）", fontsize=10.6, fontweight="bold", color=NAVY, pad=10)
    ax1.legend(loc="upper left", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.94)

    # 右图：跨领域 7 请求连续流
    req_order = ["zh", "en", "code", "math", "qa", "zh2", "en2"]
    req_labels = ["1:中文", "2:英文", "3:代码", "4:数学", "5:问答", "6:中文2", "7:英文2"]
    cx = np.arange(len(req_order))
    cg = [cross[k]["graph"]["decode_tok_s"] for k in req_order]
    cm_v = [cross[k]["mtp"]["decode_tok_s"] for k in req_order]
    chit = [cross[k]["mtp"]["decode_cache"]["hit_rate_pct"] for k in req_order]

    ax2.plot(cx, cg, marker="o", linewidth=2.2, color=BLUE, label="单位置 Graph（tok/s）", zorder=4)
    ax2.plot(cx, cm_v, marker="s", linewidth=2.4, color=TEAL, label="Graph + MTP（tok/s）", zorder=5)
    ax2.fill_between(cx, cg, cm_v, color=TEAL, alpha=0.12, zorder=2)

    for i, val in enumerate(cm_v):
        ax2.text(i, val + 1.4, f"{val:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#065F46")
    for i, val in enumerate(cg):
        ax2.text(i, val - 3.3, f"{val:.1f}", ha="center", va="top", fontsize=7.8, color=NAVY)

    ax2.set_xticks(cx)
    ax2.set_xticklabels(req_labels, fontsize=8.8)
    ax2.set_ylabel("解码吞吐（tok/s）", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_ylim(66, 108)
    ax2.set_title("B. 跨领域 7 请求连续流（MTP 7/7 全面领先）", fontsize=10.6, fontweight="bold", color=NAVY, pad=10)

    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    ax2_r.plot(cx, chit, marker="^", linestyle=":", linewidth=1.8, color=AMBER, label="Decode 阶段专家命中率（%）", zorder=3)
    ax2_r.set_ylabel("Decode 专家命中率（%）", fontsize=9.5, fontweight="bold", color="#92400E")
    ax2_r.set_ylim(93.5, 100.5)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.94)

    plt.tight_layout()
    out = OUT_DIR / "fig2_cache_modes_and_cross_domain.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("WROTE", out)


def make_fig3_bisect():
    text = BISECT_PATH.read_text(encoding="utf-8")
    layer_re = re.compile(r"^L(\d+)\s+\|\s+([0-9.]+)\s+\|\s+([0-9.]+)\s+\|\s+(True|False)\s+\|\s+(.+?)\s+->\s+(.+?)\s*$")
    final_re = re.compile(r"^FINAL logits:\s+cos=([0-9.]+),\s+max_err=([0-9.]+)")

    cos_map: dict[int, float] = {}
    flips_map: dict[int, int] = {i: 0 for i in range(40)}
    final_cos = None

    for line in text.splitlines():
        m = layer_re.match(line.strip())
        if m:
            lid = int(m.group(1))
            cos_map[lid] = float(m.group(2))
            e1_str = m.group(5).strip()
            flips_map[lid] = 0 if e1_str == "set()" else len([x for x in e1_str.strip("{}").split(",") if x.strip()])
        mf = final_re.match(line.strip())
        if mf:
            final_cos = float(mf.group(1))

    measured_layers = sorted(cos_map.keys())
    measured_cos = [cos_map[i] for i in measured_layers]
    x_plot = measured_layers + [40.8]
    y_cos = measured_cos + [final_cos]

    fig, ax1 = plt.subplots(figsize=(13.0, 5.1), dpi=200)

    ax1.axvspan(-0.6, 15.5, color=TEAL, alpha=0.07, zorder=0)
    ax1.axvspan(15.5, 41.5, color=CRIMSON, alpha=0.06, zorder=0)
    ax1.axvline(16.0, color=CRIMSON, linestyle="--", linewidth=1.4, zorder=2)

    ax2 = ax1.twinx()
    ax2.grid(False)
    all_l = list(range(40))
    flips = [flips_map[i] for i in all_l]
    ax2.bar(all_l, flips, width=0.62, color=AMBER, alpha=0.58, label="单层 Top-8 路由翻转专家数（共 8 个）", zorder=1)
    ax2.set_ylabel("每层翻转的路由专家个数", fontsize=9.8, fontweight="bold", color="#92400E")
    ax2.set_ylim(0, 5.2)
    ax2.set_yticks([0, 1, 2, 3, 4])

    ax1.plot(x_plot, y_cos, marker="o", markersize=4.6, linewidth=2.3, color=NAVY, label="隐藏状态与 Logits 余弦相似度（1-pos 对 2-pos 第 0 位）", zorder=4)
    ax1.scatter([16], [cos_map[16]], color=CRIMSON, s=82, zorder=6)
    ax1.scatter([40.8], [final_cos], color=CRIMSON, marker="D", s=68, zorder=6)

    ax1.annotate(
        "Layer 16 首次触发专家翻转：{#212} -> {#197}\n（此前 L14 仅累积 0.0117 的 BF16 归约差）",
        xy=(16, cos_map[16]), xytext=(4.8, 0.946),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.6, connectionstyle="arc3,rad=-0.15"),
        fontsize=8.6, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.38", fc="#FEF2F2", ec=CRIMSON, lw=1.0),
        zorder=7,
    )
    ax1.annotate(
        f"最终 Logits\ncos = {final_cos:.4f}",
        xy=(40.8, final_cos), xytext=(33.4, 0.916),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.3),
        fontsize=8.4, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.30", fc="white", ec=CRIMSON, lw=0.9),
        zorder=7,
    )

    ax1.text(
        7.5, 0.985,
        "L00–L15：Top-8 路由专家集合完全一致\nPLE 第 0 位误差 = 0.000000\n真机合成回滚零污染隔离 = 0.0",
        ha="center", va="center", fontsize=8.4, color="#065F46", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.40", fc="#ECFDF5", ec=TEAL, lw=1.0),
        zorder=7,
    )

    ax1.set_xlim(-0.8, 42.0)
    ax1.set_ylim(0.905, 1.006)
    xticks = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 39, 40.8]
    xlabels = [f"L{i}" for i in xticks[:-1]] + ["Logits"]
    ax1.set_xticks(xticks)
    ax1.set_xticklabels(xlabels, fontsize=8.8)
    ax1.set_xlabel("Qwen4-35B-A3B 解码层深度（首次验证，尚未发生回滚）", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_ylabel("余弦相似度（1-Pos 对 2-Pos 第 0 位）", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_title("真实 35B 模型 40 层逐层二分定位（英文样本）：细粒度 MoE 批不变性路由蝴蝶效应",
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.3), dpi=200)

    # 左图：热态 1-Pos 关键路径拆解
    parts = [
        ("Segment A（40 层 BF16 主干：\nGDN + QSA + HC + 共享专家 + 路由）", bd["seg_a_ms"], CRIMSON),
        ("Segment B（40 层原生 CUDA C++\nFP8 路由 MoE 与 HC 注入）", bd["seg_b_ms"], TEAL),
        ("主机同步与 O(1) LRU 更新\n（40 次流同步与槽表维护）", bd["sync_and_lru_ms"], AMBER),
        ("LM Head 与终层 HC 混合", bd["head_ms"], BLUE),
        ("PLE 异步消费与 Embedding", bd["ple_consume_ms"] + bd["embed_ms"], "#64748B"),
        ("单图 MTP 草稿（独立路径参考\n1-tok 拒绝分支）", bd["mtp_draft_1tok_ms"], "#6D28D9"),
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
            txt = f" {v:.3f} ms（{pct:.1f}%）"
        else:
            txt = f" {v:.3f} ms（MTP）"
        ax1.text(v + 0.12, bar.get_y() + bar.get_height() / 2, txt,
                 va="center", ha="left", fontsize=8.3, fontweight="bold", color=NAVY)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=8.3)
    ax1.set_xlim(0, 13.0)
    ax1.set_xlabel("单 token 耗时（ms）", fontsize=9.8, fontweight="bold", color=NAVY)
    ax1.set_title(f"A. 热态 1-Pos 关键路径拆解（合计 {total_1pos:.2f} ms）",
                  fontsize=10.6, fontweight="bold", color=NAVY, pad=10)
    ax1.text(
        6.0, 1.35,
        "核心实测结论：\nBF16 主干（Seg A）占 75.5%\n远超路由 MoE（9.6%）与同步（8.2%）",
        fontsize=8.2, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.38", fc="#FEF2F2", ec=CRIMSON, lw=0.9),
    )

    # 右图：128-1536 上下文阶梯 + 显存峰值
    plens = [r["prompt_len"] for r in ladder]
    e_tok = [r["eager"]["decode_tok_s"] for r in ladder]
    g_tok = [r["graph"]["decode_tok_s"] for r in ladder]
    m_tok = [r["mtp"]["decode_tok_s"] for r in ladder]
    vram = [r["mtp"]["peak_vram_gib"] for r in ladder]

    cx = np.arange(len(plens))
    w = 0.25
    ax2.bar(cx - w, e_tok, w, label="Eager（tok/s）", color="#94A3B8", edgecolor="white", zorder=3)
    bg = ax2.bar(cx, g_tok, w, label="单位置 Graph（tok/s）", color=BLUE, edgecolor="white", zorder=3)
    bm = ax2.bar(cx + w, m_tok, w, label="Graph + MTP（tok/s）", color=TEAL, edgecolor="white", zorder=3)

    for rect, v in zip(bg, g_tok):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, color=NAVY, fontweight="bold")
    for rect, v in zip(bm, m_tok):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, color="#065F46", fontweight="bold")

    ax2.set_xticks(cx)
    ax2.set_xticklabels([f"输入 {p}\n（输出 128）" for p in plens], fontsize=8.6)
    ax2.set_ylabel("解码吞吐（tok/s）", fontsize=9.8, fontweight="bold", color=NAVY)
    ax2.set_ylim(0, 144)
    ax2.set_title("B. 上下文长度阶梯（均匀预热）与显存平稳曲线",
                  fontsize=10.6, fontweight="bold", color=NAVY, pad=10)

    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    ax2_r.plot(cx, vram, marker="D", color=AMBER, linewidth=2.0, label="显存峰值（GiB）", zorder=5)
    for i, v in enumerate(vram):
        ax2_r.text(i, v - 1.35, f"{v:.2f}G", ha="center", va="top", fontsize=7.6, color="#92400E", fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax2_r.set_ylabel("峰值分配显存（GiB）", fontsize=9.5, fontweight="bold", color="#92400E")
    ax2_r.set_ylim(18, 34)

    ax2.text(
        1.5, 134.0,
        f"真实 35B 超 2048 稀疏 QSA（长度 {qsa['prompt_len']}）：全程有限无 NaN（峰值显存 {qsa['peak_vram_gib']:.2f} GiB）",
        ha="center", va="center", fontsize=7.7, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.30", fc="#ECFDF5", ec=TEAL, lw=0.9),
    )

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper center", bbox_to_anchor=(0.5, 0.89), ncol=2, fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)

    plt.tight_layout()
    out = OUT_DIR / "fig4_breakdown_and_context_ladder.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("WROTE", out)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    make_fig1_architecture()
    make_fig1_architecture_en()
    make_fig2_cache_modes(data)
    make_fig3_bisect()
    make_fig4_breakdown_and_context(data)

    nsys_cand = ROOT / "charts" / "chart1_nsys_gpu_timeline.png"
    if nsys_cand.exists():
        dst = OUT_DIR / "fig5_nsys_gpu_timeline.png"
        shutil.copy2(nsys_cand, dst)
        print("COPIED", dst)


if __name__ == "__main__":
    main()
