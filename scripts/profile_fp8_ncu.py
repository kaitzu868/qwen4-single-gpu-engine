#!/usr/bin/env python3
"""Minimal reproducible Nsight Compute (`ncu`) driver for Blackwell SM120 FP8 MoE Kernels.

Flushes the 96 MB L2 cache with a 128 MB write right before invoking the FP8 MoE kernels
so `ncu` reports true cold GDDR7 DRAM throughput and Roofline metrics.

Usage:
    ncu --set basic --kernel-name regex:"_fp8_|_reduce_experts" \
        --launch-skip 3 --launch-count 3 python scripts/profile_fp8_ncu.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen4_engine.kernels.fp8_moe import FP8MoEWorkspace, fused_fp8_moe_decode_1tok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-extra", action="store_true")
    args = parser.parse_args()

    device = "cuda"
    H, I, K = 2048, 512, 8
    torch.manual_seed(42)
    x = torch.randn((H,), dtype=torch.bfloat16, device=device)
    gu_w = (torch.randn((16, 2 * I, H), device=device) * 0.5).to(torch.float8_e4m3fn)
    gu_s = torch.rand((16, (2 * I) // 128, H // 128), dtype=torch.float32, device=device) * 0.05 + 0.01
    dn_w = (torch.randn((16, H, I), device=device) * 0.5).to(torch.float8_e4m3fn)
    dn_s = torch.rand((16, H // 128, I // 128), dtype=torch.float32, device=device) * 0.05 + 0.01
    slots = torch.arange(K, dtype=torch.int32, device=device)
    rw = F.softmax(torch.randn((K,), device=device), dim=-1)
    ws = FP8MoEWorkspace(K, I, H, device=device, max_tokens=1)
    flush = torch.empty((128 * 1024 * 1024 // 4,), dtype=torch.float32, device=device)

    if args.sweep_extra:
        total_bytes = K * (2 * I * H + H * I) + K * ((2 * I // 128) * (H // 128) + (H // 128) * (I // 128)) * 4
        for bn, nw, ns in [(4, 4, 3), (4, 8, 3), (4, 4, 4), (8, 8, 3), (8, 8, 4)]:
            gc = {"BLOCK_N": bn, "BLOCK_K": 128, "num_warps": nw, "num_stages": ns}
            dc = {"BLOCK_N": 16, "BLOCK_K": 128, "num_warps": 4, "num_stages": 2}
            for _ in range(5):
                fused_fp8_moe_decode_1tok(x, gu_w, gu_s, dn_w, dn_s, slots, rw, ws=ws, gu_cfg=gc, dn_cfg=dc)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fused_fp8_moe_decode_1tok(x, gu_w, gu_s, dn_w, dn_s, slots, rw, ws=ws, gu_cfg=gc, dn_cfg=dc)
            ts = []
            for _ in range(100):
                flush.zero_()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                g.replay()
                e1.record()
                e1.synchronize()
                ts.append(e0.elapsed_time(e1) * 1000.0)
            ts.sort()
            m = ts[len(ts) // 2]
            print(f"GU BN={bn:2d} nw={nw} ns={ns} -> {m:.2f} us ({total_bytes / (m * 1e-6) / 1e9:.1f} GB/s)")
        return

    # 1 warmup call (launch 0..2), then 128 MB L2 flush, then 1 timed cold call (launch 3..5) for ncu!
    fused_fp8_moe_decode_1tok(x, gu_w, gu_s, dn_w, dn_s, slots, rw, ws=ws)
    torch.cuda.synchronize()
    flush.zero_()
    torch.cuda.synchronize()
    fused_fp8_moe_decode_1tok(x, gu_w, gu_s, dn_w, dn_s, slots, rw, ws=ws)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
